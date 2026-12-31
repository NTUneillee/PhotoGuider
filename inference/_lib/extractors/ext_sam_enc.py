"""Per-crop SAM ENCODER features (faithful port of the benchmark extractor chain).

Stages:
  1+B. SAM full-image embeddings (256-d per image) and image patch norms (64x64), one forward per image batch
  2. SAM candidate sub-image embeddings (256-d per crop)
  A. hand-crafted scalars (5 features): sam_emb_norm/var/kurt/cos_to_image/pid_norm_rank
  B. 5 per-crop spatial scalars from the patch norms
  C. point-prompt SAM mask features (5 per crop)

Reads invocation scratch/cands.parquet, writes invocation scratch/feat_sam_enc_{handcrafted,spatial,mask}.parquet.
Run with sam_env.
"""
from job_contract import extraction_job
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import stats
from segment_anything import SamPredictor

sys.stdout.reconfigure(line_buffering=True)

FLMS_K10 = None
# The live InSPyReNet subject mask is computed in the main process (feat_saliency) and consumed
# there by every other mask feature. This extractor runs in its own environment, so the one feature
# here that compares the SAM mask against the subject mask (sam_mask_vs_inspy_iou) receives that
# same live mask through the job scratch (subject_masks.pkl, written by Extractors.deep). No cache
# is read; a missing file yields 0.
SUBJECT_MASKS = None   # bound per job to scratch/subject_masks.pkl
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared
from oom_retry import is_gpu_memory_error, retry_same  # noqa: E402

IMG_EMB = None
CAND_EMB = None
IMG_PATCH = None
A_FEATS = None
B_FEATS = None
C_FEATS = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 4
SAM_INPUT = 1024
EMB_DIM = 256

SAM_PIXEL_MEAN = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
SAM_PIXEL_STD = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)

T0 = time.time()

# The image patch norms (64 x 64 = 4,096 float32 values per image) stay in this process for the current job.
# They used to round-trip through a 4,096-column Parquet file, ~0.3 s per job. Files that already exist (a
# resumed batch run) are still read.
_JOB = {}


def _cand_matrix(embs):
    """(n, 256) float32 candidate embeddings in the memory order the Parquet round trip produced: one row
    comes back C-ordered (strides (1024, 4)), several rows as a column-major block (Fortran order); the axis-1
    reductions of stage enc.A (norm, std, kurtosis) depend on that order in their last bits."""
    return np.ascontiguousarray(embs) if len(embs) == 1 else np.asfortranarray(embs)


def _patch_cube(flat):
    """(n, 4096) patch norms -> the (n, 64, 64) float32 array exactly as the Parquet round trip produced it.
    pyarrow hands pandas a column-major block, so the (n, 4096) matrix is Fortran-ordered, the reshape is a
    strided view and astype keeps that order; the per-image sums and standard deviations of stage enc.B
    depend on that memory order in their last bits (for n > 1)."""
    return np.asfortranarray(flat).reshape(len(flat), 64, 64).astype(np.float32)


def log(msg): print(f"[{time.time()-T0:6.0f}s] {msg}", flush=True)


def preprocess_for_sam(pil_img):
    img = pil_img.resize((SAM_INPUT, SAM_INPUT), Image.BILINEAR)
    arr = np.array(img).astype(np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1)


def _encode_oom_safe(sam_model, tensors, reduce, memo=True):
    """Forward a batch through the SAM image encoder. The batch is the unit of the numerics: a per-item
    forward differs from the batch forward in the last bits. On a transient CUDA OOM (the GPU is shared
    with the other resident extractor workers) the allocator cache is freed and the *same* batch is
    retried; if it still does not fit, the job fails (oom_retry.GpuMemoryExhausted) instead of silently
    changing the features. ``memo=False``: the caller keeps the result of this exact batch itself, so the
    encoder memo's input hashing and host copy (~45 ms per batch of four) are skipped; the forward is the same."""
    encode = sam_model.image_encoder if memo else getattr(sam_model.image_encoder, "forward_unmemoised",
                                                          sam_model.image_encoder)

    def fwd():
        x = torch.stack(tensors).to(DEVICE)
        x = (x - SAM_PIXEL_MEAN.to(DEVICE)) / SAM_PIXEL_STD.to(DEVICE)
        with torch.no_grad():
            feat = encode(x)  # (B, 256, 64, 64)
        return reduce(feat).float().cpu().numpy()
    return retry_same(fwd, is_gpu_memory_error, torch.cuda.empty_cache,
                      f"SAM encoder: a batch of {len(tensors)} images", log=log)


_IMGSTATS, _IMGSTATS_MAX = {}, 512   # ordered image digests of a batch -> (mean embeddings, patch norms)


def _digest_of(path, pil):
    """Image content digest, computed once per path per job (the files of a job do not change during it)."""
    d = _JOB.setdefault("digests", {})
    if path not in d:
        d[path] = _shared.image_digest(pil)
    return d[path]


def image_batch_stats(sam_model, pils, keys=None):
    """(mean embeddings (B, 256), patch norms (B, 64, 64)) of a batch of full images, from ONE encoder forward
    of exactly that batch (both reductions are taken from the same output, as the separate enc.1 / enc.B
    forwards returned identical outputs through the encoder memo). Kept per ordered batch of image contents,
    so a repeat costs neither the resize nor the encoder memo's input hashing."""
    key = tuple(keys) if keys is not None else tuple(_shared.image_digest(p) for p in pils)
    hit = _IMGSTATS.get(key)
    if hit is None:
        tensors = [preprocess_for_sam(p) for p in pils]

        def fwd():
            x = torch.stack(tensors).to(DEVICE)
            x = (x - SAM_PIXEL_MEAN.to(DEVICE)) / SAM_PIXEL_STD.to(DEVICE)
            with torch.no_grad():
                feat = sam_model.image_encoder(x)  # (B, 256, 64, 64)
            return feat.mean(dim=(2, 3)).float().cpu().numpy(), feat.norm(dim=1).float().cpu().numpy()
        hit = retry_same(fwd, is_gpu_memory_error, torch.cuda.empty_cache,
                         f"SAM encoder: a batch of {len(tensors)} images", log=log)
        while len(_IMGSTATS) >= _IMGSTATS_MAX:
            _IMGSTATS.pop(next(iter(_IMGSTATS)))
        _IMGSTATS[key] = hit
    return hit[0].copy(), hit[1].copy()


def encode_batch_mean(sam_model, tensors, memo=True):
    """Mean-pool SAM (256, 64, 64) feature → (256,)."""
    return _encode_oom_safe(sam_model, tensors, lambda f: f.mean(dim=(2, 3)), memo)


# ─────────── Stages enc.1 + enc.B-encode: full-image embeddings and patch norms ───────────
def stage_image_stats(sam_model):
    """Per image: the mean SAM embedding (256-d, enc.1) and the 64x64 patch norms (enc.B), both from one encoder
    forward per batch of BATCH images in photo order (image_batch_stats). A table whose file exists (a resumed run)
    is not replaced."""
    need_emb, need_patch = not IMG_EMB.exists(), not IMG_PATCH.exists()
    if not (need_emb or need_patch):
        log("[enc.1/B] image embeddings and patch norms exist, skip"); return
    df = pd.read_parquet(FLMS_K10).sort_values("photo_id").reset_index(drop=True)
    pid_to_img = {p: g.image_path.iloc[0] for p, g in df.groupby("photo_id")}
    pids_sorted = sorted(pid_to_img)
    pids, embs, patches = [], [], []
    for i in range(0, len(pids_sorted), BATCH):
        chunk = []
        for pid in pids_sorted[i:i + BATCH]:
            try:
                chunk.append((pid, Image.open(pid_to_img[pid]).convert("RGB")))
            except Exception as e:   # never skip an image: the batches behind it would regroup
                raise RuntimeError(f"SAM encoder: cannot read the image of photo {pid}") from e
        emb, norms = image_batch_stats(sam_model, [im for _, im in chunk],
                                       [_digest_of(pid_to_img[p], im) for p, im in chunk])
        pids.extend(p for p, _ in chunk); embs.append(emb); patches.extend(n.flatten() for n in norms)
    if need_emb:
        _JOB["img_emb"] = (pids, np.concatenate(embs))
    if need_patch:
        _JOB["img_patch"] = (pids, np.stack(patches))
    log(f"  kept image embeddings / patch norms ({len(pids)} images)")


# ─────────── Stage enc.2: cand sub-image embeddings ───────────
# Pooled candidate embeddings of exact candidate batches, kept across jobs in this worker. A batch is keyed by
# every member's image content and integer crop box, in order (same members, same order, same batch size), so a
# hit is the stored result of the identical forward; a hit also skips cropping, resizing and the encoder memo's
# input hashing. Photo-sized frames only: a panorama's 120 views would pay more to hash than they reuse.
_CHUNKS, _CHUNKS_MAX, CHUNK_CACHE_MAX_ROWS = {}, 4096, 32


def stage_44_2_cand_emb(sam_model):
    if CAND_EMB.exists():
        log("[enc.2] cand emb exists, skip"); return
    log("=" * 60); log("[enc.2] FLMS 5000 cand sub-image embeddings"); log("=" * 60)
    df = pd.read_parquet(FLMS_K10).sort_values("photo_id").reset_index(drop=True)
    pid_to_img = {p: g.image_path.iloc[0] for p, g in df.groupby("photo_id")}
    pid_to_wh = {p: (float(g.img_w.iloc[0]), float(g.img_h.iloc[0]))
                  for p, g in df.groupby("photo_id")}
    use_cache = len(df) <= CHUNK_CACHE_MAX_ROWS and df.photo_id.nunique() <= 8   # lazy crops need every image open

    img_cache, img_keys = {}, {}
    items = []   # ((pid, rank), image key, integer box, crop or None)
    for i, row in enumerate(df.itertuples(index=False)):
        pid = row.photo_id
        if pid not in img_cache:
            img_cache[pid] = Image.open(pid_to_img[pid]).convert("RGB")
            img_keys[pid] = _digest_of(pid_to_img[pid], img_cache[pid])
            if len(img_cache) > 8:
                oldest = next(iter(img_cache))
                if oldest != pid: del img_cache[oldest]
        img = img_cache[pid]
        W_img, H_img = img.size
        ref_W, ref_H = pid_to_wh[pid]
        box = _shared.scaled_box(row.x1, row.y1, row.x2, row.y2, ref_W, ref_H, W_img, H_img)
        # crops are taken while the image is open (as before); with the cache they are taken lazily below,
        # from the same decoded image
        full = box == (0, 0, W_img, H_img)      # a whole-image crop: keep the image itself (same pixels)
        items.append(((pid, int(row.dpp_rank)), img_keys.get(pid), box,
                      img if full else (None if use_cache else img.crop(box)), full))

    log(f"  prepared {len(items)} cand crops, encoding ...")
    chunks = [items[i:i + BATCH] for i in range(0, len(items), BATCH)]
    whole = [all(c[4] for c in ch) for ch in chunks]
    keys = [(SAM_INPUT, tuple((c[1], c[2]) for c in ch)) if use_cache else None for ch in chunks]
    # the batches to forward, in order; ``known`` holds this frame's cached batches from the start (a store below may
    # evict them from _CHUNKS) and each forwarded batch (a repeated batch is forwarded once)
    todo, planned, known = [], set(), {}
    for k, ch in enumerate(chunks):
        if whole[k] or (use_cache and (keys[k] in planned or keys[k] in known)):
            continue
        if use_cache and keys[k] in _CHUNKS:
            known[keys[k]] = _CHUNKS[keys[k]]
            continue
        todo.append(k); planned.add(keys[k])
    after = {k: (todo[n + 1] if n + 1 < len(todo) else None) for n, k in enumerate(todo)}

    def inputs(k):      # the encoder inputs of batch k, exactly as the serial loop built them
        return [preprocess_for_sam(c[3] if c[3] is not None else img_cache[c[0][0]].crop(c[2])) for c in chunks[k]]

    from concurrent.futures import ThreadPoolExecutor
    out_idxs = []; out_embs = []
    t0 = time.time(); hits = 0
    # the next batch's cropping and resizing run on a helper thread during the current batch's forward
    with ThreadPoolExecutor(max_workers=1) as tp:
        ahead = {todo[0]: tp.submit(inputs, todo[0])} if todo else {}
        for k, chunk in enumerate(chunks):
            idxs = [c[0] for c in chunk]
            if whole[k]:
                # every crop is its whole image (e.g. a panorama view): the batch is a full-image batch whose stats
                # are kept per ordered image contents (enc.1 computed the same batch), i.e. the identical forward
                emb = image_batch_stats(sam_model, [c[3] for c in chunk], [c[1] for c in chunk])[0]
            elif k in ahead:
                tensors = ahead.pop(k).result()
                if after[k] is not None:
                    ahead[after[k]] = tp.submit(inputs, after[k])
                # a cached batch is kept by _CHUNKS itself: no encoder memo for it
                emb = encode_batch_mean(sam_model, tensors, memo=not use_cache)
                del tensors
                if use_cache:
                    while len(_CHUNKS) >= _CHUNKS_MAX:
                        _CHUNKS.pop(next(iter(_CHUNKS)))
                    _CHUNKS[keys[k]] = known[keys[k]] = emb.copy()
            else:
                hits += 1
                emb = known[keys[k]].copy()
            out_idxs.extend(idxs); out_embs.append(emb)
            if k % 50 == 0:
                log(f"  {k * BATCH + len(chunk)}/{len(items)} ({time.time()-t0:.0f}s)")
    if use_cache:
        log(f"  candidate batches reused: {hits}/{-(-len(items) // BATCH)}")
    meta = pd.DataFrame({"photo_id": [x[0] for x in out_idxs], "dpp_rank": [x[1] for x in out_idxs]})
    _JOB["cand_emb"] = (meta, np.concatenate(out_embs))
    log(f"  kept candidate embeddings ({len(out_idxs)} candidates)")


# ─────────── Stage enc.A: hand-crafted scalars ───────────
def stage_46_A():
    if A_FEATS.exists():
        log("[enc.A] features exist, skip"); return
    log("=" * 60); log("[enc.A] Hand-crafted scalars from SAM cand emb"); log("=" * 60)
    # each table from memory (rebuilt in the Parquet round trip's memory order) or, for a resumed run whose file
    # exists, from that file
    canonical = [f"e{j}" for j in range(EMB_DIM)]       # the in-memory tables' order
    e_cols = canonical
    if "cand_emb" in _JOB:
        df_cand, embs = _JOB["cand_emb"]
        cand_e = _cand_matrix(embs.astype(np.float32))
    else:
        df_cand = pd.read_parquet(CAND_EMB)
        e_cols = [c for c in df_cand.columns if c.startswith("e")]   # both files aligned on these names, as before
        if sorted(e_cols) != sorted(canonical):
            raise RuntimeError(f"SAM encoder: {CAND_EMB.name} does not hold the {EMB_DIM} embedding columns")
        cand_e = df_cand[e_cols].values.astype(np.float32)
    if "img_emb" in _JOB:      # read row by row into fresh 1-D arrays, as itertuples did, in e_cols' order
        img_pids, img_embs = _JOB["img_emb"]
        order = [int(c[1:]) for c in e_cols]
        img_e_lookup = {pid: np.array(img_embs[i][order], dtype=np.float32) for i, pid in enumerate(img_pids)}
    else:
        df_img = pd.read_parquet(IMG_EMB)
        img_e_lookup = {r.photo_id: np.array([getattr(r, c) for c in e_cols], dtype=np.float32)
                        for r in df_img.itertuples(index=False)}

    cand_norm = np.linalg.norm(cand_e, axis=1)
    cand_var = cand_e.std(axis=1)
    cand_kurt = stats.kurtosis(cand_e, axis=1)
    cand_e_norm = cand_e / (cand_norm[:, None] + 1e-9)
    cos_to_img = np.zeros(len(df_cand))
    for i, pid in enumerate(df_cand["photo_id"].values):
        img_e = img_e_lookup[pid]
        img_e_n = img_e / (np.linalg.norm(img_e) + 1e-9)
        cos_to_img[i] = float(np.dot(cand_e_norm[i], img_e_n))

    df_out = pd.DataFrame({
        "photo_id": df_cand["photo_id"].values,
        "dpp_rank": df_cand["dpp_rank"].values,
        "sam_emb_norm": cand_norm.astype(np.float32),
        "sam_emb_var": cand_var.astype(np.float32),
        "sam_emb_kurt": cand_kurt.astype(np.float32),
        "sam_cos_to_image": cos_to_img.astype(np.float32),
    })
    df_out["sam_pid_norm_rank"] = (
        df_out.groupby("photo_id")["sam_emb_norm"]
              .rank(method="min", ascending=False).astype(int) - 1
    )
    df_out.to_parquet(A_FEATS, index=False)
    log(f"  saved {A_FEATS.name}")


# ─────────── Stage enc.B-compute: per-cand spatial scalars ───────────
def stage_46_B_compute():
    if B_FEATS.exists():
        log("[enc.B-comp] features exist, skip"); return
    log("=" * 60); log("[enc.B-comp] Per-cand spatial scalars"); log("=" * 60)
    if "img_patch" in _JOB:
        pids, flat = _JOB["img_patch"]
        patch_mat = _patch_cube(flat)
        pid_to_idx = {pid: i for i, pid in enumerate(pids)}
    else:
        df_patch = pd.read_parquet(IMG_PATCH)
        p_cols = [c for c in df_patch.columns if c.startswith("p") and c != "photo_id"]
        patch_mat = df_patch[p_cols].values.reshape(len(df_patch), 64, 64).astype(np.float32)
        pid_to_idx = {r.photo_id: i for i, r in enumerate(df_patch.itertuples(index=False))}

    df_cands = pd.read_parquet(FLMS_K10).sort_values("photo_id").reset_index(drop=True)
    out_rows = []
    for row in df_cands.itertuples(index=False):
        pid = row.photo_id
        if pid not in pid_to_idx:      # no patch norms for this photo: fail instead of zero features
            raise RuntimeError(f"SAM encoder: no patch norms for photo {pid}")
        patch_norms = patch_mat[pid_to_idx[pid]]
        ref_W, ref_H = float(row.img_w), float(row.img_h)
        fx1 = max(0, min(int(round(row.x1 / ref_W * 64)), 63))
        fy1 = max(0, min(int(round(row.y1 / ref_H * 64)), 63))
        fx2 = max(fx1 + 1, min(int(round(row.x2 / ref_W * 64)), 64))
        fy2 = max(fy1 + 1, min(int(round(row.y2 / ref_H * 64)), 64))
        region = patch_norms[fy1:fy2, fx1:fx2]
        mask = np.zeros_like(patch_norms, dtype=bool)
        mask[fy1:fy2, fx1:fx2] = True
        outside = patch_norms[~mask]
        # a full-frame box has no outside region, so all four candidate statistics are zeroed, not
        # only the ratio; every panorama view is scored this way, matching the shipped models.
        if region.size == 0 or outside.size == 0:
            out_rows.append((pid, int(row.dpp_rank), 0.0, 0.0, 0.0, 0.0, float(patch_norms.sum())))
            continue
        cand_mean = float(region.mean()); cand_max = float(region.max())
        cand_std = float(region.std())
        outside_mean = float(outside.mean())
        cand_to_out = cand_mean / (outside_mean + 1e-9)
        img_total = float(patch_norms.sum())
        out_rows.append((pid, int(row.dpp_rank), cand_mean, cand_max, cand_std,
                          cand_to_out, img_total))
    df_out = pd.DataFrame(out_rows, columns=[
        "photo_id", "dpp_rank",
        "sam_cand_norm_mean", "sam_cand_norm_max", "sam_cand_norm_std",
        "sam_cand_to_outside_ratio", "sam_image_total_norm",
    ])
    df_out.to_parquet(B_FEATS, index=False)
    log(f"  saved {B_FEATS.name}")


# ─────────── Stage enc.C: point-prompt mask features ───────────
def stage_46_C_lite(sam_model):
    if C_FEATS.exists():
        log("[enc.C-lite] mask features exist, skip"); return
    log("=" * 60); log("[enc.C-lite] Point-prompt SAM mask features"); log("=" * 60)
    predictor = SamPredictor(sam_model)
    masks_inspy = pickle.load(open(SUBJECT_MASKS, "rb")) if SUBJECT_MASKS and Path(SUBJECT_MASKS).exists() else {}
    log(f"subject masks for {len(masks_inspy)} images" if masks_inspy else "no subject masks -> sam_mask_vs_inspy_iou = 0")

    df_cands = pd.read_parquet(FLMS_K10).sort_values("photo_id").reset_index(drop=True)
    pid_to_img = {p: g.image_path.iloc[0] for p, g in df_cands.groupby("photo_id")}

    out_rows = []
    img_cache = {}
    t0 = time.time(); last = t0
    current_pid = None
    for i, row in enumerate(df_cands.itertuples(index=False)):
        pid = row.photo_id
        if pid != current_pid:
            if pid not in img_cache:
                try:
                    img = Image.open(pid_to_img[pid]).convert("RGB")
                    img_cache[pid] = np.array(img)
                    if len(img_cache) > 4:
                        oldest = next(iter(img_cache))
                        if oldest != pid: del img_cache[oldest]
                except Exception as e:   # fail instead of zero mask features
                    raise RuntimeError(f"SAM encoder: cannot read the image of photo {pid}") from e
            _shared.set_image_cached(predictor, img_cache[pid])
            current_pid = pid

        H_img, W_img = img_cache[pid].shape[0], img_cache[pid].shape[1]
        ref_W, ref_H = float(row.img_w), float(row.img_h)
        x1, y1, x2, y2 = _shared.scaled_box(row.x1, row.y1, row.x2, row.y2, ref_W, ref_H, W_img, H_img)
        cand_area = (x2 - x1) * (y2 - y1)
        cand_cx = (x1 + x2) / 2
        cand_cy = (y1 + y2) / 2
        try:
            masks, scores, _ = _shared.gpu_retry(lambda: predictor.predict(
                point_coords=np.array([[cand_cx, cand_cy]]),
                point_labels=np.array([1]),
                multimask_output=False,
            ), "SAM point prompt")
            mask = masks[0].astype(bool)
        except Exception as exc:
            raise RuntimeError(f"SAM mask extraction failed for photo {pid} rank {int(row.dpp_rank)}") from exc

        cand_mask = mask[y1:y2, x1:x2]
        mask_area = float(cand_mask.sum())
        sam_mask_area_ratio = mask_area / max(cand_area, 1)
        if mask_area >= 1:
            ys, xs = np.where(cand_mask)
            mask_cx = xs.mean() + x1; mask_cy = ys.mean() + y1
            sam_mask_centered_x = abs(mask_cx - cand_cx) / max(x2 - x1, 1)
            sam_mask_centered_y = abs(mask_cy - cand_cy) / max(y2 - y1, 1)
            top_touch = cand_mask[0, :].sum()
            bot_touch = cand_mask[-1, :].sum() if cand_mask.shape[0] > 1 else 0
            left_touch = cand_mask[:, 0].sum()
            right_touch = cand_mask[:, -1].sum() if cand_mask.shape[1] > 1 else 0
            boundary_pixels = top_touch + bot_touch + left_touch + right_touch
            sam_mask_boundary_touch = float(boundary_pixels) / max(mask_area, 1)
        else:
            sam_mask_centered_x = 0.5; sam_mask_centered_y = 0.5
            sam_mask_boundary_touch = 0.0

        sam_mask_vs_inspy_iou = 0.0
        if pid in masks_inspy:
            inspy_mask = masks_inspy[pid][2]
            inspy_resized = np.array(Image.fromarray(inspy_mask).resize(
                (W_img, H_img), Image.NEAREST)) >= 64
            inspy_cand = inspy_resized[y1:y2, x1:x2]
            inter = (cand_mask & inspy_cand).sum()
            union = (cand_mask | inspy_cand).sum()
            sam_mask_vs_inspy_iou = float(inter / max(union, 1))

        out_rows.append((pid, int(row.dpp_rank), sam_mask_area_ratio,
                          sam_mask_centered_x, sam_mask_centered_y,
                          sam_mask_boundary_touch, sam_mask_vs_inspy_iou))

        if time.time() - last > 30:
            rate = (i + 1) / (time.time() - t0)
            eta = (len(df_cands) - i - 1) / rate / 60
            log(f"  {i+1}/{len(df_cands)} cands ({eta:.1f} min ETA)")
            last = time.time()

    df_out = pd.DataFrame(out_rows, columns=[
        "photo_id", "dpp_rank",
        "sam_mask_area_ratio", "sam_mask_centered_x", "sam_mask_centered_y",
        "sam_mask_boundary_touch", "sam_mask_vs_inspy_iou",
    ])
    df_out.to_parquet(C_FEATS, index=False)
    log(f"  saved {C_FEATS.name}")


# ─────────── Main ───────────
def load():
    _shared.get_sam()


@extraction_job({'FLMS_K10': 'cands.parquet', 'SUBJECT_MASKS': 'subject_masks.pkl', 'IMG_EMB': 'feat_sam_image_embeddings.parquet', 'CAND_EMB': 'feat_sam_cand_embeddings.parquet', 'IMG_PATCH': 'feat_sam_image_patch_norms.parquet', 'A_FEATS': 'feat_sam_enc_handcrafted.parquet', 'B_FEATS': 'feat_sam_enc_spatial.parquet', 'C_FEATS': 'feat_sam_enc_mask.parquet'})
def run(args=None):
    sam_model = _shared.get_sam()
    _JOB.clear()
    bg, handle = (args or {}).get("decoder_background"), None
    if bg:
        import ext_sam_dec
        try:
            handle = ext_sam_dec.start_background(bg)   # this job's decoder chain, during the encoder's forwards
        except Exception:
            handle = None                 # the decoder op runs the chain itself
    try:
        stage_image_stats(sam_model)
        stage_44_2_cand_emb(sam_model)
        stage_46_A()
        stage_46_B_compute()
        stage_46_C_lite(sam_model)
    finally:
        _JOB.clear()
        if handle is not None:
            ext_sam_dec.finish_background(handle)       # before this op's ACK: never outlives the job's files


def main():
    print("[extractor] SAM-encoder: SAM encoder feature chain start", flush=True)
    load()
    run()
    elapsed = (time.time() - T0) / 60
    msg = f"SAM encoder features done ({elapsed:.1f}min): A+B+C-lite all cached"
    log(msg)
    print(f"[extractor] SAM-encoder: {msg}", flush=True)


if __name__ == "__main__":
    try: main()
    except Exception as e:
        print(traceback.format_exc(), flush=True)
        print(f"[extractor] SAM-encoder: SAM encoder ERROR: {str(e)[:120]}", flush=True)
        sys.exit(1)

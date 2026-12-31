"""Per-crop CLIP-L multi-prompt similarity features (faithful port of the benchmark extractor).

For each candidate crop:
  - crop the bbox from the original image (image coords)
  - HF CLIP-L (openai/clip-vit-large-patch14, fp16) image embedding
  - cosine similarity with the 8 reference composition prompts (identical to the cached features)
  - 10 features: 8 clip_sim_{key} + clip_max_sim + clip_top3_mean_sim

Reads invocation scratch/cands.parquet, writes invocation scratch/feat_clip.parquet. Run with the main venv (transformers + CUDA).
"""
from job_contract import extraction_job
import functools
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.stdout.reconfigure(line_buffering=True)

FLMS_K10 = None
OUT = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared


# IDENTICAL prompts + keys to the cached FCDB features
REF_PROMPTS = [
    "a well-composed professional photograph",
    "a balanced composition with clear subject",
    "leading lines and depth in the composition",
    "rule of thirds composition",
    "symmetrical aesthetic composition",
    "negative space around the subject",
    "a centered subject framing",
    "dynamic off-center composition",
]
PROMPT_KEYS = ["pro", "balanced", "leading", "thirds", "symmetric",
               "negspace", "centered", "dynamic"]
@functools.cache
def _ref_embs():
    """Normalized text embeddings of the reference prompts (8, 768); the prompts never change, so a
    resident worker computes them once (a failed computation is not cached)."""
    clip_proc, clip_model = _shared.get_clip()
    device = next(clip_model.parameters()).device

    def compute():
        with torch.no_grad():
            text_in = clip_proc(text=REF_PROMPTS, return_tensors="pt", padding=True).to(device)
            ref_embs = clip_model.get_text_features(**text_in)
            if hasattr(ref_embs, "pooler_output"):
                ref_embs = ref_embs.pooler_output
            ref_embs = ref_embs / (ref_embs.norm(dim=-1, keepdim=True) + 1e-9)
            return ref_embs.cpu().float().numpy()
    return _shared.gpu_retry(compute, "CLIP prompt embeddings")


def load():
    """Load (and memoise) the CLIP-L model. The reference prompt embeddings are computed by the first job,
    in the job's own execution context, and kept."""
    _shared.get_clip()




def _cpu_batches(df, clip_proc):
    """[(pixel_values (CPU, float32), [(photo_id, dpp_rank), ...]), ...] in batches of 32, exactly as run
    feeds them to the model: crops, then the CLIP processor."""
    cur_batch, cur_keys = [], []
    last_pid = None; last_img = None
    BATCH = 32
    for i, r in enumerate(df.itertuples(index=False)):
        pid = r.photo_id
        if pid != last_pid:
            try:
                last_img = Image.open(r.image_path).convert("RGB")
                last_pid = pid
            except Exception as exc:
                raise RuntimeError(f"cannot decode candidate image {r.image_path}") from exc
        try:
            cand_crop = last_img.crop((int(r.x1), int(r.y1), int(r.x2), int(r.y2)))
            if cand_crop.size[0] < 8 or cand_crop.size[1] < 8:
                raise ValueError(f"candidate too small: {(pid, r.dpp_rank)}")
            cur_batch.append(cand_crop)
            cur_keys.append((pid, int(r.dpp_rank)))
        except Exception as exc:
            raise RuntimeError(f"cannot extract candidate {(pid, r.dpp_rank)}") from exc
        if len(cur_batch) >= BATCH:
            yield clip_proc(images=cur_batch, return_tensors="pt")["pixel_values"], cur_keys
            cur_batch = []; cur_keys = []
    if cur_batch:
        yield clip_proc(images=cur_batch, return_tensors="pt")["pixel_values"], cur_keys


@extraction_job({'FLMS_K10': 'cands.parquet', 'OUT': 'feat_clip.parquet'})
def run(args=None):
    t0 = time.time()
    clip_proc, clip_model = _shared.get_clip()
    device = next(clip_model.parameters()).device
    print(f"[device] {device}", flush=True)

    ref_embs_np = _ref_embs()  # (8, 768)

    df = pd.read_parquet(FLMS_K10)
    print(f"[loaded] {len(df)} cands, {df.photo_id.nunique()} pids", flush=True)
    rows = []
    for pixel_values, keys in _cpu_batches(df, clip_proc):
        def compute():
            with torch.no_grad():
                emb = clip_model.get_image_features(pixel_values=pixel_values.to(device, torch.float16))
                if hasattr(emb, "pooler_output"):
                    emb = emb.pooler_output
                emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-9)
                return emb.cpu().float().numpy()
        emb_np = _shared.gpu_retry(compute, "CLIP image features")
        for j, (pid, dpp_rank) in enumerate(keys):
            sims = (ref_embs_np @ emb_np[j])
            feats = {f"clip_sim_{k}": float(sims[i]) for i, k in enumerate(PROMPT_KEYS)}
            feats["clip_max_sim"] = float(sims.max())
            feats["clip_top3_mean_sim"] = float(np.sort(sims)[-3:].mean())
            rows.append({"photo_id": pid, "dpp_rank": dpp_rank, **feats})

    out = pd.DataFrame(rows)
    out.to_parquet(OUT, index=False)
    print(f"\n[saved] {OUT} ({len(out)} rows, {time.time()-t0:.0f}s)", flush=True)
    print(out[[c for c in out.columns if c.startswith('clip_')]].describe(), flush=True)
    print(f"[extractor] CLIP-features: CLIP multi-prompt done: {len(out)} candidates ({time.time()-t0:.0f}s)", flush=True)


def main():
    print("[extractor] CLIP-features: CLIP multi-prompt start", flush=True)
    load()
    run()


if __name__ == "__main__":
    try: main()
    except Exception as e:
        print(traceback.format_exc(), flush=True)
        print(f"[extractor] CLIP-features: CLIP multi-prompt ERROR: {str(e)[:120]}", flush=True)
        sys.exit(1)

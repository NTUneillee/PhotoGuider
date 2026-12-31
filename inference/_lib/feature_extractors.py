"""Deep-feature extraction behind one small interface.

The per-crop deep features (CLIP-L, LAION aesthetic head, FGAesQ, SAM encoder/decoder) are computed
by scripts that each run in their own Python environment (see envs/). This module owns everything a
caller needs to know about that:

    ex = Extractors(scratch_dir)                       # one-shot subprocess per job (cold)
    ex = Extractors(scratch_dir, runner=pool.run_op)   # jobs served by a resident ExtractorPool (warm)
    frame = ex.deep(frame)                 # + the 51 deep columns, validated row-for-row
    la, fg = ex.scale_scores(rows)         # LAION / FGAesQ scores of the refinement crops, keyed by scale

``scratch_dir`` is the only place the extractors read inputs from and write outputs to; every job
is validated against the rows it was given (feature_contract), and a missing or partial output
raises with the name of the failing extractor instead of surfacing later as a KeyError.

``OP_ENV`` is the single registry of extractor script -> environment; workers.py and
worker_serve.py read it from here.
"""
from __future__ import annotations

import os
import pickle
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXTRACTORS = HERE / "extractors"
INF_DIR = HERE.parent

import sys  # noqa: E402
sys.path.insert(0, str(INF_DIR))
from env_config import require_env  # noqa: E402
from feature_contract import validate_boxes, validate_rows  # noqa: E402

# extractor op (script stem) -> environment that runs it
OP_ENV = {
    "ext_clip": "main",
    "ext_laion": "laion", "score_crops_laion": "laion",
    "ext_fgaesq": "fgaesq", "score_crops_fgaesq": "fgaesq",
    "ext_sam_enc": "sam", "ext_sam_dec": "sam", "sam_prefetch": "sam",
    "clip_refine": "main",
}
# ops that only make sense in a resident worker (they warm its caches or reuse its loaded model): never run
# as a one-shot subprocess; Extractors computes their result in-process when no resident worker serves them
RESIDENT_ONLY_OPS = {"sam_prefetch", "clip_refine"}
ENV_OPS = {}
for _op, _env in OP_ENV.items():
    ENV_OPS.setdefault(_env, []).append(_op)

# the deep-feature outputs, by producing op; every one is required by the ranker
DEEP_OUTPUTS = {
    "ext_clip": ["feat_clip"],
    "ext_laion": ["feat_laion"],
    "ext_fgaesq": ["feat_fgaesq"],
    "ext_sam_enc": ["feat_sam_enc_handcrafted", "feat_sam_enc_spatial", "feat_sam_enc_mask"],
    "ext_sam_dec": ["feat_sam_dec_stage124", "feat_sam_dec_stage3", "feat_sam_dec_stage5"],
}
DEEP_INTERMEDIATE = ["feat_sam_image_embeddings", "feat_sam_cand_embeddings", "feat_sam_image_patch_norms"]
# The only candidate columns any deep extractor reads. Writing just these keeps pipeline-side columns
# (e.g. the conditioned pool's iou_gt, absent on twin rows) out of the extractors' echoed output,
# where the job contract would reject them as non-finite feature values.
EXTRACTOR_INPUT = ["photo_id", "dpp_rank", "image_path", "x1", "y1", "x2", "y2", "img_w", "img_h"]
# Ops whose output for a row depends only on that row's box and image (not on the frame or the batch): boxes the
# previous deep() call already featurized are not sent again (deep(reuse_previous=True)). Only the SAM decoder
# qualifies; CLIP, LAION, FGAesQ and the SAM encoder batch their rows, and the encoder also ranks them per image.
ROW_LOCAL_OPS = ("ext_sam_dec",)
# Photo-sized frames run every extractor worker at once (see Extractors._run_concurrently). Larger frames (a
# panorama's views) keep the whole SAM chain after the other workers: their image embeddings outgrow the encoder
# memo, so the decoder would re-encode images while the other workers run.
SAM_SPLIT_MAX_ROWS = 32
ROW_KEY = ["image_path", "img_w", "img_h", "x1", "y1", "x2", "y2"]


def run_cold(op, args):
    """One-shot subprocess in the op's environment. Returns True on success; prints the tail of the
    failing process's output otherwise."""
    scratch = Path(args["scratch"])
    for f in DEEP_OUTPUTS.get(op, []) + (DEEP_INTERMEDIATE if op == "ext_sam_enc" else []):
        (scratch / f"{f}.parquet").unlink(missing_ok=True)   # a failed resident attempt may have left some
    env_py = require_env(OP_ENV[op])
    r = subprocess.run([str(env_py), str(EXTRACTORS / f"{op}.py")], capture_output=True, text=True,
                       env=dict(os.environ, CROPPER_SCRATCH=str(args["scratch"])))
    if r.returncode != 0:
        print(f"  WARN {op}: {(r.stderr or r.stdout)[-1200:]}", flush=True)
        return False
    return True


class Extractors:
    def __init__(self, scratch, runner=None, release=None, warm=None):
        self.scratch = Path(scratch)
        self.runner = runner or run_cold     # callable(op, args) -> bool
        self._release = release              # frees resident workers' GPU memory; they restart on next use
        self._warm = warm                    # starts every resident worker at once (pool.warm)
        self._warming = None
        self._prev = None                    # rows + row-local outputs of the last deep() call (reuse_previous)
        self._prefetch = []                  # background image-only jobs (prefetch), joined before extraction
        self._refine_ctx = None              # (image_path, ok flag holder) of a prefetched clip_refine job

    @classmethod
    @contextmanager
    def temporary(cls, runner=None, release=None, warm=None):
        """An Extractors bound to a fresh temporary scratch directory, removed on exit."""
        with tempfile.TemporaryDirectory(prefix="crop-") as d:
            ex = cls(d, runner, release, warm)
            failing = None
            try:
                yield ex
            except BaseException as exc:
                failing = exc
                raise
            finally:
                try:
                    ex.finish_background(failing)   # a background job must not outlive its scratch directory
                finally:
                    failing = None                  # no frame -> exception -> traceback -> frame cycle

    def release_gpu(self):
        """Stop resident extractor workers before a large model (Venus, the explainer) loads on the
        same GPU; the next extraction restarts them. Cold runners hold nothing, so this is a no-op."""
        if self._release is not None:
            self._release()

    def prefetch(self, image_path):
        """Start the image-only jobs in the background while the caller computes saliency and the candidate
        pool: the image-only part of the SAM chain (sam_prefetch) and the refinement gates' CLIP inputs
        (clip_refine). Resident workers only. Returns immediately; deep(), refine_ctx() and
        wait_background() wait for them."""
        if self._release is None:                # cold runner: nothing would be kept
            return
        import threading
        self.wait_background()                   # never lose track of an earlier job
        args = {"scratch": str(self.scratch), "image_path": str(image_path)}
        ok = []
        for target, targs in ((self.runner, ("sam_prefetch", args)),
                              (lambda: ok.append(self.runner("clip_refine", args)), ())):
            job = threading.Thread(target=target, args=targs, daemon=True)
            job.start()
            self._prefetch.append(job)           # tracked as soon as it runs
        self._refine_ctx = (str(image_path), ok)

    def rewarm(self):
        """After release_gpu() (Venus): start every resident worker again, all at once, in the background, so
        their models load while the caller does CPU work. deep() waits for it before any extraction job, so
        the extraction runs on the same memory picture as before (every worker loaded and idle)."""
        if self._warm is None or self._warming is not None:
            return
        import threading
        box = {}

        def warm():
            try:
                self._warm()
            except BaseException as exc:      # surfaced by wait_background()
                box["error"] = exc

        job = threading.Thread(target=warm, daemon=True)
        job.start()
        self._warming = (job, box)

    def wait_background(self):
        """Wait for the background jobs started by prefetch() / rewarm(); call before removing their input image."""
        while self._prefetch:
            self._prefetch.pop().join()
        if self._warming is not None:
            (job, box), self._warming = self._warming, None
            job.join()
            if "error" in box:
                raise RuntimeError("restarting the extractor workers failed") from box["error"]

    def finish_background(self, failing=None):
        """wait_background() on a cleanup path. When the caller is already failing (``failing``), a background
        failure is reported and attached to that exception as a note instead of replacing it."""
        try:
            self.wait_background()
        except BaseException as bg:
            if failing is None:
                raise
            what = f"{bg!r}" + (f" (cause: {bg.__cause__!r})" if bg.__cause__ is not None else "")
            if hasattr(failing, "add_note"):
                failing.add_note(f"a background job also failed: {what}")
            try:                                  # reporting must not replace the caller's exception
                print(f"[extractors] a background job also failed: {what}", file=sys.stderr, flush=True)
            except Exception:
                pass

    def refine_ctx(self, image_path):
        """(heat 16x16x9, ct 19-d) CLIP inputs of the refinement gates for ``image_path``: from the resident
        main-environment worker (clip_refine, prefetched or run now; a failed prefetch is retried once), else
        computed in this process."""
        self.wait_background()
        out = self.scratch / "refine_ctx.npz"
        pre, self._refine_ctx = self._refine_ctx, None
        done = bool(pre is not None and pre[0] == str(image_path) and pre[1] and pre[1][0])
        if not done and self._release is not None:
            out.unlink(missing_ok=True)
            done = self.runner("clip_refine", {"scratch": str(self.scratch), "image_path": str(image_path)})
        if done and out.exists():
            with np.load(out) as z:
                return z["heat"], z["ct"]
        import feat_clip_refine as FCR
        return FCR.cam_and_ct(image_path)

    def run(self, op, args=None, scratch=None):
        return self.runner(op, {"scratch": str(scratch or self.scratch), **(args or {})})

    def _run_concurrently(self, jobs, sam_split=False):
        """Run ``jobs`` ((op, scratch) pairs; scratch None = this Extractors' scratch) with one thread per
        environment: ops of different environments overlap (each is its own worker process), ops sharing an
        environment keep their order. Returns the failed ops."""
        by_env = {}
        for op, scratch in jobs:
            by_env.setdefault(OP_ENV[op], []).append((op, scratch))
        extra = {}                           # op -> additional job arguments

        def run_chain(chain):
            for i, (op, scratch) in enumerate(chain):
                print(f"[deep] {op} ...", flush=True)
                if not self.run(op, extra.get(op), scratch=scratch):
                    return [o for o, _ in chain[i:]]     # the rest of an environment's chain is not run
            return []

        # Photo frames (``sam_split``): every worker at once, the SAM decoder chain inside the encoder op (ext_sam_dec).
        # Panoramas: the SAM chain after the other workers.
        sam_chain = by_env.pop("sam", [])
        after = sam_chain
        if sam_split and sam_chain:
            dec = [s for op, s in sam_chain if op == "ext_sam_dec"]
            if dec and self._release is not None and any(op == "ext_sam_enc" for op, _ in sam_chain):
                import uuid
                key = uuid.uuid4().hex
                extra["ext_sam_enc"] = {"decoder_background": {"scratch": str(dec[0] or self.scratch), "decoder_key": key}}
                extra["ext_sam_dec"] = {"decoder_key": key}
            by_env["sam"], after = sam_chain, []
        with ThreadPoolExecutor(max_workers=max(1, len(by_env))) as tp:
            failed = [op for f in tp.map(run_chain, by_env.values()) for op in f]
        return failed + run_chain(after)

    @staticmethod
    def _write_inputs(scratch, cands, subject_masks):
        cands.to_parquet(scratch / "cands.parquet")
        masks = scratch / "subject_masks.pkl"
        if subject_masks:
            pickle.dump({k: (None, None, v[2]) for k, v in subject_masks.items()}, open(masks, "wb"))
        else:
            masks.unlink(missing_ok=True)

    # ── the 51 deep features for a candidate frame ──
    def deep(self, frame, subject_masks=None, reuse_previous=False):
        """deep_outputs + merge_deep in one call (see deep_outputs for the arguments)."""
        return self.merge_deep(frame, self.deep_outputs(frame, subject_masks, reuse_previous))

    def deep_outputs(self, frame, subject_masks=None, reuse_previous=False):
        """Run the five deep extractors on ``frame`` (needs photo_id, dpp_rank, image_path, box, img_w/h)
        and return their outputs ({output name: DataFrame keyed on (photo_id, dpp_rank)}); merge_deep
        merges them into the frame.

        ``subject_masks``: {photo_id: (_, _, uint8 subject map)} for the frame's images — the same
        InSPyReNet map the pipeline measured. Every other mask feature is computed in-process from
        that map; the SAM encoder is the only mask consumer running in another environment, so the
        map is handed to it through the job scratch for ``sam_mask_vs_inspy_iou``. Without it that
        feature is 0 for every row.

        ``reuse_previous``: rows whose box (and image) the previous deep() call of this Extractors already
        featurized take the row-local ops' outputs (ROW_LOCAL_OPS) from that call; only new boxes are sent
        to those ops. Pass it only with the same subject masks as the previous call."""
        validate_boxes(frame)
        validate_rows(frame, frame[["photo_id", "dpp_rank"]], "candidate input")
        outputs = [f for fs in DEEP_OUTPUTS.values() for f in fs]
        for f in outputs + DEEP_INTERMEDIATE:          # exists-skip files must not leak across images
            (self.scratch / f"{f}.parquet").unlink(missing_ok=True)
        cands = frame[EXTRACTOR_INPUT]
        self._write_inputs(self.scratch, cands, subject_masks)
        prev = self._prev if reuse_previous else None
        keys = list(cands[ROW_KEY].itertuples(index=False, name=None))
        new, sub = cands, self.scratch / "new_rows"
        if prev is not None:
            new = cands[[k not in prev["rows"] for k in keys]]
            shutil.rmtree(sub, ignore_errors=True)
            if len(new):
                sub.mkdir()
                self._write_inputs(sub, new, subject_masks)
        jobs = []
        for op in DEEP_OUTPUTS:
            if prev is not None and op in ROW_LOCAL_OPS:
                if len(new):
                    jobs.append((op, sub))
            else:
                jobs.append((op, self.scratch))
        self.wait_background()                   # the extraction jobs start on the memory picture of the
        #                                          original pipeline: the image-only prefetch has finished
        failed = self._run_concurrently(jobs, sam_split=len(cands) <= SAM_SPLIT_MAX_ROWS)
        absent = sorted({op for op, d in jobs if any(not (d / f"{f}.parquet").exists() for f in DEEP_OUTPUTS[op])}
                        | set(failed))
        if absent:
            raise RuntimeError(
                f"deep feature extraction failed in: {', '.join(absent)} (its error is printed above). "
                f"The ranker needs all 60 features, so this image cannot proceed. To debug, run the "
                f"extractor directly, e.g. <env_python> {EXTRACTORS}/{absent[0]}.py with CROPPER_SCRATCH={self.scratch}")
        raw = {}
        for op, fs in DEEP_OUTPUTS.items():
            for f in fs:
                if prev is None or op not in ROW_LOCAL_OPS:
                    raw[f] = pd.read_parquet(self.scratch / f"{f}.parquet")
                    continue
                parts = [pd.read_parquet(sub / f"{f}.parquet")] if len(new) else []
                old = cands.drop(index=new.index)
                if len(old):
                    p = prev["outputs"][f].set_index(["photo_id", "dpp_rank"])
                    src = p.loc[[prev["rows"][k] for k in old[ROW_KEY].itertuples(index=False, name=None)]]
                    src = src.reset_index(drop=True)
                    src.insert(0, "dpp_rank", old["dpp_rank"].values)
                    src.insert(0, "photo_id", old["photo_id"].values)
                    parts.append(src)
                raw[f] = pd.concat(parts, ignore_index=True)
        rows = {}
        for k, pid, r in zip(keys, cands["photo_id"], cands["dpp_rank"]):
            rows.setdefault(k, (pid, r))
        self._prev = {"rows": rows, "outputs": {f: raw[f] for op in ROW_LOCAL_OPS for f in DEEP_OUTPUTS[op]}}
        return raw

    @staticmethod
    def merge_deep(frame, raw):
        """Merge the deep_outputs ``raw`` of ``frame``'s rows into ``frame`` on (photo_id, dpp_rank). Only the
        extractor-input columns of the frame given to deep_outputs matter, so a caller may build the rest of
        the frame while the extractors run."""
        df = frame.copy()
        for f in [f for fs in DEEP_OUTPUTS.values() for f in fs]:
            md = raw[f]
            validate_rows(frame, md, f)
            keep = ["photo_id", "dpp_rank"] + [c for c in md.columns if c not in df.columns]
            df = df.merge(md[keep], on=["photo_id", "dpp_rank"], how="left", validate="one_to_one")
        la = raw["feat_laion"]
        if "aes" in la.columns:
            df = df.merge(la[["photo_id", "dpp_rank", "aes"]].rename(columns={"aes": "laion_score"}),
                          on=["photo_id", "dpp_rank"], how="left")
        return df

    # ── aesthetic scores of the refinement crops (expansion gate input) ──
    def scale_scores(self, rows):
        """``rows``: records with image_path, img_w/h, x1..y2 and the scale ``s`` of each crop.
        Returns two dicts s -> score (LAION, FGAesQ). Raises if either scorer fails."""
        df = pd.DataFrame(rows)
        validate_boxes(df)
        df.to_parquet(self.scratch / "refine_crops.parquet")
        failed = self._run_concurrently([("score_crops_laion", None), ("score_crops_fgaesq", None)])
        if failed:
            raise RuntimeError(f"refinement feature extraction failed: {', '.join(failed)}")
        out = []
        for name in ("laion", "fgaesq"):
            got = pd.read_parquet(self.scratch / f"refine_{name}.parquet")
            validate_rows(df, got, name, keys=["s"])
            out.append({float(s): float(v) for s, v in zip(*got[["s", "score"]].values.T)})
        return out[0], out[1]

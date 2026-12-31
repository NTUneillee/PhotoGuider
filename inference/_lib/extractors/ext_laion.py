"""Per-crop LAION aesthetic score (laion_env). Reads invocation scratch/cands.parquet, writes invocation scratch/feat_laion.parquet."""
from job_contract import extraction_job
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
sys.stdout.reconfigure(line_buffering=True)
CANDS = None
OUT = None
BATCH = 64
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared


def load():
    _shared.get_laion()


def _cpu_batches(df, preprocess):
    """[(stacked preprocessed crops (CPU), [row index, ...]), ...] in batches of BATCH, exactly as run feeds them."""
    buf_imgs, buf_idx, cache = [], [], {}
    for i, r in enumerate(df.itertuples(index=False)):
        if r.image_path not in cache:
            cache[r.image_path] = Image.open(r.image_path).convert("RGB")
            if len(cache) > 8: cache.pop(next(iter(cache)))
        img = cache[r.image_path]; Wi, Hi = img.size
        ix1, iy1, ix2, iy2 = _shared.scaled_box(r.x1, r.y1, r.x2, r.y2, r.img_w, r.img_h, Wi, Hi)
        buf_imgs.append(preprocess(img.crop((ix1, iy1, ix2, iy2)))); buf_idx.append(i)
        if len(buf_imgs) >= BATCH:
            yield torch.stack(buf_imgs), buf_idx
            buf_imgs, buf_idx = [], []
    if buf_imgs:
        yield torch.stack(buf_imgs), buf_idx


@extraction_job({'CANDS': 'cands.parquet', 'OUT': 'feat_laion.parquet'})
def run(args=None):
    clip_model, preprocess, head, DEV = _shared.get_laion()
    df = pd.read_parquet(CANDS); print(f"{len(df)} cands", flush=True)
    aes = np.zeros(len(df), dtype=np.float32)
    for x_cpu, idx in _cpu_batches(df, preprocess):
        def compute():
            with torch.no_grad():
                x = x_cpu.to(DEV)
                f = clip_model.encode_image(x); f = f/f.norm(dim=-1, keepdim=True)
                return head(f.float()).squeeze(-1).cpu().numpy()
        a = _shared.gpu_retry(compute, "LAION aesthetic scores")
        for j, k in enumerate(idx): aes[k] = a[j]
    df["aes"] = aes; df.to_parquet(OUT); print(f"saved -> {OUT}")


def main():
    load(); run()


if __name__ == "__main__": main()

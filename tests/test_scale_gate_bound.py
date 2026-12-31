"""The aesthetics-gate bound (ReleaseModel.aes_deltas_cannot_matter) never changes a decision.

When the bound holds, the box and scale scale_box returns must be the same for every
aesthetic delta (random values, extremes and values on and next to the gate's split thresholds) as for
the empty delta table the pipeline then passes. CPU only; uses the shipped gate models.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "inference"), str(ROOT / "inference/_lib")]
import release_model as M  # noqa: E402


def main():
    model = M.ReleaseModel.load(ROOT / "inference/models")
    pts = model._aes_delta_points()
    assert pts is not None and len(pts) > 10, "aesthetics gate is expected to be a numeric LightGBM model"
    probes = sorted({*pts, *np.nextafter(pts, -np.inf), *np.nextafter(pts, np.inf), 0.0, -50.0, 50.0})
    rng = np.random.default_rng(0)
    W, H, pid, grp = 1024.0, 768.0, "__live__", "inf"
    certified = checked = 0
    for case in range(300):
        w, h = rng.uniform(0.3, 0.95) * W, rng.uniform(0.3, 0.95) * H
        x1, y1 = rng.uniform(0, W - w), rng.uniform(0, H - h)
        rc = (x1, y1, x1 + w, y1 + h)
        mask = np.zeros((int(H), int(W)), np.float32)
        cy, cx, r = rng.integers(100, 668), rng.integers(100, 924), rng.integers(30, 200)
        yy, xx = np.ogrid[:int(H), :int(W)]
        mask[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = 1.0
        ssr, samcos = float(rng.uniform(0.01, 0.6)), float(rng.uniform(0.5, 1.0))
        ct = {pid: rng.random(19).astype(np.float32)}
        glut = {(grp, pid, float(s)): float(rng.normal(0, 0.05)) for s in M.SS}
        protocol = M.protocol_for(None if case % 2 else 1.5)
        if not model.aes_deltas_cannot_matter(rc, W, H, protocol, mask, ssr, ct, glut, grp, pid):
            continue
        certified += 1
        ref = model.scale_box(rc, W, H, protocol, mask, ssr, samcos, ct, {}, glut, grp, pid)[:2]
        trials = [rng.choice(probes, size=len(M.SS)) for _ in range(20)] + [rng.normal(0, 3, len(M.SS)) for _ in range(20)]
        for dv in trials:
            alut = {(grp, pid, float(s)): float(d) for s, d in zip(M.SS, dv)}
            got = model.scale_box(rc, W, H, protocol, mask, ssr, samcos, ct, alut, glut, grp, pid)[:2]
            assert got == ref, (case, dv, got, ref)
            checked += 1
    assert certified > 0, "no case exercised the bound"
    print(f"PASS: {certified}/300 cases certified, {checked} delta tables checked, decisions unchanged")


if __name__ == "__main__":
    main()

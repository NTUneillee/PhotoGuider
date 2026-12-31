"""The refinement gates' CLIP inputs of one image (16x16 composition CAM, composition-type vector), computed by the
main-environment worker with the CLIP-L it holds for ext_clip (feat_clip_refine.cam_and_ct, unchanged). Resident
workers only: args {"image_path", "scratch"}; writes scratch/refine_ctx.npz.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import _shared  # noqa: E402
import feat_clip_refine as FCR  # noqa: E402

OUT_NAME = "refine_ctx.npz"


def load():
    """Load the shared CLIP-L only; the prompt text features are computed by the first job, in the job's own
    execution context, and kept."""
    _shared.get_clip()


def run(args=None):
    FCR._load(_shared.get_clip())
    heat, ct = FCR.cam_and_ct(args["image_path"])
    np.savez(Path(args["scratch"]) / OUT_NAME, heat=heat, ct=ct)

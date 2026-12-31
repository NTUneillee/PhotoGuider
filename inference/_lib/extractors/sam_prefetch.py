"""Fill the SAM worker's per-image caches (the image's encoder forwards, its segment-everything masks) while the
pipeline computes saliency and the candidate pool. Writes nothing and changes no value: the later calls return the
stored results of the identical computation. Resident workers only: args {"image_path": ...}.
"""
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared  # noqa: E402
import ext_sam_dec as D  # noqa: E402
import ext_sam_enc as E  # noqa: E402


def load():
    _shared.get_sam()


def run(args=None):
    from segment_anything import SamPredictor
    path = (args or {})["image_path"]
    sam = _shared.get_sam()
    E.image_batch_stats(sam, [Image.open(path).convert("RGB")])                          # enc.1 / enc.B forward
    img = D._read_rgb(path)
    with torch.no_grad():
        _shared.set_image_cached(SamPredictor(sam), img, "SAM set_image (prefetch)")      # enc.C / dec forward
    D.auto_masks(sam, img)                                                              # dec.2 masks

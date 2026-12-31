"""Cached model loaders shared by the per-crop extractors.

Each loader builds its model once and memoises it in ``_CACHE`` so a long-lived
worker process pays the (slow) construction cost only on the first job and reuses
the resident model for every subsequent image. Imports are done lazily inside each
loader because the four extractor environments do not all provide the same packages
(only the environment that actually calls a loader needs its imports).

Construction is byte-identical to the standalone extractors, so the numerics are
unchanged whether an extractor is run cold (one-shot) or warm (served by a worker).
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_pins import revision
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # inference/
from env_config import asset as _asset
from oom_retry import gpu_retry  # noqa: F401  the identical-computation retry of a GPU computation


def image_digest(arr):
    """Content identity of a decoded image (array or PIL image): shape, dtype and SHA-1 of its pixels."""
    import hashlib
    import numpy as np
    a = np.ascontiguousarray(np.asarray(arr))
    return (a.shape, str(a.dtype), hashlib.sha1(a).hexdigest())


import threading as _threading
_PRED, _PRED_MAX_BYTES, _PRED_LOCK = {}, 640 << 20, _threading.Lock()   # digest -> (host features, original_size, input_size)


def set_image_cached(predictor, img, what="SAM set_image"):
    """predictor.set_image(img), reusing the state a previous set_image of the same pixels produced in this
    worker (SAM's encoder, decoder and prefetch all set the same image): the stored features are copied back
    to the predictor's device value for value, so predictions are those of a fresh set_image; a hit also
    skips the resize, the encoder memo's input hashing and the device round trip."""
    key = image_digest(img)
    with _PRED_LOCK:            # the decoder serves several photos from threads
        hit = _PRED.get(key)
    if hit is not None:
        features, original_size, input_size = hit
        predictor.reset_image()
        predictor.original_size, predictor.input_size = original_size, input_size
        predictor.features = gpu_retry(lambda: features.to(predictor.device), what)
        predictor.is_image_set = True
        return
    gpu_retry(lambda: predictor.set_image(img), what)
    entry = (predictor.features.detach().to("cpu", copy=True), predictor.original_size, predictor.input_size)
    with _PRED_LOCK:
        size = entry[0].numel() * entry[0].element_size()
        while _PRED and sum(v[0].numel() * v[0].element_size() for v in _PRED.values()) + size > _PRED_MAX_BYTES:
            _PRED.pop(next(iter(_PRED)))
        _PRED[key] = entry


def rng_states():
    """(Python, NumPy, torch, CUDA) RNG states, for resuming an identical computation."""
    import random
    import numpy as np
    import torch
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    return states + ((torch.cuda.get_rng_state_all(),) if torch.cuda.is_available() else ())


def set_rng_states(states):
    import random
    import numpy as np
    import torch
    random.setstate(states[0]); np.random.set_state(states[1]); torch.set_rng_state(states[2])
    if len(states) > 3:
        torch.cuda.set_rng_state_all(states[3])


LAION_HEAD = _asset("laion_head", "envs/laion/weights/sa_0_4_vit_l_14_linear.pth")
FGAESQ_CKPT = _asset("fgaesq_checkpoint", "envs/fgaesq/weights/FGAesQ.pt")
FGAESQ_SOURCE = _asset("fgaesq_source", "envs/fgaesq/FGAesQ_Inference")
SAM_WEIGHTS = _asset("sam_checkpoint", "envs/sam/weights/sam_vit_b_01ec64.pth")

_CACHE = {}


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def scaled_box(x1, y1, x2, y2, ref_W, ref_H, Wi, Hi):
    """Candidate box given on a (ref_W, ref_H) canvas -> integer pixel box on the Wi x Hi image
    actually opened, clamped to at least 1x1 inside it. Shared by every crop-scoring extractor."""
    ix1 = max(0, min(int(round(x1 / ref_W * Wi)), Wi - 1))
    iy1 = max(0, min(int(round(y1 / ref_H * Hi)), Hi - 1))
    ix2 = max(ix1 + 1, min(int(round(x2 / ref_W * Wi)), Wi))
    iy2 = max(iy1 + 1, min(int(round(y2 / ref_H * Hi)), Hi))
    return ix1, iy1, ix2, iy2


def get_clip():
    """(processor, model) for openai/clip-vit-large-patch14 (fp16). Used by ext_clip."""
    if "clip" not in _CACHE:
        import torch
        from transformers import CLIPProcessor, CLIPModel
        dev = _device()
        proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14", revision=revision("clip"))
        model = CLIPModel.from_pretrained(
            "openai/clip-vit-large-patch14", revision=revision("clip"), torch_dtype=torch.float16).to(dev).eval()
        _CACHE["clip"] = (proc, model)
    return _CACHE["clip"]


def get_laion():
    """(clip_model, preprocess, head, device) for the LAION aesthetic head.

    Used by both ext_laion and score_crops_laion so the ViT-L backbone is loaded once."""
    if "laion" not in _CACHE:
        import torch
        import open_clip
        dev = _device()
        clip_model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
        clip_model = clip_model.eval().to(dev)
        head = torch.nn.Linear(768, 1)
        head.load_state_dict(torch.load(LAION_HEAD, map_location=dev, weights_only=True))
        head = head.eval().to(dev)
        _CACHE["laion"] = (clip_model, preprocess, head, dev)
    return _CACHE["laion"]


def _seed_all(s=42):
    import random
    import numpy as np
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def get_fgaesq():
    """(model, proc, device) for FGAesQ + DiffToken.

    Used by both ext_fgaesq and score_crops_fgaesq. The random-patch seeding
    discipline (seed before init and again before every batch) is preserved by the
    callers, so a resident model gives results identical to a fresh process."""
    if "fgaesq" not in _CACHE:
        import sys
        import torch
        sys.path.insert(0, str(FGAESQ_SOURCE))
        _seed_all()
        from utils.FGAesQ import FGAesQ
        from utils.DiffToken import DiffToken
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = FGAesQ(pretrained_path=None).to(dev)
        model.load_state_dict(torch.load(FGAESQ_CKPT, map_location=dev), strict=False)
        model.eval()
        proc = DiffToken(clip_model=model.clip_model, patch_selection="random")
        _CACHE["fgaesq"] = (model, proc, dev)
    return _CACHE["fgaesq"]


def _add_decomposed_rel_pos_inplace(attn, q, rel_pos_h, rel_pos_w, q_size, k_size):
    """segment_anything's add_decomposed_rel_pos with its two broadcast additions done in place on the attention map:
    the same additions in the same order (each element (attn + rel_h) + rel_w, exactly rounded), without the two
    temporary maps of the out-of-place form; a 4-crop batch's global attention map is 3.2 GB, so the encoder's peak
    drops from 10.1 to 6.9 GB. Inference only (the map is the matmul's fresh output, used by nothing else)."""
    import torch
    import segment_anything.modeling.image_encoder as IE
    if torch.is_grad_enabled():
        return _REL_POS_ORIGINAL(attn, q, rel_pos_h, rel_pos_w, q_size, k_size)
    q_h, q_w = q_size
    k_h, k_w = k_size
    Rh = IE.get_rel_pos(q_h, k_h, rel_pos_h)
    Rw = IE.get_rel_pos(q_w, k_w, rel_pos_w)
    B, _, dim = q.shape
    r_q = q.reshape(B, q_h, q_w, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)
    a = attn.view(B, q_h, q_w, k_h, k_w)
    a.add_(rel_h[:, :, :, :, None]).add_(rel_w[:, :, :, None, :])
    return a.view(B, q_h * q_w, k_h * k_w)


_REL_POS_ORIGINAL = None


def _install_inplace_rel_pos():
    global _REL_POS_ORIGINAL
    import segment_anything.modeling.image_encoder as IE
    if _REL_POS_ORIGINAL is None:
        _REL_POS_ORIGINAL = IE.add_decomposed_rel_pos
        IE.add_decomposed_rel_pos = _add_decomposed_rel_pos_inplace


def get_sam():
    """SAM ViT-B model on the active device. Shared by every SAM extractor
    (encoder features, decoder features, and segment-everything overlay) so the
    checkpoint is loaded once instead of once per stage."""
    if "sam" not in _CACHE:
        import torch
        from segment_anything import sam_model_registry
        _install_inplace_rel_pos()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry["vit_b"](checkpoint=str(SAM_WEIGHTS)).to(dev).eval()
        _memoise_encoder(sam.image_encoder)
        _CACHE["sam"] = sam
    return _CACHE["sam"]


def _memoise_encoder(enc, max_entries=160, max_bytes=3 << 29):
    """The image encoder sees the same full image several times per image (mean embedding, patch
    norms, the decoder's set_image, both extractor passes) and the same candidate batches in both
    passes. Its forward is memoised on the exact input tensor, so a repeat returns the stored output.
    The stored outputs live in host memory (a hit is copied back to the input's device, value for value):
    kept on the GPU they grew by ~60 MB per photo and took the headroom the encoder's own batches need.
    The cache holds at most ``max_entries`` outputs and ``max_bytes`` of them, so a resident
    worker (the web app) does not grow across images; the limits fit one panorama scan (120 views
    plus their candidate batches) so the second extractor pass still hits."""
    import hashlib, threading
    forward, cache, lock = enc.forward, {}, threading.Lock()   # the decoder extractor calls in from several threads

    def cached(x):
        key = (tuple(x.shape), str(x.dtype), hashlib.sha1(x.detach().cpu().numpy().tobytes()).hexdigest())
        with lock:
            if key in cache:
                return cache[key].to(x.device)
            out = forward(x)
            host = out.detach().to("cpu", copy=True)
            while cache and (len(cache) >= max_entries or
                             sum(v.numel() * v.element_size() for v in cache.values()) + host.numel() * host.element_size() > max_bytes):
                cache.pop(next(iter(cache)))
            cache[key] = host
            return out

    enc.forward = cached
    enc.forward_unmemoised = forward     # callers that keep their own exact-input cache skip the hashing

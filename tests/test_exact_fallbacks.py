"""Failure paths that used to compute something else silently now fail visibly (local; needs torch).

- saliency PCA: a GPU out-of-memory error retries the identical GPU SVD and then raises; a non-memory
  SVD failure keeps the original CPU fallback.
- SAM encoder (run with the sam environment's Python): an unreadable image raises instead of being skipped,
  and a batch forward that keeps running out of memory raises instead of switching to per-item forwards.
Skips the parts whose environment is not available (CI installs neither torch nor segment_anything).
"""
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "inference/_lib"), str(ROOT / "inference/_lib/extractors")]
import oom_retry  # noqa: E402

# the identical-computation retries without their waits, restored after each check
keeps_retry_defaults = mock.patch.object(oom_retry.retry_same, "__defaults__", ((0.0, 0.0, 0.0), None, lambda s: None))


@keeps_retry_defaults
def check_svd(torch):
    import dinov3_saliency as D
    import oom_retry
    X = torch.randn(64, 16)
    real = torch.linalg.svd
    calls = []

    def fails(n, exc):
        def svd(*a, **k):
            calls.append(a[0].device.type)
            if len(calls) <= n:
                raise exc
            return real(*a, **k)
        return svd

    try:
        ref = D.pca_per_image(X)
        for exc in (torch.cuda.OutOfMemoryError("CUDA out of memory"),
                    RuntimeError("cusolver error: CUSOLVER_STATUS_ALLOC_FAILED, when calling `cusolverDnCreate(handle)`")):
            calls.clear(); torch.linalg.svd = fails(2, exc)
            out = D.pca_per_image(X)                       # recovers on the identical computation
            assert calls == [X.device.type] * 3 and torch.equal(out, ref), (exc, calls)
            calls.clear(); torch.linalg.svd = fails(99, exc)
            try:
                D.pca_per_image(X)
                raise AssertionError(f"persistent {exc!r} must raise")
            except oom_retry.GpuMemoryExhausted:
                pass
            assert len(calls) == 4 and all(c == X.device.type for c in calls), calls
        # a failing cache release must not fall through to the CPU SVD
        calls.clear(); torch.linalg.svd = fails(1, torch.cuda.OutOfMemoryError("oom"))
        real_release = D._release_gpu_cache
        D._release_gpu_cache = lambda: (_ for _ in ()).throw(RuntimeError("cleanup failed"))
        try:
            D.pca_per_image(X)
            raise AssertionError("a failed release must raise")
        except oom_retry.GpuMemoryExhausted:
            pass
        finally:
            D._release_gpu_cache = real_release
        # a non-memory failure of the SVD itself keeps the original CPU fallback
        calls.clear(); torch.linalg.svd = fails(1, RuntimeError("linalg.svd: The algorithm failed to converge"))
        out = D.pca_per_image(X)
        assert out.shape == ref.shape and len(calls) == 2
    finally:
        torch.linalg.svd = real
    print("PASS: saliency SVD retries the identical GPU computation on any GPU allocation failure; "
          "failed cleanup raises; non-memory failures unchanged")


@keeps_retry_defaults
def check_refine_cache(torch):
    """feat_clip_refine._load publishes its cache only when complete (a failed first load can be retried)."""
    try:
        import feat_clip_refine as FCR
    except ModuleNotFoundError as e:
        if e.name != "transformers":
            raise
        print("SKIP: refinement cache check needs transformers (main environment)")
        return

    class Batch(dict):
        def to(self, dev):
            return self

    class Proc:
        def __call__(self, text, return_tensors, padding):
            return Batch(input_ids=torch.zeros(len(text), 4, dtype=torch.long),
                         attention_mask=torch.ones(len(text), 4, dtype=torch.long))

    class Out:
        def __init__(self, n):
            self.pooler_output = torch.ones(n, 8)

    class Clip(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1, dtype=torch.float16 if FCR._DEV == "cuda" else torch.float32))

        def get_text_features(self, input_ids, attention_mask):
            return torch.ones(input_ids.shape[0], 8)

        def text_model(self, input_ids, attention_mask):
            return Out(input_ids.shape[0])

        def text_projection(self, x):
            return x

    saved = dict(FCR._S); FCR._S.clear()
    real_cpu, failing = torch.Tensor.cpu, [True]

    def cpu_fails(self, *a, **k):             # the failure hits the last conversion step of the load and
        if failing[0]:                        # persists through the identical-computation retries
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real_cpu(self, *a, **k)
    import oom_retry

    try:
        clip = Clip()
        torch.Tensor.cpu = cpu_fails
        try:
            FCR._load((Proc(), clip))
            raise AssertionError("first load must fail")
        except oom_retry.GpuMemoryExhausted:
            pass
        finally:
            torch.Tensor.cpu = real_cpu
            failing[0] = False
        assert not FCR._S, f"partial cache published: {sorted(FCR._S)}"
        FCR._load((Proc(), clip))
        assert {"clip", "proc", "cam_te", "ct_tf"} <= set(FCR._S)
    finally:
        FCR._S.clear(); FCR._S.update(saved)
    print("PASS: refinement CLIP cache published only when complete; a failed load is retried cleanly")


@keeps_retry_defaults
def check_predictor_hit(torch):
    """A predictor-cache hit copies the stored features back inside the identical-computation retry."""
    import _shared
    import oom_retry
    img = (torch.rand(8, 8, 3) * 255).to(torch.uint8).numpy()

    class Features:
        def __init__(self, fails):
            self.fails = fails

        def to(self, device):
            if self.fails > 0:
                self.fails -= 1
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return "features-on-" + str(device)

    class Pred:
        device = "cpu"

        def reset_image(self):
            self.is_image_set = False; self.features = None

    key = _shared.image_digest(img)
    _shared._PRED[key] = (Features(1), (8, 8), (8, 8))
    p = Pred(); _shared.set_image_cached(p, img)
    assert p.is_image_set and p.features == "features-on-cpu"
    _shared._PRED[key] = (Features(99), (8, 8), (8, 8))
    p = Pred()
    try:
        _shared.set_image_cached(p, img)
        raise AssertionError("persistent OOM must raise")
    except oom_retry.GpuMemoryExhausted:
        pass
    assert not p.is_image_set, "a failed restore must not leave the predictor marked as set"
    _shared._PRED.pop(key, None)
    print("PASS: predictor cache hits retry the identical transfer; a failed restore leaves no set image")


@keeps_retry_defaults
def check_saliency_retry(torch):
    """The saliency forwards (DINOv3, InSPyReNet) retry the identical computation on a GPU out-of-memory error."""
    try:
        import feat_saliency as FS
    except ModuleNotFoundError as e:
        print(f"SKIP: saliency retry check needs {e.name}")
        return
    calls = []

    def flaky(path):
        calls.append(path)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "maps"
    with mock.patch.object(FS, "_build_saliency", flaky):
        assert FS.build_saliency("x.png") == "maps" and calls == ["x.png", "x.png"]
    oom = torch.cuda.OutOfMemoryError("CUDA out of memory")
    load = mock.Mock(side_effect=[oom, ("model", 5)])
    with mock.patch.dict(FS._STATE, clear=True), mock.patch.object(FS.DV3, "load_model", load), \
            mock.patch.object(FS.DV3, "get_transform", lambda: "tf"):
        assert FS._model() == ("model", 5, "tf") and load.call_count == 2
    # InSPyReNet: construction and mask processing, transient (retried) and persistent (fails visibly)
    import oom_retry
    from PIL import Image
    with tempfile.TemporaryDirectory() as d:
        img = Path(d) / "x.png"; Image.new("RGB", (8, 8)).save(img)
        rem = mock.Mock(); rem.process.side_effect = [oom, Image.new("L", (8, 8))]
        remover = mock.Mock(side_effect=[oom, rem])
        with mock.patch.dict(FS._STATE, clear=True), mock.patch.dict(sys.modules, {
                "transparent_background": mock.Mock(Remover=remover)}):
            assert FS.build_mask(img).shape == (256, 256)
            assert remover.call_count == 2 and rem.process.call_count == 2
            rem.process.side_effect = oom
            try:
                FS.build_mask(img)
                raise AssertionError("a persistent out-of-memory error must fail visibly")
            except oom_retry.GpuMemoryExhausted:
                pass
        with mock.patch.dict(FS._STATE, clear=True), mock.patch.dict(sys.modules, {
                "transparent_background": mock.Mock(Remover=mock.Mock(side_effect=oom))}):
            try:
                FS.build_mask(img)
                raise AssertionError("a persistent load failure must fail visibly")
            except oom_retry.GpuMemoryExhausted:
                pass
    print("PASS: saliency model loads and forwards retry the identical computation on GPU out-of-memory, "
          "then fail visibly")


def check_saliency_cache(torch):
    """A saliency computed through the CPU SVD fallback is used once and never kept."""
    try:
        import infer
    except ModuleNotFoundError as e:
        if e.name not in ("cv2", "transformers", "lightgbm", "joblib"):
            raise
        print(f"SKIP: saliency cache check needs {e.name}")
        return
    import dinov3_saliency as D
    import numpy as np
    calls = []

    def fake(path, fallback):
        def compute(image_path):
            calls.append(image_path)
            if fallback:
                D.CPU_FALLBACKS += 1
            a = np.zeros((4, 4), np.float32)
            return a, a.copy(), a.copy(), a.copy()
        return compute

    real = infer._compute_saliency_mask
    with tempfile.TemporaryDirectory() as d:
        img = Path(d) / "x.png"; img.write_bytes(b"pixels")
        try:
            infer._SALIENCY.clear()
            infer._compute_saliency_mask = fake(img, True)
            infer.get_saliency_mask(img); infer.get_saliency_mask(img)
            assert len(calls) == 2, "a fallback result must not be cached"
            infer._compute_saliency_mask = fake(img, False)
            infer.get_saliency_mask(img); infer.get_saliency_mask(img)
            assert len(calls) == 3, "a healthy result is computed once"
        finally:
            infer._compute_saliency_mask = real
            infer._SALIENCY.clear()
    print("PASS: saliency from the CPU SVD fallback is never cached")


@keeps_retry_defaults
def check_sam(torch):
    import pandas as pd
    import ext_sam_enc as E
    import oom_retry
    with tempfile.TemporaryDirectory() as d:
        df = pd.DataFrame({"photo_id": [7], "dpp_rank": [0], "image_path": [str(Path(d) / "missing.jpg")],
                           "x1": [0.0], "y1": [0.0], "x2": [10.0], "y2": [10.0], "img_w": [20.0], "img_h": [20.0]})
        df.to_parquet(Path(d) / "cands.parquet")
        E.FLMS_K10 = Path(d) / "cands.parquet"
        E.IMG_EMB = Path(d) / "img.parquet"
        E.IMG_PATCH = Path(d) / "patch.parquet"
        try:
            E.stage_image_stats(None)
            raise AssertionError("stage_image_stats must raise on an unreadable image")
        except RuntimeError as e:
            assert "cannot read the image" in str(e), e

    sizes = []

    class CountingEnc:
        def image_encoder(self, x):
            sizes.append(x.shape[0])
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
    ts = [torch.zeros(3, 8, 8) for _ in range(4)]
    try:
        E._encode_oom_safe(CountingEnc(), ts, lambda f: f)
        raise AssertionError("persistent OOM must raise")
    except oom_retry.GpuMemoryExhausted:
        pass
    assert sizes == [4, 4, 4, 4], sizes
    print("PASS: SAM encoder fails on unreadable images and never switches to per-item forwards")


def keeps_module_state(*names):
    """The SAM checks bind extractor paths and use the extractor caches; each restores them however it ends."""
    import functools

    def decorate(check):
        @functools.wraps(check)
        def wrapped(*a, **k):
            import ext_sam_enc as E
            import ext_sam_dec as D
            saved = {(m, n): getattr(m, n) for m in (E, D) for n in names if hasattr(m, n)}
            caches = {id(c): (c, dict(c)) for c in (E._CHUNKS, E._JOB, D._AUTO, D._BG_DONE)}
            try:
                return check(*a, **k)
            finally:
                for (m, n), v in saved.items():
                    setattr(m, n, v)
                for c, content in caches.values():
                    c.clear(); c.update(content)
        return wrapped
    return decorate


_PATHS = ("FLMS_K10", "CAND_EMB", "IMG_EMB", "IMG_PATCH", "A_FEATS", "B_FEATS", "C_FEATS", "SUBJECT_MASKS",
          "A124_CACHE", "A3_CACHE", "A5_CACHE", "_CHUNKS_MAX")


@keeps_module_state(*_PATHS)
def check_sam_batches(torch):
    """Candidate batches: one forward per distinct batch, inputs built one batch ahead, cached frames skip the
    encoder memo, a planned hit survives its eviction, and every embedding equals the serial batch computation."""
    import numpy as np
    import pandas as pd
    from PIL import Image
    import _shared
    import ext_sam_enc as E
    calls = {"memo": 0, "direct": 0}
    proj = torch.linspace(-1, 1, 256 * 3).reshape(256, 3)

    def raw(x):
        p = torch.nn.functional.avg_pool2d(x, 16)                          # (B, 3, 64, 64)
        return torch.einsum("kc,bchw->bkhw", proj.to(x.device), p)        # (B, 256, 64, 64)

    class Enc:
        def forward(self, x):
            calls["direct"] += 1
            return raw(x)

        def __call__(self, x):
            return self.forward(x)

    enc = Enc()
    _shared._memoise_encoder(enc)
    memoised = enc.forward

    def counted(x):
        calls["memo"] += 1
        return memoised(x)
    enc.forward = counted

    class Sam:
        image_encoder = enc

    def reference(rows, img):
        out = []
        for i in range(0, len(rows), 4):
            ts = []
            for r in rows[i:i + 4]:
                box = _shared.scaled_box(r[0], r[1], r[2], r[3], img.size[0], img.size[1], *img.size)
                ts.append(E.preprocess_for_sam(img if box == (0, 0) + img.size else img.crop(box)))
            x = (torch.stack(ts).to(E.DEVICE) - E.SAM_PIXEL_MEAN.to(E.DEVICE)) / E.SAM_PIXEL_STD.to(E.DEVICE)
            out.append(raw(x).mean(dim=(2, 3)).float().cpu().numpy())
        return np.concatenate(out)

    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        img = Image.fromarray(rng.integers(0, 255, (60, 80, 3), dtype=np.uint8))
        path = Path(d) / "x.png"; img.save(path)
        boxes = [(0, 0, 80, 60)] + [(int(a), int(b), int(a) + 30, int(b) + 20)
                                    for a, b in zip(rng.integers(0, 50, 9), rng.integers(0, 40, 9))]

        def job(rows):
            pd.DataFrame({"photo_id": 0, "dpp_rank": range(len(rows)), "image_path": str(path),
                          "x1": [float(r[0]) for r in rows], "y1": [float(r[1]) for r in rows],
                          "x2": [float(r[2]) for r in rows], "y2": [float(r[3]) for r in rows],
                          "img_w": 80.0, "img_h": 60.0}).to_parquet(Path(d) / "cands.parquet")
            E.FLMS_K10, E.CAND_EMB = Path(d) / "cands.parquet", Path(d) / "absent.parquet"
            E._JOB.clear(); calls.update(memo=0, direct=0)
            E.stage_44_2_cand_emb(Sam())
            return E._JOB["cand_emb"][1]

        E._CHUNKS.clear()
        assert np.array_equal(job(boxes), reference(boxes, img))
        assert calls == {"memo": 0, "direct": 3}, calls                     # cached frame: no memo, 3 batches
        assert np.array_equal(job(boxes), reference(boxes, img)) and calls["direct"] == 0   # all hits
        twice = boxes[1:5] * 2                                             # the same batch twice in one frame
        E._CHUNKS.clear()
        assert np.array_equal(job(twice), reference(twice, img)) and calls["direct"] == 1, calls
        # a hit planned from the oldest entry, evicted by an earlier store of the same job
        E._CHUNKS.clear(); job(boxes[4:8])
        old_max, E._CHUNKS_MAX = E._CHUNKS_MAX, 1
        try:
            mixed = boxes[1:5] + boxes[4:8]
            assert np.array_equal(job(mixed), reference(mixed, img)) and calls["direct"] == 1, calls
        finally:
            E._CHUNKS_MAX = old_max
        many = (boxes[1:] * 4)[:33]                                         # > 32 rows: no batch cache, memo on
        E._CHUNKS.clear()
        assert np.array_equal(job(many), reference(many, img))
        assert calls["memo"] == 9, calls
    E._JOB.clear(); E._CHUNKS.clear()
    print("PASS: SAM candidate batches: one forward per distinct batch, read-ahead inputs, memo skipped only for "
          "cached frames, evicted planned hits kept, embeddings equal to the serial computation")


@keeps_module_state(*_PATHS)
def check_legacy_alignment(torch):
    """A resumed run with the candidate embeddings on disk (columns in any order) and the image embeddings in memory
    pairs the dimensions by name, as the two-file path always did."""
    import numpy as np
    import pandas as pd
    import ext_sam_enc as E
    with tempfile.TemporaryDirectory() as d:
        v = np.zeros(E.EMB_DIM, np.float32); v[0], v[1] = 1.0, 0.25
        cols = [f"e{j}" for j in range(E.EMB_DIM)]
        cols[0], cols[1] = cols[1], cols[0]                         # the file's columns in another order
        cand = pd.DataFrame([[0, 0] + [v[int(c[1:])] for c in cols]], columns=["photo_id", "dpp_rank"] + cols)
        cand.to_parquet(Path(d) / "cand.parquet")
        E.CAND_EMB, E.A_FEATS = Path(d) / "cand.parquet", Path(d) / "a.parquet"
        E._JOB.clear(); E._JOB["img_emb"] = ([0], v[None, :].copy())
        E.stage_46_A()
        cos = float(pd.read_parquet(E.A_FEATS).sam_cos_to_image.iloc[0])
        assert abs(cos - 1.0) < 1e-6, cos
        Path(E.A_FEATS).unlink()
        cand.drop(columns=["e255"]).to_parquet(Path(d) / "cand.parquet")          # an incomplete table is refused
        try:
            E.stage_46_A()
            raise AssertionError("an incomplete embedding table must raise")
        except RuntimeError as e:
            assert "embedding columns" in str(e), e
    print("PASS: resumed candidate embeddings pair with the in-memory image embeddings by name; incomplete ones fail")


@keeps_module_state(*_PATHS)
def check_background_decoder(torch):
    """The background decoder chain: joined by the encoder op before its ACK and collected by the decoder op; a failed
    chain is recorded as text only (nothing keeps its tensors alive), its outputs are removed and the identical chain
    reruns in the decoder op; a chain that cannot start is never recorded."""
    import gc
    import threading
    import weakref
    import ext_sam_dec as D
    calls, sentinels = [], []

    class Sentinel:
        pass

    def fake_job(args, fail=False):
        s = Sentinel(); sentinels.append(weakref.ref(s))
        calls.append(threading.current_thread() is threading.main_thread())
        Path(args["scratch"], D.OUTPUTS[0]).write_bytes(b"partial")
        if fail:
            raise RuntimeError("chain failed")
    real_job, real_pref = D._job, D.prefetched
    D.prefetched = lambda path: True
    try:
        with tempfile.TemporaryDirectory() as d:
            args = {"scratch": d, "decoder_key": "k1"}
            D._job = fake_job
            D.finish_background(D.start_background(args))
            assert D._BG_DONE == {"k1": True}
            D._job = lambda a: calls.append("foreground")
            D.run(args)
            assert calls == [False], calls                  # ran once, on the background thread
            calls.clear()
            D._job = lambda a: fake_job(a, fail=True)
            handle = D.start_background({"scratch": d, "decoder_key": "k2"})
            D.finish_background(handle)
            assert D._BG_DONE == {"k2": False} and isinstance(handle[2]["error"], str), handle[2]
            assert sentinels[-1]() is None, "a failed chain must not keep its objects alive"
            D._job = lambda a: calls.append("foreground")
            D.run({"scratch": d, "decoder_key": "k2"})
            assert calls == [False, "foreground"] and not Path(d, D.OUTPUTS[0]).exists(), calls
            with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("cannot start")):
                try:
                    D.start_background({"scratch": d, "decoder_key": "k3"})
                    raise AssertionError("a start failure must raise")
                except RuntimeError:
                    pass
            assert "k3" not in D._BG_DONE
            with mock.patch.object(threading.Thread, "start") as start:
                try:
                    D.start_background({"scratch": d})      # no decoder key: refused before any thread starts
                    raise AssertionError("a malformed request must raise")
                except KeyError:
                    pass
            start.assert_not_called()
            # an asynchronous CUDA error reported by the stream's synchronize: the chain failed (rerun by the op)
            import contextlib

            class FailingStream:
                def synchronize(self):
                    raise RuntimeError("CUDA error: an illegal memory access")
            real = (D.torch.cuda.is_available, D.torch.cuda.Stream, D.torch.cuda.stream)
            D.torch.cuda.is_available, D.torch.cuda.Stream = (lambda: True), FailingStream
            D.torch.cuda.stream = lambda s: contextlib.nullcontext()
            D._job = lambda a: None
            try:
                D.finish_background(D.start_background({"scratch": d, "decoder_key": "k4"}))
            finally:
                D.torch.cuda.is_available, D.torch.cuda.Stream, D.torch.cuda.stream = real
            assert D._BG_DONE == {"k4": False}, D._BG_DONE
    finally:
        D._job, D.prefetched = real_job, real_pref
        gc.collect()
    print("PASS: background decoder joined before the encoder's ACK, failures recorded as text and rerun, "
          "start failures not recorded")


def check_inplace_rel_pos(torch):
    """The in-place relative-position addition gives the SAM image encoder's output bit for bit."""
    import _shared
    import segment_anything.modeling.image_encoder as IE
    sam = _shared.get_sam()
    assert IE.add_decomposed_rel_pos is _shared._add_decomposed_rel_pos_inplace
    dev = next(sam.parameters()).device
    x = torch.randn(2, 3, 1024, 1024, generator=torch.Generator().manual_seed(3)).to(dev)
    outs = []
    try:
        for fn in (_shared._REL_POS_ORIGINAL, _shared._add_decomposed_rel_pos_inplace):
            IE.add_decomposed_rel_pos = fn
            with torch.no_grad():
                outs.append(sam.image_encoder.forward_unmemoised(x).cpu().numpy().tobytes())
    finally:
        IE.add_decomposed_rel_pos = _shared._add_decomposed_rel_pos_inplace
    assert outs[0] == outs[1], "in-place relative positions changed the encoder output"
    print("PASS: in-place relative-position addition leaves the SAM encoder output unchanged bit for bit")


def main():
    try:
        import torch
    except ImportError:
        print("SKIP: torch not installed")
        return
    check_svd(torch)
    check_refine_cache(torch)
    check_predictor_hit(torch)
    check_saliency_retry(torch)
    check_saliency_cache(torch)
    try:
        import segment_anything  # noqa: F401
    except ImportError:
        print("SKIP: SAM checks need the sam environment (envs/sam/venv/bin/python tests/test_exact_fallbacks.py)")
        return
    check_sam(torch)                     # simulated encoders and decoders first,
    check_background_decoder(torch)
    check_legacy_alignment(torch)
    check_sam_batches(torch)
    check_inplace_rel_pos(torch)         # then the real SAM weights


if __name__ == "__main__":
    main()

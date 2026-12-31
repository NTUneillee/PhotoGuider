"""Session cache of identical fast-mode requests (photoguider.crop_only).

A fake crop stage stands in for the pipeline (no GPU): the second identical request (same input bytes, even
under another file name) returns the stored result without recomputing, writes the same crop.jpg bytes and
reports its own input path; a different aspect, strict-aspect setting, mode or input bytes recomputes; a caller
mutating a returned result cannot change the stored one; PHOTOGUIDER_SESSION_CACHE=0 disables it.
Skips when the pipeline modules cannot be imported (CI installs no torch).
"""
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "inference"), str(ROOT / "inference/_lib")]


class FakeSession:
    pass


def main():
    try:
        import photoguider as PG
    except ModuleNotFoundError as e:
        if e.name not in ("torch", "cv2", "transformers"):
            raise
        print(f"SKIP: pipeline modules need {e.name} (not installed here)")
        return
    calls = []

    def fake_crop(s, ex, image, aspect, mode, out, strict_aspect):
        calls.append((Path(image).name, aspect, mode, strict_aspect))
        (Path(out) / "crop.jpg").write_bytes(b"jpeg:" + Path(image).read_bytes()[:8] + str(aspect).encode())
        return {"input": str(image), "box": [1.0, 2.0, 3.0, 4.0], "scores": {"S": 1}, "explanation": None}, "prompt"

    class Pool:
        run_op = close = warm = None

    real = PG._crop_image
    PG._crop_image = fake_crop
    s = FakeSession(); s.pool = Pool(); s.results = {}
    for name in ("request_key", "cached", "remember"):
        setattr(s, name, getattr(PG.Session, name).__get__(s))
    try:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            a = d / "a.jpg"; a.write_bytes(b"\xff\xd8 photo one")
            b = d / "b.jpg"; shutil.copy(a, b)
            c = d / "c.jpg"; c.write_bytes(b"\xff\xd8 photo two")
            r1, p1 = PG.crop_only(s, a, None, "fast", d / "o1")
            r1["explanation"] = "mutated by the caller"
            r2, p2 = PG.crop_only(s, b, None, "fast", d / "o2")         # same bytes, other name: hit
            assert len(calls) == 1, calls
            assert r2["input"] == str(b) and r2["explanation"] is None and p2 == p1
            assert (d / "o1/crop.jpg").read_bytes() == (d / "o2/crop.jpg").read_bytes()
            PG.crop_only(s, a, "16:9", "fast", d / "o3")                 # other aspect: miss
            PG.crop_only(s, a, None, "fast", d / "o4", strict_aspect=False)
            PG.crop_only(s, c, None, "fast", d / "o5")                   # other bytes: miss
            PG.crop_only(s, a, None, "full", d / "o6")                   # full mode is never cached
            PG.crop_only(s, a, None, "full", d / "o7")
            assert len(calls) == 6, calls
            PG.SESSION_CACHE = False
            PG.crop_only(s, a, None, "fast", d / "o8")                   # disabled: recompute
            assert len(calls) == 7, calls
            PG.SESSION_CACHE = True
            counter = [0]
            real_fb = PG.pipeline.cpu_fallbacks
            PG.pipeline.cpu_fallbacks = lambda: counter[0]
            try:
                def with_fallback(*args):
                    counter[0] += 1                                       # the CPU SVD fallback ran
                    return fake_crop(*args)
                PG._crop_image = with_fallback
                PG.crop_only(s, c, "4:3", "fast", d / "o9")
                PG.crop_only(s, c, "4:3", "fast", d / "o10")             # not stored: recomputed
                assert len(calls) == 9, calls
            finally:
                PG.pipeline.cpu_fallbacks = real_fb
    finally:
        PG._crop_image = real
        PG.SESSION_CACHE = True
    print("PASS: identical requests reuse the stored result; any difference recomputes; full mode never cached; "
          "a result computed through the CPU SVD fallback is never replayed")


if __name__ == "__main__":
    main()

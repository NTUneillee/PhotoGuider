#!/usr/bin/env python3
"""Colour maps computed once per image (infer.start_colour_maps) give the core features bit for bit: the forked pool
path (memory-mapped maps) and the serial path, against stage_c_features decoding and computing them per chunk.
Skips where the pipeline modules cannot be imported (CI installs no torch)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "inference"), str(ROOT / "inference" / "_lib")]


def same(a, b):
    if list(a.columns) != list(b.columns) or list(a.dtypes) != list(b.dtypes) or len(a) != len(b):
        return False
    for c in a.columns:
        u, v = a[c].to_numpy(), b[c].to_numpy()
        if u.dtype.kind in "fiub":
            if u.tobytes() != v.tobytes():
                return False
        elif list(u) != list(v):
            return False
    return True


def main():
    try:
        import numpy as np
        import infer
    except ModuleNotFoundError as e:
        print(f"SKIP: pipeline modules not importable here ({e.name})")
        return
    from PIL import Image
    rng = np.random.default_rng(5)
    photos = sorted((ROOT / "examples" / "photos").glob("*.jpg"))[:3]
    for path in photos:
        W, H = Image.open(path).size
        vmix = rng.random((48, 64), dtype=np.float32); v1 = rng.random((48, 64), dtype=np.float32)
        mask = rng.integers(0, 255, (256, 256), dtype=np.uint8)
        infer.drop_colour_maps()
        ref_pool = infer.gen_pool_ff(W, H, vmix, v1, mask, path)            # >= 200 rows: forked workers
        small = ref_pool.iloc[:40][["photo_id", "image_path", "src", "x1", "y1", "x2", "y2", "img_w", "img_h", "gt_aspect"]]
        ref_small = infer.af_chain_features(small, vmix, v1, mask)          # serial
        infer.start_colour_maps(path)
        got_pool = infer.gen_pool_ff(W, H, vmix, v1, mask, path)
        got_small = infer.af_chain_features(small, vmix, v1, mask)
        entry = next(iter(infer._COLOUR.values()))
        assert "maps" in entry and all(Path(f).exists() for f in entry["files"]), entry.get("error")
        assert len(ref_pool) >= 200 and same(ref_pool, got_pool), f"pool path differs for {path.name}"
        assert same(ref_small, got_small), f"serial path differs for {path.name}"
    infer.start_colour_maps(photos[0]); infer.start_colour_maps(photos[1])
    assert len(infer._COLOUR) == 2, "kept for the last two images"
    infer.start_colour_maps(photos[2])
    for e in list(infer._COLOUR.values()):
        e["done"].wait()
    assert len(infer._COLOUR) == 2 and len(list(Path(infer._colour_dir()).iterdir())) == 6, "evicted files removed"

    # failures never block: a thread that cannot start leaves no entry; a failed write leaves no file and the
    # features decode the image themselves; files that disappeared make the workers decode the image
    import threading
    infer.drop_colour_maps()
    assert not infer._COLOUR and not list(Path(infer._colour_dir()).iterdir())
    real_start = threading.Thread.start
    threading.Thread.start = lambda self: (_ for _ in ()).throw(RuntimeError("cannot start"))
    try:
        infer.start_colour_maps(photos[0])
    finally:
        threading.Thread.start = real_start
    assert not infer._COLOUR, "an entry nobody will finish must not stay"
    W, H = Image.open(photos[0]).size
    vmix = rng.random((48, 64), dtype=np.float32); v1 = rng.random((48, 64), dtype=np.float32)
    mask = rng.integers(0, 255, (256, 256), dtype=np.uint8)
    ref = infer.gen_pool_ff(W, H, vmix, v1, mask, photos[0])          # no kept maps: decoded per chunk
    real_save, saves = np.save, []

    def failing_save(f, arr):
        saves.append(f)
        if len(saves) == 2:
            Path(f).write_bytes(b"partial"); raise OSError("disk full")
        real_save(f, arr)
    np.save = failing_save
    try:
        infer.start_colour_maps(photos[0])
        entry = next(iter(infer._COLOUR.values())); entry["done"].wait()
    finally:
        np.save = real_save
    assert "maps" not in entry and not list(Path(infer._colour_dir()).iterdir()), "a failed write is cleaned up"
    assert same(ref, infer.gen_pool_ff(W, H, vmix, v1, mask, photos[0])), "failed write (entry kept): features unchanged"
    infer.drop_colour_maps()
    # a failure right after publishing the entry (eviction bookkeeping) rolls it back too
    real_max, infer._COLOUR_MAX = infer._COLOUR_MAX, "not a number"
    try:
        infer.start_colour_maps(photos[1])
    finally:
        infer._COLOUR_MAX = real_max
    assert not infer._COLOUR, "an entry nobody will finish must not stay"
    chunk = ref.iloc[:5][["photo_id", "image_path", "src", "x1", "y1", "x2", "y2", "img_w", "img_h", "gt_aspect"]]
    maps = infer.maps_for(0, vmix, v1, mask)
    gone = infer._chunk_features((chunk, maps, (0, [str(Path(infer._colour_dir()) / "missing.npy")] * 3)))
    assert same(gone, infer._chunk_features((chunk, maps, None))), "missing files: the worker decodes the image"
    infer.drop_colour_maps()
    print(f"PASS: precomputed colour maps give identical core features (pool and serial paths, {len(photos)} photos); "
          "eviction, failed start, failed write and missing files never block or change them")


if __name__ == "__main__":
    main()

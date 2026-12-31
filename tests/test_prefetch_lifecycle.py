"""Background image-only jobs (Extractors.prefetch) never outlive their inputs and are always tracked.

Fake resident runner, no GPU: a slow prefetch job must finish before the scratch directory is removed
(Extractors.temporary) and before wait_background() returns; a thread that fails to start does not leave an
earlier one untracked; a failed clip_refine prefetch is retried once on the worker before the in-process path.
"""
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference/_lib"))
from feature_extractors import Extractors  # noqa: E402


def slow_runner(log, delay=0.3, clip_ok=True):
    def runner(op, args):
        time.sleep(delay)
        scratch = Path(args["scratch"])
        log.append((op, scratch.exists()))
        if op == "clip_refine" and clip_ok:
            np.savez(scratch / "refine_ctx.npz", heat=np.zeros((16, 16, 9), np.float32), ct=np.ones(19, np.float32))
        return op != "clip_refine" or clip_ok
    return runner


def main():
    # 1. leaving the scratch context waits for the slow jobs, which still see their scratch directory
    log = []
    with Extractors.temporary(runner=slow_runner(log), release=lambda: None) as ex:
        scratch = ex.scratch
        ex.prefetch(scratch / "photo.png")
    assert not scratch.exists() and sorted(log) == [("clip_refine", True), ("sam_prefetch", True)], log

    # 2. wait_background joins every started job
    log = []
    with tempfile.TemporaryDirectory() as d:
        ex = Extractors(d, runner=slow_runner(log), release=lambda: None)
        ex.prefetch(Path(d) / "photo.png")
        ex.wait_background()
        assert len(log) == 2 and not ex._prefetch

    # 3. a second thread that fails to start leaves the first one tracked and joinable
    log, real_start, starts = [], threading.Thread.start, []

    def flaky_start(self):
        starts.append(self)
        if len(starts) == 2:
            raise RuntimeError("cannot start thread")
        return real_start(self)

    with tempfile.TemporaryDirectory() as d:
        ex = Extractors(d, runner=slow_runner(log), release=lambda: None)
        threading.Thread.start = flaky_start
        try:
            ex.prefetch(Path(d) / "photo.png")
        except RuntimeError:
            pass
        finally:
            threading.Thread.start = real_start
        assert len(ex._prefetch) == 1, "the started job must be tracked"
        ex.wait_background()
        assert log == [("sam_prefetch", True)] and not ex._prefetch

    # 4. a failed clip_refine prefetch is retried once on the worker (no second CLIP-L in this process)
    calls = []

    def runner(op, args):
        calls.append(op)
        if op == "clip_refine":
            if calls.count("clip_refine") == 1:
                return False                      # the prefetched attempt fails
            np.savez(Path(args["scratch"]) / "refine_ctx.npz", heat=np.full((16, 16, 9), 2, np.float32),
                     ct=np.full(19, 3, np.float32))
        return True

    with tempfile.TemporaryDirectory() as d:
        ex = Extractors(d, runner=runner, release=lambda: None)
        ex.prefetch(Path(d) / "photo.png")
        heat, ct = ex.refine_ctx(Path(d) / "photo.png")
        assert calls.count("clip_refine") == 2 and heat[0, 0, 0] == 2 and ct[0] == 3, calls
    # 5. a warm-up error after Venus surfaces in the requesting thread
    def bad_warm():
        raise OSError("cannot start worker")

    with tempfile.TemporaryDirectory() as d:
        ex = Extractors(d, runner=lambda op, args: True, release=lambda: None, warm=bad_warm)
        ex.rewarm()
        try:
            ex.wait_background()
            raise AssertionError("the warm-up error must surface")
        except RuntimeError as e:
            assert isinstance(e.__cause__, OSError)
        assert ex._warming is None
        threading.Thread.start = lambda self: (_ for _ in ()).throw(RuntimeError("no thread"))
        try:
            ex.rewarm()
        except RuntimeError:
            pass
        finally:
            threading.Thread.start = real_start
        assert ex._warming is None, "an unstarted warm-up must not be tracked"

    # 6. pool.warm reaps every spawned worker when a later spawn fails
    import workers

    class FakeProc:
        def __init__(self):
            self.killed = self.waited = False

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            self.waited = True

        def poll(self):
            return 0 if self.killed else None     # exits once killed

    spawned = []

    def spawn(env_key, offline=True):
        if len(spawned) == 2:
            raise OSError("Popen failed")
        spawned.append(FakeProc())
        return spawned[-1]

    pool = workers.ExtractorPool()
    pool._spawn = spawn
    try:
        pool.warm()
        raise AssertionError("the spawn error must propagate")
    except OSError:
        pass
    assert len(spawned) == 2 and all(p.killed and p.waited for p in spawned), "spawned workers must be reaped"
    assert not any(isinstance(v, FakeProc) for v in pool.procs.values()), "no half-started worker registered"
    # 7. offline load rejected, then the online replacement's readiness read fails: both are reaped
    procs = []

    def spawn2(env_key, offline=True):
        p = FakeProc(); p.offline = offline; procs.append(p)
        return p

    def read_ack(proc):
        if proc is procs[0]:
            return {"ok": False, "ready": False}
        raise OSError("broken pipe")

    pool = workers.ExtractorPool()
    pool._spawn, pool._read_ack = spawn2, read_ack
    try:
        pool._await_ready("main", spawn2("main"))
        raise AssertionError("the readiness error must propagate")
    except OSError:
        pass
    assert len(procs) == 2 and all(p.killed and p.waited for p in procs), "both attempts must be reaped"
    assert "main" not in pool.procs
    # 7b. a valid ACK whose registration fails, and a non-object ACK: the worker is reaped either way
    class FailingProcs(dict):
        def __setitem__(self, k, v):
            if isinstance(v, FakeProc):
                raise MemoryError("cannot register")
            super().__setitem__(k, v)
    procs.clear()
    pool = workers.ExtractorPool()
    pool._spawn, pool._read_ack, pool.procs = spawn2, (lambda proc: {"ok": True, "ready": True}), FailingProcs()
    try:
        pool._await_ready("main", spawn2("main"))
        raise AssertionError("the registration error must propagate")
    except MemoryError:
        pass
    assert procs[0].killed and procs[0].waited and "main" not in pool.procs
    procs.clear()
    pool = workers.ExtractorPool()
    pool._spawn, pool._read_ack = spawn2, (lambda proc: ["ready"])
    assert pool._await_ready("main", spawn2("main", offline=False)) is None
    assert procs[0].killed and procs[0].waited and pool.procs["main"] == "cold"
    # 7d. a worker that answers an op with a malformed or foreign ACK is reaped before the cold retry; a cold retry
    #     removes the op's partial outputs first (the SAM stages skip existing files)
    import feature_extractors as FE
    import workers as W
    cold_runs = []
    real_cold = W.run_cold
    W.run_cold = lambda op, args: cold_runs.append(op) or True
    try:
        for ack in (["not", "a", "dict"], {"ok": True, "op": "ext_laion"}):
            pool = workers.ExtractorPool()
            live = FakeProc(); live.stdin = type("In", (), {"write": lambda s, x: None, "flush": lambda s: None})()
            pool._ensure = lambda env_key: live
            pool._read_ack = lambda proc, a=ack: a
            assert pool.run_op("ext_clip", {"scratch": "/x"}) is True
            assert live.killed and live.waited and pool.procs.get("main") is None
        assert cold_runs == ["ext_clip", "ext_clip"], cold_runs
        # an exception while reading the ACK: reaped, then the cold retry; an interrupt: reaped, then propagated;
        # a worker that does not stop: no cold retry next to it
        for exc, retried in ((OSError("read failed"), True), (KeyboardInterrupt(), False)):
            pool = workers.ExtractorPool(); cold_runs.clear()
            live = FakeProc(); live.stdin = type("In", (), {"write": lambda s, x: None, "flush": lambda s: None})()
            pool._ensure = lambda env_key: live

            def raising(proc, e=exc):
                raise e
            pool._read_ack = raising
            try:
                assert pool.run_op("ext_clip", {"scratch": "/x"}) is True and retried
            except KeyboardInterrupt:
                assert not retried
            assert live.killed and live.waited and pool.procs.get("main") is None and cold_runs == (["ext_clip"] if retried else [])
        pool = workers.ExtractorPool(); cold_runs.clear()
        stuck = FakeProc(); stuck.poll = lambda: None
        stuck.stdin = type("In", (), {"write": lambda s, x: None, "flush": lambda s: None})()
        pool._ensure = lambda env_key: stuck
        pool._read_ack = lambda proc: None
        assert pool.run_op("ext_clip", {"scratch": "/x"}) is False and cold_runs == [], "no cold run beside a live worker"
        spawns = []
        pool._ensure = lambda env_key: spawns.append(env_key)        # the env takes no new work while it lives
        assert pool.run_op("ext_clip", {"scratch": "/x"}) is False and spawns == [] and cold_runs == []
        stuck.poll = lambda: 0                                           # once it has exited, work resumes
        pool._ensure = lambda env_key: None
        assert pool.run_op("ext_clip", {"scratch": "/x"}) is True and cold_runs == ["ext_clip"]
        # an ACK whose "ok" is not a boolean breaks the protocol (reaped, cold retry); ok=False is the op's failure
        cold_runs.clear()
        for ok, expect, reaped in (("false", True, True), (False, False, False)):
            pool = workers.ExtractorPool()
            live = FakeProc(); live.stdin = type("In", (), {"write": lambda s, x: None, "flush": lambda s: None})()
            pool.procs["main"] = live
            pool._read_ack = lambda proc, ok=ok: {"op": "ext_clip", "ok": ok}
            assert pool.run_op("ext_clip", {"scratch": "/x"}) is expect and live.killed is reaped
            assert (pool.procs.get("main") is None) if reaped else (pool.procs["main"] is live)
        assert cold_runs == ["ext_clip"], cold_runs
        # close() of a worker that does not stop, then warm(): no second worker for that env, no dispatch beside it
        pool = workers.ExtractorPool()
        stubborn = FakeProc(); stubborn.poll = lambda: None; stubborn.stdin = None      # quit fails, kill is ignored
        pool.procs["main"] = stubborn
        pool.close()
        assert pool.stuck.get("main") is stubborn
        spawned_envs = []
        pool._spawn = lambda env_key, offline=True: spawned_envs.append(env_key)
        pool.warm()
        assert "main" not in spawned_envs, spawned_envs
        cold_runs.clear()
        assert pool.run_op("ext_clip", {"scratch": "/x"}) is False and cold_runs == []
    finally:
        W.run_cold = real_cold
    with tempfile.TemporaryDirectory() as d:
        for f in FE.DEEP_OUTPUTS["ext_sam_dec"]:
            Path(d, f + ".parquet").write_bytes(b"partial")
        real_run, real_env = FE.subprocess.run, FE.require_env
        FE.subprocess.run = lambda *a, **k: type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()
        FE.require_env = lambda env: sys.executable
        try:
            assert FE.run_cold("ext_sam_dec", {"scratch": d})
        finally:
            FE.subprocess.run, FE.require_env = real_run, real_env
        assert not any(Path(d, f + ".parquet").exists() for f in FE.DEEP_OUTPUTS["ext_sam_dec"])
    # 7c. a failing caller keeps its own exception; a background failure is attached as a note
    with tempfile.TemporaryDirectory() as d:
        ex = Extractors(d, runner=lambda op, a: True, release=lambda: None)
        failed_warm = threading.Thread(target=lambda: None); failed_warm.start()
        ex._warming = (failed_warm, {"error": OSError("restart failed")})
        try:
            try:
                raise ValueError("foreground")
            except ValueError as fg:
                ex.finish_background(fg)
                raise
        except ValueError as exc:
            assert any("restart failed" in n for n in getattr(exc, "__notes__", [])), exc
        ex._warming = (failed_warm, {"error": OSError("restart failed")})
        try:
            ex.finish_background(None)
            raise AssertionError("a background failure alone must surface")
        except RuntimeError:
            pass
    try:
        with Extractors.temporary(runner=lambda op, a: True, release=lambda: None) as ex:
            ex._warming = (failed_warm, {"error": OSError("restart failed")})
            raise ValueError("foreground")
    except ValueError as exc:
        assert any("restart failed" in n for n in getattr(exc, "__notes__", [])), exc
    # 8. photo frames: every worker at once; the SAM encoder carries this job's decoder background (decoder scratch,
    #    shared key) and the decoder op the same key; panoramas: the SAM chain after the other workers
    log = []

    def runner(op, args):
        t0 = time.time(); time.sleep(0.2 if op == "ext_sam_enc" else 0.05)
        log.append((op, dict(args), t0, time.time())); return True

    with tempfile.TemporaryDirectory() as d:
        sub = Path(d) / "new_rows"
        ops = ("ext_clip", "ext_laion", "ext_fgaesq", "ext_sam_enc", "ext_sam_dec")
        jobs = [(op, sub if op == "ext_sam_dec" else Path(d)) for op in ops]
        assert Extractors(d, runner=runner, release=lambda: None)._run_concurrently(jobs, sam_split=True) == []
        by = {op: (a, s, e) for op, a, s, e in log}
        enc_end = by["ext_sam_enc"][2]
        assert all(by[op][1] < enc_end for op in ("ext_clip", "ext_laion", "ext_fgaesq")), "photo frames: all at once"
        assert by["ext_sam_dec"][1] >= enc_end, "the decoder op follows the encoder in the SAM worker"
        bg = by["ext_sam_enc"][0]["decoder_background"]
        assert bg["scratch"] == str(sub) and bg["decoder_key"] == by["ext_sam_dec"][0]["decoder_key"]
        log.clear()
        Extractors(d, runner=runner)._run_concurrently(jobs, sam_split=True)     # cold runner: no background
        assert all("decoder_background" not in a and "decoder_key" not in a for _, a, _, _ in log), log
        log.clear()
        Extractors(d, runner=runner, release=lambda: None)._run_concurrently(jobs, sam_split=False)
        by = {op: (a, s, e) for op, a, s, e in log}
        others_end = max(by[op][2] for op in ("ext_clip", "ext_laion", "ext_fgaesq"))
        assert by["ext_sam_enc"][1] >= others_end and "decoder_background" not in by["ext_sam_enc"][0], "panorama order"
        # a failed op ends its environment's chain: no decoder op after a failed encoder
        log.clear()
        fails = Extractors(d, runner=lambda op, a: runner(op, a) and op != "ext_sam_enc",
                           release=lambda: None)._run_concurrently(jobs, sam_split=True)
        assert sorted(fails) == ["ext_sam_dec", "ext_sam_enc"] and "ext_sam_dec" not in [op for op, *_ in log], fails
    print("PASS: prefetch jobs joined before cleanup, always tracked, failed clip_refine retried on the worker, "
          "warm-up errors surface, half-started and replacement workers reaped (registration failures and malformed "
          "ACKs too), protocol failures reap the worker before a clean cold retry, a failing caller keeps its exception, "
          "photo frames run every worker at once "
          "with the decoder in the encoder's window, panoramas keep the SAM chain last")


if __name__ == "__main__":
    main()

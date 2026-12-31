"""oom_retry.retry_same: an out-of-memory error retries the identical computation, then fails visibly.

No silent alternative computation: the same callable is retried with the same inputs, the allocator release
runs before every retry, exhaustion raises GpuMemoryExhausted, and any other error propagates untouched.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference/_lib"))
from oom_retry import GpuMemoryExhausted, is_gpu_memory_error, retry_same  # noqa: E402


class FakeOOM(RuntimeError):
    pass


def run(fail_times, exc=FakeOOM):
    calls, releases, waits = [], [], []

    def fn():
        calls.append(("batch", 4))                 # the identical computation every time
        if len(calls) <= fail_times:
            raise exc("out of memory")
        return "result"

    try:
        out = retry_same(fn, lambda e: isinstance(e, FakeOOM), lambda: releases.append(1), "test op",
                         sleep=waits.append)
    except Exception as e:
        out = e
    return out, calls, releases, waits


def main():
    out, calls, rel, waits = run(0)
    assert out == "result" and calls == [("batch", 4)] and rel == [] and waits == []
    out, calls, rel, waits = run(1)
    assert out == "result" and calls == [("batch", 4)] * 2 and len(rel) == 1 and waits == [0.5]
    out, calls, rel, waits = run(3)
    assert out == "result" and len(calls) == 4 and len(rel) == 3 and waits == [0.5, 1.0, 2.0]
    out, calls, rel, waits = run(99)
    assert isinstance(out, GpuMemoryExhausted) and len(calls) == 4 and len(rel) == 4, (out, calls)
    assert all(c == ("batch", 4) for c in calls), "never a smaller or different computation"
    out, calls, rel, waits = run(1, exc=ValueError)
    assert isinstance(out, ValueError) and len(calls) == 1 and rel == [], "non-OOM errors propagate at once"
    # a failed cleanup never passes for an ordinary error
    def boom():
        raise RuntimeError("cleanup failed")
    try:
        retry_same(lambda: (_ for _ in ()).throw(FakeOOM("oom")), lambda e: isinstance(e, FakeOOM), boom, "x",
                   sleep=lambda s: None)
        raise AssertionError("must raise")
    except GpuMemoryExhausted:
        pass
    # CUDA library allocation failures reported as plain RuntimeError count as memory errors
    class OutOfMemoryError(RuntimeError):
        pass
    assert is_gpu_memory_error(OutOfMemoryError("CUDA out of memory"))
    class SubOOM(OutOfMemoryError):
        pass
    assert is_gpu_memory_error(SubOOM("oom")), "subclasses of OutOfMemoryError count, whatever the message"
    assert is_gpu_memory_error(RuntimeError("cusolver error: CUSOLVER_STATUS_ALLOC_FAILED, when calling ..."))
    assert is_gpu_memory_error(RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate"))
    assert not is_gpu_memory_error(RuntimeError("linalg.svd: The algorithm failed to converge"))
    print("PASS: identical retries, visible exhaustion, failed cleanup visible, library ALLOC_FAILED classified")


if __name__ == "__main__":
    main()

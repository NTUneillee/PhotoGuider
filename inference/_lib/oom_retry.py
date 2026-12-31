"""Retry a GPU computation unchanged after a transient out-of-memory error, then fail visibly.

The SAM encoder batches and the saliency SVD each had a cheaper fallback (per-item forwards, a CPU SVD)
whose last bits differ from the original computation. The GPU is shared with other resident workers, so an
out-of-memory error can be transient: the exact pipeline frees the allocator cache and retries the identical
computation, and raises GpuMemoryExhausted if it still does not fit, instead of silently computing something
else. Torch-free so it can be tested without a GPU.
"""
import time

RETRY_WAITS = (0.5, 1.0, 2.0)   # seconds before each retry of the identical computation


class GpuMemoryExhausted(RuntimeError):
    """The identical computation still did not fit in GPU memory after the retries."""


# CUDA libraries report some allocation failures as a plain RuntimeError (TORCH_CHECK) rather than
# torch.cuda.OutOfMemoryError, e.g. cuSOLVER inside torch.linalg.svd
_MEMORY_MARKERS = ("out of memory", "CUSOLVER_STATUS_ALLOC_FAILED", "CUBLAS_STATUS_ALLOC_FAILED",
                   "CUDNN_STATUS_ALLOC_FAILED", "CUFFT_ALLOC_FAILED", "CUSPARSE_STATUS_ALLOC_FAILED")


def is_gpu_memory_error(exc):
    """True for a GPU memory allocation failure, typed (OutOfMemoryError) or reported by a CUDA library."""
    return (any(c.__name__ == "OutOfMemoryError" for c in type(exc).__mro__)   # incl. subclasses
            or any(m in str(exc) for m in _MEMORY_MARKERS))


def retry_same(fn, is_oom, release, what, waits=RETRY_WAITS, log=None, sleep=time.sleep):
    """Return fn(); on an exception for which is_oom(exc) is true, call release() and retry fn() unchanged
    after each wait in ``waits``; raise GpuMemoryExhausted when the retries are used up. Any other exception
    propagates at once, untouched."""
    for wait in (*waits, None):
        try:
            return fn()
        except Exception as exc:
            if not is_oom(exc):
                raise
            try:
                release()
            except Exception as rexc:      # never let a failed cleanup pass for an ordinary error
                raise GpuMemoryExhausted(f"{what}: freeing GPU memory after an out-of-memory error failed") from rexc
            if wait is None:
                raise GpuMemoryExhausted(
                    f"{what} does not fit in GPU memory after {len(waits)} retries. Free GPU memory (close "
                    "other GPU programs) and retry.") from exc
            if log is not None:
                log(f"{what}: CUDA out of memory, retrying the same computation in {wait}s")
            sleep(wait)


def gpu_retry(fn, what):
    """retry_same for a GPU computation: an out-of-memory error frees the allocator cache and retries the identical
    computation, then fails visibly. ``fn`` must rebuild any input the computation mutates."""
    import torch
    release = torch.cuda.empty_cache if torch.cuda.is_available() else (lambda: None)
    return retry_same(fn, is_gpu_memory_error, release, what)

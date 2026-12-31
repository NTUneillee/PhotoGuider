"""Persistent extractor worker pool.

Each per-crop feature extractor runs in its own Python environment and, cold,
reloads a heavy model (CLIP-L, LAION ViT-L, FGAesQ, SAM) on every invocation.
This pool starts one long-lived worker process per environment, each of which
loads its model once and then serves extraction jobs over a line-based JSON
protocol, so repeated images pay the model-load cost only once.

Usage:
    pool = ExtractorPool()
    ex = Extractors(scratch, runner=pool.run_op)      # feature_extractors.Extractors served warm
    ...
    pool.close()

``run_op(op, args)`` is the runner signature feature_extractors.Extractors takes; the op's
environment comes from the shared OP_ENV registry. If a worker fails to start (missing
environment), that environment transparently falls back to a one-shot subprocess.
"""
import json
import os
import subprocess
import sys
import threading
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from env_config import env_python
sys.path.insert(0, str(HERE))
from feature_extractors import OP_ENV, RESIDENT_ONLY_OPS, run_cold
EXTRACTORS = HERE / "extractors"
WORKER = EXTRACTORS / "worker_serve.py"
ACK = "@@ACK@@"

ENV_PY = {name: env_python(name) for name in ("main", "laion", "fgaesq", "sam")}


class ExtractorPool:
    def __init__(self, verbose=False):
        self.procs = {}          # env_key -> Popen (or "cold" sentinel if unavailable)
        self.stuck = {}          # env_key -> a worker that did not stop when killed: no new work for its env
        self.verbose = verbose
        self._locks = defaultdict(threading.Lock)   # one job at a time per worker (prefetch + extraction threads)

    def _log(self, msg):
        if self.verbose:
            print(f"[pool] {msg}", flush=True)

    def warm(self):
        """Start every extractor worker now instead of on the first request. All workers are spawned
        first and then awaited, so they load their models at the same time (each is its own process)."""
        started = {}
        try:
            for env_key in ENV_PY:
                p = self.procs.get(env_key)
                if p == "cold" or (p is not None and p.poll() is None) or not self._available(env_key, "warm-up"):
                    continue
                started[env_key] = self._spawn(env_key)
            for env_key in list(started):
                self._await_ready(env_key, started[env_key])     # registers the worker or kills it
                del started[env_key]
        except BaseException:
            for env_key, proc in started.items():              # spawned but never registered: reap them
                if proc is not None and not self._reap(proc):
                    self.stuck[env_key] = proc
            raise

    def _ensure(self, env_key):
        """Return a live worker for env_key, or None if it must fall back to cold runs."""
        p = self.procs.get(env_key)
        if p == "cold":
            return None
        if p is not None and p.poll() is None:
            return p
        return self._await_ready(env_key, self._spawn(env_key))

    def _spawn(self, env_key, offline=True):
        """Start env_key's worker process (it begins loading its model); None if the env is missing.

        ``offline``: load the Hugging Face weights from the local cache without contacting the Hub
        (HF_HUB_OFFLINE=1), which skips one version check per model at start-up; a worker that cannot load
        that way (incomplete cache) is restarted online by _await_ready. An HF_HUB_OFFLINE the user set
        is left as it is."""
        py = ENV_PY[env_key]
        if not Path(py).exists():
            self._log(f"env '{env_key}' interpreter missing -> cold fallback")
            self.procs[env_key] = "cold"
            return None
        env = dict(os.environ)
        env.setdefault("OMP_WAIT_POLICY", "PASSIVE")   # sleeping idle OpenMP threads (see photoguider.py)
        offline = offline and "HF_HUB_OFFLINE" not in os.environ
        if offline:
            env["HF_HUB_OFFLINE"] = "1"
        self._log(f"starting '{env_key}' worker{' (offline cache)' if offline else ''} ...")
        proc = subprocess.Popen(
            [str(py), "-u", str(WORKER), "--env", env_key],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)   # stray lines are forwarded by _read_ack
        proc.offline = offline
        return proc

    def _await_ready(self, env_key, proc):
        """Wait for a spawned worker's ready ACK; register it. A worker that failed to load from the offline
        cache is restarted online once; otherwise the env falls back to cold runs. Until it is registered the
        process belongs to this call: any failure (reading or validating the ACK, registering) reaps it."""
        if proc is None:
            return None
        registered = False
        try:
            resp = self._read_ack(proc)
            if isinstance(resp, dict) and resp.get("ok") is True and resp.get("ready") is True:
                self.procs[env_key] = proc
                registered = True
                return proc
        finally:
            if not registered and not self._reap(proc):
                self.stuck[env_key] = proc     # still alive: no replacement, no cold run beside it
        if env_key in self.stuck:
            self.procs[env_key] = None
            return None
        if getattr(proc, "offline", False):
            self._log(f"env '{env_key}' worker could not load offline -> restarting online")
            return self._await_ready(env_key, self._spawn(env_key, offline=False))
        self._log(f"env '{env_key}' worker failed to load -> cold fallback")
        self.procs[env_key] = "cold"
        return None

    def _forget(self, env_key, proc):
        """Drop a worker that failed the protocol and stop it (it restarts lazily); True once it has exited, else it
        is kept in ``stuck`` and its env takes no new work until it has."""
        self.procs[env_key] = None
        if self._reap(proc):
            return True
        self.stuck[env_key] = proc
        return False

    @staticmethod
    def _reap(proc):
        """Kill a worker that will not be (or is no longer) registered and wait for it to exit; True once it has."""
        for step in (proc.kill, lambda: proc.wait(timeout=10)):
            try:
                step()
            except Exception:
                pass
        try:
            return proc.poll() is not None
        except Exception:
            return False

    def _read_ack(self, proc):
        """Read stdout lines until an ACK marker; forward stray lines to stderr."""
        while True:
            line = proc.stdout.readline()
            if not line:
                return None
            if line.startswith(ACK):
                try:
                    return json.loads(line[len(ACK):])
                except Exception:
                    return None
            else:
                sys.stderr.write(f"[worker] {line}")

    def run_op(self, op, args=None):
        """Run one extraction op (script stem) with ``args`` (must carry "scratch"). True on success.
        Jobs for the same worker are serialized (one job at a time)."""
        env_key = OP_ENV.get(op)
        if env_key is None:
            raise ValueError(f"unknown extractor op '{op}'")
        with self._locks[env_key]:
            return self._run_locked(op, args, env_key)

    def _available(self, env_key, op):
        """False while a worker of env_key that failed did not stop (no new run of any job beside it)."""
        p = self.stuck.get(env_key)
        if p is None:
            return True
        try:
            alive = p.poll() is None
        except Exception:
            alive = True
        if not alive:
            del self.stuck[env_key]
            return True
        print(f"[pool] a '{env_key}' worker that failed did not stop: '{op}' is not run", file=sys.stderr, flush=True)
        return False

    def _run_locked(self, op, args, env_key):
        cold = (lambda: False) if op in RESIDENT_ONLY_OPS else (lambda: run_cold(op, args))
        if not self._available(env_key, op):
            return False
        proc = self._ensure(env_key)
        if proc is None:
            return cold() if self._available(env_key, op) else False
        try:
            proc.stdin.write(json.dumps({"op": op, "args": args}) + "\n")
            proc.stdin.flush()
            resp = self._read_ack(proc)
            ok_protocol = isinstance(resp, dict) and resp.get("op") == op and isinstance(resp.get("ok"), bool)
        except Exception:
            resp, ok_protocol = None, False
        except BaseException:
            self._forget(env_key, proc)      # interrupted: the worker is stopped before the error propagates
            raise
        if not ok_protocol:
            if not self._forget(env_key, proc):      # never two runs of the job at once
                print(f"[pool] worker '{env_key}' failed on '{op}' and did not stop: no cold retry",
                      file=sys.stderr, flush=True)
                return False
            self._log(f"worker '{env_key}' died or broke the protocol on '{op}' -> cold retry")
            return cold()
        if not resp["ok"]:
            # extractor failures must be visible even without verbose mode: this is the only
            # place the worker's traceback surfaces (its stdout/stderr go to devnull)
            print(f"[pool] op '{op}' FAILED in '{env_key}' worker:\n{resp.get('error')}",
                  file=sys.stderr, flush=True)
            return False
        return True

    def close(self):
        for env_key, proc in list(self.procs.items()):
            if proc == "cold" or proc is None:
                continue
            try:
                proc.stdin.write(json.dumps({"op": "__quit__"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:
                self.stuck[env_key] = proc        # reaped below; kept if it does not stop
        self.procs.clear()
        for env_key, proc in list(self.stuck.items()):
            if self._reap(proc):
                del self.stuck[env_key]

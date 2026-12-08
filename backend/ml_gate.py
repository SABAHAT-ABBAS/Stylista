"""Keep the laptop responsive while the AI models run.

* Only one heavy AI job (background removal, garment analysis, styled-look
  rendering) runs at a time; other requests wait their turn instead of all
  fighting for the CPU and memory at once.
* The models use at most half of the CPU cores.
* Async endpoints hand heavy work to a worker thread, so the server keeps
  answering the phone (no frozen event loop, no dropped connections).
"""
from __future__ import annotations

import functools
import hashlib
import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

from starlette.concurrency import run_in_threadpool

# At most half the cores and never more than 4, so the laptop, browser and
# Expo bundler always keep CPU to spare. Override with STYLISTA_ML_THREADS.
ML_THREADS = max(1, int(os.environ.get(
    "STYLISTA_ML_THREADS", min(4, (os.cpu_count() or 2) // 2)
)))
# Read by onnxruntime (rembg) and PyTorch when they start.
os.environ.setdefault("OMP_NUM_THREADS", str(ML_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(ML_THREADS))

def _lower_process_priority() -> None:
    """Run the backend 'below normal' so Windows keeps the desktop smooth."""
    if os.environ.get("STYLISTA_NORMAL_PRIORITY"):
        return
    try:
        if sys.platform == "win32":
            import ctypes

            below_normal = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, below_normal)
        else:
            os.nice(5)
    except Exception:
        pass


_lower_process_priority()

_GATE = threading.RLock()  # re-entrant: a heavy job may call another heavy helper


def limit_torch_threads() -> None:
    try:
        import torch

        torch.set_num_threads(ML_THREADS)
    except Exception:
        pass


@contextmanager
def heavy():
    with _GATE:
        yield


async def run_heavy(function, *args, **kwargs):
    def job():
        with _GATE:
            return function(*args, **kwargs)

    return await run_in_threadpool(job)


def gated(function):
    """Decorator for sync FastAPI endpoints that run AI models: one at a time."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with _GATE:
            return function(*args, **kwargs)

    return wrapper


_DIGESTS: dict[tuple[str, int, int], str] = {}
_DIGEST_LOCK = threading.Lock()


def file_digest(path: Path) -> str:
    """SHA-256 of a file, remembered until the file changes (avoids re-reading
    every wardrobe photo on every suggestion request)."""
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    with _DIGEST_LOCK:
        cached = _DIGESTS.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with _DIGEST_LOCK:
        if len(_DIGESTS) > 5000:
            _DIGESTS.clear()
        _DIGESTS[key] = digest
    return digest

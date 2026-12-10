"""One dedicated thread for every MLX call.

MLX GPU streams are thread-bound, so all model inference (VAD, Smart Turn, STT, TTS) must
run on the same thread. Every call records how long it waited in the queue and how long it
ran, so contention (e.g. TTS blocking VAD) shows up in the logs.
"""

import asyncio
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

# MLX keeps freed GPU buffers for reuse. Re-decoding a growing utterance needs ever-larger
# buffers, so without a cap the cache climbs to several GB (peak 5.7 GB seen) under memory pressure.
CACHE_LIMIT_MB = int(os.environ.get("VST_MLX_CACHE_MB", "1024"))


def _init_thread():
    import mlx.core as mx

    mx.set_cache_limit(CACHE_LIMIT_MB * 2**20)


def memory_mb() -> dict:
    """MLX allocator state: live arrays, cached free buffers, peak since start."""
    import mlx.core as mx

    return {k: round(f() / 2**20) for k, f in (("mlx_active_mb", mx.get_active_memory), ("mlx_cache_mb", mx.get_cache_memory), ("mlx_peak_mb", mx.get_peak_memory))}


_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx", initializer=_init_thread)
_inflight = 0
_lock = threading.Lock()


@dataclass
class CallStats:
    wait_ms: float
    run_ms: float


async def run(fn, *args, **kwargs):
    """Run fn on the MLX thread. Returns (result, CallStats)."""
    global _inflight
    loop = asyncio.get_running_loop()
    submitted = time.perf_counter()
    started = [0.0]

    def wrapper():
        started[0] = time.perf_counter()
        return fn(*args, **kwargs)

    with _lock:
        _inflight += 1
    try:
        result = await loop.run_in_executor(_executor, wrapper)
    finally:
        with _lock:
            _inflight -= 1
    done = time.perf_counter()
    return result, CallStats(wait_ms=(started[0] - submitted) * 1000, run_ms=(done - started[0]) * 1000)


def queue_depth() -> int:
    return _inflight

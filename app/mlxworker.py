"""One dedicated thread for every MLX call.

MLX GPU streams are thread-bound, so every MLX model call (STT and TTS) runs on this one
thread. Every call records how long it waited in the queue and how long it ran, so contention
(e.g. a TTS model load delaying an STT final) shows up in the logs. VAD and Smart Turn run on
CPU through onnxruntime and never queue here.
"""

import asyncio
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

# MLX keeps freed GPU buffers for reuse. Re-decoding a growing utterance needs ever-larger
# buffers, so without a cap the cache climbs to several GB (peak 5.7 GB seen) under memory pressure.
CACHE_LIMIT_MB = int(os.environ.get("VST_MLX_CACHE_MB", "1024"))


def _init_thread():
    import mlx.core as mx

    mx.set_cache_limit(CACHE_LIMIT_MB * 2**20)


def memory_mb() -> dict[str, int]:
    """MLX allocator state: live arrays, cached free buffers, peak since start."""
    if "mlx.core" not in sys.modules:
        return {}
    import mlx.core as mx

    return {
        k: round(f() / 2**20)
        for k, f in (
            ("mlx_active_mb", mx.get_active_memory),
            ("mlx_cache_mb", mx.get_cache_memory),
            ("mlx_peak_mb", mx.get_peak_memory),
        )
    }


def load_exclusive(cache: dict, repo: str, load: Callable[[str], object]) -> tuple[object, bool]:
    """Return (model, freshly_loaded) for repo, keeping at most one model in `cache`.

    The previous model is dropped and MLX's buffer cache cleared before loading, so two large
    models are never resident at once. Call on the MLX thread.
    """
    if repo in cache:
        return cache[repo], False
    cache.clear()
    import mlx.core as mx

    mx.clear_cache()
    cache[repo] = load(repo)
    return cache[repo], True


_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx", initializer=_init_thread)


@dataclass
class CallStats:
    wait_ms: float
    run_ms: float


async def run[**P, R](fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> tuple[R, CallStats]:
    """Run fn on the MLX thread. Returns (result, CallStats)."""
    loop = asyncio.get_running_loop()
    submitted = time.perf_counter()
    started = [0.0]

    def wrapper():
        started[0] = time.perf_counter()
        return fn(*args, **kwargs)

    result = await loop.run_in_executor(_executor, wrapper)
    done = time.perf_counter()
    return result, CallStats(wait_ms=(started[0] - submitted) * 1000, run_ms=(done - started[0]) * 1000)

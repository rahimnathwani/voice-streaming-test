"""Log Python garbage-collection pauses (they stop every thread) and optionally freeze loaded models out of the GC.

Model libraries (spaCy, misaki lexicons, transformers) create millions of long-lived objects; every full
collection walks all of them. gc.freeze() moves everything alive now into a permanent generation the
collector skips. Call freeze() after each model load. VST_GC_FREEZE=0 disables it (for A/B tests).
"""

import gc
import os
import time
import weakref

PAUSE_LOG_MS = 20
FREEZE = os.environ.get("VST_GC_FREEZE", "1") != "0"
_logs: "weakref.WeakSet" = weakref.WeakSet()
_start: float | None = None


def _cb(phase, info):
    global _start
    if phase == "start":
        _start = time.perf_counter()
    elif _start is not None:
        ms = (time.perf_counter() - _start) * 1000
        _start = None
        if ms >= PAUSE_LOG_MS:
            for log in list(_logs):
                log.log(
                    "gc_pause",
                    ms=round(ms, 1),
                    generation=info.get("generation"),
                    collected=info.get("collected"),
                    frozen=gc.get_freeze_count(),
                )


gc.callbacks.append(_cb)


def watch(log):
    _logs.add(log)


def unwatch(log):
    _logs.discard(log)


def freeze(log=None, why: str = ""):
    if not FREEZE:
        return
    t0 = time.perf_counter()
    gc.unfreeze()  # let swapped-out models (now unreferenced, often cyclic) be collected
    gc.collect()
    gc.freeze()
    if log is not None:
        log.log("gc_freeze", why=why, frozen=gc.get_freeze_count(), ms=round((time.perf_counter() - t0) * 1000))

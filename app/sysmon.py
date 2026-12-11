"""Machine-level context for stalls, logged every few seconds as `sys_mem`.

Major page faults mean memory had been swapped or compressed away; reading it back stalls every
thread, which is the usual cause of an otherwise unexplained `vad_lag`.
"""

import asyncio
import os
import resource

from . import mlxworker
from .eventlog import EventLog

_PAGE = resource.getpagesize()


async def _vm_stat() -> tuple[int | None, int | None]:
    """(swap-ins since boot, pages held in the compressor), or Nones if vm_stat fails."""
    p = None
    try:
        p = await asyncio.create_subprocess_exec("vm_stat", stdout=asyncio.subprocess.PIPE)
        out = (await p.communicate())[0].decode()
    except asyncio.CancelledError:
        if p is not None and p.returncode is None:
            p.kill()
            await p.wait()
        raise
    except OSError:
        return None, None
    vals = {}
    for line in out.splitlines()[1:]:
        key, _, val = line.partition(":")
        if val.strip().rstrip(".").isdigit():
            vals[key.strip()] = int(val.strip().rstrip("."))
    return vals.get("Swapins"), vals.get("Pages stored in compressor")


async def watch(log: EventLog, every_s: float = 5.0) -> None:
    """Log this process's major page faults, system swap-ins, compressed memory, load and MLX
    memory every `every_s` seconds, until cancelled."""
    prev_flt = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
    prev_swapins, _ = await _vm_stat()
    while True:
        await asyncio.sleep(every_s)
        ru = resource.getrusage(resource.RUSAGE_SELF)
        swapins, compressed = await _vm_stat()
        log.log(
            "sys_mem",
            majflt=ru.ru_majflt - prev_flt,
            swapins=None if swapins is None or prev_swapins is None else swapins - prev_swapins,
            compressed_mb=round(compressed * _PAGE / 2**20) if compressed is not None else None,
            load1=round(os.getloadavg()[0], 2),
            maxrss_mb=round(ru.ru_maxrss / 2**20),
            **mlxworker.memory_mb(),
        )
        prev_flt, prev_swapins = ru.ru_majflt, swapins

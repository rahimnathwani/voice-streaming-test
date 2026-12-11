"""Structured per-session event log (JSONL) plus audio recordings, built for later analysis.

Layout:
  logs/sessions/<YYYYmmdd-HHMMSS>_<sid>.jsonl   one JSON object per event
  <RECORDINGS_DIR>/<YYYYmmdd-HHMMSS>_<sid>/
      mic.wav                 every mic sample the server received (16 kHz mono int16)
      turn_<n>_user.wav       audio that was fed to STT for turn n
      turn_<n>_tts.wav        audio sent to the browser for turn n (24 kHz)

Every event has: ts (ISO wall clock), t_ms (ms since session start, monotonic), sid, turn, ev.
Turn events carry mic_sample_* fields (sample indexes into mic.wav) so audio and events line up.

All disk writes happen on one background thread: a slow disk can delay the log, never the
audio path. A write that takes over 100 ms is itself logged as `disk_stall`.
"""

import json
import os
import platform
import queue
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import MIC_SR

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = Path(os.environ.get("VST_LOG_DIR", ROOT / "logs" / "sessions"))
# internal SSD on purpose: live audio must not go to a slow (e.g. spinning) disk
REC_DIR = Path(os.environ.get("VST_RECORDINGS_DIR", ROOT / "logs" / "recordings"))
STALL_MS = 100


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if hasattr(o, "model_dump"):
        return o.model_dump(mode="json")
    return repr(o)


class EventLog:
    def __init__(self, sid: str):
        self.sid = sid
        self.t0 = time.perf_counter()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.name = f"{stamp}_{sid}"
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.path = LOG_DIR / f"{self.name}.jsonl"
        self.rec_dir = REC_DIR / self.name
        self.mic_samples = 0
        self.turn = 0
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._closed = False
        self._writer = threading.Thread(target=self._write_loop, name=f"eventlog-{sid}", daemon=True)
        self._writer.start()

    def now_ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000

    def _record(self, ev: str, turn: int | None, fields: dict) -> str:
        rec = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "t_ms": round(self.now_ms(), 1),
            "sid": self.sid,
            "turn": self.turn if turn is None else turn,
            "ev": ev,
            **fields,
        }
        return json.dumps(rec, default=_json_default) + "\n"

    def log(self, ev: str, turn: int | None = None, **fields):
        # serialized here (cheap, and later mutation of the fields can't change it); written by the writer thread
        if not self._closed:
            self._q.put(("line", self._record(ev, turn, fields)))

    def error(self, ev: str, exc: BaseException, **fields):
        self.log(ev, error=repr(exc), traceback="".join(traceback.format_exception(exc)), **fields)

    def mic_write(self, pcm16: np.ndarray):
        self.mic_samples += len(pcm16)
        if not self._closed:
            self._q.put(("mic", pcm16.copy()))

    def save_wav(self, name: str, audio: np.ndarray, sr: int):
        """Queue a WAV write; returns the path it will have."""
        if audio is None or len(audio) == 0 or self._closed:
            return None
        p = self.rec_dir / name
        self._q.put(("wav", (p, np.asarray(audio).copy(), sr)))
        return str(p)

    def close(self):
        """Flush everything queued and stop the writer. Blocks: call via asyncio.to_thread."""
        if self._closed:
            return
        self._closed = True
        self._q.put(("stop", None))
        self._writer.join(timeout=30)

    def _write_loop(self):
        mic: sf.SoundFile | None = None
        rec_dir_ready = False
        try:
            with open(self.path, "a") as f:
                while True:
                    kind, item = self._q.get()
                    if kind == "stop":
                        return
                    t0 = time.perf_counter()
                    try:
                        if kind == "line":
                            f.write(item)
                            if self._q.empty():
                                f.flush()
                        elif kind in ("mic", "wav"):
                            if not rec_dir_ready:
                                self.rec_dir.mkdir(parents=True, exist_ok=True)
                                rec_dir_ready = True
                            if kind == "mic":
                                if mic is None:
                                    mic = sf.SoundFile(
                                        self.rec_dir / "mic.wav", "w", samplerate=MIC_SR, channels=1, subtype="PCM_16"
                                    )
                                mic.write(item)
                            else:
                                p, audio, sr = item
                                sf.write(p, audio, sr, subtype="PCM_16")
                    except Exception as e:  # noqa: BLE001
                        print(f"[eventlog {self.sid}] {kind} write failed: {e!r}", file=sys.stderr)
                    ms = (time.perf_counter() - t0) * 1000
                    if ms > STALL_MS:
                        try:
                            f.write(
                                self._record(
                                    "disk_stall", None, {"op": kind, "ms": round(ms), "queued": self._q.qsize()}
                                )
                            )
                        except Exception as e:  # noqa: BLE001
                            print(f"[eventlog {self.sid}] disk_stall write failed: {e!r}", file=sys.stderr)
        finally:
            if mic is not None:
                try:
                    mic.close()
                except Exception as e:  # noqa: BLE001
                    print(f"[eventlog {self.sid}] mic.wav close failed: {e!r}", file=sys.stderr)


def environment_info() -> dict:
    import importlib.metadata as md

    vers = {}
    for pkg in ("mlx", "mlx-audio", "anthropic", "httpx", "websockets", "fastapi", "uvicorn", "numpy"):
        try:
            vers[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    try:
        import subprocess

        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
        mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip())
    except Exception:  # noqa: BLE001
        chip, mem = None, None
    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "chip": chip,
        "mem_bytes": mem,
        "packages": vers,
    }

"""Turn-taking: Silero VAD frame probabilities + Smart Turn v3.2 end-of-turn classifier.

Both run on CPU via onnxruntime, independent of the MLX thread, so TTS/STT GPU work can never
delay speech detection, endpointing, or barge-in. The session drives this frame by frame
(512 samples = 32 ms at 16 kHz).
"""

import asyncio
import math
import time
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np

from .audio import MIC_SR

if TYPE_CHECKING:
    from .eventlog import EventLog

FRAME = 512
_SR_INPUT = np.array(MIC_SR, dtype=np.int64)
FRAME_MS = 1000 * FRAME / MIC_SR  # 32 ms


class SileroOnnx:
    """Silero VAD v5 via onnxruntime on CPU (~0.1 ms per 32 ms frame).

    Runs inline on the event loop, deliberately off the MLX thread, so voice activity and
    barge-in detection never queue behind STT/TTS GPU work. One instance per session (stateful).
    """

    REPO, FILE = "onnx-community/silero-vad", "onnx/model.onnx"
    _session = None

    @classmethod
    def load_session(cls):
        """Load the shared ONNX session (once per process); instances only hold recurrent state."""
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        if cls._session is None:
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            cls._session = ort.InferenceSession(
                hf_hub_download(cls.REPO, cls.FILE), so, providers=["CPUExecutionProvider"]
            )
        return cls._session

    def __init__(self):
        self.sess = self.load_session()
        self.state = np.zeros((2, 1, 128), np.float32)
        self.ctx = np.zeros(64, np.float32)

    def prob(self, frame: np.ndarray) -> float:
        f32 = frame.astype(np.float32, copy=False)
        x = np.concatenate([self.ctx, f32])[None, :]
        out, self.state = self.sess.run(None, {"input": x, "state": self.state, "sr": _SR_INPUT})
        self.ctx = f32[-64:]
        return float(out.reshape(-1)[0])


class SmartTurnOnnx:
    """Smart Turn v3.2 (pipecat-ai) via onnxruntime on CPU, ~26 ms per call on M1 Max.

    Input: the user's turn audio so far; the last 8 s are used, left-padded with silence
    (right-padding makes incomplete sentences look finished). Output: P(turn is complete).
    Called via asyncio.to_thread so it never blocks the event loop or the MLX thread.
    """

    REPO, FILE = "pipecat-ai/smart-turn-v3", "smart-turn-v3.2-cpu.onnx"

    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import WhisperFeatureExtractor

        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(hf_hub_download(self.REPO, self.FILE), so, providers=["CPUExecutionProvider"])
        self.fe = WhisperFeatureExtractor(chunk_length=8)
        self.predict(np.zeros(MIC_SR, np.float32))  # warm-up

    def predict(self, audio: np.ndarray) -> float:
        n = 8 * MIC_SR
        x = audio[-n:].astype(np.float32, copy=False)
        if len(x) < n:
            x = np.pad(x, (n - len(x), 0))
        f = self.fe(
            x,
            sampling_rate=MIC_SR,
            return_tensors="np",
            padding="max_length",
            max_length=n,
            truncation=True,
            do_normalize=True,
        ).input_features.astype(np.float32)
        out = self.sess.run(None, {"input_features": f})
        return float(np.asarray(out[0]).reshape(-1)[0])


# Process-wide Smart Turn model (stateless). Silero VAD is per session (recurrent state).
_SMART: SmartTurnOnnx | None = None
_models_lock = asyncio.Lock()


async def load_shared_models(log: "EventLog | None" = None) -> None:
    """Load Smart Turn and the shared Silero VAD ONNX session off the event loop, once per process."""
    global _SMART
    async with _models_lock:
        if _SMART is not None:
            return
        t0 = time.perf_counter()

        def _load():
            smart = SmartTurnOnnx()
            SileroOnnx.load_session()
            return smart

        _SMART = await asyncio.to_thread(_load)
        if log is not None:
            log.log(
                "model_load",
                kind="turn_taking",
                repo=[SmartTurnOnnx.REPO, SileroOnnx.REPO],
                load_ms=round((time.perf_counter() - t0) * 1000),
            )


def get_smart_turn() -> SmartTurnOnnx:
    if _SMART is None:
        raise RuntimeError("Shared turn-taking models have not been loaded")
    return _SMART


_BOUNDS: dict[str, tuple[float, float, bool]] = {
    # field -> (min, max, allow_equal_min)
    "vad_threshold": (0.0, 1.0, True),
    "min_speech_ms": (0, 10_000, False),
    "pause_ms": (0, 10_000, True),
    "smart_turn_threshold": (0.0, 1.0, True),
    "max_silence_ms": (0, 60_000, False),
    "barge_in_threshold": (0.0, 1.0, True),
    "barge_in_ms": (0, 10_000, False),
    "preroll_ms": (0, 10_000, True),
}


@dataclass
class TurnParams:
    """Turn-taking knobs; the defaults are what the UI starts with."""

    vad_threshold: float = 0.5  # speech probability to count a frame as speech
    min_speech_ms: int = 128  # speech needed to open a user turn
    pause_ms: int = 224  # silence before asking Smart Turn whether the turn is over
    smart_turn_threshold: float = 0.5
    max_silence_ms: int = 1600  # end the turn regardless after this much silence
    barge_in_threshold: float = 0.7  # stricter VAD threshold while the assistant talks (echo safety)
    barge_in_ms: int = 288  # speech needed to interrupt the assistant
    preroll_ms: int = 320  # audio before the detected speech onset that is sent to STT

    @classmethod
    def from_dict(cls, d: dict | None) -> "TurnParams":
        p = cls()
        if not d:
            return p
        valid_fields = {f.name: type(getattr(p, f.name)) for f in fields(cls)}
        for k, v in d.items():
            typ = valid_fields.get(k)
            if typ is None:
                continue
            if isinstance(v, bool):
                raise ValueError(f"Invalid turn parameter {k}: boolean not allowed")
            try:
                val = typ(v)
            except (TypeError, ValueError) as e:
                raise ValueError(f"Invalid turn parameter {k}: {v!r}") from e
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError(f"Invalid turn parameter {k}: must be finite")
            lo, hi, allow_eq = _BOUNDS[k]
            if (val < lo if allow_eq else val <= lo) or val > hi:
                op = ">=" if allow_eq else ">"
                raise ValueError(f"Turn parameter {k} must be {op} {lo} and <= {hi}")
            setattr(p, k, val)
        return p


@dataclass
class VadTracker:
    """Tracks speech/silence runs. `strict` raises the threshold (used while the assistant talks)."""

    params: TurnParams
    speech_run_ms: float = 0.0
    silence_run_ms: float = 0.0
    in_speech: bool = False  # VAD-level speech (hysteresis), independent of user turns

    def push(self, prob: float, strict: bool) -> None:
        thr = self.params.barge_in_threshold if strict else self.params.vad_threshold
        if prob >= thr:
            self.speech_run_ms += FRAME_MS
            self.silence_run_ms = 0.0
            self.in_speech = True
        elif prob < thr - 0.15:
            self.silence_run_ms += FRAME_MS
            if self.silence_run_ms >= FRAME_MS * 2:
                self.speech_run_ms = 0.0
                self.in_speech = False
        # probabilities in the hysteresis band keep the current runs

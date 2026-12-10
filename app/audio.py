"""Audio formats shared by the mic path, STT and TTS."""

import numpy as np

MIC_SR = 16000  # browser mic -> server: mono int16 at 16 kHz; VAD, Smart Turn and STT all use it
OUT_SR = 24000  # server -> browser: TTS audio, mono int16 at 24 kHz


def to_pcm16(x: np.ndarray) -> bytes:
    """float32 in [-1, 1] -> little-endian int16 bytes."""
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def from_pcm16(b: bytes) -> np.ndarray:
    """little-endian int16 bytes -> float32 in [-1, 1)."""
    return np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0

"""Reassemble mic packets into VAD frames, preserving recording offsets and arrival times."""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from math import ceil

import numpy as np

from .turn import FRAME, FRAME_MS, TURN_BOUNDS

# Retain speech confirmation and pre-roll even if the thresholds change mid-turn.
_CONFIRM_MS = max(TURN_BOUNDS[k][1] for k in ("min_speech_ms", "barge_in_ms"))
_HISTORY = ceil(_CONFIRM_MS / FRAME_MS) + ceil(TURN_BOUNDS["preroll_ms"][1] / FRAME_MS)


@dataclass
class Frame:
    samples: np.ndarray
    end_sample: int  # index in mic.wav just past this frame
    arrival: float  # perf_counter when its last sample reached the server


class MicFrames:
    def __init__(self, history: int = _HISTORY):
        self.history: deque[Frame] = deque(maxlen=history)
        self.reset()

    def reset(self) -> None:
        self.buf = np.empty(0, np.float32)
        self.next_sample = 0
        self.history.clear()

    def frames(self, start: int, pcm: np.ndarray, arrival: float) -> Iterator[Frame]:
        """Consume one packet. Only expose history up to the frame being processed.

        A single packet or a backlog may exceed the entire pre-roll window.
        """
        if start != self.next_sample:
            self.reset()
        self.next_sample = start + len(pcm)
        start -= len(self.buf)
        if len(self.buf):
            pcm = np.concatenate([self.buf, pcm])
        whole = len(pcm) // FRAME * FRAME
        self.buf = pcm[whole:].copy()
        for end in range(FRAME, whole + 1, FRAME):
            frame = Frame(pcm[end - FRAME : end], start + end, arrival)
            self.history.append(frame)
            yield frame

    def recent(self, since_sample: int) -> list[np.ndarray]:
        return [f.samples for f in self.history if f.end_sample > since_sample]

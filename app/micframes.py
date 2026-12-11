"""Mic packets -> fixed-size VAD frames, each tagged with its place in mic.wav and when it arrived."""

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from .turn import FRAME


@dataclass
class Frame:
    samples: np.ndarray  # FRAME float32 samples
    end_sample: int  # index in mic.wav just past this frame
    arrival: float  # perf_counter when its last sample reached the server


class MicFrames:
    """Reassembles packets (any size) into FRAME-sample frames and keeps the last ~2 s of them
    for pre-roll. A packet that doesn't continue the previous one (first after Start) re-anchors
    the frame grid to its position, so `end_sample` always indexes mic.wav."""

    def __init__(self, history: int = 64):
        self.buf = np.zeros(0, np.float32)
        self.buf_start = 0  # mic.wav index of buf[0]
        self.arrivals: deque[tuple[int, float]] = deque(maxlen=400)  # (end_sample, perf) per packet
        self.history: deque[Frame] = deque(maxlen=history)

    def reset(self) -> None:
        self.buf = np.zeros(0, np.float32)
        self.buf_start = 0
        self.arrivals.clear()
        self.history.clear()

    def arrived(self, end_sample: int, perf: float | None = None) -> None:
        """Record that mic.wav samples up to end_sample had arrived at `perf`."""
        self.arrivals.append((end_sample, time.perf_counter() if perf is None else perf))

    def push(self, start: int, pcm: np.ndarray) -> list[Frame]:
        """Add a packet that starts at mic.wav index `start`; return the frames it completes."""
        if start != self.buf_start + len(self.buf):
            self.buf, self.buf_start = np.zeros(0, np.float32), start
        self.buf = np.concatenate([self.buf, pcm])
        n = len(self.buf) // FRAME
        frames = []
        for i in range(n):
            end = self.buf_start + (i + 1) * FRAME
            frames.append(Frame(self.buf[i * FRAME : (i + 1) * FRAME], end, self.arrival(end)))
        self.buf = self.buf[n * FRAME :]
        self.buf_start += n * FRAME
        self.history.extend(frames)
        return frames

    def arrival(self, end_sample: int) -> float:
        """When the packet holding the sample just before `end_sample` arrived."""
        for end, perf in self.arrivals:
            if end >= end_sample:
                return perf
        return self.arrivals[-1][1] if self.arrivals else time.perf_counter()

    def recent(self, since_sample: int, until_sample: int | None = None) -> list[np.ndarray]:
        """Remembered frames ending in (since_sample, until_sample], oldest first (pre-roll for STT)."""
        return [
            f.samples
            for f in self.history
            if f.end_sample > since_sample and (until_sample is None or f.end_sample <= until_sample)
        ]

import numpy as np

from app.metrics import ms, turn_metrics
from app.micframes import MicFrames
from app.turn import FRAME


def packet(n: int, value: float = 0.0) -> np.ndarray:
    return np.full(n, value, np.float32)


def test_packets_of_any_size_become_whole_frames_indexed_into_mic_wav():
    mic = MicFrames()
    assert mic.push(0, packet(300)) == []
    frames = mic.push(300, packet(FRAME * 2))
    assert [f.end_sample for f in frames] == [FRAME, 2 * FRAME]
    assert all(len(f.samples) == FRAME for f in frames)


def test_a_gap_reanchors_the_frame_grid():
    mic = MicFrames()
    mic.push(0, packet(100))  # leftover from before Stop is dropped
    frames = mic.push(50_000, packet(FRAME))
    assert [f.end_sample for f in frames] == [50_000 + FRAME]


def test_frames_carry_the_arrival_time_of_their_packet():
    mic = MicFrames()
    mic.arrived(FRAME, perf=10.0)
    mic.arrived(2 * FRAME, perf=11.0)
    frames = mic.push(0, packet(2 * FRAME))
    assert [f.arrival for f in frames] == [10.0, 11.0]


def test_a_frame_arrives_with_the_packet_that_completes_it():
    # 320-sample packets (what the browser sends) against 512-sample frames
    mic = MicFrames()
    frames = []
    for i in range(4):
        mic.arrived((i + 1) * 320, perf=float(i))
        frames += mic.push(i * 320, packet(320))
    # frame 1 ends at 512, inside packet 1 (320..640); frame 2 ends at 1024, inside packet 3 (960..1280)
    assert [(f.end_sample, f.arrival) for f in frames] == [(512, 1.0), (1024, 3.0)]


def test_recent_returns_preroll_after_a_sample():
    mic = MicFrames(history=3)
    for i in range(5):
        mic.push(i * FRAME, packet(FRAME, float(i)))
    assert [f[0] for f in mic.recent(3 * FRAME)] == [3.0, 4.0]  # frame i ends at (i + 1) * FRAME
    assert len(mic.recent(0)) == 3  # history is bounded


def test_recent_until_sample_excludes_later_batched_frames():
    mic = MicFrames(history=10)
    mic.push(0, np.concatenate([packet(FRAME, float(i)) for i in range(4)]))
    assert [f[0] for f in mic.recent(FRAME, until_sample=2 * FRAME)] == [1.0]


def test_reset_clears_buffer_and_history():
    mic = MicFrames()
    mic.arrived(FRAME, perf=1.0)
    mic.push(0, packet(FRAME + 100, 1.0))
    mic.reset()
    assert mic.recent(0) == []
    frames = mic.push(0, packet(FRAME, 2.0))
    assert len(frames) == 1 and frames[0].end_sample == FRAME


def test_metrics_skip_missing_marks():
    marks = {"last_voiced": 1.0, "turn_close": 1.3, "playback_started": 2.5}
    m = turn_metrics(marks, samples_sent=24_000, underruns=[{"gap_ms": 40}, {"gap_ms": None}])
    assert m["endpoint_ms"] == 300 and m["voice_to_voice_ms"] == 1500
    assert m["llm_ttft_ms"] is None
    assert m["reply_audio_ms"] == 1000 and m["underruns"] == 2 and m["underrun_ms"] == 40
    assert ms(marks, "nope", "turn_close") is None

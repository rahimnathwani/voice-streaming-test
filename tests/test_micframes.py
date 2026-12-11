import numpy as np

from app.metrics import ms, turn_metrics
from app.micframes import MicFrames
from app.turn import FRAME


def packet(n: int, value: float = 0.0) -> np.ndarray:
    return np.full(n, value, np.float32)


def test_packets_of_any_size_become_whole_frames_indexed_into_mic_wav():
    mic = MicFrames()
    assert list(mic.frames(0, packet(300), 0)) == []
    frames = list(mic.frames(300, packet(FRAME * 2), 0))
    assert [f.end_sample for f in frames] == [FRAME, 2 * FRAME]
    assert all(len(f.samples) == FRAME for f in frames)


def test_a_gap_reanchors_the_frame_grid():
    mic = MicFrames()
    list(mic.frames(0, packet(100), 0))  # leftover from before Stop is dropped
    frames = list(mic.frames(50_000, packet(FRAME), 0))
    assert [f.end_sample for f in frames] == [50_000 + FRAME]


def test_frames_carry_the_arrival_time_of_their_packet():
    mic = MicFrames()
    frames = [*mic.frames(0, packet(FRAME), 10), *mic.frames(FRAME, packet(FRAME), 11)]
    assert [f.arrival for f in frames] == [10.0, 11.0]


def test_a_frame_arrives_with_the_packet_that_completes_it():
    # 320-sample packets (what the browser sends) against 512-sample frames
    mic = MicFrames()
    frames = []
    for i in range(4):
        frames += mic.frames(i * 320, packet(320), float(i))
    # frame 1 ends at 512, inside packet 1 (320..640); frame 2 ends at 1024, inside packet 3 (960..1280)
    assert [(f.end_sample, f.arrival) for f in frames] == [(512, 1.0), (1024, 3.0)]


def test_recent_returns_preroll_after_a_sample():
    mic = MicFrames(history=3)
    for i in range(5):
        list(mic.frames(i * FRAME, packet(FRAME, float(i)), 0))
    assert [f[0] for f in mic.recent(3 * FRAME)] == [3.0, 4.0]  # frame i ends at (i + 1) * FRAME
    assert len(mic.recent(0)) == 3  # history is bounded


def test_packet_larger_than_history_never_evicts_speech_before_vad_sees_it():
    mic = MicFrames(history=3)
    pcm = np.repeat(np.arange(100, dtype=np.float32), FRAME)
    for i, frame in enumerate(mic.frames(0, pcm, 0)):
        assert [x[0] for x in mic.recent(0)] == list(range(max(0, i - 2), i + 1))
        assert frame.end_sample == (i + 1) * FRAME


def test_reset_clears_buffer_and_history():
    mic = MicFrames()
    list(mic.frames(0, packet(FRAME + 100, 1.0), 0))
    mic.reset()
    assert mic.recent(0) == []
    frames = list(mic.frames(0, packet(FRAME, 2.0), 0))
    assert len(frames) == 1 and frames[0].end_sample == FRAME


def test_metrics_skip_missing_marks():
    marks = {"last_voiced": 1.0, "turn_close": 1.3, "playback_started": 2.5}
    m = turn_metrics(marks, samples_sent=24_000, underruns=[{"gap_ms": 40}, {"gap_ms": None}])
    assert m["endpoint_ms"] == 300 and m["voice_to_voice_ms"] == 1500
    assert m["llm_ttft_ms"] is None
    assert m["reply_audio_ms"] == 1000 and m["underruns"] == 2 and m["underrun_ms"] == 40
    assert ms(marks, "nope", "turn_close") is None

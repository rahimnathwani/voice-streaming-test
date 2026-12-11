import pytest

from app.catalog import TURN_DEFAULTS, public_catalog
from app.turn import FRAME_MS, TurnParams, VadTracker


def test_from_dict_coerces_types_and_ignores_unknown_keys():
    p = TurnParams.from_dict({"pause_ms": "300", "vad_threshold": "0.6", "bogus": 1})
    assert p.pause_ms == 300 and isinstance(p.pause_ms, int)
    assert p.vad_threshold == 0.6
    assert not hasattr(p, "bogus")


def test_from_dict_none_gives_defaults():
    assert TurnParams.from_dict(None) == TurnParams()


def test_from_dict_rejects_methods_booleans_nan_and_out_of_range():
    # methods/dunders are ignored, never overwritten
    p = TurnParams.from_dict({"from_dict": "evil", "__class__": "evil"})
    assert callable(p.from_dict)

    for bad in (
        {"vad_threshold": True},
        {"vad_threshold": "nan"},
        {"vad_threshold": float("inf")},
        {"vad_threshold": 1.5},
        {"vad_threshold": -0.1},
        {"min_speech_ms": 0},
        {"max_silence_ms": "not_an_int"},
        {"barge_in_ms": -10},
    ):
        with pytest.raises(ValueError):
            TurnParams.from_dict(bad)


def test_ui_defaults_come_from_turn_params():
    assert public_catalog()["turn_defaults"] == TURN_DEFAULTS
    assert TURN_DEFAULTS["pause_ms"] == TurnParams().pause_ms


def test_vad_tracker_counts_speech_and_needs_two_quiet_frames_to_end_it():
    t = VadTracker(TurnParams())
    for _ in range(4):
        t.push(0.9, strict=False)
    assert t.in_speech and t.speech_run_ms == 4 * FRAME_MS
    t.push(0.1, strict=False)
    assert t.in_speech  # one quiet frame is not enough
    t.push(0.1, strict=False)
    assert not t.in_speech and t.speech_run_ms == 0


def test_vad_tracker_hysteresis_band_keeps_state():
    t = VadTracker(TurnParams(vad_threshold=0.5))
    t.push(0.9, strict=False)
    for _ in range(5):
        t.push(0.4, strict=False)  # between 0.35 and 0.5: neither speech nor silence
    assert t.in_speech and t.silence_run_ms == 0


def test_strict_mode_uses_barge_in_threshold():
    t = VadTracker(TurnParams(vad_threshold=0.5, barge_in_threshold=0.8))
    t.push(0.7, strict=True)
    assert not t.in_speech
    t.push(0.7, strict=False)
    assert t.in_speech


def test_low_threshold_still_releases_speech():
    t = VadTracker(TurnParams(vad_threshold=0.1))
    for prob in (0.3, 0.01, 0.01):
        t.push(prob, strict=False)
    assert not t.in_speech

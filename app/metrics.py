"""Per-turn latency metrics from the perf_counter marks a reply collects along the way.

Marks: last_voiced (last speech frame arrived), turn_close (end of turn decided), stt_final,
request (LLM request sent), first_thinking, first_text, done, first_segment (first text handed
to TTS), first_audio (first TTS audio sent), playback_started (browser started playing it).
"""

import time

from .audio import OUT_SR


def ms(marks: dict, a: str, b: str | None) -> int | None:
    """Milliseconds from mark a to mark b (to now if b is None); None if a mark is missing."""
    if a not in marks or (b is not None and b not in marks):
        return None
    end = marks[b] if b is not None else time.perf_counter()
    return round((end - marks[a]) * 1000)


def turn_metrics(marks: dict, samples_sent: int, underruns: list[dict]) -> dict:
    return {
        "endpoint_ms": ms(marks, "last_voiced", "turn_close"),
        "stt_finalize_ms": ms(marks, "turn_close", "stt_final"),
        "request_wait_ms": ms(marks, "stt_final", "request"),
        "llm_ttft_ms": ms(marks, "request", "first_text"),
        "llm_first_thinking_ms": ms(marks, "request", "first_thinking"),
        "first_segment_ms": ms(marks, "first_text", "first_segment"),
        "tts_first_audio_ms": ms(marks, "first_segment", "first_audio"),
        "playback_start_lag_ms": ms(marks, "first_audio", "playback_started"),
        "voice_to_voice_ms": ms(marks, "last_voiced", "playback_started"),
        "speech_end_to_first_audio_ms": ms(marks, "last_voiced", "first_audio"),
        "llm_total_ms": ms(marks, "request", "done"),
        "reply_audio_ms": round(samples_sent / OUT_SR * 1000),
        "underruns": len(underruns),
        "underrun_ms": round(sum(u.get("gap_ms") or 0 for u in underruns)),
    }

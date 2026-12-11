from app.audio import OUT_SR
from scripts.e2e_test import Playback


def test_headless_playback_excludes_gaps_and_counts_queued_audio():
    p = Playback()
    assert p.enqueue(OUT_SR, 10) == 0
    assert p.enqueue(OUT_SR, 10.5) == 0
    assert p.played(11) == OUT_SR
    assert p.played(15) == 2 * OUT_SR
    assert p.enqueue(OUT_SR, 15) == 3
    assert p.played(15.5) == 5 * OUT_SR // 2

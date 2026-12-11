from app.transcript import heard_text

SEGS = [(0, "Sure, here is"), (1, "the answer you wanted today.")]
STARTS = {0: 0, 1: 1000}
TOTAL = 3000


def test_nothing_played_yet():
    assert heard_text(SEGS, STARTS, TOTAL, played=0) == ""


def test_whole_first_segment_and_half_of_second():
    # segment 1 spans 1000..3000 with 5 words; 1000 of 2000 samples played -> round(2.5) = 2 words
    assert heard_text(SEGS, STARTS, TOTAL, played=2000) == "Sure, here is the answer"


def test_cut_inside_segment_keeps_at_least_one_word():
    assert heard_text(SEGS, STARTS, TOTAL, played=1) == "Sure,"


def test_everything_played():
    assert heard_text(SEGS, STARTS, TOTAL, played=TOTAL) == "Sure, here is the answer you wanted today."


def test_no_ack_assumes_everything_sent_was_heard():
    assert heard_text(SEGS, STARTS, TOTAL, played=None) == "Sure, here is the answer you wanted today."


def test_segment_without_audio_yet_is_not_heard():
    # segment 1 was submitted but no audio for it had been sent
    assert heard_text(SEGS, {0: 0}, 1000, played=1000) == "Sure, here is"

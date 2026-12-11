from app.segmenter import Segmenter, clean_for_speech


def feed(text: str, step: int = 3) -> list[str]:
    """Stream `text` in small deltas, like Claude does, then flush."""
    seg = Segmenter()
    out = []
    for i in range(0, len(text), step):
        out += seg.push(text[i : i + step])
    return out + seg.flush()


def test_first_segment_cut_early_at_clause():
    segs = feed("Well, the weather in Paris tomorrow, as far as I know, will be sunny. Enjoy it! ")
    assert segs[0] == "Well, the weather in Paris tomorrow,"
    assert segs[1:] == ["as far as I know, will be sunny.", "Enjoy it!"]


def test_first_segment_waits_for_enough_words_before_a_clause_break():
    # "Yes," is too short to be worth a TTS round trip on its own
    assert feed("Yes, that works fine for me. ")[0] == "Yes, that works fine for me."


def test_streamed_sentences_are_emitted_as_they_end():
    assert feed("Hi there. One. Two. Three. ") == ["Hi there.", "One.", "Two.", "Three."]


def test_a_delta_with_several_sentences_is_cut_at_the_last_one():
    seg = Segmenter()
    seg.push("Hi there. ")
    assert seg.push("One. Two. Three. Fo") == ["One. Two. Three."]
    assert seg.flush() == ["Fo"]


def test_abbreviations_and_initials_do_not_end_sentences():
    segs = feed("Sure thing. Talk to Dr. Smith, e.g. tomorrow, or J. Doe. Bye. ")
    assert "Talk to Dr. Smith, e.g. tomorrow, or J. Doe." in " ".join(segs)
    assert not any(s.endswith("Dr.") or s.endswith("e.g.") for s in segs)


def test_parenthesized_abbreviations_and_dotted_acronyms_do_not_end_sentences():
    segs = feed("Sure thing. Visit the U.S. (e.g. Boston) today. Bye. ")
    assert "Visit the U.S. (e.g. Boston) today." in " ".join(segs)
    assert not any(s.endswith("U.S.") or s.endswith("e.g.") for s in segs)


def test_paragraph_break_ends_segment():
    assert feed("First line here\nSecond line") == ["First line here", "Second line"]


def test_long_run_without_sentence_end_is_split():
    seg = Segmenter(max_chars=40)
    seg.push("Done. ")
    out = seg.push("one, two, three, four, five, six, seven, eight, nine, ten ")
    assert out and all(len(s) <= 40 for s in out)


def test_long_first_segment_without_punctuation_is_split():
    seg = Segmenter(first_min_chars=24, max_chars=40)
    out = seg.push("one two three four five six seven eight nine ten eleven")
    assert out and len(out[0]) <= 40


def test_markdown_is_not_read_aloud():
    assert clean_for_speech("## Steps\n- **Bold** and `code` [link](http://x.y)") == "Steps Bold and code link"
    assert clean_for_speech("1. first\n2. second") == "first second"
    assert clean_for_speech("```py\nprint(1)\n```after") == "after"
    assert feed("```python\nx = 1\n```") == ["x = 1"]


def test_flush_empty():
    assert Segmenter().flush() == []


def test_large_deltas_and_unbroken_tokens_cannot_bypass_the_segment_limit():
    for text in ("a" * 1024, "word " * 90 + "end. ", "Hi. " + "One. Two. " * 30, "long " * 90 + "\nnext"):
        segmenter = Segmenter(max_chars=40)
        parts = segmenter.push(text) + segmenter.flush()
        assert all(0 < len(part) <= 40 for part in parts)
        assert "".join("".join(parts).split()) == "".join(text.split())

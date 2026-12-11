"""Pure transcript helpers: barge-in truncation and resumed-turn merging."""


def heard_text(
    segments: list[tuple[int, str]], seg_start: dict[int, int], samples_sent: int, played: int | None
) -> str:
    """The words of a reply the user actually heard before cutting in.

    Segments whose audio finished playing are kept whole; the segment that was playing is cut in
    proportion to how much of its audio played (at least one word). `played` is None when the
    browser never acknowledged the stop: assume everything sent was heard.
    """
    if played is None:
        played = samples_sent
    text_of = dict(segments)
    starts = sorted(seg_start.items())
    words: list[str] = []
    for i, (idx, start) in enumerate(starts):
        if start >= played:
            break
        seg_words = text_of.get(idx, "").split()
        end = starts[i + 1][1] if i + 1 < len(starts) else samples_sent
        if played >= end:
            words += seg_words
        else:
            frac = (played - start) / max(1, end - start)
            words += seg_words[: max(1, round(frac * len(seg_words)))]
    return " ".join(words)


def _norm(word: str) -> str:
    return "".join(c for c in word.lower() if c.isalnum())


def join_transcripts(prev: str, new: str, max_overlap: int = 3) -> str:
    """Append a resumed turn's transcript to the previous one, dropping the words they share.

    A resumed turn's pre-roll reaches back over the pause into audio the previous turn already
    transcribed, so its first word or two may repeat the previous turn's last ("tell me what" +
    "what the weather"). Pre-roll can't simply be cut short: a word split by the pause would then
    be lost from both turns. Compared ignoring case and punctuation.
    """
    a, b = prev.split(), new.split()
    for k in range(min(max_overlap, len(a), len(b)), 0, -1):
        if [_norm(w) for w in a[-k:]] == [_norm(w) for w in b[:k]]:
            b = b[k:]
            break
    return " ".join([*a, *b])

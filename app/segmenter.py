"""Split Claude's streamed text into speakable segments for TTS.

First segment is cut early (at a clause break once it has a few words) to minimize time to
first audio; later segments are cut at sentence ends, since audio for them is queued behind
what is already playing. Markdown is stripped because it would be read aloud.
"""

import re

_SENT_END = re.compile(r"[.!?…]+[\"')\]]*\s")
_CLAUSE = re.compile(r"[,;:—–]\s")
_ABBREV = {"e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "st", "jr", "sr", "approx", "no", "fig"}


def _is_non_terminal_abbrev(word: str, punct: str) -> bool:
    if punct != ".":
        return False
    if word in _ABBREV:
        return True
    if len(word) == 1 and word.isalpha():
        return True
    if "." in word:
        parts = [p for p in word.split(".") if p]
        if parts and all(p.isalpha() and 1 <= len(p) <= 2 for p in parts):
            return True
    return False


def _sentence_ends(b: str):
    for m in _SENT_END.finditer(b):
        raw = re.split(r"\s", b[: m.start()])[-1]
        word = raw.lstrip("([\"'").lower().rstrip(".")
        if _is_non_terminal_abbrev(word, b[m.start()]):
            continue
        yield m


def _last(it):
    last = None
    for last in it:  # noqa: B007
        pass
    return last


_MD = [
    (re.compile(r"```.*?```", re.S), " "),
    (re.compile(r"```[^\n]*"), ""),
    (re.compile(r"`([^`]*)`"), r"\1"),
    (re.compile(r"\*\*([^*]+)\*\*"), r"\1"),
    (re.compile(r"\*([^*]+)\*"), r"\1"),
    (re.compile(r"^#{1,6}\s*", re.M), ""),
    (re.compile(r"^\s*[-*•]\s+", re.M), ""),
    (re.compile(r"^\s*\d+\.\s+", re.M), ""),
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),
]


def clean_for_speech(text: str) -> str:
    for pat, rep in _MD:
        text = pat.sub(rep, text)
    text = text.replace("`", "").replace("*", "").replace("#", "")
    return re.sub(r"\s+", " ", text).strip()


class Segmenter:
    def __init__(self, first_min_chars: int = 24, max_chars: int = 240):
        self.buf = ""
        self.count = 0
        self.first_min_chars = first_min_chars
        self.max_chars = max_chars

    def push(self, delta: str) -> list[str]:
        """Add streamed text; return the segments it completed, ready to speak."""
        self.buf += delta
        out = []
        while True:
            seg = self._cut()
            if seg is None:
                break
            seg = clean_for_speech(seg)
            if seg:
                out.append(seg)
                self.count += 1
        return out

    def _split_long(self, b: str) -> int | None:
        end = _last(m.end() for m in _CLAUSE.finditer(b, 0, self.max_chars))
        if end is None:
            sp = b.rfind(" ", 0, self.max_chars)
            end = sp + 1 if sp > 0 else None
        return end

    def _cut(self) -> str | None:
        """Remove and return the next segment from the buffer, or None if it isn't complete yet."""
        b = self.buf.lstrip("\n")
        self.buf = b
        if "\n" in b:  # a paragraph break always ends a segment
            end = b.index("\n")
        elif self.count == 0:
            # first segment: the earlier of a sentence end and a clause break after a few words
            clause = next((m.end() for m in _CLAUSE.finditer(b) if m.end() >= self.first_min_chars), None)
            sentence = next((m.end() for m in _sentence_ends(b)), None)
            end = min((e for e in (clause, sentence) if e is not None), default=None)
            if end is None and len(b) > self.max_chars:
                end = self._split_long(b)
        else:
            # later segments queue behind audio already playing: take every complete sentence
            end = _last(m.end() for m in _sentence_ends(b))
            if end is None and len(b) > self.max_chars:
                end = self._split_long(b)
        if end is None:
            return None
        self.buf = b[end:]
        return b[:end]

    def flush(self) -> list[str]:
        seg = clean_for_speech(self.buf)
        self.buf = ""
        if seg:
            self.count += 1
            return [seg]
        return []

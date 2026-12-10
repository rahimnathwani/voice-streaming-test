"""Split Claude's streamed text into speakable segments for TTS.

First segment is cut early (at a clause break once it has a few words) to minimize time to
first audio; later segments are cut at sentence ends, since audio for them is queued behind
what is already playing. Markdown is stripped because it would be read aloud.
"""

import re

_SENT_END = re.compile(r"[.!?…]+[\"')\]]*\s")
_CLAUSE = re.compile(r"[,;:—–]\s")
_ABBREV = {"e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "st", "jr", "sr", "approx", "no", "fig"}


def _sentence_ends(b: str):
    for m in _SENT_END.finditer(b):
        word = re.split(r"\s", b[: m.start()])[-1].lower().rstrip(".")
        if word in _ABBREV or (len(word) == 1 and word.isalpha() and b[m.start()] == "."):
            continue
        yield m
_MD = [
    (re.compile(r"```.*?```", re.S), " "),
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
    text = text.replace("*", "").replace("#", "")
    return re.sub(r"\s+", " ", text).strip()


class Segmenter:
    def __init__(self, first_min_chars: int = 24, max_chars: int = 240):
        self.buf = ""
        self.count = 0
        self.first_min_chars = first_min_chars
        self.max_chars = max_chars

    def push(self, delta: str) -> list[str]:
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

    def _cut(self):
        b = self.buf
        # paragraph break always ends a segment
        nl = b.find("\n")
        if nl != -1 and b[:nl].strip():
            self.buf = b[nl + 1 :]
            return b[:nl]
        if nl == 0:
            self.buf = b[1:]
            return None if not self.buf else self._cut()
        if self.count == 0:
            m = None
            for m in _CLAUSE.finditer(b):
                if m.end() >= self.first_min_chars:
                    break
            else:
                m = None
            s = next(_sentence_ends(b), None)
            cands = [x.end() for x in (m, s) if x is not None]
            if cands:
                end = min(cands)
                self.buf = b[end:]
                return b[:end]
            return None
        s = None
        for s in _sentence_ends(b):
            pass
        if s is not None:
            self.buf = b[s.end() :]
            return b[: s.end()]
        if len(b) > self.max_chars:
            c = None
            for c in _CLAUSE.finditer(b):
                pass
            end = c.end() if c else b.rfind(" ")
            if end > 0:
                self.buf = b[end:]
                return b[:end]
        return None

    def flush(self) -> list[str]:
        seg = clean_for_speech(self.buf)
        self.buf = ""
        if seg:
            self.count += 1
            return [seg]
        return []

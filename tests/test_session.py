"""Session state machine with fake STT, TTS, Claude and browser: no models, keys or network."""

import asyncio
import json
import time

import numpy as np

from app.session import Session
from app.stt import DeepgramSTT
from app.tts import TTSStream

SEG_SAMPLES = 24000  # every spoken segment is 1 s of audio
CFG = {
    "llm": {"model": "claude-haiku-5-5", "reasoning": "off"},
    "stt": {"id": "fake"},
    "tts": {"id": "fake"},
}


class FakeWS:
    def __init__(self):
        self.sent: list[dict] = []

    async def send_text(self, text):
        self.sent.append(json.loads(text))

    async def send_bytes(self, data):
        pass


class FakeSTTTurn:
    def __init__(self, text: str, gate: asyncio.Event | None = None):
        self.text, self.gate = text, gate

    async def feed(self, pcm):
        pass

    async def finish(self):
        if self.gate:
            await self.gate.wait()
        return self.text

    async def cancel(self):
        pass


class FakeTTSStream(TTSStream):
    def push(self, idx, text):
        self.out.put_nowait((idx, np.zeros(SEG_SAMPLES, np.float32)))

    def end(self):
        self.out.put_nowait(None)


class FakeTTS:
    def open(self, turn):
        return FakeTTSStream(None, turn)

    async def close(self):
        pass


class FakeClaude:
    def __init__(self, reply: str):
        self.reply, self.requests = reply, []

    async def stream(self, params, on_thinking, on_text, marks):
        self.requests.append(params)
        marks["request"] = time.perf_counter()
        for word in self.reply.split(" "):
            marks.setdefault("first_text", time.perf_counter())
            await on_text(word + " ")
        marks["done"] = time.perf_counter()
        return {
            "request_id": "req_fake",
            "stop_reason": "end_turn",
            "usage": None,
            "block_types": ["text"],
            "message": {},
        }


def make_session(reply="First part here. Second part there.") -> Session:
    s = Session(FakeWS(), {})
    s.cfg, s.running = CFG, True
    s.tts, s.claude = FakeTTS(), FakeClaude(reply)
    return s


def user_turn(s: Session, n: int, text: str, gate=None):
    from app.session import UserTurn

    return UserTurn(n=n, stt=FakeSTTTurn(text, gate), started_perf=time.perf_counter(), stt_cfg=CFG["stt"])


def run(coro, timeout=5.0):
    """asyncio.run with a deadline, so a lifecycle bug fails the test instead of hanging it."""
    asyncio.run(asyncio.wait_for(coro, timeout))


async def wait_for(cond, timeout=2.0):
    t0 = time.perf_counter()
    while not cond():
        assert time.perf_counter() - t0 < timeout, "timed out"
        await asyncio.sleep(0.005)


def test_reply_is_sent_when_the_follow_up_turn_is_only_noise():
    async def go():
        s = make_session()
        first = user_turn(s, 1, "what's the weather")
        s.user_turn = user_turn(s, 2, "")  # user (or a cough) already started another turn
        await s._finish_user_turn(first, "smart_turn", time.perf_counter())
        assert s.claude.requests == []  # deferred to the next turn
        noise, s.user_turn = s.user_turn, None
        await s._finish_user_turn(noise, "smart_turn", time.perf_counter())
        await wait_for(lambda: s.claude.requests)
        assert s.claude.requests[0]["messages"] == [{"role": "user", "content": "what's the weather"}]
        await s.close()

    run(go())


def test_merged_follow_up_produces_one_reply_with_both_parts():
    async def go():
        s = make_session()
        s.user_turn = user_turn(s, 2, "")
        await s._finish_user_turn(user_turn(s, 1, "tell me"), "smart_turn", time.perf_counter())
        follow, s.user_turn = s.user_turn, None
        follow.stt.text = "about Paris"
        await s._finish_user_turn(follow, "smart_turn", time.perf_counter())
        await wait_for(lambda: s.claude.requests)
        assert s.claude.requests[0]["messages"] == [{"role": "user", "content": "tell me about Paris"}]
        await s.close()

    run(go())


def test_stop_while_transcribing_never_calls_claude():
    async def go():
        s = make_session()
        s.user_turn = user_turn(s, 1, "hello", gate=asyncio.Event())
        await s._close_user_turn("smart_turn")
        await asyncio.sleep(0.01)
        await s.stop()
        assert not s.finishing and s.claude.requests == []
        await s.close()

    run(go())


def test_barge_in_keeps_only_the_heard_words():
    async def go():
        s = make_session()
        await s._finish_user_turn(user_turn(s, 1, "hi"), "smart_turn", time.perf_counter())
        r = s.response
        await wait_for(lambda: r.samples_sent == 2 * SEG_SAMPLES)
        await s.on_client_event({"event": "playback_started", "turn": 1})
        interrupt = asyncio.create_task(s._interrupt(r))
        await wait_for(lambda: r.stopped_fut is not None)
        # browser: 1.5 of the 2 seconds played when it stopped
        await s.on_client_event({"event": "playback_stopped", "turn": 1, "played_samples": SEG_SAMPLES * 3 // 2})
        await interrupt
        assert s.messages[-1] == {"role": "assistant", "content": "First part here. Second part…"}
        await s.close()

    run(go())


def test_completed_reply_goes_into_history_whole():
    async def go():
        s = make_session("Short answer.")
        await s._finish_user_turn(user_turn(s, 1, "hi"), "smart_turn", time.perf_counter())
        r = s.response
        await wait_for(lambda: r.generation_done)
        await s.on_client_event({"event": "playback_drained", "turn": 1, "played_samples": SEG_SAMPLES})
        assert s.messages[-1] == {"role": "assistant", "content": "Short answer."}
        assert any(m["type"] == "turn_metrics" and m["outcome"] == "completed" for m in s.ws.sent)
        await s.close()

    run(go())


def test_deepgram_results_go_to_the_finishing_turn_until_its_finalize_reply():
    async def go():
        from app.eventlog import EventLog

        eng = DeepgramSTT({"model": "nova-3"}, "key", EventLog("dgtest"))
        partials: list[str] = []

        async def on_partial(text):
            partials.append(text)

        first = eng.start_turn(on_partial)
        first.finishing = True  # waiting for its Finalize reply...
        second = eng.start_turn(on_partial)  # ...while the user already talks again

        def result(text, **flags):
            return {"is_final": True, "channel": {"alternatives": [{"transcript": text}]}, **flags}

        await eng._on_results(result("end of first"))
        await eng._on_results(result("first done", from_finalize=True))
        await eng._on_results(result("start of second"))
        assert first.finals == ["end of first", "first done"] and first.finalized.is_set()
        assert second.finals == ["start of second"]
        eng.log.close()

    run(go())


def test_stop_while_the_reply_plays_keeps_the_heard_part_in_history():
    async def go():
        s = make_session()
        await s._finish_user_turn(user_turn(s, 1, "hi"), "smart_turn", time.perf_counter())
        r = s.response
        await wait_for(lambda: r.samples_sent == 2 * SEG_SAMPLES)
        await s.on_client_event({"event": "playback_started", "turn": 1})
        r.marks["playback_started"] -= 1.5  # pretend 1.5 of the 2 seconds have played
        await s.stop()
        assert s.messages[-1] == {"role": "assistant", "content": "First part here. Second part…"}
        await s.close()

    run(go())


class FailingTTSStream(FakeTTSStream):
    def push(self, idx, text):
        if idx == 0:
            super().push(idx, text)
        else:
            self.fail(RuntimeError("synthesis blew up"))


class FailingTTS(FakeTTS):
    def open(self, turn):
        return FailingTTSStream(None, turn)


def test_tts_failure_mid_reply_is_reported_and_only_spoken_text_kept():
    async def go():
        s = make_session()
        s.tts = FailingTTS()
        await s._finish_user_turn(user_turn(s, 1, "hi"), "smart_turn", time.perf_counter())
        r = s.response
        await wait_for(lambda: r.generation_done)
        await s.on_client_event({"event": "playback_drained", "turn": 1, "played_samples": SEG_SAMPLES})
        assert s.messages[-1] == {"role": "assistant", "content": "First part here.…"}
        assert any(m["type"] == "error" and "Text-to-speech failed" in m["message"] for m in s.ws.sent)
        assert any(m["type"] == "turn_metrics" and m["outcome"] == "tts_error" for m in s.ws.sent)
        await s.close()

    run(go())


def test_tts_failure_keeps_the_reply_interruptible_until_its_audio_drains():
    async def go():
        s = make_session()
        s.tts = FailingTTS()
        await s._finish_user_turn(user_turn(s, 1, "hi"), "smart_turn", time.perf_counter())
        r = s.response
        await wait_for(lambda: r.generation_done)
        assert s._assistant_active()  # the first segment is still playing in the browser
        await s.on_client_event({"event": "playback_drained", "turn": 1, "played_samples": SEG_SAMPLES})
        assert s.response is None and r.tts_failed
        await s.close()

    run(go())


def test_a_heard_reply_is_never_followed_by_a_request_ending_in_an_assistant_message():
    async def go():
        s = make_session()
        s.messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello…"}]
        await s._start_response(user_turn(s, 2, ""), time.perf_counter(), time.perf_counter())
        assert s.response is None and s.claude.requests == []
        await s.close()

    run(go())


def test_join_transcripts_drops_the_words_preroll_repeated():
    from app.session import join_transcripts

    assert join_transcripts("Can you tell me what", "what the weather is?") == "Can you tell me what the weather is?"
    assert join_transcripts("tell me What,", "what the weather") == "tell me What, the weather"  # case, punctuation
    assert join_transcripts("tell me", "about Paris") == "tell me about Paris"
    assert join_transcripts("a b c d", "b c d e") == "a b c d e"


def merge(overlap: bool, first: str, second: str) -> str:
    async def go():
        s = make_session()
        s.user_turn = user_turn(s, 2, "")
        await s._finish_user_turn(user_turn(s, 1, first), "smart_turn", time.perf_counter())
        follow, s.user_turn = s.user_turn, None
        follow.stt.text, follow.preroll_overlaps_previous = second, overlap
        await s._finish_user_turn(follow, "smart_turn", time.perf_counter())
        content = s.messages[0]["content"]
        await s.close()
        return content

    out = []
    run(_collect(go(), out))
    return out[0]


async def _collect(coro, out):
    out.append(await coro)


def test_repeated_words_are_dropped_only_when_preroll_overlapped_the_previous_turn():
    assert merge(True, "tell me what", "what the weather") == "tell me what the weather"
    # a real pause: the repeat is the user's own words ("four four... four seven")
    assert merge(False, "my code is four four", "four seven") == "my code is four four four seven"


def test_nothing_to_answer_returns_to_listening():
    async def go():
        s = make_session()
        s.messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello…"}]
        s.state = "transcribing"
        await s._start_response(user_turn(s, 2, ""), time.perf_counter(), time.perf_counter())
        assert s.state == "listening"
        await s.close()

    run(go())


class ClosedSocket:
    """A Deepgram socket whose close has just completed: iterating it ends at once."""

    close_code, close_reason = 1011, "server error"

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


def test_deepgram_tts_socket_closing_fails_only_replies_that_used_it():
    from app.eventlog import EventLog
    from app.tts import DeepgramTTS

    async def go():
        eng = DeepgramTTS({"id": "deepgram-aura-2"}, "aura-2-thalia-en", "key", EventLog("dgtts"))
        old, new = ClosedSocket(), ClosedSocket()
        reply = eng.open(1)
        reply.sockets = {old, new}  # sent a segment on the old socket, then reconnected
        eng.ws = new
        await eng._read(old)
        assert isinstance(reply.error, ConnectionError)

        other = eng.open(2)
        other.sockets = {new}  # streamed entirely on the new socket
        await eng._read(old)
        assert other.error is None
        for r in (reply, other):
            await r.cancel()
        eng.log.close()

    run(go())


class ScriptedSTT:
    """Each turn's transcript comes from a list, in order."""

    def __init__(self, texts):
        self.texts = list(texts)

    def start_turn(self, on_partial):
        return FakeSTTTurn(self.texts.pop(0))


def test_turn_taking_from_vad_frames_through_resume_and_barge_in(monkeypatch):
    """Drives _on_frame with scripted speech probabilities, as the audio loop does."""
    from app import session as session_mod
    from app.micframes import Frame
    from app.turn import FRAME

    class AlwaysDone:
        def predict(self, audio):
            return 1.0  # Smart Turn: every pause ends the turn

    monkeypatch.setattr(session_mod, "_SMART", AlwaysDone())

    async def go():
        s = make_session("One. Two.")
        s.stt = ScriptedSTT(["what's the", "weather", "stop"])
        sample = 0

        async def frames(prob, ms):
            nonlocal sample
            for _ in range(ms // 32):
                sample += FRAME
                await s._on_frame(Frame(np.zeros(FRAME, np.float32), sample, time.perf_counter()), prob)

        await frames(0.9, 320)  # speech opens turn 1
        assert s.user_turn is not None and s.user_turn.n == 1
        await frames(0.0, 256)  # pause >= pause_ms: Smart Turn ends it, reply starts
        await wait_for(lambda: s.response is not None)
        assert s.messages == [{"role": "user", "content": "what's the"}]

        # speech before any reply audio played: resumes the same user message
        await frames(0.9, 320)
        await frames(0.0, 256)
        await wait_for(lambda: s.messages[-1]["content"] == "what's the weather" and s.response is not None)
        r = s.response
        await wait_for(lambda: r.samples_sent == 2 * SEG_SAMPLES)

        # once the reply is audible, speech interrupts it
        await s.on_client_event({"event": "playback_started", "turn": r.n})
        await frames(0.9, 320)
        await wait_for(lambda: r.stopped_fut is not None)
        await s.on_client_event({"event": "playback_stopped", "turn": r.n, "played_samples": SEG_SAMPLES})
        await wait_for(lambda: r.finalized)
        assert s.messages[1:] == [{"role": "assistant", "content": "One.…"}]
        assert len(s.claude.requests) == 2  # the first, resumed-over reply was cancelled before audio
        await s.close()

    run(go())

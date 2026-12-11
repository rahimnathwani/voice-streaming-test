"""Session state machine with fake STT, TTS, Claude and browser: no models, keys or network."""

import asyncio
import json
import time

import numpy as np

from app.session import Session
from app.transcript import join_transcripts
from app.tts import TTSStream

SEG_SAMPLES = 24000  # every spoken segment is 1 s of audio
CFG = {
    "llm": {"model": "claude-haiku-5-5", "reasoning": "off"},
    "stt": {"id": "deepgram-nova-3"},
    "tts": {"id": "deepgram-aura-2"},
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
        self.fed: list[np.ndarray] = []

    async def feed(self, pcm):
        self.fed.append(pcm)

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


class FakeLLM:
    def __init__(self, reply: str, thinking: str = ""):
        self.reply, self.thinking, self.requests = reply, thinking, []

    async def close(self):
        pass

    async def stream(self, params, on_thinking, on_text, marks):
        self.requests.append(params)
        marks["request"] = time.perf_counter()
        if self.thinking:
            marks.setdefault("first_thinking", time.perf_counter())
            await on_thinking(self.thinking)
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
    s.tts, s.llm = FakeTTS(), FakeLLM(reply)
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
        assert s.llm.requests == []  # deferred to the next turn
        noise, s.user_turn = s.user_turn, None
        await s._finish_user_turn(noise, "smart_turn", time.perf_counter())
        await wait_for(lambda: s.llm.requests)
        assert s.llm.requests[0]["messages"] == [{"role": "user", "content": "what's the weather"}]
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
        await wait_for(lambda: s.llm.requests)
        assert s.llm.requests[0]["messages"] == [{"role": "user", "content": "tell me about Paris"}]
        await s.close()

    run(go())


def test_out_of_order_finishing_turns_commit_chronologically():
    async def go():
        s = make_session()
        gate1 = asyncio.Event()
        gate2 = asyncio.Event()
        s.user_turn = user_turn(s, 1, "first part", gate=gate1)
        await s._close_user_turn("smart_turn")
        s.user_turn = user_turn(s, 2, "second part", gate=gate2)
        await s._close_user_turn("smart_turn")
        # turn 2's STT returns before turn 1's
        gate2.set()
        await asyncio.sleep(0.02)
        assert s.llm.requests == []
        gate1.set()
        await wait_for(lambda: s.llm.requests)
        assert s.llm.requests[0]["messages"] == [{"role": "user", "content": "first part second part"}]
        assert len(s.llm.requests) == 1
        await s.close()

    run(go())


def test_stop_while_transcribing_never_calls_claude():
    async def go():
        s = make_session()
        s.user_turn = user_turn(s, 1, "hello", gate=asyncio.Event())
        await s._close_user_turn("smart_turn")
        await asyncio.sleep(0.01)
        await s.stop()
        assert not s.finishing and s.llm.requests == []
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
        assert s.response is None and s.llm.requests == []
        await s.close()

    run(go())


def test_join_transcripts_drops_the_words_preroll_repeated():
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


class ScriptedSTT:
    """Each turn's transcript comes from a list, in order."""

    def __init__(self, texts):
        self.texts = list(texts)
        self.turns: list[FakeSTTTurn] = []

    async def close(self):
        pass

    def start_turn(self, on_partial):
        t = FakeSTTTurn(self.texts.pop(0))
        self.turns.append(t)
        return t


def test_turn_taking_from_vad_frames_through_resume_and_barge_in(monkeypatch):
    """Drives _on_frame with scripted speech probabilities, as the audio loop does."""
    from app import turn as turn_mod
    from app.micframes import Frame
    from app.turn import FRAME

    class AlwaysDone:
        def predict(self, audio):
            return 1.0  # Smart Turn: every pause ends the turn

    monkeypatch.setattr(turn_mod, "_SMART", AlwaysDone())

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
        assert len(s.llm.requests) == 2  # the first, resumed-over reply was cancelled before audio
        await s.close()

    run(go())


def test_batched_frames_do_not_double_feed_stt():
    from app.turn import FRAME

    async def go():
        s = make_session()
        s.stt = ScriptedSTT(["hi"])
        # Push 6 frames (192 ms, crossing min_speech_ms=128 ms on frame 4) in one batch
        pcm = np.concatenate([np.full(FRAME, float(i + 1), np.float32) for i in range(6)])
        frames = s.mic.frames(0, pcm, time.perf_counter())
        for f in frames:
            await s._on_frame(f, 0.9)
        assert s.user_turn is not None
        fed_firsts = [x[0] for x in s.stt.turns[0].fed]
        assert fed_firsts == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        await s.close()

    run(go())


def test_stop_then_start_resets_micframes_and_overlap(monkeypatch):
    from app import turn as turn_mod
    from app.turn import FRAME, SileroOnnx

    class FakeVad:
        def prob(self, frame):
            return 0.0

    monkeypatch.setattr(turn_mod, "_SMART", object())
    monkeypatch.setattr(SileroOnnx, "load_session", classmethod(lambda cls: None))

    async def go():
        s = make_session()
        s.stt = ScriptedSTT([])
        s.prev_turn_last_voiced = 5000
        list(s.mic.frames(0, np.zeros(FRAME, np.float32), 0))
        await s.stop()
        monkeypatch.setattr("app.session.SileroOnnx", FakeVad)
        await s.start()
        assert s.prev_turn_last_voiced == -1
        assert s.mic.recent(0) == []
        await s.close()

    run(go())


def test_reset_during_a_reply_returns_to_listening():
    async def go():
        s = make_session()
        await s._finish_user_turn(user_turn(s, 1, "hi"), "smart_turn", time.perf_counter())
        await wait_for(lambda: s.state == "speaking")
        await s.reset_conversation()
        assert s.state == "listening" and s.messages == [] and s.response is None
        await s.close()

    run(go())


def test_reset_cancels_finishing_and_open_turns():
    async def go():
        s = make_session()
        s.user_turn = user_turn(s, 1, "old speech", gate=asyncio.Event())
        await s._close_user_turn("smart_turn")
        s.user_turn = user_turn(s, 2, "more speech")
        await asyncio.sleep(0.01)
        await s.reset_conversation()
        assert not s.finishing and s.user_turn is None and s.messages == [] and s.llm.requests == []
        await s.close()

    run(go())


def test_apply_config_rejects_invalid_values_without_mutating_state():
    async def go():
        s = make_session()
        s.params = s.params  # default
        orig_cfg = s.cfg
        for bad in (
            {"llm": {"model": "claude-haiku-5-5", "reasoning": "off"}, "stt": {"id": "no-such-stt"}},
            {
                "llm": {"model": "claude-haiku-5-5", "reasoning": "off"},
                "tts": {"id": "kokoro-82m", "voice": "no-such-voice"},
            },
            {
                "llm": {"model": "claude-haiku-5-5", "reasoning": "off"},
                "turn": {"vad_threshold": 5.0},
            },
        ):
            await s.apply_config(bad)
            assert s.cfg is orig_cfg
        assert len([m for m in s.ws.sent if m["type"] == "error"]) == 3
        await s.close()

    run(go())


class BrokenTTS(FakeTTS):
    def open(self, turn):
        raise RuntimeError("engine was swapped out")


def test_a_reply_that_crashes_is_finalized_not_left_active():
    async def go():
        s = make_session()
        s.tts = BrokenTTS()
        await s._finish_user_turn(user_turn(s, 1, "hi"), "smart_turn", time.perf_counter())
        await wait_for(lambda: s.response is None)
        assert s.state == "listening"
        assert any(m.get("type") == "error" and "Reply failed" in m["message"] for m in s.ws.sent)
        await s.close()

    run(go())


class FailingLLM(FakeLLM):
    async def stream(self, params, on_thinking, on_text, marks):
        raise RuntimeError("API unavailable")


def test_llm_error_finalizes_with_llm_error_outcome():
    async def go():
        s = make_session()
        s.llm = FailingLLM("")
        await s._finish_user_turn(user_turn(s, 1, "hi"), "smart_turn", time.perf_counter())
        await wait_for(lambda: any(m.get("type") == "turn_metrics" for m in s.ws.sent))
        tm = next(m for m in s.ws.sent if m.get("type") == "turn_metrics")
        assert tm["outcome"] == "llm_error"
        assert s.state == "listening"
        await s.close()

    run(go())


def test_show_thinking_false_suppresses_thinking_events():
    async def go():
        s = make_session()
        s.cfg = {
            "llm": {"model": "deepseek-flash", "reasoning": "high", "show_thinking": False},
            "stt": {"id": "deepgram-nova-3"},
            "tts": {"id": "deepgram-aura-2"},
        }
        s.llm = FakeLLM("Done.", thinking="secret reasoning")
        await s._finish_user_turn(user_turn(s, 1, "hi"), "smart_turn", time.perf_counter())
        await wait_for(lambda: s.response is not None and s.response.generation_done)
        assert s.response.thinking == ""
        assert not any(m.get("type") == "llm_thinking" for m in s.ws.sent)
        await s.close()

    run(go())


def test_apply_config_accepts_openai_and_deepseek():
    async def go():
        s = make_session()
        s.keys = {"OPENAI_API_KEY": "test", "DEEPSEEK_API_KEY": "test", "DEEPGRAM_API_KEY": "test"}
        s.stt = ScriptedSTT([])
        for llm_cfg in (
            {"model": "gpt-5.4-mini", "reasoning": "low", "show_thinking": True},
            {"model": "deepseek-flash", "reasoning": "high", "show_thinking": False},
        ):
            await s.apply_config({"llm": llm_cfg})
            assert s.cfg == {**CFG, "llm": llm_cfg}
        assert len([m for m in s.ws.sent if m.get("type") == "config_ok"]) == 2
        await s.close()

    run(go())


def test_on_mic_ignores_odd_byte_frames():
    async def go():
        s = make_session()
        s.on_mic(b"\x00\x01\x02")
        assert s.log.mic_samples == 0 and s.audio_q.empty()
        await s.close()

    run(go())


def test_partial_llm_failure_keeps_only_spoken_segments_and_is_not_completed():
    class PartialLLM(FakeLLM):
        async def stream(self, params, on_thinking, on_text, marks):
            marks["request"] = time.perf_counter()
            await on_text("This was spoken. This is still buffered")
            raise RuntimeError("truncated stream")

    async def go():
        s = make_session()
        s.llm = PartialLLM("")
        await s._finish_user_turn(user_turn(s, 1, "hi"), "smart_turn", time.perf_counter())
        await s.response.task
        await s.on_client_event({"event": "playback_started", "turn": 1})
        await s.on_client_event({"event": "playback_drained", "turn": 1, "played_samples": SEG_SAMPLES})
        assert s.messages[-1]["content"] == "This was spoken.…"
        metrics = next(m for m in s.ws.sent if m["type"] == "turn_metrics")
        assert metrics["outcome"] == "llm_error"
        await s.close()

    run(go())


def test_reset_discards_pre_roll_and_pending_mic_packets(monkeypatch):
    class Speech:
        def prob(self, samples):
            return 1.0

    monkeypatch.setattr("app.session.SileroOnnx", Speech)

    async def go():
        s = make_session()
        s.stt = ScriptedSTT(["hello"])
        s.vad = Speech()
        list(s.mic.frames(0, np.ones(512, np.float32), 0))
        s.on_mic(bytes(4096))
        await s.reset_conversation()
        assert not s.mic.history and s.audio_q.empty()
        s.on_mic(bytes(4096))
        await wait_for(lambda: s.user_turn is not None)
        assert len(s.user_turn.audio) == 4
        await s.stop()
        recorded = s.log.mic_samples
        s.on_mic(bytes(4096))
        assert s.log.mic_samples == recorded
        await s.close()

    run(go())


def test_failed_load_releases_engine_and_retry_acknowledges_only_after_ready(monkeypatch):
    class Engine:
        closed = False

        async def load(self):
            if self is failed:
                raise OSError("unavailable")

        async def close(self):
            self.closed = True

    failed = Engine()
    engines = iter([failed, Engine()])
    monkeypatch.setattr("app.session.make_stt", lambda *args: next(engines))
    monkeypatch.setattr("app.session.make_tts", lambda *args: Engine())
    monkeypatch.setattr("app.session.gcmon.freeze", lambda *args: None)

    async def go():
        s = Session(FakeWS(), {"ANTHROPIC_API_KEY": "test", "DEEPGRAM_API_KEY": "test"})
        await s.apply_config(CFG, 1)
        assert failed.closed and s.stt is None
        assert s.ws.sent[-1]["type"] == "error" and s.ws.sent[-1]["revision"] == 1
        assert all(m["type"] != "config_ok" for m in s.ws.sent)
        await s.apply_config(CFG, 2)
        assert s.ws.sent[-2]["status"] == "ready"
        assert s.ws.sent[-1] == {"type": "config_ok", "revision": 2}
        await s.close()

    run(go())


def test_audio_failure_stops_monitor_and_can_restart(monkeypatch):
    class BrokenVad:
        def prob(self, samples):
            raise RuntimeError("broken VAD")

    async def loaded(log):
        pass

    monkeypatch.setattr("app.session.load_shared_models", loaded)
    monkeypatch.setattr("app.session.SileroOnnx", BrokenVad)

    async def go():
        s = make_session()
        s.running = False
        s.stt = ScriptedSTT([])
        await s.start()
        monitor = s.sysmon_task
        s.on_mic(bytes(1024))
        await wait_for(lambda: s.state == "idle")
        assert not s.running and monitor.done() and s.audio_task is None
        await s.start()
        assert s.state == "listening"
        await s.close()

    run(go())

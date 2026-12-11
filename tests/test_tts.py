"""TTS engine unit tests against fakes: no network or models."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from app.catalog import TTS_BY_ID
from app.eventlog import EventLog
from app.mlxworker import CallStats
from app.tts import DeepgramTTS, LocalTTS


def run(coro):
    asyncio.run(asyncio.wait_for(coro, 5))


class ClosedSocket:
    """A Deepgram socket whose close has just completed: iterating it ends at once."""

    close_code, close_reason = 1011, "server error"
    state = SimpleNamespace(name="CLOSED")

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


def test_deepgram_tts_socket_closing_fails_only_replies_that_used_it():
    async def go():
        eng = DeepgramTTS(TTS_BY_ID["deepgram-aura-2"], "aura-2-thalia-en", "key", EventLog("dgtts"))
        try:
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
        finally:
            await eng.close()
            eng.log.close()

    run(go())


def test_deepgram_tts_empty_api_key_rejected():
    async def go():
        eng = DeepgramTTS(TTS_BY_ID["deepgram-aura-2"], "aura-2-thalia-en", "", EventLog("dgtts_nokey"))
        try:
            with pytest.raises(ValueError, match="DEEPGRAM_API_KEY"):
                await eng.load()
        finally:
            await eng.close()
            eng.log.close()

    run(go())


def test_deepgram_tts_cancel_does_not_reconnect_when_unused():
    async def go():
        eng = DeepgramTTS(TTS_BY_ID["deepgram-aura-2"], "aura-2-thalia-en", "", EventLog("dgtts_unused"))
        connect_calls = 0

        async def fail_connect():
            nonlocal connect_calls
            connect_calls += 1
            raise AssertionError("should not connect on cancel")

        eng.ensure_connected = fail_connect
        try:
            stream = eng.open(1)
            await stream.cancel()
            assert connect_calls == 0
            assert stream.sender.done()
        finally:
            await eng.close()
            eng.log.close()

    run(go())


def test_deepgram_tts_cancel_awaits_sender_then_sends_clear():
    class FakeSocket:
        def __init__(self):
            self.sent = []
            self.state = SimpleNamespace(name="OPEN")

        async def send(self, item):
            self.sent.append(item)

        async def close(self):
            pass

    async def go():
        eng = DeepgramTTS(TTS_BY_ID["deepgram-aura-2"], "aura-2-thalia-en", "key", EventLog("dgtts_clear"))
        ws = FakeSocket()
        eng.ws = ws
        try:
            stream = eng.open(1)
            stream.push(0, "Hello world.")
            await asyncio.sleep(0.01)
            await stream.cancel()
            assert any('"type": "Clear"' in s for s in ws.sent)
            assert eng.clearing is True
        finally:
            await eng.close()
            eng.log.close()

    run(go())


def test_deepgram_tts_close_awaits_reader():
    async def go():
        eng = DeepgramTTS(TTS_BY_ID["deepgram-aura-2"], "aura-2-thalia-en", "key", EventLog("dgtts_close"))
        cancelled = False

        async def sleeper():
            nonlocal cancelled
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled = True
                raise

        eng.reader = asyncio.create_task(sleeper())
        await asyncio.sleep(0.01)
        try:
            await eng.close()
            assert cancelled and eng.reader.done()
        finally:
            eng.log.close()

    run(go())


def test_kokoro_lang_code_matches_voice_prefix():
    class FakeModel:
        def __init__(self):
            self.calls = []

        def generate(self, text, **kw):
            self.calls.append(kw)
            return iter([])

    log = EventLog("kokoro_lang")
    try:
        us = LocalTTS(TTS_BY_ID["kokoro-82m"], "af_heart", {}, log)
        gb = LocalTTS(TTS_BY_ID["kokoro-82m"], "bf_emma", {}, log)
        m = FakeModel()
        list(us._generate(m, "hi"))
        list(gb._generate(m, "hi"))
        assert [c["lang_code"] for c in m.calls] == ["a", "b"]
    finally:
        log.close()


def test_local_tts_stream_synthesis_and_error(monkeypatch):
    from app import tts as tts_mod

    class FakeGen:
        def __init__(self, items):
            self.items = iter(items)
            self.closed = False

        def __next__(self):
            return next(self.items)

        def close(self):
            self.closed = True

    class FakeModel:
        def __init__(self, fail=False):
            self.fail = fail

        def generate(self, text, **kw):
            if self.fail:
                raise RuntimeError("synth fail")
            return FakeGen([SimpleNamespace(audio=np.ones(100, np.float32), sample_rate=24000)])

    async def fake_run(fn, *args, **kwargs):
        return fn(*args, **kwargs), CallStats(wait_ms=0.0, run_ms=0.1)

    monkeypatch.setattr(tts_mod.mlxworker, "run", fake_run)

    async def go():
        log = EventLog("local_tts")
        try:
            eng = LocalTTS(TTS_BY_ID["kokoro-82m"], "af_heart", {}, log)
            eng.model = FakeModel()
            s = eng.open(1)
            s.push(0, "Hello.")
            s.end()
            chunks = [c async for c in s.chunks()]
            assert len(chunks) == 1 and chunks[0][0] == 0 and len(chunks[0][1]) == 100
            assert s.error is None

            eng.model = FakeModel(fail=True)
            s2 = eng.open(2)
            s2.push(0, "Boom.")
            s2.end()
            assert [c async for c in s2.chunks()] == []
            assert isinstance(s2.error, RuntimeError)
        finally:
            log.close()

    run(go())

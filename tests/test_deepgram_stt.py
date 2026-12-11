"""DeepgramSTT and local MLX turn wrappers against fakes: no network or models."""

import asyncio
import json

import numpy as np
import pytest

from app.catalog import STT_BY_ID
from app.eventlog import EventLog
from app.stt import DeepgramSTT, MlxRedecodeSTT, MlxSessionSTT


class FakeSocket:
    def __init__(self):
        self.sent: list = []
        self.state = type("S", (), {"name": "OPEN"})()

    async def send(self, item):
        self.sent.append(item)

    async def close(self):
        pass


def engine(ws) -> DeepgramSTT:
    eng = DeepgramSTT(STT_BY_ID["deepgram-nova-3"], "key", EventLog("dgstt"))
    eng.ws = ws
    eng.sender = asyncio.create_task(eng._send_loop())
    return eng


async def noop(text):
    pass


def run(coro):
    asyncio.run(asyncio.wait_for(coro, 5))


def result(text, start, duration, **flags):
    """A Deepgram final result covering [start, start + duration) s of the socket's audio."""
    alt = {"transcript": text}
    return {"is_final": True, "start": start, "duration": duration, "channel": {"alternatives": [alt]}, **flags}


SECOND = np.zeros(16000, np.float32)  # 1 s of audio


def test_audio_and_finalize_go_out_in_order_and_finalize_starts_the_reply_wait():
    async def go():
        ws = FakeSocket()
        eng = engine(ws)
        try:
            t = eng.start_turn(noop)
            await t.feed(np.zeros(512, np.float32))
            fin = asyncio.create_task(t.finish())
            await asyncio.sleep(0.01)
            assert isinstance(ws.sent[0], bytes) and json.loads(ws.sent[1]) == {"type": "Finalize"}
            await eng._on_results(result("hi", 0.0, 0.032, from_finalize=True), ws)
            assert await fin == "hi"
        finally:
            await eng.close()
            eng.log.close()

    run(go())


def test_audio_of_an_ended_turn_is_not_sent_to_the_next_one():
    async def go():
        ws = FakeSocket()
        eng = engine(ws)
        try:
            gate = asyncio.Event()
            orig = eng.ensure_connected

            async def slow_connect():  # a reconnect that takes a while
                await gate.wait()
                await orig()

            eng.ensure_connected = slow_connect
            old = eng.start_turn(noop)
            await old.feed(np.zeros(512, np.float32))
            await old.cancel()
            new = eng.start_turn(noop)
            await new.feed(np.ones(512, np.float32))
            gate.set()
            await asyncio.sleep(0.01)
            assert len(ws.sent) == 1  # only the new turn's frame
        finally:
            await eng.close()
            eng.log.close()

    run(go())


def test_closing_the_engine_fails_its_open_turns_loudly():
    async def go():
        eng = engine(FakeSocket())
        try:
            t = eng.start_turn(noop)
            await eng.close()  # e.g. the user switched STT engine mid-turn
            with pytest.raises(RuntimeError):
                await t.feed(np.zeros(512, np.float32))
        finally:
            eng.log.close()

    run(go())


def test_a_failed_connect_fails_the_queued_turns():
    async def go():
        eng = engine(FakeSocket())
        try:

            async def refuse():
                raise ConnectionError("network down")

            eng.ensure_connected = refuse
            t = eng.start_turn(noop)
            await t.feed(np.zeros(512, np.float32))
            await asyncio.sleep(0.01)
            with pytest.raises(ConnectionError):
                await t.finish()
        finally:
            await eng.close()
            eng.log.close()

    run(go())


def test_results_go_to_the_turn_whose_audio_they_cover():
    async def go():
        ws = FakeSocket()
        eng = engine(ws)
        try:
            first = eng.start_turn(noop)
            await first.feed(SECOND)  # stream 0-1 s
            fin = asyncio.create_task(first.finish())  # waiting for its Finalize reply...
            second = eng.start_turn(noop)  # ...while the user already talks again
            await second.feed(SECOND)  # stream 1-2 s
            await asyncio.sleep(0.01)
            await eng._on_results(result("end of first", 0.0, 0.8), ws)
            await eng._on_results(result("first done", 0.8, 0.2, from_finalize=True), ws)
            await eng._on_results(result("start of second", 1.0, 0.5), ws)
            assert await fin == "end of first first done"
            assert second.finals == ["start of second"] and not second.finalized.is_set()
        finally:
            await eng.close()
            eng.log.close()

    run(go())


def test_a_finalize_reply_that_never_comes_costs_only_its_own_turn(monkeypatch):
    async def go():
        ws = FakeSocket()
        eng = engine(ws)
        try:
            real_wait_for = asyncio.wait_for

            async def instant_timeout(aw, timeout):
                aw.cancel()
                raise TimeoutError

            first = eng.start_turn(noop)
            await first.feed(SECOND)  # stream 0-1 s
            await asyncio.sleep(0.01)
            monkeypatch.setattr(asyncio, "wait_for", instant_timeout)
            await first.finish()  # Deepgram is slow: gives up waiting
            monkeypatch.setattr(asyncio, "wait_for", real_wait_for)

            second = eng.start_turn(noop)
            await second.feed(SECOND)  # stream 1-2 s
            fin = asyncio.create_task(second.finish())
            await asyncio.sleep(0.01)
            await eng._on_results(result("late words of first", 0.5, 0.5, from_finalize=True), ws)  # dropped
            await eng._on_results(result("second", 1.0, 0.6), ws)
            assert not second.finalized.is_set()  # the first turn's late reply didn't end it
            await eng._on_results(result("done", 1.6, 0.4, from_finalize=True), ws)
            assert await fin == "second done"
        finally:
            await eng.close()
            eng.log.close()

    run(go())


def test_a_turn_spanning_a_reconnect_is_routed_on_the_new_socket():
    async def go():
        old, new = FakeSocket(), FakeSocket()
        eng = engine(old)
        try:
            t = eng.start_turn(noop)
            await t.feed(SECOND)  # 0-1 s on the old socket
            await asyncio.sleep(0.01)
            old.state.name = "CLOSED"

            async def reconnect():  # what ensure_connected does with a fresh socket
                if eng.ws is old:
                    eng.ws, eng.stream_samples = new, 0

            eng.ensure_connected = reconnect
            await t.feed(SECOND)  # 0-1 s on the new socket
            fin = asyncio.create_task(t.finish())
            await asyncio.sleep(0.01)
            await eng._on_results(result("stale", 0.0, 1.0), old)  # the old socket: dropped
            await eng._on_results(result("fresh", 0.0, 1.0, from_finalize=True), new)
            assert await fin == "fresh"
        finally:
            await eng.close()
            eng.log.close()

    run(go())


def test_finalize_after_a_reconnect_with_no_audio_on_the_new_socket_returns_at_once():
    async def go():
        old, new = FakeSocket(), FakeSocket()
        eng = engine(old)
        try:
            t = eng.start_turn(noop)
            await t.feed(SECOND)
            await asyncio.sleep(0.01)
            await eng._on_results(result("kept", 0.0, 0.5), old)
            old.state.name = "CLOSED"

            async def reconnect():
                eng.ws, eng.stream_samples = new, 0

            eng.ensure_connected = reconnect
            assert await asyncio.wait_for(t.finish(), 0.5) == "kept"  # no 2.5 s wait
            assert new.sent == []
        finally:
            await eng.close()
            eng.log.close()

    run(go())


def test_empty_api_key_rejected_before_network():
    async def go():
        eng = DeepgramSTT(STT_BY_ID["deepgram-nova-3"], "", EventLog("dg_nokey"))
        try:
            with pytest.raises(ValueError, match="DEEPGRAM_API_KEY"):
                await eng.load()
        finally:
            await eng.close()
            eng.log.close()

    run(go())


def test_cancelling_finish_does_not_leak_turn_in_engine():
    async def go():
        ws = FakeSocket()
        eng = engine(ws)
        try:
            t = eng.start_turn(noop)
            await t.feed(SECOND)
            fin = asyncio.create_task(t.finish())
            await asyncio.sleep(0.01)
            fin.cancel()
            with pytest.raises(asyncio.CancelledError):
                await fin
            assert t not in eng.turns
        finally:
            await eng.close()
            eng.log.close()

    run(go())


def test_mlx_session_turn_cancel_awaits_pump(monkeypatch):
    from app import stt as stt_mod

    class FakeStreamSession:
        def __init__(self):
            self.done = False
            self.closed = False

        def feed(self, chunk):
            pass

        def step(self, max_decode_tokens=16):
            self.done = True
            return ["hello "]

        def close(self):
            self.closed = True

    class FakeModel:
        def create_streaming_session(self, **kw):
            return FakeStreamSession()

    async def fake_run(fn, *args, **kwargs):
        from app.mlxworker import CallStats

        return fn(*args, **kwargs), CallStats(wait_ms=0.0, run_ms=0.1)

    monkeypatch.setattr(stt_mod.mlxworker, "run", fake_run)

    async def go():
        eng = MlxSessionSTT(STT_BY_ID["nemotron-3.5-streaming"], {}, EventLog("mlxsess"))
        eng.model = FakeModel()
        try:
            t = eng.start_turn(noop)
            await t.feed(np.zeros(1280, np.float32))
            await asyncio.sleep(0.01)
            await t.cancel()
            assert t.pump.done()
        finally:
            await eng.close()
            eng.log.close()

    run(go())


def test_mlx_redecode_turn_error_logged_and_cancel_cleans_loop(monkeypatch):
    from app import stt as stt_mod

    async def failing_run(fn, *args, **kwargs):
        raise RuntimeError("decode boom")

    monkeypatch.setattr(stt_mod.mlxworker, "run", failing_run)

    async def go():
        eng = MlxRedecodeSTT(STT_BY_ID["parakeet-tdt-0.6b-v3"], {"redecode_ms": 10}, EventLog("mlxredec"))
        try:
            t = eng.start_turn(noop)
            await t.feed(SECOND)
            await asyncio.sleep(0.05)
            assert t.loop_task.done() and not t.loop_task.cancelled()
            assert t.loop_task.exception() is None  # caught & logged, not leaked
            await t.cancel()
        finally:
            eng.log.close()

    run(go())

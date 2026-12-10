"""DeepgramSTT's send queue, against a fake socket: no network."""

import asyncio
import json

import numpy as np

from app.eventlog import EventLog
from app.stt import DeepgramSTT


class FakeSocket:
    def __init__(self):
        self.sent: list = []
        self.state = type("S", (), {"name": "OPEN"})()

    async def send(self, item):
        self.sent.append(item)

    async def close(self):
        pass


def engine(ws) -> DeepgramSTT:
    eng = DeepgramSTT({"model": "nova-3"}, "key", EventLog("dgstt"))
    eng.ws = ws
    eng.sender = asyncio.create_task(eng._send_loop())
    return eng


async def noop(text):
    pass


def run(coro):
    asyncio.run(asyncio.wait_for(coro, 5))


def test_audio_and_finalize_go_out_in_order_and_finalize_starts_the_reply_wait():
    async def go():
        ws = FakeSocket()
        eng = engine(ws)
        t = eng.start_turn(noop)
        await t.feed(np.zeros(512, np.float32))
        fin = asyncio.create_task(t.finish())
        await asyncio.sleep(0.01)
        assert isinstance(ws.sent[0], bytes) and json.loads(ws.sent[1]) == {"type": "Finalize"}
        await eng._on_results(
            {"is_final": True, "from_finalize": True, "channel": {"alternatives": [{"transcript": "hi"}]}}
        )
        assert await fin == "hi"
        await eng.close()

    run(go())


def test_audio_of_an_ended_turn_is_not_sent_to_the_next_one():
    async def go():
        ws = FakeSocket()
        eng = engine(ws)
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
        await eng.close()

    run(go())


def test_closing_the_engine_fails_its_open_turns_loudly():
    async def go():
        eng = engine(FakeSocket())
        t = eng.start_turn(noop)
        await eng.close()  # e.g. the user switched STT engine mid-turn
        try:
            await t.feed(np.zeros(512, np.float32))
        except RuntimeError:
            pass
        else:
            raise AssertionError("feed on a closed engine must raise")

    run(go())


def test_a_failed_connect_fails_the_queued_turns():
    async def go():
        eng = engine(FakeSocket())

        async def refuse():
            raise ConnectionError("network down")

        eng.ensure_connected = refuse
        t = eng.start_turn(noop)
        await t.feed(np.zeros(512, np.float32))
        await asyncio.sleep(0.01)
        try:
            await t.finish()
        except ConnectionError:
            pass
        else:
            raise AssertionError("finish must report the connection failure")
        await eng.close()

    run(go())

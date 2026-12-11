"""Speech-to-text engines. One engine per session; one STTTurn per user turn.

Engine kinds:
  deepgram      native streaming over a persistent WebSocket (Nova-3)
  mlx_session   native incremental streaming (mlx-audio StreamingSession: Nemotron)
  mlx_redecode  pseudo-streaming: re-transcribe the growing utterance every N ms
"""

import asyncio
import contextlib
import json
import time
from collections.abc import Awaitable, Callable
from typing import Protocol
from urllib.parse import urlencode

import numpy as np

from . import deepgram, mlxworker
from .audio import MIC_SR, to_pcm16
from .catalog import STTEngineSpec
from .eventlog import EventLog

PartialCb = Callable[[str], Awaitable[None]]

_MODEL_CACHE: dict[str, object] = {}  # repo -> loaded model (process-wide, MLX thread owns it)


def _load_mlx_stt(spec: STTEngineSpec):
    def load(repo: str):
        from mlx_audio.stt import load

        model = load(repo)
        if spec.processor_repo:
            from transformers import WhisperProcessor

            model._processor = WhisperProcessor.from_pretrained(spec.processor_repo)
        return model

    assert spec.repo is not None
    return mlxworker.load_exclusive(_MODEL_CACHE, spec.repo, load)


class STTTurn(Protocol):
    """One user utterance. Partials go to the on_partial callback given to start_turn.

    feed() must return at once: it runs on the mic/VAD path, which must never wait on STT.
    """

    async def feed(self, pcm: np.ndarray) -> None: ...
    async def finish(self) -> str: ...  # final transcript
    async def cancel(self) -> None: ...


class STTEngine(Protocol):
    async def load(self) -> None: ...  # connect or load + warm up the model
    def start_turn(self, on_partial: PartialCb) -> STTTurn: ...
    async def close(self) -> None: ...


# ================================================================== Deepgram
class DeepgramSTT:
    """One WebSocket for the whole session; turns share it.

    Turns' audio goes out back to back on the socket, so each result is routed by where it ends
    in the socket's audio stream (Deepgram's start + duration): it belongs to the last turn whose
    audio began before that point. A finishing turn keeps getting its own late results while the
    user already speaks again, and results for a turn that has already ended (Finalize reply
    timed out) are dropped instead of landing in the next one.

    Audio and Finalize messages go through a queue and a sender task, so a slow (re)connect
    delays the transcript, never the caller.
    """

    def __init__(self, spec: STTEngineSpec, api_key: str, log: EventLog):
        self.spec, self.key, self.log = spec, api_key, log
        self.ws = None
        self.reader = None
        self.keepalive = None
        self.turns: list[DeepgramTurn] = []  # open turns, oldest first
        self.stream_samples = 0  # audio sent on the current socket
        self.last_send = 0.0
        self.closed = False
        self._connect_lock = asyncio.Lock()
        # (turn, PCM bytes or a JSON control message)
        self.outq: asyncio.Queue[tuple[DeepgramTurn, bytes | str]] = asyncio.Queue()
        self.sender: asyncio.Task | None = None

    def url(self) -> str:
        q = {
            "model": self.spec.model,
            "language": "en",
            "encoding": "linear16",
            "sample_rate": MIC_SR,
            "channels": 1,
            "interim_results": "true",
            "smart_format": "true",
            "punctuate": "true",
            "vad_events": "true",
            "endpointing": 300,
        }
        return "wss://api.deepgram.com/v1/listen?" + urlencode(q)

    async def load(self):
        await self.ensure_connected()
        self.sender = asyncio.create_task(self._send_loop())

    async def _send_loop(self):
        while True:
            turn, item = await self.outq.get()
            if turn not in self.turns:
                continue  # the turn already ended (finished, cancelled or failed): its audio is stale
            try:
                await self.ensure_connected()
                if isinstance(item, str) and turn.ws is not self.ws:
                    # reconnected after this turn's last audio: this socket has nothing of it to
                    # finalize, and its audio on the old socket is gone
                    turn.finalized.set()
                    continue
                if isinstance(item, bytes) and turn.ws is not self.ws:
                    turn.ws, turn.stream_start = self.ws, self.stream_samples / MIC_SR
                await self.ws.send(item)
                self.last_send = time.perf_counter()
                if isinstance(item, bytes):
                    self.stream_samples += len(item) // 2
                else:
                    turn.finalize_ws = self.ws
                    turn.finalize_sent.set()
            except Exception as e:  # noqa: BLE001 - costs the open turns, never the session
                self.log.error("stt_send_error", e, provider="deepgram", queued=self.outq.qsize())
                self._fail_turns(e)

    def _fail_turns(self, e: Exception):
        """The audio queued for every open turn can't be sent: end them all with the error."""
        for t in self.turns:
            t.error = e
            t.finalized.set()
        self.turns.clear()

    async def ensure_connected(self):
        async with self._connect_lock:
            if self.closed:
                raise RuntimeError("Deepgram STT engine is closed")
            if self.ws is not None and self.ws.state.name == "OPEN":
                return
            if not self.key:
                raise ValueError("DEEPGRAM_API_KEY is not set")
            self.ws = await deepgram.open_socket(self.url(), self.key, self.log, "stt_connect")
            self.stream_samples = 0
            self.last_send = time.perf_counter()
            self.reader = asyncio.create_task(self._read(self.ws))
            if self.keepalive is None or self.keepalive.done():
                self.keepalive = asyncio.create_task(self._keepalive())

    async def _read(self, ws):
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)
                typ = msg.get("type")
                if typ == "Results":
                    await self._on_results(msg, ws)
                else:
                    self.log.log("dg_stt_event", msg=msg)
        except Exception as e:  # noqa: BLE001
            self.log.error("stt_ws_closed", e, provider="deepgram")
        finally:
            code = getattr(ws, "close_code", None)
            reason = getattr(ws, "close_reason", None)
            self.log.log("stt_ws_end", provider="deepgram", close_code=code, close_reason=reason)
            for t in self.turns:
                if t.finalize_ws is ws:  # its Finalize went out on this socket: no reply will come
                    t.finalized.set()

    async def _on_results(self, msg: dict, ws):
        alt = (msg.get("channel") or {}).get("alternatives") or [{}]
        end = (msg.get("start") or 0.0) + (msg.get("duration") or 0.0)
        owner = None
        for t in self.turns:
            if t.ws is ws and t.stream_start < end - 0.001:
                owner = t
        self.log.log(
            "dg_stt_result",
            is_final=msg.get("is_final"),
            speech_final=msg.get("speech_final"),
            from_finalize=msg.get("from_finalize"),
            transcript=alt[0].get("transcript", ""),
            confidence=alt[0].get("confidence"),
            start=msg.get("start"),
            duration=msg.get("duration"),
            request_id=(msg.get("metadata") or {}).get("request_id"),
            dropped=owner is None,  # its turn already ended
        )
        if owner is not None:
            await owner.on_result(msg, alt[0].get("transcript", ""))

    async def _keepalive(self):
        while True:
            await asyncio.sleep(1.0)
            ws = self.ws
            if ws is None or ws.state.name != "OPEN":
                continue
            if time.perf_counter() - self.last_send > 3.5:
                try:
                    await ws.send(json.dumps({"type": "KeepAlive"}))
                    self.last_send = time.perf_counter()
                except Exception as e:  # noqa: BLE001
                    self.log.error("stt_keepalive_error", e)

    def send(self, turn: "DeepgramTurn", item: bytes | str):
        if turn.error is not None:
            raise turn.error
        self.outq.put_nowait((turn, item))

    def start_turn(self, on_partial: PartialCb) -> "DeepgramTurn":
        turn = DeepgramTurn(self, on_partial)
        self.turns.append(turn)
        return turn

    def _drop(self, turn: "DeepgramTurn"):
        if turn in self.turns:
            self.turns.remove(turn)

    async def close(self):
        self.closed = True
        tasks = [t for t in (self.keepalive, self.reader, self.sender) if t is not None]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._fail_turns(RuntimeError("Deepgram STT engine was closed (engine switched?)"))
        if self.ws is not None:
            try:
                await self.ws.send(json.dumps({"type": "CloseStream"}))
                await self.ws.close()
            except Exception:  # noqa: BLE001
                pass


class DeepgramTurn:
    def __init__(self, eng: DeepgramSTT, on_partial: PartialCb):
        self.eng, self.on_partial = eng, on_partial
        self.finals: list[str] = []
        self.interim = ""
        self.finalized = asyncio.Event()
        self.finalize_sent = asyncio.Event()
        self.finalize_ws = None  # the socket its Finalize went out on
        self.ws = None  # the socket its audio is going out on, and where in that stream it began (s)
        self.stream_start = 0.0
        self.finishing = False
        self.error: Exception | None = None
        self.text = ""

    async def feed(self, pcm):
        self.eng.send(self, to_pcm16(pcm))

    async def on_result(self, msg: dict, transcript: str):
        if msg.get("is_final"):
            if transcript.strip():
                self.finals.append(transcript.strip())
            self.interim = ""
        else:
            self.interim = transcript.strip()
        self.text = " ".join([*self.finals, self.interim]).strip()
        if self.finishing and msg.get("from_finalize"):
            self.finalized.set()
        if not self.finishing:
            await self.on_partial(self.text)

    async def finish(self) -> str:
        self.finishing = True
        self.eng.send(self, json.dumps({"type": "Finalize"}))  # queued behind this turn's audio
        sent = done = None
        try:
            # the reply deadline starts once Finalize is on the wire, not while a reconnect holds it
            sent = asyncio.ensure_future(self.finalize_sent.wait())
            done = asyncio.ensure_future(self.finalized.wait())
            await asyncio.wait({sent, done}, return_when=asyncio.FIRST_COMPLETED)
            sent.cancel()
            await asyncio.wait_for(done, timeout=2.5)
        except TimeoutError:
            self.eng.log.log("stt_finalize_timeout", provider="deepgram")
        finally:
            for f in (sent, done):
                if f is not None and not f.done():
                    f.cancel()
            self.eng._drop(self)  # results still arriving for its audio are dropped, not misrouted
        if self.error is not None:
            raise self.error
        return " ".join(self.finals).strip() or self.interim

    async def cancel(self):
        self.eng._drop(self)


# ================================================================== MLX streaming session (Nemotron)
class MlxSessionSTT:
    def __init__(self, spec: STTEngineSpec, opts: dict, log: EventLog):
        self.spec, self.opts, self.log = spec, opts, log
        self.model = None

    async def load(self):
        def _load():
            t0 = time.perf_counter()
            model, fresh = _load_mlx_stt(self.spec)
            load_ms = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
            s = model.create_streaming_session(**self._session_kwargs())
            s.feed(np.random.default_rng(0).normal(0, 0.01, MIC_SR).astype(np.float32))
            s.step(max_decode_tokens=16)
            s.close()
            while not s.done:
                s.step(max_decode_tokens=16)
            return model, fresh, load_ms, (time.perf_counter() - t1) * 1000

        (self.model, fresh, load_ms, warm_ms), st = await mlxworker.run(_load)
        self.log.log(
            "model_load",
            kind="stt",
            engine=self.spec.id,
            repo=self.spec.repo,
            fresh=fresh,
            load_ms=round(load_ms),
            warmup_ms=round(warm_ms),
            queue_wait_ms=round(st.wait_ms),
        )

    def _session_kwargs(self):
        kw: dict[str, object] = {"language": "en-US"}
        if self.opts.get("transcription_delay_ms"):
            kw["transcription_delay_ms"] = int(self.opts["transcription_delay_ms"])
        return kw

    def start_turn(self, on_partial: PartialCb) -> "MlxSessionTurn":
        return MlxSessionTurn(self, on_partial)

    async def close(self):
        pass


class MlxSessionTurn:
    """feed() never blocks: audio is queued and a pump task steps the model on the MLX thread
    every 80 ms of audio, so speech detection is never held up by STT work."""

    STEP_SAMPLES = 1280  # 80 ms

    def __init__(self, eng: MlxSessionSTT, on_partial: PartialCb):
        self.eng, self.on_partial = eng, on_partial
        self.session = None
        self.pending: list[np.ndarray] = []
        self.pending_n = 0
        self.parts: list[str] = []
        self.text = ""
        self.wake = asyncio.Event()
        self.closing = False
        self.steps = 0
        self.step_ms_total = 0.0
        self.wait_ms_max = 0.0
        self.pump = asyncio.create_task(self._pump())

    async def feed(self, pcm):
        self.pending.append(pcm)
        self.pending_n += len(pcm)
        if self.pending_n >= self.STEP_SAMPLES:
            self.wake.set()

    async def _pump(self):
        self.session, _ = await mlxworker.run(self.eng.model.create_streaming_session, **self.eng._session_kwargs())
        s = self.session
        while True:
            await self.wake.wait()
            self.wake.clear()
            while self.pending_n >= self.STEP_SAMPLES:
                chunk = np.concatenate(self.pending)
                self.pending, self.pending_n = [], 0

                def _step(chunk=chunk):
                    s.feed(chunk)
                    return s.step(max_decode_tokens=16)

                deltas, st = await mlxworker.run(_step)
                self.steps += 1
                self.step_ms_total += st.run_ms
                self.wait_ms_max = max(self.wait_ms_max, st.wait_ms)
                if deltas:
                    self.parts.extend(deltas)
                    self.text = "".join(self.parts).strip()
                    await self.on_partial(self.text)
            if self.closing:
                return

    async def finish(self) -> str:
        self.closing = True
        self.wake.set()
        try:
            await self.pump
        except asyncio.CancelledError:
            self.pump.cancel()
            await asyncio.gather(self.pump, return_exceptions=True)
            raise
        s = self.session
        rest = np.concatenate(self.pending) if self.pending else None
        self.pending, self.pending_n = [], 0

        def _drain():
            if rest is not None and len(rest):
                s.feed(rest)
            s.close()
            out = []
            while not s.done:
                out.extend(s.step(max_decode_tokens=32))
            return out

        deltas, st = await mlxworker.run(_drain)
        self.parts.extend(deltas)
        self.text = "".join(self.parts).strip()
        self.eng.log.log(
            "stt_session_stats",
            engine=self.eng.spec.id,
            steps=self.steps,
            step_ms_mean=round(self.step_ms_total / max(1, self.steps), 2),
            queue_wait_ms_max=round(self.wait_ms_max, 1),
            drain_ms=round(st.run_ms, 1),
            drain_wait_ms=round(st.wait_ms, 1),
        )
        return self.text

    async def cancel(self):
        self.pump.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.pump


# ================================================================== MLX re-decode (pseudo-streaming)
class MlxRedecodeSTT:
    def __init__(self, spec: STTEngineSpec, opts: dict, log: EventLog):
        self.spec, self.opts, self.log = spec, opts, log
        self.model = None
        self.interval_ms = int(opts.get("redecode_ms") or spec.default_option("redecode_ms"))

    async def load(self):
        def _load():
            t0 = time.perf_counter()
            model, fresh = _load_mlx_stt(self.spec)
            load_ms = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
            self._decode_with(model, np.random.default_rng(0).normal(0, 0.01, MIC_SR).astype(np.float32))
            return model, fresh, load_ms, (time.perf_counter() - t1) * 1000

        (self.model, fresh, load_ms, warm_ms), st = await mlxworker.run(_load)
        self.log.log(
            "model_load",
            kind="stt",
            engine=self.spec.id,
            repo=self.spec.repo,
            fresh=fresh,
            load_ms=round(load_ms),
            warmup_ms=round(warm_ms),
            queue_wait_ms=round(st.wait_ms),
        )

    def _decode_with(self, model, audio: np.ndarray) -> str:
        import mlx.core as mx

        res = model.generate(mx.array(audio), **self.spec.gen_kwargs)
        return (res.text or "").strip()

    def decode(self, audio: np.ndarray) -> str:
        return self._decode_with(self.model, audio)

    def start_turn(self, on_partial: PartialCb) -> "MlxRedecodeTurn":
        return MlxRedecodeTurn(self, on_partial)

    async def close(self):
        pass


class MlxRedecodeTurn:
    def __init__(self, eng: MlxRedecodeSTT, on_partial: PartialCb):
        self.eng, self.on_partial = eng, on_partial
        self.chunks: list[np.ndarray] = []
        self.n = 0
        self.decoded_n = 0
        self.text = ""
        self.decodes: list[dict] = []
        self.loop_task = asyncio.create_task(self._loop())

    async def feed(self, pcm):
        self.chunks.append(pcm)
        self.n += len(pcm)

    async def _decode_now(self, kind: str) -> str:
        audio = np.concatenate(self.chunks) if self.chunks else np.zeros(MIC_SR // 10, np.float32)
        n = len(audio)
        text, st = await mlxworker.run(self.eng.decode, audio)
        self.decoded_n = n
        self.decodes.append(
            {
                "kind": kind,
                "audio_ms": round(n / MIC_SR * 1000),
                "run_ms": round(st.run_ms, 1),
                "wait_ms": round(st.wait_ms, 1),
            }
        )
        return text

    async def _loop(self):
        try:
            while True:
                await asyncio.sleep(self.eng.interval_ms / 1000)
                if self.n - self.decoded_n < MIC_SR * 0.15:  # need >=150 ms of new audio
                    continue
                text = await self._decode_now("partial")
                if text:
                    self.text = text
                    await self.on_partial(text)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            self.eng.log.error("stt_redecode_error", e, engine=self.eng.spec.id)

    async def finish(self) -> str:
        # A partial decode still running on the MLX thread finishes first: the thread is serial.
        self.loop_task.cancel()
        await asyncio.gather(self.loop_task, return_exceptions=True)
        self.text = await self._decode_now("final")
        self.eng.log.log(
            "stt_redecode_stats", engine=self.eng.spec.id, interval_ms=self.eng.interval_ms, decodes=self.decodes
        )
        return self.text

    async def cancel(self):
        self.loop_task.cancel()
        await asyncio.gather(self.loop_task, return_exceptions=True)


def make_stt(spec: STTEngineSpec, opts: dict, keys: dict, log: EventLog) -> STTEngine:
    if spec.kind == "deepgram":
        return DeepgramSTT(spec, keys["DEEPGRAM_API_KEY"], log)
    if spec.kind == "mlx_session":
        return MlxSessionSTT(spec, opts, log)
    if spec.kind == "mlx_redecode":
        return MlxRedecodeSTT(spec, opts, log)
    raise ValueError(spec.kind)

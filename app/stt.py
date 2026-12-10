"""Speech-to-text engines. One engine per session; one STTTurn per user turn.

Engine kinds:
  deepgram      native streaming over a persistent WebSocket (Nova-3)
  mlx_session   native incremental streaming (mlx-audio StreamingSession: Nemotron)
  mlx_redecode  pseudo-streaming: re-transcribe the growing utterance every N ms
"""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from typing import Protocol
from urllib.parse import urlencode

import numpy as np

from . import mlxworker
from .audio import MIC_SR, to_pcm16
from .eventlog import EventLog

PartialCb = Callable[[str], Awaitable[None]]

_MODEL_CACHE: dict[str, object] = {}  # repo -> loaded model (process-wide, MLX thread owns it)


def _load_mlx_stt(spec: dict):
    repo = spec["repo"]
    if repo in _MODEL_CACHE:
        return _MODEL_CACHE[repo], False
    # one STT model resident at a time: drop the old one before loading the new
    for k in list(_MODEL_CACHE):
        del _MODEL_CACHE[k]
    import mlx.core as mx
    from mlx_audio.stt import load

    mx.clear_cache()
    model = load(repo)
    if spec.get("processor_repo"):
        from transformers import WhisperProcessor

        model._processor = WhisperProcessor.from_pretrained(spec["processor_repo"])
    _MODEL_CACHE[repo] = model
    return model, True


class STTTurn(Protocol):
    """One user utterance. Partials go to the on_partial callback given to start_turn."""

    text: str

    async def feed(self, pcm: np.ndarray) -> None: ...
    async def finish(self) -> str: ...  # final transcript
    async def cancel(self) -> None: ...


class STTEngine(Protocol):
    async def load(self) -> None: ...  # connect or load + warm up the model
    def start_turn(self, on_partial: PartialCb) -> STTTurn: ...
    async def close(self) -> None: ...


# ================================================================== Deepgram
class DeepgramSTT:
    def __init__(self, spec: dict, opts: dict, api_key: str, log: EventLog):
        self.spec, self.opts, self.key, self.log = spec, opts, api_key, log
        self.ws = None
        self.reader = None
        self.keepalive = None
        self.turn: DeepgramTurn | None = None
        self.last_send = 0.0
        self._connect_lock = asyncio.Lock()

    def url(self) -> str:
        q = {
            "model": self.spec["model"],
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

    async def ensure_connected(self):
        from websockets.asyncio.client import connect

        async with self._connect_lock:
            if self.ws is not None and self.ws.state.name == "OPEN":
                return
            t0 = time.perf_counter()
            self.ws = await connect(
                self.url(), additional_headers={"Authorization": f"Token {self.key}"}, max_size=None
            )
            rid = self.ws.response.headers.get("dg-request-id") if self.ws.response else None
            self.log.log(
                "stt_connect",
                provider="deepgram",
                url=self.url(),
                connect_ms=round((time.perf_counter() - t0) * 1000, 1),
                request_id=rid,
            )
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
                    alt = (msg.get("channel") or {}).get("alternatives") or [{}]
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
                    )
                    if self.turn:
                        await self.turn.on_result(msg, alt[0].get("transcript", ""))
                else:
                    self.log.log("dg_stt_event", msg=msg)
        except Exception as e:  # noqa: BLE001
            self.log.error("stt_ws_closed", e, provider="deepgram")
        finally:
            code = getattr(ws, "close_code", None)
            reason = getattr(ws, "close_reason", None)
            self.log.log("stt_ws_end", provider="deepgram", close_code=code, close_reason=reason)
            if self.turn:
                self.turn.finalized.set()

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

    async def send_audio(self, pcm: np.ndarray):
        await self.ensure_connected()
        await self.ws.send(to_pcm16(pcm))
        self.last_send = time.perf_counter()

    def start_turn(self, on_partial: PartialCb) -> "DeepgramTurn":
        self.turn = DeepgramTurn(self, on_partial)
        return self.turn

    async def close(self):
        for t in (self.keepalive, self.reader):
            if t:
                t.cancel()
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
        self.finishing = False
        self.text = ""

    async def feed(self, pcm):
        await self.eng.send_audio(pcm)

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
        try:
            await self.eng.ws.send(json.dumps({"type": "Finalize"}))
            await asyncio.wait_for(self.finalized.wait(), timeout=2.5)
        except TimeoutError:
            self.eng.log.log("stt_finalize_timeout", provider="deepgram")
        self.eng.turn = None
        return " ".join(self.finals).strip() or self.interim

    async def cancel(self):
        self.eng.turn = None


# ================================================================== MLX streaming session (Nemotron)
class MlxSessionSTT:
    def __init__(self, spec: dict, opts: dict, log: EventLog):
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
            engine=self.spec["id"],
            repo=self.spec["repo"],
            fresh=fresh,
            load_ms=round(load_ms),
            warmup_ms=round(warm_ms),
            queue_wait_ms=round(st.wait_ms),
        )

    def _session_kwargs(self):
        kw = {"language": "en-US"}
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
        if self.session is None:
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
        await self.pump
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
            engine=self.eng.spec["id"],
            steps=self.steps,
            step_ms_mean=round(self.step_ms_total / max(1, self.steps), 2),
            queue_wait_ms_max=round(self.wait_ms_max, 1),
            drain_ms=round(st.run_ms, 1),
            drain_wait_ms=round(st.wait_ms, 1),
        )
        return self.text

    async def cancel(self):
        self.pump.cancel()


# ================================================================== MLX re-decode (pseudo-streaming)
class MlxRedecodeSTT:
    def __init__(self, spec: dict, opts: dict, log: EventLog):
        self.spec, self.opts, self.log = spec, opts, log
        self.model = None
        self.interval_ms = int(opts.get("redecode_ms") or spec["options"]["redecode_ms"]["default"])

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
            engine=self.spec["id"],
            repo=self.spec["repo"],
            fresh=fresh,
            load_ms=round(load_ms),
            warmup_ms=round(warm_ms),
            queue_wait_ms=round(st.wait_ms),
        )

    def _decode_with(self, model, audio: np.ndarray) -> str:
        import mlx.core as mx

        res = model.generate(mx.array(audio), **self.spec.get("gen_kwargs", {}))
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
        self.lock = asyncio.Lock()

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
                async with self.lock:
                    text = await self._decode_now("partial")
                if text:
                    self.text = text
                    await self.on_partial(text)
        except asyncio.CancelledError:
            pass

    async def finish(self) -> str:
        self.loop_task.cancel()
        async with self.lock:
            self.text = await self._decode_now("final")
        self.eng.log.log(
            "stt_redecode_stats", engine=self.eng.spec["id"], interval_ms=self.eng.interval_ms, decodes=self.decodes
        )
        return self.text

    async def cancel(self):
        self.loop_task.cancel()


def make_stt(spec: dict, opts: dict, keys: dict, log: EventLog) -> STTEngine:
    if spec["kind"] == "deepgram":
        return DeepgramSTT(spec, opts, keys["DEEPGRAM_API_KEY"], log)
    if spec["kind"] == "mlx_session":
        return MlxSessionSTT(spec, opts, log)
    if spec["kind"] == "mlx_redecode":
        return MlxRedecodeSTT(spec, opts, log)
    raise ValueError(spec["kind"])

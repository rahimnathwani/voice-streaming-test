"""Text-to-speech engines behind one streaming interface.

A TTSStream lives for one assistant response: the session pushes text segments as the LLM
produces them, and reads (segment_index, float32 audio @ 24 kHz) chunks back as they are made.
"""

import asyncio
import json
import time
from abc import ABC, abstractmethod
from typing import Protocol
from urllib.parse import urlencode

import numpy as np

from . import deepgram, mlxworker
from .audio import OUT_SR, from_pcm16
from .catalog import TTSEngineSpec
from .eventlog import EventLog

_MODEL_CACHE: dict[str, object] = {}


def _load_mlx_tts(repo: str):
    from mlx_audio.tts import load

    return mlxworker.load_exclusive(_MODEL_CACHE, repo, load)


def _next_audio(gen):
    """Advance a TTS generator on the MLX thread and materialize its audio there
    (MLX arrays can't be evaluated from another thread)."""
    res = next(gen, None)
    if res is None:
        return None
    audio = np.array(res.audio, dtype=np.float32).reshape(-1)
    if res.sample_rate != OUT_SR:
        from mlx_audio.stt.utils import resample_audio

        audio = resample_audio(audio, res.sample_rate, OUT_SR).astype(np.float32)
    return audio


class TTSEngine(Protocol):
    async def load(self) -> None: ...  # connect or load + warm up the model
    def open(self, turn: int) -> "TTSStream": ...
    async def close(self) -> None: ...


class TTSStream(ABC):
    """One reply: segments in via push()/end(), (seg_idx, audio) out via chunks()."""

    def __init__(self, log: EventLog, turn: int):
        self.log, self.turn = log, turn
        self.out: asyncio.Queue = asyncio.Queue()
        self.cancelled = False
        self.error: BaseException | None = None  # set when the stream ended because synthesis failed

    @abstractmethod
    def push(self, idx: int, text: str): ...

    @abstractmethod
    def end(self): ...  # no more segments will be pushed

    async def chunks(self):
        while True:
            item = await self.out.get()
            if item is None:
                return
            yield item

    def fail(self, e: BaseException):
        """End the stream early because synthesis failed; the session reads `error`."""
        if self.error is None:
            self.error = e
        self.out.put_nowait(None)

    async def cancel(self):
        self.cancelled = True
        self.out.put_nowait(None)


# ================================================================== local MLX engines
class LocalTTS:
    def __init__(self, spec: TTSEngineSpec, voice: str, opts: dict, log: EventLog):
        self.spec, self.voice, self.opts, self.log = spec, voice, opts, log
        self.model = None

    async def load(self):
        assert self.spec.repo is not None
        repo = self.spec.repo

        def _load():
            t0 = time.perf_counter()
            m, fresh = _load_mlx_tts(repo)
            load_ms = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
            # several lengths, so first-call kernel compilation for common shapes happens now
            for text in (
                "Hi!",
                "Sure, I can help with that.",
                "Hello, this is a slightly longer warm up sentence for the speech model.",
            ):
                for _ in self._generate(m, text):
                    pass
            return m, fresh, load_ms, (time.perf_counter() - t1) * 1000

        (self.model, fresh, load_ms, warm_ms), st = await mlxworker.run(_load)
        self.log.log(
            "model_load",
            kind="tts",
            engine=self.spec.id,
            repo=repo,
            voice=self.voice,
            fresh=fresh,
            load_ms=round(load_ms),
            warmup_ms=round(warm_ms),
            queue_wait_ms=round(st.wait_ms),
        )

    def _generate(self, model, text: str):
        kind = self.spec.kind
        if kind == "kokoro":
            lang_code = "b" if self.voice.startswith(("bf_", "bm_")) else "a"
            return model.generate(text, voice=self.voice, speed=1.0, lang_code=lang_code, split_pattern=r"\n+")
        if kind == "qwen3":
            interval = float(self.opts.get("streaming_interval") or self.spec.default_option("streaming_interval"))
            return model.generate(text, voice=self.voice, lang_code="english", stream=True, streaming_interval=interval)
        raise ValueError(kind)

    def open(self, turn: int) -> "LocalTTSStream":
        return LocalTTSStream(self, turn)

    async def close(self):
        pass


class LocalTTSStream(TTSStream):
    def __init__(self, eng: LocalTTS, turn: int):
        super().__init__(eng.log, turn)
        self.eng = eng
        self.segs: asyncio.Queue = asyncio.Queue()
        self.task = asyncio.create_task(self._run())

    def push(self, idx, text):
        self.segs.put_nowait((idx, text))

    def end(self):
        self.segs.put_nowait(None)

    async def _run(self):
        try:
            while not self.cancelled:
                item = await self.segs.get()
                if item is None:
                    break
                idx, text = item
                t_submit = time.perf_counter()
                gen, _ = await mlxworker.run(self.eng._generate, self.eng.model, text)
                n_chunks, samples, run_ms, wait_ms_max, first_ms = 0, 0, 0.0, 0.0, None
                while not self.cancelled:
                    audio, st = await mlxworker.run(_next_audio, gen)
                    run_ms += st.run_ms
                    wait_ms_max = max(wait_ms_max, st.wait_ms)
                    if audio is None:
                        break
                    if first_ms is None:
                        first_ms = (time.perf_counter() - t_submit) * 1000
                        self.log.log("tts_first_audio", turn=self.turn, seg=idx, ms_since_submit=round(first_ms, 1))
                    n_chunks += 1
                    samples += len(audio)
                    self.out.put_nowait((idx, audio))
                if self.cancelled:
                    await mlxworker.run(gen.close)
                audio_ms = samples / OUT_SR * 1000
                self.log.log(
                    "tts_segment_done",
                    turn=self.turn,
                    seg=idx,
                    engine=self.eng.spec.id,
                    voice=self.eng.voice,
                    chars=len(text),
                    chunks=n_chunks,
                    audio_ms=round(audio_ms),
                    gen_run_ms=round(run_ms),
                    first_audio_ms=round(first_ms, 1) if first_ms is not None else None,
                    total_ms=round((time.perf_counter() - t_submit) * 1000),
                    rtf=round(run_ms / audio_ms, 3) if audio_ms else None,
                    queue_wait_ms_max=round(wait_ms_max, 1),
                    cancelled=self.cancelled,
                )
        except Exception as e:  # noqa: BLE001
            self.log.error("tts_error", e, turn=self.turn, engine=self.eng.spec.id)
            self.fail(e)
        else:
            self.out.put_nowait(None)

    async def cancel(self):
        self.cancelled = True
        self.segs.put_nowait(None)
        self.out.put_nowait(None)


# ================================================================== Deepgram Aura-2
class DeepgramTTS:
    def __init__(self, spec: TTSEngineSpec, voice: str, api_key: str, log: EventLog):
        self.spec, self.voice, self.key, self.log = spec, voice, api_key, log
        self.ws = None
        self.reader = None
        self.stream: DeepgramTTSStream | None = None
        self.flush_times: list[float] = []
        self._lock = asyncio.Lock()
        self.clearing = False
        self.closed = False

    def url(self):
        return "wss://api.deepgram.com/v1/speak?" + urlencode(
            {"model": self.voice, "encoding": "linear16", "sample_rate": OUT_SR}
        )

    async def load(self):
        await self.ensure_connected()

    async def ensure_connected(self):
        async with self._lock:
            if self.closed:
                raise RuntimeError("Deepgram TTS engine is closed")
            if self.ws is not None and self.ws.state.name == "OPEN":
                return
            if not self.key:
                raise ValueError("DEEPGRAM_API_KEY is not set")
            self.ws = await deepgram.open_socket(self.url(), self.key, self.log, "tts_connect")
            self.clearing = False  # a Clear sent on the old socket will never be answered on this one
            self.reader = asyncio.create_task(self._read(self.ws))

    async def _read(self, ws):
        leftover = b""
        closed_by: BaseException | None = None
        try:
            async for raw in ws:
                s = self.stream
                if isinstance(raw, bytes):
                    if self.clearing or s is None or s.cancelled:
                        continue
                    data = leftover + raw
                    if len(data) % 2:
                        leftover, data = data[-1:], data[:-1]
                    else:
                        leftover = b""
                    audio = from_pcm16(data)
                    s.on_audio(audio)
                    continue
                msg = json.loads(raw)
                typ = msg.get("type")
                self.log.log("dg_tts_event", msg=msg)
                if typ == "Flushed" and s is not None and not self.clearing:
                    s.on_flushed()
                elif typ == "Cleared":
                    self.clearing = False
                elif typ == "Warning":
                    self.log.log("tts_warning", provider="deepgram", msg=msg)
        except Exception as e:  # noqa: BLE001
            self.log.error("tts_ws_closed", e, provider="deepgram")
            closed_by = e
        finally:
            self.log.log(
                "tts_ws_end",
                provider="deepgram",
                close_code=getattr(ws, "close_code", None),
                close_reason=getattr(ws, "close_reason", None),
            )
            s = self.stream
            # Fail the reply only if it used this socket: segments sent on it will never be
            # flushed. An old socket finishing its close must not fail a reply that streams
            # entirely on its replacement.
            if s is not None and not s.cancelled and not s.done_sent and ws in s.sockets:
                # mid-reply: the rest of it will never arrive
                s.fail(closed_by or ConnectionError(f"Deepgram TTS socket closed ({getattr(ws, 'close_code', None)})"))

    async def send(self, obj: dict):
        await self.ensure_connected()
        ws = self.ws
        if obj.get("type") == "Flush":
            now = time.perf_counter()
            self.flush_times = [t for t in self.flush_times if now - t < 60] + [now]
            if len(self.flush_times) > 18:
                self.log.log("tts_flush_rate_high", flushes_last_60s=len(self.flush_times))
        await ws.send(json.dumps(obj))
        return ws

    def open(self, turn: int) -> "DeepgramTTSStream":
        self.stream = DeepgramTTSStream(self, turn)
        return self.stream

    async def close(self):
        self.closed = True
        if self.reader is not None:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
        if self.ws is not None:
            try:
                await self.ws.send(json.dumps({"type": "Close"}))
                await self.ws.close()
            except Exception:  # noqa: BLE001
                pass


class DeepgramTTSStream(TTSStream):
    def __init__(self, eng: DeepgramTTS, turn: int):
        super().__init__(eng.log, turn)
        self.eng = eng
        self.pushed: list[tuple[int, str, float]] = []  # (idx, text, submit_time)
        self.flushed = 0
        self.ended = False
        self.done_sent = False
        self.first_audio_logged: set[int] = set()
        self.seg_samples: dict[int, int] = {}
        self.sendq: asyncio.Queue = asyncio.Queue()
        self.sockets: set = set()  # every socket a segment of this reply was sent on
        self.sender = asyncio.create_task(self._send_loop())

    async def _send_loop(self):
        try:
            while True:
                item = await self.sendq.get()
                if item is None:
                    return
                idx, text = item
                self.pushed.append((idx, text, time.perf_counter()))
                ws = await self.eng.send({"type": "Speak", "text": text})
                self.sockets.add(ws)
                ws = await self.eng.send({"type": "Flush"})
                self.sockets.add(ws)
        except Exception as e:  # noqa: BLE001
            self.log.error("tts_error", e, turn=self.turn, engine="deepgram-aura-2")
            self.fail(e)

    def push(self, idx, text):
        self.sendq.put_nowait((idx, text))

    def end(self):
        self.ended = True
        self.sendq.put_nowait(None)
        self.sender.add_done_callback(lambda _: self._maybe_done())

    def _current(self):
        return self.pushed[self.flushed] if self.flushed < len(self.pushed) else None

    def on_audio(self, audio: np.ndarray):
        cur = self._current()
        if cur is None:
            return
        idx, _, t_sub = cur
        if idx not in self.first_audio_logged:
            self.first_audio_logged.add(idx)
            self.log.log(
                "tts_first_audio",
                turn=self.turn,
                seg=idx,
                ms_since_submit=round((time.perf_counter() - t_sub) * 1000, 1),
            )
        self.seg_samples[idx] = self.seg_samples.get(idx, 0) + len(audio)
        self.out.put_nowait((idx, audio))

    def on_flushed(self):
        cur = self._current()
        if cur is not None:
            idx, text, t_sub = cur
            n = self.seg_samples.get(idx, 0)
            self.log.log(
                "tts_segment_done",
                turn=self.turn,
                seg=idx,
                engine="deepgram-aura-2",
                voice=self.eng.voice,
                chars=len(text),
                audio_ms=round(n / OUT_SR * 1000),
                total_ms=round((time.perf_counter() - t_sub) * 1000),
            )
        self.flushed += 1
        self._maybe_done()

    def _maybe_done(self):
        """End of stream once every pushed segment has been sent and flushed."""
        if not self.ended or self.done_sent:
            return
        if not self.sender.done():
            return  # called again from the sender's done callback (set in end())
        if self.flushed >= len(self.pushed):
            self.done_sent = True
            self.out.put_nowait(None)

    async def cancel(self):
        if self.cancelled:
            return
        self.cancelled = True
        self.sender.cancel()
        await asyncio.gather(self.sender, return_exceptions=True)
        if self.sockets and getattr(getattr(self.eng.ws, "state", None), "name", None) == "OPEN":
            self.eng.clearing = True
            try:
                await self.eng.send({"type": "Clear"})
            except Exception as e:  # noqa: BLE001
                self.log.error("tts_clear_error", e)
                self.eng.clearing = False
        self.out.put_nowait(None)


def make_tts(spec: TTSEngineSpec, voice: str, opts: dict, keys: dict, log: EventLog) -> TTSEngine:
    if spec.kind == "deepgram":
        return DeepgramTTS(spec, voice, keys["DEEPGRAM_API_KEY"], log)
    return LocalTTS(spec, voice, opts, log)

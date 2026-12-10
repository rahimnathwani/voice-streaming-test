"""One browser connection = one Session: mic in -> turn-taking -> STT -> Claude -> TTS -> speaker.

Conversation rules:
  * A user turn opens when VAD sees >= min_speech_ms of speech; STT gets pre-roll audio too.
  * On each pause >= pause_ms, Smart Turn decides if the turn is over; max_silence_ms forces it.
  * If the user starts talking again before any reply audio has played, the pending reply is
    cancelled and the new speech is appended to the same user message ("turn resumed").
  * If reply audio has started playing, new speech (stricter VAD) interrupts it; the assistant
    message keeps only the text that was actually played, ending with '…'.
"""

import asyncio
import json
import os
import resource
import struct
import time
import uuid
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from fastapi import WebSocket

from . import catalog, gcmon, mlxworker
from .audio import MIC_SR, OUT_SR, from_pcm16, to_pcm16
from .eventlog import EventLog, environment_info
from .llm import DEFAULT_SYSTEM, Claude, build_params
from .segmenter import Segmenter
from .stt import STTEngine, STTTurn, make_stt
from .tts import TTSEngine, TTSStream, make_tts
from .turn import FRAME, FRAME_MS, SileroOnnx, SmartTurnOnnx, TurnParams, VadTracker

AUDIO_KIND_TTS = 1  # first byte of every binary frame sent to the browser
# Talking over the last ~0.3 s of a finished reply (usually trailing silence) is not an interruption.
FULLY_HEARD_TAIL_S = 0.3

# Process-wide Smart Turn model (stateless). Silero VAD is per session (recurrent state).
_SMART: SmartTurnOnnx | None = None


async def load_shared_models(log: EventLog | None = None):
    global _SMART
    if _SMART is None:
        t0 = time.perf_counter()
        _SMART = await asyncio.to_thread(SmartTurnOnnx)
        SileroOnnx.load_session()
        if log:
            log.log(
                "model_load",
                kind="turn_taking",
                repo=[SmartTurnOnnx.REPO, SileroOnnx.REPO],
                load_ms=round((time.perf_counter() - t0) * 1000),
            )


@dataclass
class UserTurn:
    n: int
    stt: STTTurn | None
    started_perf: float
    speech_start_sample: int
    audio: list = field(default_factory=list)
    silence_ms: float = 0.0
    smart_checked: bool = False
    last_voiced_perf: float = 0.0  # arrival time of the last voiced frame
    last_voiced_sample: int = 0
    smart_calls: list = field(default_factory=list)
    partials: int = 0
    first_partial_perf: float | None = None
    feed_failed: bool = False


@dataclass
class Response:
    n: int
    user_text: str
    marks: dict = field(default_factory=dict)  # perf_counter timestamps
    task: asyncio.Task | None = None
    tts_stream: TTSStream | None = None
    text: str = ""
    thinking: str = ""
    segments: list = field(default_factory=list)  # [(idx, text)]
    seg_start: dict = field(default_factory=dict)  # idx -> first sample offset in reply audio
    samples_sent: int = 0
    audio: list = field(default_factory=list)
    audible: bool = False
    generation_done: bool = False
    finalized: bool = False
    stopping: bool = False  # interrupt/cancel running in the background
    stopped_fut: asyncio.Future | None = None
    llm_result: dict | None = None
    underruns: list = field(default_factory=list)
    drain_timer: asyncio.Task | None = None
    drained_early: int | None = None  # playback_drained arrived before generation_done was set


class Session:
    def __init__(self, ws: WebSocket, keys: dict):
        self.ws = ws
        self.keys = keys
        self.sid = uuid.uuid4().hex[:8]
        self.log = EventLog(self.sid)
        gcmon.watch(self.log)
        self.send_lock = asyncio.Lock()
        self.cfg: dict | None = None
        self.params = TurnParams()
        self.stt: STTEngine | None = None
        self.stt_key = None
        self.tts: TTSEngine | None = None
        self.tts_key = None
        self.claude = Claude()
        self.messages: list[dict] = []
        self.audio_q: asyncio.Queue = asyncio.Queue()
        self.running = False
        self.turn_n = 0
        self.user_turn: UserTurn | None = None
        self.response: Response | None = None
        self.tracker = VadTracker(self.params)
        self.vad: SileroOnnx | None = None
        self.ring: deque = deque(maxlen=64)  # (frame, arrival_perf, end_sample) ~2 s
        self.vad_buf = np.zeros(0, np.float32)
        self.vad_buf_start = 0  # mic sample index of vad_buf[0]
        self.arrivals: deque = deque(maxlen=400)  # (end_sample, perf) per received mic message
        self.audio_task: asyncio.Task | None = None
        self.sysmon_task: asyncio.Task | None = None
        self.warned_no_stt = False
        self.finishing: set[asyncio.Task] = set()
        self.cleanup: asyncio.Task | None = None  # background interrupt/cancel of the previous reply
        self.state = "idle"
        self.config_lock = asyncio.Lock()
        self.log.log("session_start", env=environment_info(), catalog=catalog.public_catalog())

    # ------------------------------------------------------------------ io helpers
    # Sends never raise: a closed socket ends the session through the receive loop in server.py,
    # and the audio/response tasks must not die halfway because the browser went away first.
    async def send(self, obj: dict):
        async with self.send_lock:
            try:
                await self.ws.send_text(json.dumps(obj))
            except Exception:  # noqa: BLE001
                pass

    async def send_audio(self, turn: int, audio: np.ndarray):
        async with self.send_lock:
            try:
                await self.ws.send_bytes(struct.pack("<BI", AUDIO_KIND_TTS, turn) + to_pcm16(audio))
            except Exception:  # noqa: BLE001
                pass

    async def set_state(self, state: str):
        if state != self.state:
            self.state = state
            self.log.log("state", state=state)
            await self.send({"type": "state", "state": state})

    # ------------------------------------------------------------------ config
    async def apply_config(self, cfg: dict):
        async with self.config_lock:
            self.log.log("config", config=cfg)
            llm = cfg.get("llm") or {}
            model = llm.get("model")
            reasoning = llm.get("reasoning")
            if model not in catalog.LLM_BY_ID:
                return await self.send({"type": "error", "message": "Choose a Claude model."})
            if reasoning not in catalog.LLM_BY_ID[model]["reasoning"]:
                return await self.send({"type": "error", "message": f"Choose a reasoning level valid for {model}."})
            self.params = TurnParams.from_dict(cfg.get("turn") or {})
            self.tracker.params = self.params
            self.cfg = cfg
            await self.send({"type": "config_ok"})

            stt_cfg = cfg.get("stt") or {}
            spec = catalog.STT_BY_ID.get(stt_cfg.get("id"))
            key = json.dumps([stt_cfg.get("id"), stt_cfg.get("options")], sort_keys=True)
            if spec and key != self.stt_key:
                await self._swap(
                    "stt", spec, key, lambda: make_stt(spec, stt_cfg.get("options") or {}, self.keys, self.log)
                )

            tts_cfg = cfg.get("tts") or {}
            spec = catalog.TTS_BY_ID.get(tts_cfg.get("id"))
            key = json.dumps([tts_cfg.get("id"), tts_cfg.get("voice"), tts_cfg.get("options")], sort_keys=True)
            if spec and key != self.tts_key:
                voice = tts_cfg.get("voice") or spec["voices"][0][0]
                opts = tts_cfg.get("options") or {}
                await self._swap("tts", spec, key, lambda: make_tts(spec, voice, opts, self.keys, self.log))

    async def _swap(self, kind: str, spec: dict, key: str, make):
        """Replace the STT or TTS engine. The old one is closed first, so a failed load leaves none."""
        status = {"type": "model_status", "kind": kind, "id": spec["id"]}
        await self.send({**status, "status": "loading"})
        t0 = time.perf_counter()
        old = getattr(self, kind)
        setattr(self, kind, None)
        setattr(self, f"{kind}_key", None)
        if old:
            await old.close()
        try:
            eng = make()
            await eng.load()
        except Exception as e:  # noqa: BLE001
            self.log.error("model_load_error", e, kind=kind, engine=spec["id"])
            await self.send({**status, "status": "error", "message": repr(e)})
            return
        setattr(self, kind, eng)
        setattr(self, f"{kind}_key", key)
        gcmon.freeze(self.log, f"{kind} {spec['id']}")
        await self.send({**status, "status": "ready", "ms": round((time.perf_counter() - t0) * 1000)})

    # ------------------------------------------------------------------ lifecycle
    async def start(self):
        if self.running:
            return
        await load_shared_models(self.log)
        self.vad = SileroOnnx()
        self.tracker = VadTracker(self.params)
        self.audio_q = asyncio.Queue()  # drop audio that arrived while stopped
        self.vad_buf = np.zeros(0, np.float32)
        self.running = True
        self.audio_task = asyncio.create_task(self._audio_loop())
        self.sysmon_task = asyncio.create_task(self._sysmon())
        self.log.log("listening_start")
        await self.set_state("listening")

    async def stop(self):
        was_running, self.running = self.running, False
        if self.audio_task:
            self.audio_task.cancel()
        if self.sysmon_task:
            self.sysmon_task.cancel()
        for t in list(self.finishing):  # a turn still being transcribed must not start a reply
            t.cancel()
        await asyncio.gather(*self.finishing, return_exceptions=True)
        if self.cleanup is not None:  # an interrupted reply's heard text still goes into history
            await asyncio.gather(self.cleanup, return_exceptions=True)
        await self._cancel_response("stopped")
        if self.user_turn:
            await self.user_turn.stt.cancel()
            self.user_turn = None
        if was_running:
            self.log.log("listening_stop")
        await self.set_state("idle")

    async def reset_conversation(self):
        await self._cancel_response("reset")
        self.messages = []
        self.log.log("conversation_reset")
        await self.send({"type": "conversation_reset"})

    async def close(self):
        await self.stop()
        for eng in (self.stt, self.tts):
            if eng:
                try:
                    await eng.close()
                except Exception:  # noqa: BLE001
                    pass
        self.log.log("session_end")
        await asyncio.to_thread(self.log.close)

    # ------------------------------------------------------------------ mic path
    def on_mic(self, data: bytes):
        start = self.log.mic_samples  # index of this packet's first sample in mic.wav
        pcm16 = np.frombuffer(data, dtype="<i2")
        self.log.mic_write(pcm16)
        self.arrivals.append((self.log.mic_samples, time.perf_counter()))
        if self.running:
            self.audio_q.put_nowait((start, from_pcm16(data)))

    async def _sysmon(self, every_s: float = 5.0):
        """Machine-level context for stalls: this process's major page faults (memory swapped or
        compressed away and paged back in stalls every thread), system swap-ins, load average."""

        async def vm():
            try:
                p = await asyncio.create_subprocess_exec("vm_stat", stdout=asyncio.subprocess.PIPE)
                out = (await p.communicate())[0].decode()
                vals = {
                    ln.split(":")[0].strip(): int(ln.split(":")[1].strip().rstrip("."))
                    for ln in out.splitlines()[1:]
                    if ":" in ln
                }
                return vals.get("Swapins", 0), vals.get("Pages stored in compressor", 0)
            except Exception:  # noqa: BLE001
                return None, None

        prev_flt = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
        prev_swapins, _ = await vm()
        try:
            while True:
                await asyncio.sleep(every_s)
                ru = resource.getrusage(resource.RUSAGE_SELF)
                swapins, compressed = await vm()
                self.log.log(
                    "sys_mem",
                    majflt=ru.ru_majflt - prev_flt,
                    swapins=None if swapins is None or prev_swapins is None else swapins - prev_swapins,
                    compressed_mb=compressed and round(compressed * 16384 / 2**20),
                    load1=round(os.getloadavg()[0], 2),
                    maxrss_mb=round(ru.ru_maxrss / 2**20),
                    **mlxworker.memory_mb(),
                )
                prev_flt, prev_swapins = ru.ru_majflt, swapins
        except asyncio.CancelledError:
            pass

    def _arrival_perf(self, sample: int) -> float:
        for end, perf in reversed(self.arrivals):
            if end <= sample:
                return perf
        return self.arrivals[0][1] if self.arrivals else time.perf_counter()

    async def _audio_loop(self):
        try:
            while self.running:
                chunks = [await self.audio_q.get()]
                while not self.audio_q.empty():
                    chunks.append(self.audio_q.get_nowait())
                for start, pcm in chunks:
                    if start != self.vad_buf_start + len(self.vad_buf):
                        # first packet after (re)start: anchor frame positions to mic.wav
                        self.vad_buf, self.vad_buf_start = np.zeros(0, np.float32), start
                    self.vad_buf = np.concatenate([self.vad_buf, pcm])
                n = len(self.vad_buf) // FRAME
                if n == 0:
                    continue
                frames = [self.vad_buf[i * FRAME : (i + 1) * FRAME] for i in range(n)]
                start_sample = self.vad_buf_start
                self.vad_buf = self.vad_buf[n * FRAME :]
                self.vad_buf_start += n * FRAME

                # backlog = how far behind real time the turn-taking path is running
                lag_ms = (time.perf_counter() - self._arrival_perf(start_sample + n * FRAME)) * 1000
                if lag_ms > 100:
                    self.log.log("vad_lag", lag_ms=round(lag_ms), frames=n)
                for i, f in enumerate(frames):
                    end_sample = start_sample + (i + 1) * FRAME
                    await self._on_frame(f, self.vad.prob(f), end_sample)
        except asyncio.CancelledError:
            pass
        except Exception as e:  # noqa: BLE001
            self.log.error("audio_loop_error", e)
            self.running = False  # stop queueing mic audio nobody will read
            await self.send({"type": "error", "message": f"audio loop crashed, press Start again: {e!r}"})
            await self.set_state("idle")

    def _assistant_active(self) -> bool:
        r = self.response
        return r is not None and not r.finalized and not r.stopping

    async def _on_frame(self, frame: np.ndarray, prob: float, end_sample: int):
        arrival = self._arrival_perf(end_sample)
        self.ring.append((frame, arrival, end_sample))
        active = self._assistant_active() and self.user_turn is None
        was_speech = self.tracker.in_speech
        self.tracker.push(prob, strict=active)
        if self.tracker.in_speech != was_speech:
            await self.send({"type": "vad", "speech": self.tracker.in_speech})

        ut = self.user_turn
        if ut is None:
            need = self.params.barge_in_ms if active else self.params.min_speech_ms
            if self.tracker.speech_run_ms >= need:
                await self._open_user_turn(end_sample, active)
            return

        await self._feed(ut, frame)
        if self.tracker.in_speech:
            ut.silence_ms = 0.0
            ut.smart_checked = False
            ut.last_voiced_perf = arrival
            ut.last_voiced_sample = end_sample
            return
        ut.silence_ms += FRAME_MS
        if ut.silence_ms >= self.params.pause_ms and not ut.smart_checked:
            ut.smart_checked = True
            audio = np.concatenate(ut.audio)
            t0 = time.perf_counter()
            prob_done = await asyncio.to_thread(_SMART.predict, audio)
            call = {
                "silence_ms": round(ut.silence_ms),
                "p": round(prob_done, 4),
                "run_ms": round((time.perf_counter() - t0) * 1000, 1),
                "audio_ms": round(len(audio) / MIC_SR * 1000),
            }
            ut.smart_calls.append(call)
            self.log.log("smart_turn", turn=ut.n, **call)
            if prob_done >= self.params.smart_turn_threshold:
                await self._close_user_turn("smart_turn")
        elif ut.silence_ms >= self.params.max_silence_ms:
            await self._close_user_turn("max_silence")

    async def _open_user_turn(self, end_sample: int, assistant_active: bool):
        if self.stt is None:
            if not self.warned_no_stt:
                self.warned_no_stt = True
                await self.send({"type": "error", "message": "Speech-to-text engine not ready yet."})
            return
        self.warned_no_stt = False
        r = self.response
        if assistant_active and r is not None:
            # in the background: the mic/VAD loop must never wait on stopping the old reply
            r.stopping = True
            self._start_cleanup(self._interrupt(r) if r.audible else self._cancel_response("turn_resumed"), r.n)
        self.turn_n += 1
        self.log.turn = self.turn_n
        speech_run = self.tracker.speech_run_ms
        onset_sample = end_sample - int(speech_run / 1000 * MIC_SR)
        pre = int(self.params.preroll_ms / 1000 * MIC_SR)
        frames = [f for f, _, es in self.ring if es > onset_sample - pre]
        ut = UserTurn(
            n=self.turn_n,
            stt=None,
            started_perf=time.perf_counter(),
            speech_start_sample=onset_sample,
            last_voiced_perf=time.perf_counter(),
            last_voiced_sample=end_sample,
        )

        async def on_partial(text: str, ut=ut):
            ut.partials += 1
            if ut.first_partial_perf is None:
                ut.first_partial_perf = time.perf_counter()
            self.log.log(
                "stt_partial",
                turn=ut.n,
                text=text,
                ms_since_turn_open=round((time.perf_counter() - ut.started_perf) * 1000),
            )
            await self.send({"type": "stt_partial", "turn": ut.n, "text": text})

        ut.stt = self.stt.start_turn(on_partial)
        self.user_turn = ut
        self.log.log(
            "user_turn_open",
            turn=ut.n,
            mic_sample_onset=onset_sample,
            mic_sample_confirm=end_sample,
            speech_run_ms=round(speech_run),
            preroll_frames=len(frames),
            interrupted_assistant=assistant_active and r is not None and r.audible,
            resumed=assistant_active and r is not None and not r.audible,
            stt=self.cfg["stt"] if self.cfg else None,
        )
        await self.set_state("user_speaking")
        await self.send({"type": "user_turn_open", "turn": ut.n})
        for f in frames:
            await self._feed(ut, f)

    async def _feed(self, ut: UserTurn, frame: np.ndarray):
        """STT errors (e.g. a dropped Deepgram socket) cost this turn's transcript, never turn-taking."""
        ut.audio.append(frame)
        if ut.feed_failed:
            return
        try:
            await ut.stt.feed(frame)
        except Exception as e:  # noqa: BLE001
            ut.feed_failed = True
            self.log.error("stt_feed_error", e, turn=ut.n)
            await self.send({"type": "error", "message": f"Speech-to-text failed for this turn: {e!r}"})

    def _start_cleanup(self, coro, turn: int):
        prev = self.cleanup
        t0 = time.perf_counter()

        async def run():
            if prev is not None:
                await asyncio.gather(prev, return_exceptions=True)
            try:
                await coro
            except Exception as e:  # noqa: BLE001
                self.log.error("cleanup_error", e, turn=turn)
            self.log.log("cleanup_done", turn=turn, ms=round((time.perf_counter() - t0) * 1000))

        self.cleanup = asyncio.create_task(run())

    async def _close_user_turn(self, reason: str):
        ut = self.user_turn
        self.user_turn = None
        t_close = time.perf_counter()
        self.log.log(
            "user_turn_close",
            turn=ut.n,
            reason=reason,
            silence_ms=round(ut.silence_ms),
            mic_sample_last_voiced=ut.last_voiced_sample,
            endpoint_delay_ms=round((t_close - ut.last_voiced_perf) * 1000),
            smart_calls=ut.smart_calls,
        )
        task = asyncio.create_task(self._finish_user_turn(ut, reason, t_close))
        self.finishing.add(task)
        task.add_done_callback(self.finishing.discard)

    async def _finish_user_turn(self, ut: UserTurn, reason: str, t_close: float):
        try:
            await self.set_state("transcribing")
            text = (await ut.stt.finish()).strip()
            t_final = time.perf_counter()
            audio = np.concatenate(ut.audio) if ut.audio else np.zeros(0, np.float32)
            wav = self.log.save_wav(f"turn_{ut.n:03d}_user.wav", audio, MIC_SR)
            self.log.log(
                "stt_final",
                turn=ut.n,
                text=text,
                engine=self.cfg["stt"]["id"],
                finalize_ms=round((t_final - t_close) * 1000),
                audio_ms=round(len(audio) / MIC_SR * 1000),
                first_partial_ms=ut.first_partial_perf and round((ut.first_partial_perf - ut.started_perf) * 1000),
                partials=ut.partials,
                wav=wav,
            )
            await self.send(
                {"type": "stt_final", "turn": ut.n, "text": text, "finalize_ms": round((t_final - t_close) * 1000)}
            )
            if self.cleanup is not None:
                # the interrupted reply's heard text must land in history before this user message
                await asyncio.gather(self.cleanup, return_exceptions=True)
            if not text:
                self.log.log("empty_turn", turn=ut.n)
                await self._reply_if_waiting(ut, t_close, t_final)
                return
            if self.messages and self.messages[-1]["role"] == "user":
                self.messages[-1]["content"] += " " + text
                merged = True
            else:
                self.messages.append({"role": "user", "content": text})
                merged = False
            self.log.log("user_message", turn=ut.n, merged_into_previous=merged, content=self.messages[-1]["content"])
            if self.user_turn is not None:
                # user already speaking again: their next turn will merge and trigger the reply
                return
            await self._start_response(ut, t_close, t_final)
        except Exception as e:  # noqa: BLE001
            self.log.error("finish_turn_error", e, turn=ut.n)
            await self.send({"type": "error", "message": f"STT failed: {e!r}"})
            await self._reply_if_waiting(ut, t_close, time.perf_counter())

    async def _reply_if_waiting(self, ut: UserTurn, t_close: float, t_final: float):
        """After a turn that added nothing (noise, STT error): an earlier turn may have deferred its
        reply to this one, so answer the pending user message now if nothing else will."""
        if self.user_turn is not None or self._assistant_active():
            return
        if self.messages and self.messages[-1]["role"] == "user":
            await self._start_response(ut, t_close, t_final)
        else:
            await self.set_state("listening")

    # ------------------------------------------------------------------ response path
    async def _start_response(self, ut: UserTurn, t_close: float, t_final: float):
        if not self.running:
            return
        if self.tts is None:
            await self.send({"type": "error", "message": "Text-to-speech engine not ready yet."})
            return
        await self._cancel_response("superseded")
        r = Response(n=ut.n, user_text=self.messages[-1]["content"])
        r.marks.update({"last_voiced": ut.last_voiced_perf, "turn_close": t_close, "stt_final": t_final})
        self.response = r
        r.task = asyncio.create_task(self._run_response(r))

    async def _run_response(self, r: Response):
        llm_cfg = self.cfg["llm"]
        params = build_params(
            llm_cfg["model"],
            llm_cfg["reasoning"],
            bool(llm_cfg.get("show_thinking")),
            self.cfg.get("system_prompt") or DEFAULT_SYSTEM,
            [dict(m) for m in self.messages],
        )
        self.log.log(
            "llm_request",
            turn=r.n,
            params=params,
            tts=self.cfg["tts"],
            show_thinking=bool(llm_cfg.get("show_thinking")),
        )
        await self.set_state("thinking")
        await self.send(
            {"type": "assistant_start", "turn": r.n, "model": llm_cfg["model"], "reasoning": llm_cfg["reasoning"]}
        )
        tts_stream = self.tts.open(r.n)
        r.tts_stream = tts_stream
        seg = Segmenter()

        def push(segs):
            for s in segs:
                idx = len(r.segments)
                r.segments.append((idx, s))
                if idx == 0:
                    r.marks["first_segment"] = time.perf_counter()
                self.log.log(
                    "tts_segment_submit",
                    turn=r.n,
                    seg=idx,
                    text=s,
                    ms_since_request=round((time.perf_counter() - r.marks["request"]) * 1000),
                )
                tts_stream.push(idx, s)

        async def on_thinking(d: str):
            r.thinking += d
            await self.send({"type": "llm_thinking", "turn": r.n, "delta": d})

        async def on_text(d: str):
            r.text += d
            await self.send({"type": "llm_text", "turn": r.n, "delta": d})
            push(seg.push(d))

        async def llm_side():
            try:
                r.llm_result = await self.claude.stream(params, on_thinking, on_text, r.marks)
                push(seg.flush())
                res = r.llm_result
                self.log.log(
                    "llm_done",
                    turn=r.n,
                    request_id=res["request_id"],
                    stop_reason=res["stop_reason"],
                    usage=res["usage"],
                    block_types=res["block_types"],
                    text=r.text,
                    thinking=r.thinking,
                    message=res["message"],
                    ttft_ms=_ms(r.marks, "request", "first_text"),
                    first_thinking_ms=_ms(r.marks, "request", "first_thinking"),
                    headers_ms=_ms(r.marks, "request", "headers"),
                    total_ms=_ms(r.marks, "request", "done"),
                )
                await self.send(
                    {"type": "llm_done", "turn": r.n, "stop_reason": res["stop_reason"], "usage": res["usage"]}
                )
                if res["stop_reason"] == "refusal":
                    await self.send({"type": "error", "message": "Claude declined this request (stop_reason=refusal)."})
            except asyncio.CancelledError:
                self.log.log(
                    "llm_cancelled", turn=r.n, text_so_far=r.text, ms_since_request=_ms(r.marks, "request", None)
                )
                raise
            except Exception as e:  # noqa: BLE001
                self.log.error("llm_error", e, turn=r.n, request_id=r.marks.get("request_id"))
                await self.send({"type": "error", "message": f"Claude error: {e}"})
            finally:
                tts_stream.end()

        async def audio_side():
            await self.send({"type": "tts_start", "turn": r.n, "sample_rate": OUT_SR})
            async for idx, audio in tts_stream.chunks():
                if idx not in r.seg_start:
                    r.seg_start[idx] = r.samples_sent
                if "first_audio" not in r.marks:
                    r.marks["first_audio"] = time.perf_counter()
                    await self.set_state("speaking")
                await self.send_audio(r.n, audio)
                r.audio.append(audio)
                r.samples_sent += len(audio)
            r.marks["tts_done"] = time.perf_counter()
            await self.send({"type": "tts_end", "turn": r.n, "total_samples": r.samples_sent})

        llm_task = asyncio.create_task(llm_side())
        audio_task = asyncio.create_task(audio_side())
        try:
            await asyncio.gather(llm_task, audio_task)
            r.generation_done = True
            self.log.log(
                "response_generated",
                turn=r.n,
                samples=r.samples_sent,
                audio_ms=round(r.samples_sent / OUT_SR * 1000),
                segments=len(r.segments),
            )
            if r.samples_sent == 0:
                await self._finalize_response(r, "", "no_audio")  # nothing was spoken: keep it out of history
            elif r.drained_early is not None:
                await self._finalize_response(r, r.text.strip(), "completed", r.drained_early)
            else:
                # playback may still be running in the browser; finalize on 'playback_drained'
                remaining = r.samples_sent / OUT_SR - (
                    time.perf_counter() - r.marks.get("playback_started", time.perf_counter())
                )
                r.drain_timer = asyncio.create_task(self._drain_watchdog(r, max(0.0, remaining) + 3.0))
        except asyncio.CancelledError:
            llm_task.cancel()
            audio_task.cancel()
            await tts_stream.cancel()
            await asyncio.gather(llm_task, audio_task, return_exceptions=True)
            raise

    async def _drain_watchdog(self, r: Response, delay: float):
        await asyncio.sleep(delay)
        if not r.finalized:
            self.log.log("drain_watchdog_fired", turn=r.n)
            # the audio was sent and its playing time has passed; only the browser's ack went missing
            await self._finalize_response(r, r.text.strip(), "drain_timeout")

    async def _finalize_response(
        self, r: Response, assistant_text: str, outcome: str, played_samples: int | None = None
    ):
        if r.finalized:
            return
        r.finalized = True
        if r.drain_timer and r.drain_timer is not asyncio.current_task():
            r.drain_timer.cancel()
        if assistant_text and self.messages and self.messages[-1]["role"] == "user":
            self.messages.append({"role": "assistant", "content": assistant_text})
        wav = self.log.save_wav(f"turn_{r.n:03d}_tts.wav", np.concatenate(r.audio) if r.audio else None, OUT_SR)
        m = r.marks
        metrics = {
            "endpoint_ms": _ms(m, "last_voiced", "turn_close"),
            "stt_finalize_ms": _ms(m, "turn_close", "stt_final"),
            "llm_ttft_ms": _ms(m, "request", "first_text"),
            "llm_first_thinking_ms": _ms(m, "request", "first_thinking"),
            "first_segment_ms": _ms(m, "first_text", "first_segment"),
            "tts_first_audio_ms": _ms(m, "first_segment", "first_audio"),
            "playback_start_lag_ms": _ms(m, "first_audio", "playback_started"),
            "voice_to_voice_ms": _ms(m, "last_voiced", "playback_started"),
            "speech_end_to_first_audio_ms": _ms(m, "last_voiced", "first_audio"),
            "llm_total_ms": _ms(m, "request", "done"),
            "reply_audio_ms": round(r.samples_sent / OUT_SR * 1000),
            "underruns": len(r.underruns),
            "underrun_ms": round(sum(u.get("gap_ms") or 0 for u in r.underruns)),
        }
        cfg = self.cfg or {}
        self.log.log(
            "turn_summary",
            turn=r.n,
            outcome=outcome,
            played_samples=played_samples,
            heard_text=assistant_text,
            full_text=r.text,
            metrics=metrics,
            llm=cfg.get("llm"),
            stt=cfg.get("stt"),
            tts=cfg.get("tts"),
            turn_params=cfg.get("turn"),
            usage=(r.llm_result or {}).get("usage"),
            request_id=r.marks.get("request_id"),
            tts_wav=wav,
            underrun_events=r.underruns,
        )
        cfg_label = f"{(cfg.get('llm') or {}).get('model', '').replace('claude-', '')}/{(cfg.get('llm') or {}).get('reasoning')} · {(cfg.get('stt') or {}).get('id')} · {(cfg.get('tts') or {}).get('id')}"
        await self.send(
            {
                "type": "turn_metrics",
                "turn": r.n,
                "outcome": outcome,
                "metrics": metrics,
                "config": cfg_label,
                "heard_text": assistant_text if outcome == "interrupted" else None,
            }
        )
        if self.response is r:
            self.response = None
            if self.user_turn is None:
                await self.set_state("listening")

    async def _cancel_response(self, reason: str):
        r = self.response
        if r is None:
            return
        self.response = None
        if r.task and not r.task.done():
            r.task.cancel()
            await asyncio.gather(r.task, return_exceptions=True)
        if r.drain_timer:
            r.drain_timer.cancel()
        self.log.log("response_cancelled", turn=r.n, reason=reason, audible=r.audible, text_so_far=r.text)
        await self.send({"type": "interrupt", "turn": r.n, "reason": reason})
        if not r.finalized:
            r.finalized = True
            await self.send({"type": "turn_metrics", "turn": r.n, "outcome": reason, "metrics": {}, "heard_text": None})

    async def _interrupt(self, r: Response):
        """Barge-in after reply audio started: stop everything, keep only what was heard."""
        t0 = time.perf_counter()
        generation_done = r.generation_done
        loop = asyncio.get_running_loop()
        r.stopped_fut = loop.create_future()
        if r.task and not r.task.done():
            r.task.cancel()
        await self.send({"type": "interrupt", "turn": r.n, "reason": "barge_in"})
        played = None
        try:
            played = await asyncio.wait_for(r.stopped_fut, timeout=0.6)
        except TimeoutError:
            self.log.log("interrupt_no_ack", turn=r.n)
        if r.task:
            await asyncio.gather(r.task, return_exceptions=True)
        # speaking over the last ~0.3 s (usually trailing silence) of a finished reply isn't an interruption
        fully_heard = (
            generation_done and played is not None and played >= r.samples_sent - int(FULLY_HEARD_TAIL_S * OUT_SR)
        )
        heard = r.text.strip() if fully_heard else heard_text(r.segments, r.seg_start, r.samples_sent, played)
        self.log.log(
            "barge_in",
            turn=r.n,
            played_samples=played,
            played_ms=played and round(played / OUT_SR * 1000),
            total_samples=r.samples_sent,
            fully_heard=fully_heard,
            heard_text=heard,
            full_text=r.text,
            ack_ms=round((time.perf_counter() - t0) * 1000),
        )
        if fully_heard:
            await self._finalize_response(r, heard, "completed", played)
        else:
            await self._finalize_response(r, (heard + "…") if heard else "", "interrupted", played)

    # ------------------------------------------------------------------ client events
    async def on_client_event(self, msg: dict):
        ev = msg.get("event")
        turn = msg.get("turn")
        self.log.log(
            "client_" + str(ev),
            turn=turn if turn is not None else self.turn_n,
            **{k: v for k, v in msg.items() if k not in ("type", "event", "turn")},
        )
        r = self.response
        if r is None or r.n != turn:
            # late events for an already-finalized response are still logged above
            return
        if ev == "playback_started":
            r.audible = True
            r.marks["playback_started"] = time.perf_counter()
        elif ev == "underrun":
            r.underruns.append({k: msg.get(k) for k in ("at_samples", "gap_ms")})
        elif ev == "playback_stopped":
            if r.stopped_fut and not r.stopped_fut.done():
                r.stopped_fut.set_result(int(msg.get("played_samples") or 0))
        elif ev == "playback_drained":
            played = int(msg.get("played_samples") or 0)
            if r.generation_done:
                await self._finalize_response(r, r.text.strip(), "completed", played)
            else:
                r.drained_early = played


def _ms(marks: dict, a: str, b: str | None):
    if a not in marks or (b is not None and b not in marks):
        return None
    end = marks[b] if b is not None else time.perf_counter()
    return round((end - marks[a]) * 1000)


def heard_text(
    segments: list[tuple[int, str]], seg_start: dict[int, int], samples_sent: int, played: int | None
) -> str:
    """The words of a reply the user actually heard before cutting in.

    Segments whose audio finished playing are kept whole; the segment that was playing is cut in
    proportion to how much of its audio played (at least one word). `played` is None when the
    browser never acknowledged the stop: assume everything sent was heard.
    """
    if played is None:
        played = samples_sent
    text_of = dict(segments)
    starts = sorted(seg_start.items())
    words: list[str] = []
    for i, (idx, start) in enumerate(starts):
        if start >= played:
            break
        seg_words = text_of.get(idx, "").split()
        end = starts[i + 1][1] if i + 1 < len(starts) else samples_sent
        if played >= end:
            words += seg_words
        else:
            frac = (played - start) / max(1, end - start)
            words += seg_words[: max(1, round(frac * len(seg_words)))]
    return " ".join(words)

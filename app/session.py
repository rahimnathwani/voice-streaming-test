"""One browser connection = one Session: mic in -> turn-taking -> STT -> Claude -> TTS -> speaker.

Conversation rules:
  * A user turn opens when VAD sees >= min_speech_ms of speech; STT gets pre-roll audio too.
  * On each pause >= pause_ms, Smart Turn decides if the turn is over; max_silence_ms forces it.
  * If the user starts talking again before any reply audio has played, the pending reply is
    cancelled and the new speech is appended to the same user message ("turn resumed").
  * While a reply is pending or playing, opening a turn takes the stricter barge-in VAD settings
    (echo safety). Once reply audio has played, the assistant message keeps only the text that
    was actually heard, ending with '…'; this also applies when the user presses Stop.
"""

import asyncio
import contextlib
import json
import struct
import time
import uuid
from dataclasses import dataclass, field

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from . import catalog, gcmon, sysmon
from .audio import MIC_SR, OUT_SR, to_pcm16
from .eventlog import EventLog, environment_info
from .llm import DEFAULT_SYSTEM, LLMClient, build_params
from .metrics import ms, turn_metrics
from .micframes import Frame, MicFrames
from .segmenter import Segmenter
from .stt import STTEngine, STTTurn, make_stt
from .transcript import heard_text, join_transcripts
from .tts import TTSEngine, TTSStream, make_tts
from .turn import FRAME_MS, SileroOnnx, TurnParams, VadTracker, get_smart_turn, load_shared_models

AUDIO_KIND_TTS = 1  # first byte of every binary frame sent to the browser
# Talking over the last ~0.3 s of a finished reply (usually trailing silence) is not an interruption.
FULLY_HEARD_TAIL_S = 0.3
# what sending to a closed browser WebSocket raises (Starlette/uvicorn)
_GONE = (WebSocketDisconnect, RuntimeError, ConnectionError)


@dataclass
class UserTurn:
    n: int
    stt: STTTurn | None
    started_perf: float
    stt_cfg: dict  # the STT config this turn was transcribed with
    audio: list = field(default_factory=list)
    silence_ms: float = 0.0
    smart_checked: bool = False
    last_voiced_perf: float = 0.0  # arrival time of the last voiced frame
    last_voiced_sample: int = 0
    smart_calls: list = field(default_factory=list)
    partials: int = 0
    first_partial_perf: float | None = None
    feed_failed: bool = False
    preroll_overlaps_previous: bool = False  # pre-roll reached into the previous turn's speech


@dataclass
class Response:
    n: int
    cfg: dict  # the config this reply was generated with (the live one may change meanwhile)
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
    tts_failed: bool = False  # synthesis stopped partway: only the audio already sent is spoken
    llm_failed: bool = False


def _config_label(cfg: dict) -> str:
    llm = cfg.get("llm") or {}
    model = (llm.get("model") or "").removeprefix("claude-")
    return f"{model}/{llm.get('reasoning')} · {(cfg.get('stt') or {}).get('id')} · {(cfg.get('tts') or {}).get('id')}"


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
        self.llm = LLMClient(keys)
        self.messages: list[dict] = []
        self.audio_q: asyncio.Queue = asyncio.Queue()
        self.running = False
        self.turn_n = 0
        self.user_turn: UserTurn | None = None
        self.response: Response | None = None
        self.tracker = VadTracker(self.params)
        self.vad: SileroOnnx | None = None
        self.mic = MicFrames()
        self.prev_turn_last_voiced = -1  # mic.wav sample of the last speech in the last closed turn
        self.audio_task: asyncio.Task | None = None
        self.sysmon_task: asyncio.Task | None = None
        self.warned_no_stt = False
        self.finishing: set[asyncio.Task] = set()
        self._finishing_turns: dict[int, asyncio.Task] = {}
        self._last_finish: asyncio.Task | None = None
        self.cleanup: asyncio.Task | None = None  # background interrupt/cancel of the previous reply
        self.state = "idle"
        self.config_lock = asyncio.Lock()
        self.lifecycle_lock = asyncio.Lock()  # start(), stop(), and reset_conversation() never interleave
        self.log.log("session_start", env=environment_info(), catalog=catalog.public_catalog())

    # ------------------------------------------------------------------ io helpers
    # Sends to a browser that has gone away are dropped: the receive loop in server.py ends the
    # session, and the audio/response tasks must not die halfway because the browser left first.
    async def send(self, obj: dict):
        text = json.dumps(obj)
        async with self.send_lock:
            with contextlib.suppress(*_GONE):
                await self.ws.send_text(text)

    async def send_audio(self, turn: int, audio: np.ndarray):
        data = struct.pack("<BI", AUDIO_KIND_TTS, turn) + to_pcm16(audio)
        async with self.send_lock:
            with contextlib.suppress(*_GONE):
                await self.ws.send_bytes(data)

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
            llm_spec = catalog.LLM_BY_ID.get(model)
            if llm_spec is None:
                return await self.send({"type": "error", "message": "Choose an LLM model."})
            if reasoning not in llm_spec.reasoning:
                return await self.send({"type": "error", "message": f"Choose a reasoning level valid for {model}."})
            try:
                params = TurnParams.from_dict(cfg.get("turn") or {})
            except ValueError as e:
                return await self.send({"type": "error", "message": str(e)})

            stt_cfg = cfg.get("stt") or {}
            stt_spec = None
            if "id" in stt_cfg:
                stt_id = stt_cfg.get("id")
                stt_spec = catalog.STT_BY_ID.get(stt_id)
                if stt_spec is None:
                    return await self.send({"type": "error", "message": f"Unknown speech-to-text engine: {stt_id!r}."})

            tts_cfg = cfg.get("tts") or {}
            tts_spec = None
            voice = None
            if "id" in tts_cfg:
                tts_id = tts_cfg.get("id")
                tts_spec = catalog.TTS_BY_ID.get(tts_id)
                if tts_spec is None:
                    return await self.send({"type": "error", "message": f"Unknown text-to-speech engine: {tts_id!r}."})
                raw_voice = tts_cfg.get("voice")
                if raw_voice:
                    if raw_voice not in tts_spec.voice_ids:
                        return await self.send(
                            {"type": "error", "message": f"Unknown voice {raw_voice!r} for {tts_id}."}
                        )
                    voice = raw_voice
                else:
                    voice = tts_spec.default_voice

            self.params = params
            self.tracker.params = self.params
            self.cfg = cfg
            await self.send({"type": "config_ok"})

            if stt_spec is not None:
                key = json.dumps([stt_spec.id, stt_cfg.get("options")], sort_keys=True)
                if key != self.stt_key:
                    await self._swap(
                        "stt",
                        stt_spec.id,
                        key,
                        lambda: make_stt(stt_spec, stt_cfg.get("options") or {}, self.keys, self.log),
                    )

            if tts_spec is not None:
                key = json.dumps([tts_spec.id, voice, tts_cfg.get("options")], sort_keys=True)
                if key != self.tts_key:
                    opts = tts_cfg.get("options") or {}
                    await self._swap(
                        "tts",
                        tts_spec.id,
                        key,
                        lambda: make_tts(tts_spec, voice, opts, self.keys, self.log),
                    )

    async def _swap(self, kind: str, engine_id: str, key: str, make):
        """Replace the STT or TTS engine. The old one is closed first, so a failed load leaves none."""
        status = {"type": "model_status", "kind": kind, "id": engine_id}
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
            self.log.error("model_load_error", e, kind=kind, engine=engine_id)
            await self.send({**status, "status": "error", "message": repr(e)})
            return
        setattr(self, kind, eng)
        setattr(self, f"{kind}_key", key)
        gcmon.freeze(self.log, f"{kind} {engine_id}")
        await self.send({**status, "status": "ready", "ms": round((time.perf_counter() - t0) * 1000)})

    # ------------------------------------------------------------------ lifecycle
    async def start(self):
        async with self.lifecycle_lock:
            await self._start()

    async def stop(self):
        async with self.lifecycle_lock:
            await self._stop()

    async def _start(self):
        if self.running:
            return
        await load_shared_models(self.log)
        self.vad = SileroOnnx()
        self.tracker = VadTracker(self.params)
        self.mic.reset()
        self.prev_turn_last_voiced = -1
        self.audio_q = asyncio.Queue()  # drop audio that arrived while stopped
        self.running = True
        self.audio_task = asyncio.create_task(self._audio_loop())
        self.sysmon_task = asyncio.create_task(sysmon.watch(self.log))
        self.log.log("listening_start")
        await self.set_state("listening")

    async def _stop(self):
        was_running, self.running = self.running, False
        for t in (self.audio_task, self.sysmon_task):
            if t:
                t.cancel()
                await asyncio.gather(t, return_exceptions=True)
        for t in list(self.finishing):  # a turn still being transcribed must not start a reply
            t.cancel()
        await asyncio.gather(*self.finishing, return_exceptions=True)
        self._last_finish = None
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
        async with self.lifecycle_lock:
            for t in list(self.finishing):
                t.cancel()
            await asyncio.gather(*self.finishing, return_exceptions=True)
            self._last_finish = None
            if self.user_turn is not None:
                await self.user_turn.stt.cancel()
                self.user_turn = None
            self.tracker = VadTracker(self.params)
            self.prev_turn_last_voiced = -1
            if self.cleanup is not None:
                await asyncio.gather(self.cleanup, return_exceptions=True)
            await self._cancel_response("reset")
            self.messages = []
            self.log.log("conversation_reset")
            await self.send({"type": "conversation_reset"})
            await self.set_state("listening" if self.running else "idle")

    async def close(self):
        await self.stop()
        await self.llm.close()
        for eng in (self.stt, self.tts):
            if eng:
                try:
                    await eng.close()
                except Exception as e:  # noqa: BLE001 - one engine failing to close must not stop the other
                    self.log.error("engine_close_error", e)
        self.log.log("session_end")
        gcmon.unwatch(self.log)
        await asyncio.to_thread(self.log.close)

    # ------------------------------------------------------------------ mic path
    def on_mic(self, data: bytes):
        if not data:
            return
        if len(data) % 2 != 0:
            self.log.log("mic_odd_bytes", bytes=len(data))
            return
        start = self.log.mic_samples  # index of this packet's first sample in mic.wav
        pcm16 = np.frombuffer(data, dtype="<i2")
        self.log.mic_write(pcm16)
        self.mic.arrived(self.log.mic_samples)
        if self.running:
            self.audio_q.put_nowait((start, pcm16.astype(np.float32) / 32768.0))

    async def _audio_loop(self):
        try:
            while self.running:
                chunks = [await self.audio_q.get()]
                while not self.audio_q.empty():
                    chunks.append(self.audio_q.get_nowait())
                frames = [f for start, pcm in chunks for f in self.mic.push(start, pcm)]
                if not frames:
                    continue
                # backlog = how far behind real time the turn-taking path is running
                lag_ms = (time.perf_counter() - frames[-1].arrival) * 1000
                if lag_ms > 100:
                    self.log.log("vad_lag", lag_ms=round(lag_ms), frames=len(frames))
                for f in frames:
                    await self._on_frame(f, self.vad.prob(f.samples))
        except Exception as e:  # noqa: BLE001
            self.log.error("audio_loop_error", e)
            self.running = False  # stop queueing mic audio nobody will read
            if self.user_turn:
                await self.user_turn.stt.cancel()
                self.user_turn = None
            await self.send({"type": "error", "message": f"Audio loop crashed; press Stop, then Start: {e!r}"})
            await self.set_state("idle")

    def _assistant_active(self) -> bool:
        r = self.response
        return r is not None and not r.finalized and not r.stopping

    async def _on_frame(self, f: Frame, prob: float):
        active = self._assistant_active() and self.user_turn is None
        was_speech = self.tracker.in_speech
        self.tracker.push(prob, strict=active)
        if self.tracker.in_speech != was_speech:
            await self.send({"type": "vad", "speech": self.tracker.in_speech})

        ut = self.user_turn
        if ut is None:
            need = self.params.barge_in_ms if active else self.params.min_speech_ms
            if self.tracker.speech_run_ms >= need:
                await self._open_user_turn(f, active)
            return

        await self._feed(ut, f.samples)
        if self.tracker.in_speech:
            ut.silence_ms = 0.0
            ut.smart_checked = False
            ut.last_voiced_perf = f.arrival
            ut.last_voiced_sample = f.end_sample
            return
        ut.silence_ms += FRAME_MS
        if ut.silence_ms >= self.params.pause_ms and not ut.smart_checked:
            ut.smart_checked = True
            audio = np.concatenate(ut.audio)
            t0 = time.perf_counter()
            prob_done = await asyncio.to_thread(get_smart_turn().predict, audio)
            if self.user_turn is not ut:
                return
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

    async def _open_user_turn(self, f: Frame, assistant_active: bool):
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
            self._start_cleanup(
                self._interrupt(r) if r.audible else self._cancel_response("turn_resumed", target=r), r.n
            )
        self.turn_n += 1
        self.log.turn = self.turn_n
        end_sample = f.end_sample
        speech_run = self.tracker.speech_run_ms
        onset_sample = end_sample - int(speech_run / 1000 * MIC_SR)
        pre = int(self.params.preroll_ms / 1000 * MIC_SR)
        frames = self.mic.recent(onset_sample - pre, until_sample=end_sample)
        ut = UserTurn(
            n=self.turn_n,
            stt=None,
            started_perf=time.perf_counter(),
            stt_cfg=self.cfg["stt"],
            last_voiced_perf=f.arrival,
            last_voiced_sample=end_sample,
            preroll_overlaps_previous=onset_sample - pre < self.prev_turn_last_voiced,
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
            stt=ut.stt_cfg,
        )
        await self.set_state("user_speaking")
        await self.send({"type": "user_turn_open", "turn": ut.n})
        for frame_samples in frames:
            await self._feed(ut, frame_samples)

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
                await asyncio.wait({prev})
            try:
                await coro
            except Exception as e:  # noqa: BLE001
                self.log.error("cleanup_error", e, turn=turn)
            self.log.log("cleanup_done", turn=turn, ms=round((time.perf_counter() - t0) * 1000))

        task = asyncio.create_task(run())
        self.cleanup = task
        task.add_done_callback(lambda t: setattr(self, "cleanup", None) if self.cleanup is t else None)

    async def _close_user_turn(self, reason: str):
        ut = self.user_turn
        self.user_turn = None
        self.prev_turn_last_voiced = ut.last_voiced_sample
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
        prev_finish = self._last_finish
        task = asyncio.create_task(self._finish_user_turn(ut, reason, t_close, prev_finish))
        self._last_finish = task
        self.finishing.add(task)
        self._finishing_turns[ut.n] = task

        def _done(t: asyncio.Task, n: int = ut.n):
            self.finishing.discard(t)
            self._finishing_turns.pop(n, None)
            if self._last_finish is t:
                self._last_finish = None

        task.add_done_callback(_done)

    async def _finish_user_turn(
        self, ut: UserTurn, reason: str, t_close: float, prev_finish: asyncio.Task | None = None
    ):
        if self.user_turn is None:
            await self.set_state("transcribing")
        try:
            text = (await ut.stt.finish()).strip()
        except Exception as e:  # noqa: BLE001 - any engine failure costs this turn's words, nothing else
            self.log.error("stt_finish_error", e, turn=ut.n)
            await self.send({"type": "error", "message": f"Speech-to-text failed: {e!r}"})
            text = ""
        t_final = time.perf_counter()
        audio = np.concatenate(ut.audio) if ut.audio else np.zeros(0, np.float32)
        wav = self.log.save_wav(f"turn_{ut.n:03d}_user.wav", audio, MIC_SR)
        self.log.log(
            "stt_final",
            turn=ut.n,
            text=text,
            engine=ut.stt_cfg["id"],
            finalize_ms=round((t_final - t_close) * 1000),
            audio_ms=round(len(audio) / MIC_SR * 1000),
            first_partial_ms=(
                round((ut.first_partial_perf - ut.started_perf) * 1000) if ut.first_partial_perf is not None else None
            ),
            partials=ut.partials,
            wav=wav,
        )
        await self.send(
            {"type": "stt_final", "turn": ut.n, "text": text, "finalize_ms": round((t_final - t_close) * 1000)}
        )
        if prev_finish is not None and not prev_finish.done():
            await asyncio.wait({prev_finish})
        if self.cleanup is not None:
            # the interrupted reply's heard text must land in history before this user message;
            # wait() rather than gather(): cancelling this task (Stop) must not cancel the cleanup
            await asyncio.wait({self.cleanup})
        if not text:
            self.log.log("empty_turn", turn=ut.n)
            await self._reply_if_waiting(ut, t_close, t_final)
            return
        if self.messages and self.messages[-1]["role"] == "user":
            prev = self.messages[-1]["content"]
            # only pre-roll that re-sent the previous turn's last words can repeat them
            joined = join_transcripts(prev, text) if ut.preroll_overlaps_previous else f"{prev} {text}"
            self.messages[-1]["content"] = joined
            merged = True
        else:
            self.messages.append({"role": "user", "content": text})
            merged = False
        self.log.log("user_message", turn=ut.n, merged_into_previous=merged, content=self.messages[-1]["content"])
        if self.user_turn is not None or any(n > ut.n for n in self._finishing_turns):
            # user already speaking again (or a newer turn is finalizing): defer the reply
            return
        await self._start_response(ut, t_close, t_final)

    async def _reply_if_waiting(self, ut: UserTurn, t_close: float, t_final: float):
        """After a turn that added nothing (noise, STT error): an earlier turn may have deferred its
        reply to this one, so answer the pending user message now if nothing else will."""
        if self.user_turn is not None or any(n > ut.n for n in self._finishing_turns) or self._assistant_active():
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
            # the user message stays in history; the next turn merges into it and gets the reply
            await self.send({"type": "error", "message": "Text-to-speech engine not ready yet."})
            if self.user_turn is None:
                await self.set_state("listening")
            return
        await self._cancel_response("superseded")
        if not self.messages or self.messages[-1]["role"] != "user":
            # the superseded reply was heard and is now the last message: nothing to answer
            if self.user_turn is None:
                await self.set_state("listening")
            return
        r = Response(n=ut.n, cfg=self.cfg)
        r.marks.update({"last_voiced": ut.last_voiced_perf, "turn_close": t_close, "stt_final": t_final})
        self.response = r
        # the engine is taken now: a TTS switch during the awaits below would leave self.tts None
        r.task = asyncio.create_task(self._run_response(r, self.tts))

    async def _run_response(self, r: Response, tts: TTSEngine):
        try:
            await self._generate(r, tts)
        except Exception as e:  # noqa: BLE001 - a bug here must not leave the reply active forever
            self.log.error("response_error", e, turn=r.n)
            await self.send({"type": "error", "message": f"Reply failed: {e!r}"})
            await self._finalize_response(r, _heard(r, None)[0] if r.audible else "", "error")

    async def _generate(self, r: Response, tts: TTSEngine):
        llm_cfg = r.cfg["llm"]
        params = build_params(
            llm_cfg["model"],
            llm_cfg["reasoning"],
            bool(llm_cfg.get("show_thinking")),
            r.cfg.get("system_prompt") or DEFAULT_SYSTEM,
            [dict(m) for m in self.messages],
        )
        self.log.log(
            "llm_request",
            turn=r.n,
            params=params,
            tts=r.cfg["tts"],
            show_thinking=bool(llm_cfg.get("show_thinking")),
        )
        if self.response is r and not r.stopping and self.user_turn is None:
            await self.set_state("thinking")
        await self.send(
            {"type": "assistant_start", "turn": r.n, "model": llm_cfg["model"], "reasoning": llm_cfg["reasoning"]}
        )
        tts_stream = tts.open(r.n)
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
            if not llm_cfg.get("show_thinking"):
                return
            r.thinking += d
            await self.send({"type": "llm_thinking", "turn": r.n, "delta": d})

        async def on_text(d: str):
            r.text += d
            await self.send({"type": "llm_text", "turn": r.n, "delta": d})
            push(seg.push(d))

        async def llm_side():
            try:
                r.llm_result = await self.llm.stream(params, on_thinking, on_text, r.marks)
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
                    ttft_ms=ms(r.marks, "request", "first_text"),
                    first_thinking_ms=ms(r.marks, "request", "first_thinking"),
                    headers_ms=ms(r.marks, "request", "headers"),
                    total_ms=ms(r.marks, "request", "done"),
                )
                await self.send(
                    {"type": "llm_done", "turn": r.n, "stop_reason": res["stop_reason"], "usage": res["usage"]}
                )
                if res["stop_reason"] == "refusal":
                    await self.send(
                        {"type": "error", "message": "The model declined this request (stop_reason=refusal)."}
                    )
            except asyncio.CancelledError:
                self.log.log(
                    "llm_cancelled", turn=r.n, text_so_far=r.text, ms_since_request=ms(r.marks, "request", None)
                )
                raise
            except Exception as e:  # noqa: BLE001
                r.llm_failed = True
                self.log.error("llm_error", e, turn=r.n, request_id=r.marks.get("request_id"))
                await self.send({"type": "error", "message": f"LLM error: {e}"})
            finally:
                tts_stream.end()

        async def audio_side():
            await self.send({"type": "tts_start", "turn": r.n, "sample_rate": OUT_SR})
            async for idx, audio in tts_stream.chunks():
                if idx not in r.seg_start:
                    r.seg_start[idx] = r.samples_sent
                if "first_audio" not in r.marks:
                    r.marks["first_audio"] = time.perf_counter()
                    if self.response is r and not r.stopping and self.user_turn is None:
                        await self.set_state("speaking")
                await self.send_audio(r.n, audio)
                r.audio.append(audio)
                r.samples_sent += len(audio)
            r.marks["tts_done"] = time.perf_counter()
            await self.send({"type": "tts_end", "turn": r.n, "total_samples": r.samples_sent})

        llm_task = asyncio.create_task(llm_side())
        audio_task = asyncio.create_task(audio_side())
        try:
            # the audio side ends after the LLM side has ended the TTS stream, or as soon as TTS fails
            await audio_task
            if tts_stream.error is not None:
                r.tts_failed = True
                llm_task.cancel()  # nothing more can be spoken
                await self.send({"type": "error", "message": f"Text-to-speech failed mid-reply: {tts_stream.error!r}"})
            await asyncio.gather(llm_task, return_exceptions=True)
            r.generation_done = True
            self.log.log(
                "response_generated",
                turn=r.n,
                samples=r.samples_sent,
                audio_ms=round(r.samples_sent / OUT_SR * 1000),
                segments=len(r.segments),
            )
            if r.samples_sent == 0:
                outcome = "llm_error" if r.llm_failed else ("tts_error" if r.tts_failed else "no_audio")
                await self._finalize_response(r, "", outcome)  # nothing was spoken: keep it out of history
            elif r.drained_early is not None:
                await self._finish_played(r, "completed", r.drained_early)
            else:
                # playback may still be running in the browser; finalize on 'playback_drained'
                remaining = r.samples_sent / OUT_SR - (
                    time.perf_counter() - r.marks.get("playback_started", time.perf_counter())
                )
                r.drain_timer = asyncio.create_task(self._drain_watchdog(r, max(0.0, remaining) + 3.0))
        except BaseException:  # cancelled (barge-in, Stop) or failed: stop both sides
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
            await self._finish_played(r, "drain_timeout")

    async def _finish_played(self, r: Response, outcome: str, played: int | None = None):
        """Finalize a reply whose audio played to the end."""
        if r.tts_failed:
            await self._finalize_response(r, _heard(r, None)[0], "tts_error", played)
        else:
            await self._finalize_response(r, r.text.strip(), outcome, played)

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
        metrics = turn_metrics(r.marks, r.samples_sent, r.underruns)
        cfg = r.cfg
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
        await self.send(
            {
                "type": "turn_metrics",
                "turn": r.n,
                "outcome": outcome,
                "metrics": metrics,
                "config": _config_label(cfg),
                # whenever history differs from what was generated, so the page can mark the unheard part
                "heard_text": assistant_text if assistant_text != r.text.strip() else None,
            }
        )
        if self.response is r:
            self.response = None
            if self.running and self.user_turn is None and not self.finishing:
                await self.set_state("listening")

    async def _cancel_response(self, reason: str, target: Response | None = None):
        r = target if target is not None else self.response
        if r is None:
            return
        if self.response is r:
            self.response = None
        if target is not None and r.finalized:
            return
        if r.task and not r.task.done():
            r.task.cancel()
            await asyncio.gather(r.task, return_exceptions=True)
        if r.drain_timer:
            r.drain_timer.cancel()
        self.log.log("response_cancelled", turn=r.n, reason=reason, audible=r.audible, text_so_far=r.text)
        await self.send({"type": "interrupt", "turn": r.n, "reason": reason})
        if r.audible and not r.finalized:
            # e.g. Stop while the reply plays: the browser's audio is torn down and won't report
            # how much it played, so estimate it from when playback started
            played = min(r.samples_sent, int((time.perf_counter() - r.marks["playback_started"]) * OUT_SR))
            await self._finalize_response(r, _heard(r, played)[0], reason, played)
        if not r.finalized:
            r.finalized = True
            await self.send({"type": "turn_metrics", "turn": r.n, "outcome": reason, "metrics": {}, "heard_text": None})

    async def _interrupt(self, r: Response):
        """Barge-in after reply audio started: stop everything, keep only what was heard."""
        t0 = time.perf_counter()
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
        heard, fully_heard = _heard(r, played)
        self.log.log(
            "barge_in",
            turn=r.n,
            played_samples=played,
            played_ms=round(played / OUT_SR * 1000) if played is not None else None,
            total_samples=r.samples_sent,
            fully_heard=fully_heard,
            heard_text=heard,
            full_text=r.text,
            ack_ms=round((time.perf_counter() - t0) * 1000),
        )
        await self._finalize_response(r, heard, "completed" if fully_heard else "interrupted", played)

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
                await self._finish_played(r, "completed", played)
            else:
                r.drained_early = played


def _heard(r: Response, played: int | None) -> tuple[str, bool]:
    """(history text, fully heard) for a reply whose playback stopped after `played` samples.

    Talking over the last ~0.3 s of a finished reply (usually trailing silence) counts as having
    heard it all. Otherwise history keeps the heard words plus '…'.
    """
    tail = int(FULLY_HEARD_TAIL_S * OUT_SR)
    if not r.tts_failed and r.generation_done and played is not None and played >= r.samples_sent - tail:
        return r.text.strip(), True
    words = heard_text(r.segments, r.seg_start, r.samples_sent, played)
    return (words + "…" if words else ""), False

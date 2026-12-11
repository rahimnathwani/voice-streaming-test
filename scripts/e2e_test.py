"""Headless end-to-end test against a running server: acts like the browser. Streams a WAV as
live mic audio (real-time paced), simulates the playback worklet's events, and prints each
turn's metrics. Calls the selected LLM and any cloud speech engines using the server’s keys.

Usage:
  uv run python scripts/probe_local.py tts      # once: synthesizes the test utterance
  uv run python scripts/e2e_test.py --stt nemotron-3.5-streaming --tts kokoro-82m
  uv run python scripts/e2e_test.py --matrix    # every STT x one TTS, then every TTS x one STT
  uv run python scripts/e2e_test.py --barge-in  # second utterance while the reply is playing
"""

import argparse
import asyncio
import json
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from dotenv import load_dotenv
from websockets.asyncio.client import connect

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.audio import MIC_SR, OUT_SR, to_pcm16  # noqa: E402
from app.catalog import STT_ENGINES, TTS_ENGINES  # noqa: E402

load_dotenv(ROOT / ".env")
URL = f"ws://127.0.0.1:{os.environ.get('PORT', '8770')}/ws"
PROBE_DIR = Path(os.environ.get("VST_PROBE_DIR", ROOT / "logs" / "probe"))
WAV = PROBE_DIR / "utterance_16k.wav"


@dataclass
class Playback:
    """Only queued samples count as heard. A gap delays the end of playback."""

    samples: int = 0
    ends_at: float = 0
    stopped: bool = False

    def enqueue(self, count: int, now: float) -> float:
        gap = max(0.0, now - self.ends_at) if self.samples else 0.0
        self.ends_at = max(now, self.ends_at) + count / OUT_SR
        self.samples += count
        return gap

    def played(self, now: float) -> int:
        remaining = round(max(0.0, self.ends_at - now) * OUT_SR)
        return max(0, self.samples - remaining)


async def run(
    wav: Path, stt: str, tts: str, model: str, reasoning: str, barge_in: bool = False, voice: str | None = None
):
    utt, sr = sf.read(wav, dtype="float32")
    if not len(utt) or utt.ndim != 1:
        raise SystemExit(f"{wav}: expected nonempty mono audio")
    if sr != MIC_SR:
        raise SystemExit(f"{wav}: expected 16 kHz, got {sr}")
    results = {"metrics": [], "errors": [], "finals": [], "final_turns": [], "texts": {}}
    async with connect(URL, max_size=None) as ws:
        cfg = {
            "llm": {"model": model, "reasoning": reasoning, "show_thinking": False},
            "stt": {"id": stt, "options": {}},
            "tts": {"id": tts, "voice": voice, "options": {}},
            "turn": {},
            "system_prompt": "",
        }
        await ws.send(json.dumps({"type": "config", "config": cfg}))
        ready = asyncio.Event()
        listening = asyncio.Event()
        idle = asyncio.Event()
        play: dict[int, Playback] = {}
        drains: set[asyncio.Task] = set()

        async def event(name, turn, **fields):
            await ws.send(json.dumps({"type": "client_event", "event": name, "turn": turn, **fields}))

        async def drain(turn, p):
            await asyncio.sleep(max(0.0, p.ends_at - time.perf_counter()))
            if not p.stopped:
                await event("playback_drained", turn, played_samples=p.samples)

        async def reader():
            async for raw in ws:
                if isinstance(raw, bytes):
                    _, turn = struct.unpack_from("<BI", raw)
                    p = play.setdefault(turn, Playback())
                    if p.stopped:
                        continue
                    before = p.samples
                    gap = p.enqueue((len(raw) - 5) // 2, time.perf_counter())
                    if not before:
                        await event("playback_started", turn)
                    elif gap:
                        await event("underrun", turn, at_samples=before, gap_ms=round(gap * 1000))
                    continue
                m = json.loads(raw)
                t = m["type"]
                if t == "model_status":
                    print(f"  model {m['kind']}: {m['status']} {m.get('ms', '')} {m.get('message', '')}")
                elif t == "config_ok":
                    ready.set()
                elif t == "state":
                    if m["state"] == "listening":
                        listening.set()
                    elif m["state"] == "idle":
                        idle.set()
                elif t == "stt_final":
                    print(f"  [turn {m['turn']}] STT final ({m['finalize_ms']} ms): {m['text']!r}")
                    results["finals"].append(m["text"])
                    if m["text"]:
                        results["final_turns"].append(m["turn"])
                elif t == "llm_text":
                    results["texts"][m["turn"]] = results["texts"].get(m["turn"], "") + m["delta"]
                elif t == "tts_end" and m["turn"] in play:
                    task = asyncio.create_task(drain(m["turn"], play[m["turn"]]))
                    drains.add(task)
                    task.add_done_callback(drains.discard)
                elif t == "interrupt":
                    p = play.setdefault(m["turn"], Playback())
                    p.stopped = True
                    await event("playback_stopped", m["turn"], played_samples=p.played(time.perf_counter()))
                elif t == "turn_metrics":
                    print(f"  [turn {m['turn']}] {m['outcome']} metrics={m['metrics']} heard={m.get('heard_text')!r}")
                    results["metrics"].append(m)
                elif t == "error":
                    results["errors"].append(m)
                    ready.set()
                    listening.set()
                elif t == "hello":
                    results["log"] = m["log"]

        async def read_until_closed():
            try:
                await reader()
            except Exception as exc:  # noqa: BLE001 - report the failed run in the matrix
                results["errors"].append(str(exc))
            else:
                results["errors"].append("Server closed the connection")
            ready.set()
            listening.set()
            idle.set()

        rt = asyncio.create_task(read_until_closed())
        try:
            await asyncio.wait_for(ready.wait(), 120)
            if results["errors"]:
                return results
            await ws.send(json.dumps({"type": "start"}))
            await asyncio.wait_for(listening.wait(), 10)
            if results["errors"]:
                return results

            async def stream(audio):
                frame = 320
                t_start = time.perf_counter()
                for i in range(0, len(audio), frame):
                    if results["errors"]:
                        return
                    chunk = audio[i : i + frame]
                    await ws.send(to_pcm16(chunk))
                    target = t_start + (i + len(chunk)) / MIC_SR
                    await asyncio.sleep(max(0, target - time.perf_counter()))

            silence = np.zeros(MIC_SR, np.float32)
            await stream(np.concatenate([silence, utt]))
            first_turn = None
            if barge_in:
                # keep "silence" flowing until reply audio is playing, then talk over it
                t_play = time.perf_counter()
                while not play and not results["errors"] and time.perf_counter() - t_play < 30:
                    await stream(np.zeros(1600, np.float32))
                if not play:
                    results["errors"].append("No audio to interrupt")
                    return results
                first_turn = max(play)
                await stream(silence)
                await stream(utt)
            # keep feeding silence until the reply to the last transcribed turn is finished. Counting
            # finished turns isn't enough: a fast reply can play during the utterance's pause and be
            # interrupted by its second half, which then needs its own reply.
            t_wait = time.perf_counter()

            def last_reply():
                last = max(results["final_turns"], default=0)
                if not last or (first_turn is not None and last <= first_turn):
                    return None
                return next((m for m in results["metrics"] if m["turn"] == last and m.get("config")), None)

            while not last_reply() and not results["errors"] and time.perf_counter() - t_wait < 60:
                await stream(silence[:3200])
            if results["errors"]:
                return results
            reply = last_reply()
            await ws.send(json.dumps({"type": "stop"}))
            await asyncio.wait_for(idle.wait(), 5)
            if reply is None:
                results["errors"].append("Timed out waiting for a transcribed turn and its reply")
            elif reply["outcome"] != "completed" or reply["metrics"].get("voice_to_voice_ms") is None:
                results["errors"].append("No completed playback for the last turn")
            if barge_in and not any(
                m["turn"] == first_turn and m["outcome"] == "interrupted" for m in results["metrics"]
            ):
                results["errors"].append("No interruption observed")
        except TimeoutError:
            results["errors"].append("Timed out waiting for server acknowledgement")
        finally:
            rt.cancel()
            for task in drains:
                task.cancel()
            await asyncio.gather(rt, *drains, return_exceptions=True)
    return results


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stt", default="nemotron-3.5-streaming")
    ap.add_argument("--tts", default="kokoro-82m")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--reasoning", default="off")
    ap.add_argument("--matrix", action="store_true")
    ap.add_argument("--barge-in", action="store_true")
    ap.add_argument("--wav", type=Path, default=WAV, help="16 kHz mono utterance (default: %(default)s)")
    a = ap.parse_args()
    combos = [(a.stt, a.tts)]
    if a.matrix:
        stts = [e.id for e in STT_ENGINES]
        ttss = [e.id for e in TTS_ENGINES]
        combos = [(s, "kokoro-82m") for s in stts] + [("nemotron-3.5-streaming", t) for t in ttss if t != "kokoro-82m"]
    summary = []
    any_errors = False
    for stt, tts in combos:
        print(f"=== STT={stt} TTS={tts} LLM={a.model}/{a.reasoning}")
        r = await run(a.wav, stt, tts, a.model, a.reasoning, a.barge_in)
        if r["errors"]:
            any_errors = True
            for error in r["errors"]:
                print("  ERROR", error)
        for m in r["metrics"]:
            summary.append(
                (
                    stt,
                    tts,
                    m["turn"],
                    m["outcome"],
                    m["metrics"].get("voice_to_voice_ms"),
                    m["metrics"].get("stt_finalize_ms"),
                    m["metrics"].get("llm_ttft_ms"),
                    m["metrics"].get("tts_first_audio_ms"),
                )
            )
        print("  log:", r.get("log"))
    print("\nSTT | TTS | turn | outcome | v2v | stt_final | ttft | tts_first")
    for row in summary:
        print(" | ".join(str(x) for x in row))
    if any_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())

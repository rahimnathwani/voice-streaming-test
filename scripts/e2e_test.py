"""Headless end-to-end test against a running server: acts like the browser. Streams a WAV as
live mic audio (real-time paced), simulates the playback worklet's events, and prints each
turn's metrics. Calls Claude for real, so each run costs a few cents.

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
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import soundfile as sf
from websockets.asyncio.client import connect

from app.catalog import STT_ENGINES, TTS_ENGINES

URL = f"ws://127.0.0.1:{os.environ.get('PORT', '8770')}/ws"
PROBE_DIR = Path(os.environ.get("VST_PROBE_DIR", Path(__file__).resolve().parent.parent / "logs" / "probe"))
WAV = PROBE_DIR / "utterance_16k.wav"


async def run(
    wav: Path, stt: str, tts: str, model: str, reasoning: str, barge_in: bool = False, voice: str | None = None
):
    utt, sr = sf.read(wav, dtype="float32")
    if sr != 16000:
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
        ready = set()
        play = {}  # turn -> {"samples": n, "end": bool, "t_first": perf}
        done_turns = asyncio.Queue()
        drains: set[asyncio.Task] = set()  # keep references so pending drains aren't garbage-collected

        async def reader():
            async for raw in ws:
                if isinstance(raw, bytes):
                    _kind, turn = struct.unpack("<BI", raw[:5])
                    n = (len(raw) - 5) // 2
                    p = play.setdefault(turn, {"samples": 0, "end": False, "t_first": None, "stopped": False})
                    if p["stopped"]:
                        continue
                    if p["t_first"] is None:
                        p["t_first"] = time.perf_counter()
                        await ws.send(json.dumps({"type": "client_event", "event": "playback_started", "turn": turn}))
                    p["samples"] += n
                    continue
                m = json.loads(raw)
                t = m["type"]
                if t == "model_status":
                    print(f"  model {m['kind']}: {m['status']} {m.get('ms', '')} {m.get('message', '')}")
                    if m["status"] == "ready":
                        ready.add(m["kind"])
                    if m["status"] == "error":
                        results["errors"].append(m)
                        ready.add(m["kind"])
                elif t == "stt_final":
                    print(f"  [turn {m['turn']}] STT final ({m['finalize_ms']} ms): {m['text']!r}")
                    results["finals"].append(m["text"])
                    if m["text"]:
                        results["final_turns"].append(m["turn"])
                elif t == "llm_text":
                    results["texts"][m["turn"]] = results["texts"].get(m["turn"], "") + m["delta"]
                elif t == "tts_end":
                    p = play.setdefault(m["turn"], {"samples": 0, "end": False, "t_first": None, "stopped": False})
                    p["end"] = True

                    async def drain(turn=m["turn"], p=p):
                        # simulate real-time playback finishing
                        dur = p["samples"] / 24000
                        el = time.perf_counter() - (p["t_first"] or time.perf_counter())
                        await asyncio.sleep(max(0, dur - el))
                        if not p["stopped"]:
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "client_event",
                                        "event": "playback_drained",
                                        "turn": turn,
                                        "played_samples": p["samples"],
                                    }
                                )
                            )

                    task = asyncio.create_task(drain())
                    drains.add(task)
                    task.add_done_callback(drains.discard)
                elif t == "interrupt":
                    p = play.setdefault(m["turn"], {"samples": 0, "end": False, "t_first": None, "stopped": False})
                    p["stopped"] = True
                    played = int((time.perf_counter() - p["t_first"]) * 24000) if p["t_first"] else 0
                    played = min(played, p["samples"])
                    await ws.send(
                        json.dumps(
                            {
                                "type": "client_event",
                                "event": "playback_stopped",
                                "turn": m["turn"],
                                "played_samples": played,
                            }
                        )
                    )
                elif t == "turn_metrics":
                    print(f"  [turn {m['turn']}] {m['outcome']} metrics={m['metrics']} heard={m.get('heard_text')!r}")
                    results["metrics"].append(m)
                    await done_turns.put(m)
                elif t == "error":
                    print("  ERROR", m["message"])
                    results["errors"].append(m)
                elif t == "hello":
                    results["log"] = m["log"]

        rt = asyncio.create_task(reader())
        try:
            t0 = time.perf_counter()
            while len(ready) < 2 and time.perf_counter() - t0 < 120:
                await asyncio.sleep(0.1)
            await ws.send(json.dumps({"type": "start"}))
            await asyncio.sleep(0.3)

            async def stream(audio):
                frame = 320
                t_start = time.perf_counter()
                for i in range(0, len(audio), frame):
                    chunk = audio[i : i + frame]
                    await ws.send((np.clip(chunk, -1, 1) * 32767).astype("<i2").tobytes())
                    target = t_start + (i + frame) / 16000
                    await asyncio.sleep(max(0, target - time.perf_counter()))

            silence = np.zeros(16000, np.float32)
            await stream(np.concatenate([silence, utt]))
            if barge_in:
                # keep "silence" flowing until reply audio is playing, then talk over it
                t_play = time.perf_counter()
                while not any(p["t_first"] for p in play.values()) and time.perf_counter() - t_play < 30:
                    await stream(np.zeros(1600, np.float32))
                if any(p["t_first"] for p in play.values()):
                    await stream(np.zeros(int(1.0 * 16000), np.float32))
                    await stream(utt)
            # keep feeding silence until the reply to the last transcribed turn is finished. Counting
            # finished turns isn't enough: a fast reply can play during the utterance's pause and be
            # interrupted by its second half, which then needs its own reply.
            t_wait = time.perf_counter()
            final_outcomes = ("completed", "interrupted", "no_audio", "drain_timeout", "tts_error", "error")

            def settled() -> bool:
                if not results["final_turns"]:
                    return False
                last = max(results["final_turns"])
                return any(m["turn"] == last and m["outcome"] in final_outcomes for m in results["metrics"])

            while not settled() and time.perf_counter() - t_wait < 60:
                await stream(np.zeros(3200, np.float32))
            await ws.send(json.dumps({"type": "stop"}))
            await asyncio.sleep(0.3)
        finally:
            for task in list(drains):
                task.cancel()
            await asyncio.gather(*drains, return_exceptions=True)
            rt.cancel()
            await asyncio.gather(rt, return_exceptions=True)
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

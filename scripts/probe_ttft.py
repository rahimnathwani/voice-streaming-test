"""A/B test of Claude time-to-first-token: prompt caching on/off x server-side fallback on/off.

Replays one real request from a session log (default: the largest Claude request in the newest session
that has one), with reasoning as recorded. Arms are interleaved round-robin in shuffled order, one
call at a time (the key allows few concurrent connections). Every call is written to
$VST_PROBE_DIR/ttft_<stamp>.jsonl (default logs/probe).

  uv run python scripts/probe_ttft.py                       # Sonnet arms from the newest session
  uv run python scripts/probe_ttft.py --n 8 --haiku 6       # + Haiku cache on/off
  uv run python scripts/probe_ttft.py --session a3a67312 --turn 15
"""

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import anthropic  # noqa: E402

from app.catalog import LLM_BY_ID  # noqa: E402
from app.eventlog import LOG_DIR  # noqa: E402
from app.llm import FALLBACK_BETA  # noqa: E402


def find_request(session: str | None, turn: int | None) -> dict:
    files = sorted(LOG_DIR.glob("*.jsonl"), reverse=True)
    if session:
        files = [f for f in files if session in f.name]
    for f in files:
        with open(f) as fh:
            reqs = [json.loads(line) for line in fh if '"ev": "llm_request"' in line]
        # Responses requests use "input" and cannot be replayed as Anthropic Messages.
        reqs = [r for r in reqs if "messages" in r["params"]]
        if turn is not None:
            reqs = [r for r in reqs if r["turn"] == turn]
        if reqs:
            r = max(reqs, key=lambda r: len(json.dumps(r["params"]["messages"])))
            print(f"replaying {f.name} turn {r['turn']}: {len(r['params']['messages'])} messages")
            return r["params"]
    raise SystemExit("no Anthropic Messages request found")


def arm_params(base: dict, model: str, cache: bool) -> dict:
    p = {k: v for k, v in base.items() if k != "cache_control"}
    p["model"] = model
    if base.get("thinking", {}).get("type") != "adaptive":
        p["thinking"] = LLM_BY_ID[model].off_thinking
    if cache:
        p["cache_control"] = {"type": "ephemeral"}
    return p


async def one(client, params: dict, fallback: bool) -> dict:
    t0 = time.perf_counter()
    marks = {}
    cm = (
        client.beta.messages.stream(betas=[FALLBACK_BETA], fallbacks="default", **params)
        if fallback
        else client.messages.stream(**params)
    )
    async with cm as s:
        marks["headers"] = time.perf_counter()
        rid = s.response.headers.get("request-id")
        async for ev in s:
            if ev.type == "content_block_delta" and ev.delta.type == "text_delta":
                marks.setdefault("first_text", time.perf_counter())
        final = await s.get_final_message()
    done = time.perf_counter()
    u = final.usage
    return {
        "headers_ms": round((marks["headers"] - t0) * 1000),
        "ttft_ms": round((marks.get("first_text", done) - t0) * 1000),
        "total_ms": round((done - t0) * 1000),
        "request_id": rid,
        "input_tokens": u.input_tokens,
        "cache_read": u.cache_read_input_tokens,
        "cache_write": u.cache_creation_input_tokens,
        "output_tokens": u.output_tokens,
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session")
    ap.add_argument("--turn", type=int)
    ap.add_argument("--n", type=int, default=8, help="calls per Sonnet arm")
    ap.add_argument("--haiku", type=int, default=0, help="calls per Haiku arm (cache on/off)")
    a = ap.parse_args()

    base = find_request(a.session, a.turn)
    arms = [
        ("sonnet cache+fallback", "claude-sonnet-5-5", True, True),
        ("sonnet nocache+fallback", "claude-sonnet-5-5", False, True),
        ("sonnet cache", "claude-sonnet-5-5", True, False),
        ("sonnet nocache", "claude-sonnet-5-5", False, False),
    ]
    rounds = [list(arms) for _ in range(a.n)]
    if a.haiku:
        h = [("haiku cache", "claude-haiku-5-5", True, False), ("haiku nocache", "claude-haiku-5-5", False, False)]
        for i in range(a.haiku):
            if i >= len(rounds):
                rounds.append([])
            rounds[i].extend(h)
    client = anthropic.AsyncAnthropic(max_retries=0)
    out_dir = Path(os.environ.get("VST_PROBE_DIR", ROOT / "logs" / "probe"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"ttft_{datetime.now():%Y%m%d-%H%M%S}.jsonl"

    try:
        # warm the connection and the cache (not measured)
        for _, model, _, fb in arms[:1] + ([("haiku cache", "claude-haiku-5-5", True, False)] if a.haiku else []):
            await one(client, arm_params(base, model, True), fb)

        res: dict[str, list[dict]] = {}
        with open(out, "w") as f:
            for i, rnd in enumerate(rounds):
                random.shuffle(rnd)
                for name, model, cache, fb in rnd:
                    try:
                        r = await one(client, arm_params(base, model, cache), fb)
                    except Exception as e:  # noqa: BLE001
                        r = {"error": repr(e)}
                    r.update(arm=name, round=i, ts=datetime.now().isoformat(timespec="milliseconds"))
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    res.setdefault(name, []).append(r)
                    print(
                        f"  r{i} {name:26} "
                        + (
                            f"ttft={r['ttft_ms']:5} hdr={r['headers_ms']:5} cache_read={r['cache_read']}"
                            if "error" not in r
                            else r["error"][:120]
                        )
                    )
                    await asyncio.sleep(0.5)

        print(f"\n{'arm':26} {'n':>3} {'median':>7} {'p90':>6} {'min':>6} {'max':>6}  cache_read")
        for name, rs in res.items():
            t = sorted(r["ttft_ms"] for r in rs if "error" not in r)
            if not t:
                continue
            p90 = t[min(len(t) - 1, round(0.9 * (len(t) - 1)))]
            cr = sorted({r["cache_read"] for r in rs if "error" not in r})
            print(f"{name:26} {len(t):3} {statistics.median(t):7.0f} {p90:6} {t[0]:6} {t[-1]:6}  {cr}")
        print(f"\nraw: {out}")
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())

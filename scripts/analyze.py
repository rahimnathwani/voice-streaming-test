# /// script
# requires-python = ">=3.11"
# dependencies = ["python-dotenv"]
# ///
"""Analyze session logs.

uv run scripts/analyze.py                      # per-turn table for every session (newest last)
uv run scripts/analyze.py --last 3             # only the 3 newest sessions
uv run scripts/analyze.py --session <sid|file> --timeline 4   # event timeline of turn 4
uv run scripts/analyze.py --by stt|tts|llm     # median/p90 latencies grouped by engine
uv run scripts/analyze.py --errors             # every error/warning event with context
"""

import argparse
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
LOG_DIR = Path(os.environ.get("VST_LOG_DIR", ROOT / "logs" / "sessions"))
METRICS = [
    "endpoint_ms",
    "stt_finalize_ms",
    "request_wait_ms",
    "llm_ttft_ms",
    "llm_first_thinking_ms",
    "first_segment_ms",
    "tts_first_audio_ms",
    "playback_start_lag_ms",
    "voice_to_voice_ms",
    "underruns",
]
# Any event with an "error" key (everything logged through EventLog.error) counts as an error;
# these are the warnings and stalls that don't carry one.
WARNING_EVENTS = {
    "stt_finalize_timeout",
    "tts_warning",
    "tts_flush_rate_high",
    "interrupt_no_ack",
    "drain_watchdog_fired",
    "vad_lag",
    "client_log",
    "disk_stall",
    "gc_pause",
}


def load(path: Path) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def sessions(args) -> list[Path]:
    files = sorted(LOG_DIR.glob("*.jsonl"))
    if args.session:
        matched = [f for f in files if args.session in f.name]
        if matched:
            files = matched
        else:
            p = Path(args.session)
            if not p.exists():
                raise SystemExit(f"session not found: {args.session}")
            files = [p]
    if args.last:
        files = files[-args.last :]
    return files


def label(s: dict) -> str:
    llm = s.get("llm") or {}
    return f"{(llm.get('model') or '').replace('claude-', '')}/{llm.get('reasoning')} | {(s.get('stt') or {}).get('id')} | {(s.get('tts') or {}).get('id')}"


def table(files):
    hdr = ["session", "turn", "outcome", *[m.replace("_ms", "") for m in METRICS], "config"]
    print("\t".join(hdr))
    for f in files:
        for e in load(f):
            if e["ev"] == "turn_summary":
                m = e.get("metrics") or {}
                print(
                    "\t".join(
                        str(x)
                        for x in [
                            e["sid"],
                            e["turn"],
                            e["outcome"],
                            *[m.get(k, "") if m.get(k) is not None else "-" for k in METRICS],
                            label(e),
                        ]
                    )
                )


def by(files, key):
    groups = defaultdict(lambda: defaultdict(list))
    for f in files:
        for e in load(f):
            if e["ev"] != "turn_summary" or e["outcome"] != "completed":
                continue
            g = {
                "stt": (e.get("stt") or {}).get("id"),
                "tts": (e.get("tts") or {}).get("id"),
                "llm": "/".join(str((e.get("llm") or {}).get(k)) for k in ("model", "reasoning")),
            }[key]
            for k, v in (e.get("metrics") or {}).items():
                if isinstance(v, (int, float)):
                    groups[g][k].append(v)
    for g, ms in groups.items():
        n = len(ms.get("voice_to_voice_ms", []))
        print(f"\n== {key}={g}  (n={n} completed turns)")
        for k in METRICS:
            v = sorted(ms.get(k, []))
            if v:
                p90 = v[min(len(v) - 1, round(0.9 * (len(v) - 1)))]
                print(f"  {k:28} median {statistics.median(v):8.0f}   p90 {p90:8.0f}   n={len(v)}")


def timeline(files, turn):
    for f in files:
        evs = [e for e in load(f) if e.get("turn") == turn]
        if not evs:
            continue
        print(f"== {f.name} turn {turn}")
        t0 = evs[0]["t_ms"]
        for e in evs:
            extra = {
                k: v
                for k, v in e.items()
                if k not in ("ts", "t_ms", "sid", "turn", "ev", "params", "message", "traceback", "env", "catalog")
            }
            s = json.dumps(extra)
            print(f"  +{e['t_ms'] - t0:8.1f} ms  {e['ev']:24} {s[:220]}")


def errors(files):
    for f in files:
        for e in load(f):
            if e["ev"] == "client_log" and e.get("what") == "rtt" and (e.get("rtt_ms") or 0) < 50:
                continue
            if e["ev"] == "sys_mem" and (e.get("majflt") or 0) > 50:
                e = {**e, "ev": "sys_mem_paging"}
            if "error" in e or e["ev"] in WARNING_EVENTS or e["ev"] == "sys_mem_paging":
                print(
                    f"{f.name} t={e['t_ms']:.0f} turn={e.get('turn')} {e['ev']}: {json.dumps({k: v for k, v in e.items() if k not in ('ts', 'sid', 'traceback')})[:400]}"
                )
                if e.get("traceback"):
                    print("   " + e["traceback"].strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session")
    ap.add_argument("--last", type=int)
    ap.add_argument("--timeline", type=int)
    ap.add_argument("--by", choices=["stt", "tts", "llm"])
    ap.add_argument("--errors", action="store_true")
    a = ap.parse_args()
    files = sessions(a)
    if a.timeline is not None:
        timeline(files, a.timeline)
    elif a.by:
        by(files, a.by)
    elif a.errors:
        errors(files)
    else:
        table(files)


if __name__ == "__main__":
    main()

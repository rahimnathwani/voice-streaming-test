"""A/B: does thinking display "summarized" delay the first text token compared with "omitted"?

Runs sequentially, alternating the order of the two arms, so neither gets a warm-connection edge.
Calls the API for real.

  uv run python scripts/probe_thinking_display.py
"""

import asyncio
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import anthropic  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from app.catalog import LLM_MODELS  # noqa: E402

load_dotenv(ROOT / ".env")

QUESTIONS = [
    "What's a good way to learn to juggle? Answer in two sentences.",
    "If a train leaves at 3:40 and the trip takes 2 hours 35 minutes, when does it arrive? One sentence.",
    "Give me one surprising fact about octopuses, briefly.",
]
MODELS = [m.id for m in LLM_MODELS if m.provider == "anthropic"]
EFFORT = "high"
REPS = 2


async def ttft(client: anthropic.AsyncAnthropic, model: str, display: str, question: str) -> tuple[float | None, int]:
    t0 = time.perf_counter()
    first_text = None
    async with client.messages.stream(
        model=model,
        max_tokens=4000,
        thinking={"type": "adaptive", "display": display},
        output_config={"effort": EFFORT},
        messages=[{"role": "user", "content": question}],
    ) as s:
        async for ev in s:
            if ev.type == "content_block_delta" and ev.delta.type == "text_delta" and first_text is None:
                first_text = time.perf_counter() - t0
        m = await s.get_final_message()
    return first_text, m.usage.output_tokens


async def main():
    client = anthropic.AsyncAnthropic()
    try:
        for model in MODELS:
            runs: dict[str, list[tuple[float, int]]] = {"summarized": [], "omitted": []}
            for rep in range(REPS):
                order = ("summarized", "omitted") if rep % 2 == 0 else ("omitted", "summarized")
                for q in QUESTIONS:
                    for display in order:
                        try:
                            t, out = await ttft(client, model, display, q)
                        except anthropic.APIStatusError as e:
                            print(f"error {model} {display}: {e.status_code}")
                            continue
                        if t is not None:
                            runs[display].append((t, out))
            for display, v in runs.items():
                if not v:
                    continue
                times = [round(t, 2) for t, _ in v]
                print(
                    f"{model} effort={EFFORT} {display:10}: ttft median {statistics.median(times):.2f}s "
                    f"runs={times} output tokens median {statistics.median(o for _, o in v)}",
                    flush=True,
                )
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())

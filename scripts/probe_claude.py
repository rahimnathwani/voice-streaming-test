"""Which thinking/effort combinations each model accepts, and time to first text token.

Results are recorded in app/catalog.py (LLM_MODELS) and README.md. Calls the API for real.

  uv run python scripts/probe_claude.py
"""

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import anthropic  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from app.catalog import EFFORTS, LLM_MODELS, LLMModel  # noqa: E402
from app.llm import FALLBACK_BETA  # noqa: E402

load_dotenv(ROOT / ".env")

PROMPT = [{"role": "user", "content": "In one short sentence: why is the sky blue?"}]


async def probe(
    client: anthropic.AsyncAnthropic, model: str, thinking: dict, effort: str | None, use_fallback: bool
) -> dict:
    kw: dict = {"model": model, "max_tokens": 2000, "messages": PROMPT, "thinking": thinking}
    if effort:
        kw["output_config"] = {"effort": effort}
    if use_fallback:
        cm = client.beta.messages.stream(betas=[FALLBACK_BETA], fallbacks="default", **kw)
    else:
        cm = client.messages.stream(**kw)
    t0 = time.perf_counter()
    first_thinking = first_text = None
    thinking_chars = 0
    try:
        async with cm as s:
            async for ev in s:
                if ev.type != "content_block_delta":
                    continue
                if ev.delta.type == "thinking_delta":
                    thinking_chars += len(ev.delta.thinking)
                    first_thinking = first_thinking or time.perf_counter() - t0
                elif ev.delta.type == "text_delta" and first_text is None:
                    first_text = time.perf_counter() - t0
            m = await s.get_final_message()
    except anthropic.APIStatusError as e:
        return {"ok": False, "error": f"{e.status_code} {str(e.message)[:160]}"}
    return {
        "ok": True,
        "ttft_s": first_text and round(first_text, 2),
        "first_thinking_s": first_thinking and round(first_thinking, 2),
        "thinking_chars": thinking_chars,
        "output_tokens": m.usage.output_tokens,
        "stop_reason": m.stop_reason,
    }


def combos(model: LLMModel) -> list[tuple[str, dict, str | None]]:
    off = model.off_thinking or {"type": "disabled"}
    out = [("off", off, None)]
    out += [(e, {"type": "adaptive", "display": "summarized"}, e) for e in EFFORTS]
    out += [("off+low", off, "low"), ("off+xhigh", off, "xhigh")]
    out += [("medium, omitted", {"type": "adaptive", "display": "omitted"}, "medium")]
    return out


async def main():
    client = anthropic.AsyncAnthropic()
    try:
        for model in [m for m in LLM_MODELS if m.provider == "anthropic"]:
            cs = combos(model)
            results = await asyncio.gather(*(probe(client, model.id, th, ef, model.fallbacks) for _, th, ef in cs))
            for (name, _, _), r in zip(cs, results, strict=True):
                print(f"{model.id:18} {name:16} {json.dumps(r)}", flush=True)
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())

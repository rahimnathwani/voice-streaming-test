"""Probe which thinking/effort combos each model accepts, and TTFT with summarized vs omitted thinking."""
import asyncio, time, json
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.AsyncAnthropic()
MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
OFF = {"claude-opus-5-5": None, "claude-sonnet-5-5": {"type": "between_tools"}, "claude-haiku-5-5": {"type": "disabled"}}
PROMPT = [{"role": "user", "content": "In one short sentence: why is the sky blue?"}]

async def run(model, thinking, effort, use_fallback):
    kw = dict(model=model, max_tokens=2000, messages=PROMPT)
    if thinking: kw["thinking"] = thinking
    if effort: kw["output_config"] = {"effort": effort}
    t0 = time.perf_counter(); first_think = first_text = None; think_chars = 0
    try:
        if use_fallback:
            cm = client.beta.messages.stream(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
        else:
            cm = client.messages.stream(**kw)
        async with cm as s:
            async for ev in s:
                if ev.type == "content_block_delta":
                    if ev.delta.type == "thinking_delta":
                        think_chars += len(ev.delta.thinking)
                        first_think = first_think or time.perf_counter() - t0
                    elif ev.delta.type == "text_delta" and first_text is None:
                        first_text = time.perf_counter() - t0
            m = await s.get_final_message()
        return dict(ok=True, ttft=round(first_text or -1, 2), first_think=first_think and round(first_think, 2),
                    think_chars=think_chars, out=m.usage.output_tokens, stop=m.stop_reason)
    except anthropic.APIStatusError as e:
        return dict(ok=False, err=f"{e.status_code} {str(e.message)[:160]}")

async def main():
    rows = []
    for model in MODELS:
        fb = model != "claude-haiku-5-5"
        combos = [("off", OFF[model], None)] if OFF[model] else [("off(adaptive-omitted)", {"type": "disabled"}, None)]
        combos += [(e, {"type": "adaptive", "display": "summarized"}, e) for e in ["low", "medium", "high", "xhigh", "max"]]
        combos += [("off+low", OFF[model] or {"type": "disabled"}, "low"), ("off+xhigh", OFF[model] or {"type": "disabled"}, "xhigh"),
                   ("medium-omitted", {"type": "adaptive", "display": "omitted"}, "medium")]
        res = await asyncio.gather(*[run(model, th, ef, fb) for _, th, ef in combos])
        for (name, th, ef), r in zip(combos, res):
            print(model, f"{name:22}", json.dumps(r), flush=True)

asyncio.run(main())

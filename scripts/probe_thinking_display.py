"""A/B: does display=summarized delay the first text token vs display=omitted? Sequential runs."""
import asyncio, time, statistics as st
from dotenv import load_dotenv
import anthropic
load_dotenv()
c = anthropic.AsyncAnthropic()
Q = ["What's a good way to learn to juggle? Answer in two sentences.",
     "If a train leaves at 3:40 and the trip takes 2 hours 35 minutes, when does it arrive? One sentence.",
     "Give me one surprising fact about octopuses, briefly."]
async def one(model, effort, display, q):
    t0 = time.perf_counter(); ft = fx = None
    async with c.messages.stream(model=model, max_tokens=4000, thinking={"type": "adaptive", "display": display},
                                 output_config={"effort": effort}, messages=[{"role": "user", "content": q}]) as s:
        async for e in s:
            if e.type == "content_block_delta":
                if e.delta.type == "thinking_delta" and ft is None: ft = time.perf_counter() - t0
                if e.delta.type == "text_delta" and fx is None: fx = time.perf_counter() - t0
        m = await s.get_final_message()
    return fx, m.usage.output_tokens
async def main():
    for model, effort in [("claude-opus-5-5", "high"), ("claude-sonnet-5-5", "high"), ("claude-haiku-5-5", "high")]:
        res = {"summarized": [], "omitted": []}
        for rep in range(2):
            for q in Q:
                for d in (("summarized", "omitted") if rep % 2 == 0 else ("omitted", "summarized")):
                    try:
                        fx, out = await one(model, effort, d, q); res[d].append((fx, out))
                    except anthropic.APIStatusError as e:
                        print("err", model, d, e.status_code)
        for d, v in res.items():
            print(f"{model} effort={effort} {d:10}: ttft median={st.median(x[0] for x in v):.2f}s  runs={[round(x[0],2) for x in v]} out_tokens median={st.median(x[1] for x in v)}", flush=True)
asyncio.run(main())

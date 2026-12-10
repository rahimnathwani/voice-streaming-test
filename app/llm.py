"""Claude streaming client for the voice loop.

Request shape per reasoning choice (validated live, see scripts/probe_claude.py):
  off      -> model's off_thinking ({"type": "between_tools"} Sonnet / {"type": "disabled"} Haiku), no effort
  <effort> -> thinking {"type": "adaptive", "display": summarized|omitted} + output_config.effort

Opus/Sonnet requests use the server-side refusal fallback (beta, fallbacks="default").
History is sent as plain text only (no thinking blocks), so switching models or truncating
an interrupted reply never trips the thinking-block replay checks.
"""

import time
from collections.abc import Awaitable, Callable

import anthropic

from .catalog import LLM_BY_ID

DEFAULT_SYSTEM = (
    "You are a friendly, helpful voice assistant in a live spoken conversation. "
    "Everything you write is converted to speech, so: talk naturally in plain sentences; "
    "never use markdown, bullet points, headings, code blocks, emoji, or URLs; "
    "keep replies short (one to three sentences) unless the user asks for detail; "
    "write numbers, symbols, and abbreviations the way they should be spoken. "
    "The user's words come from speech recognition and may contain recognition errors; "
    "infer what they most likely meant. "
    "If one of your earlier replies ends with '…', the user interrupted you at that point "
    "and did not hear the rest."
)


def build_params(model_id: str, reasoning: str, show_thinking: bool, system: str, messages: list[dict]) -> dict:
    spec = LLM_BY_ID[model_id]
    if reasoning not in spec["reasoning"]:
        raise ValueError(f"{reasoning!r} is not a valid reasoning option for {model_id}")
    p: dict = {
        "model": model_id,
        "max_tokens": 4096,
        "system": system or DEFAULT_SYSTEM,
        "messages": messages,
        "cache_control": {"type": "ephemeral"},
    }
    if reasoning == "off":
        p["thinking"] = spec["off_thinking"]
    else:
        p["thinking"] = {"type": "adaptive", "display": "summarized" if show_thinking else "omitted"}
        p["output_config"] = {"effort": reasoning}
    return p


class Claude:
    def __init__(self):
        self.client = anthropic.AsyncAnthropic(max_retries=1)

    async def stream(
        self,
        params: dict,
        on_thinking: Callable[[str], Awaitable[None]],
        on_text: Callable[[str], Awaitable[None]],
        marks: dict,
    ) -> dict:
        """Stream one reply. Fills `marks` with perf_counter timestamps as events happen
        (so a cancelled stream still leaves partial timings). Returns a result dict."""
        use_fb = LLM_BY_ID[params["model"]]["fallbacks"]
        marks["request"] = time.perf_counter()
        if use_fb:
            cm = self.client.beta.messages.stream(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params
            )
        else:
            cm = self.client.messages.stream(**params)
        block_types = []
        async with cm as s:
            marks["headers"] = time.perf_counter()
            request_id = None
            try:
                request_id = s.response.headers.get("request-id")
            except Exception:  # noqa: BLE001
                pass
            marks["request_id"] = request_id
            async for ev in s:
                if ev.type == "message_start":
                    marks.setdefault("message_start", time.perf_counter())
                elif ev.type == "content_block_start":
                    block_types.append(ev.content_block.type)
                    if ev.content_block.type == "thinking":
                        marks.setdefault("thinking_start", time.perf_counter())
                elif ev.type == "content_block_delta":
                    if ev.delta.type == "thinking_delta":
                        if ev.delta.thinking:
                            marks.setdefault("first_thinking", time.perf_counter())
                            await on_thinking(ev.delta.thinking)
                    elif ev.delta.type == "text_delta":
                        marks.setdefault("first_text", time.perf_counter())
                        await on_text(ev.delta.text)
            final = await s.get_final_message()
        marks["done"] = time.perf_counter()
        return {
            "fallback_used": use_fb,
            "request_id": request_id,
            "block_types": block_types,
            "message": final.model_dump(mode="json"),
            "stop_reason": final.stop_reason,
            "usage": final.usage.model_dump(mode="json") if final.usage else None,
        }

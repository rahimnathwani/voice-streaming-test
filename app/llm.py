"""Streaming LLM client for the voice loop (Anthropic Messages API + OpenAI/DeepSeek Responses API).

Anthropic request shape per reasoning choice (validated live, see scripts/probe_claude.py):
  off      -> model's off_thinking ({"type": "between_tools"} Sonnet / {"type": "disabled"} Haiku), no effort
  <effort> -> thinking {"type": "adaptive", "display": summarized|omitted} + output_config.effort

Responses API request shape (OpenAI, DeepSeek):
  off      -> reasoning.effort = "none"
  <effort> -> reasoning.effort = <effort> (+ reasoning.summary = "auto" on OpenAI when show_thinking)
  store=False, stream=True, instructions=system, input=messages

History is sent as plain text only (no thinking/reasoning items), so switching models/providers
or truncating an interrupted reply never trips provider replay checks.
"""

import json
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable

import anthropic
import httpx

from .catalog import LLM_BY_ID, LLMModel

FALLBACK_BETA = "server-side-fallback-2026-07-01"

# provider -> (api_key_env, base_url_env, default_base_url)
RESPONSES_PROVIDERS: dict[str, tuple[str, str, str]] = {
    "openai": ("OPENAI_API_KEY", "OPENAI_BASE_URL", "https://api.openai.com/v1"),
    "deepseek": ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
}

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
    if reasoning not in spec.reasoning:
        raise ValueError(f"{reasoning!r} is not a valid reasoning option for {model_id}")
    if spec.api == "anthropic":
        p: dict = {
            "model": model_id,
            "max_tokens": 4096,
            "system": system or DEFAULT_SYSTEM,
            "messages": messages,
            "cache_control": {"type": "ephemeral"},
        }
        if reasoning == "off":
            p["thinking"] = spec.off_thinking
        else:
            p["thinking"] = {"type": "adaptive", "display": "summarized" if show_thinking else "omitted"}
            p["output_config"] = {"effort": reasoning}
        return p
    if spec.api == "responses":
        effort = "none" if reasoning == "off" else reasoning
        reasoning_cfg: dict[str, str] = {"effort": effort}
        if reasoning != "off" and show_thinking and spec.provider == "openai":
            reasoning_cfg["summary"] = "auto"
        return {
            "model": model_id,
            "instructions": system or DEFAULT_SYSTEM,
            "input": messages,
            "max_output_tokens": 4096,
            "store": False,
            "stream": True,
            "reasoning": reasoning_cfg,
        }
    raise ValueError(f"Unsupported LLM API {spec.api!r} for {model_id}")


async def _iter_sse(lines: AsyncIterator[str]) -> AsyncIterator[tuple[str | None, str]]:
    """Parse SSE lines into (event_name, data) pairs, skipping comments and [DONE]."""
    event_name: str | None = None
    data_lines: list[str] = []
    async for raw in lines:
        line = raw.rstrip("\r")
        if line == "":
            if data_lines:
                payload = "\n".join(data_lines)
                ev_name = event_name
                event_name = None
                data_lines.clear()
                if payload != "[DONE]":
                    yield ev_name, payload
            else:
                event_name = None
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        payload = "\n".join(data_lines)
        if payload != "[DONE]":
            yield event_name, payload


def _error_detail(raw: bytes | dict) -> str:
    if isinstance(raw, bytes):
        text = raw.decode(errors="replace")
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return text[:300]
    else:
        obj = raw
    if isinstance(obj, dict):
        err = obj.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if obj.get("message"):
            return str(obj["message"])
    return json.dumps(obj)[:300]


class LLMClient:
    def __init__(
        self,
        keys: dict[str, str] | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.keys = dict(keys) if keys else {}
        self._http_transport = http_transport
        self._anthropic: anthropic.AsyncAnthropic | None = None
        self._http_clients: dict[str, httpx.AsyncClient] = {}

    def _key(self, name: str) -> str:
        return self.keys.get(name) or os.environ.get(name, "")

    def _get_anthropic(self) -> anthropic.AsyncAnthropic:
        api_key = self._key("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set")
        if self._anthropic is None:
            self._anthropic = anthropic.AsyncAnthropic(api_key=api_key, max_retries=1)
        return self._anthropic

    def _get_http(self, provider: str) -> httpx.AsyncClient:
        client = self._http_clients.get(provider)
        if client is None:
            kw: dict = {"timeout": httpx.Timeout(connect=15.0, read=120.0, write=15.0, pool=15.0)}
            if self._http_transport is not None:
                kw["transport"] = self._http_transport
            client = httpx.AsyncClient(**kw)
            self._http_clients[provider] = client
        return client

    async def close(self):
        if self._anthropic is not None:
            await self._anthropic.close()
            self._anthropic = None
        for client in self._http_clients.values():
            await client.aclose()
        self._http_clients.clear()

    async def stream(
        self,
        params: dict,
        on_thinking: Callable[[str], Awaitable[None]],
        on_text: Callable[[str], Awaitable[None]],
        marks: dict,
    ) -> dict:
        """Stream one reply. Fills `marks` with perf_counter timestamps as events happen
        (so a cancelled stream still leaves partial timings). Returns a result dict."""
        spec = LLM_BY_ID[params["model"]]
        if spec.api == "anthropic":
            return await self._stream_anthropic(spec, params, on_thinking, on_text, marks)
        if spec.api == "responses":
            return await self._stream_responses(spec, params, on_thinking, on_text, marks)
        raise ValueError(f"Unsupported LLM API {spec.api!r}")

    async def _stream_anthropic(
        self,
        spec: LLMModel,
        params: dict,
        on_thinking: Callable[[str], Awaitable[None]],
        on_text: Callable[[str], Awaitable[None]],
        marks: dict,
    ) -> dict:
        client = self._get_anthropic()
        use_fb = spec.fallbacks
        marks["request"] = time.perf_counter()
        if use_fb:
            cm = client.beta.messages.stream(betas=[FALLBACK_BETA], fallbacks="default", **params)
        else:
            cm = client.messages.stream(**params)
        block_types = []
        async with cm as s:
            marks["headers"] = time.perf_counter()
            request_id = s.request_id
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
                    elif ev.delta.type == "text_delta" and ev.delta.text:
                        marks.setdefault("first_text", time.perf_counter())
                        await on_text(ev.delta.text)
            final = await s.get_final_message()
        marks["done"] = time.perf_counter()
        return {
            "fallback_enabled": use_fb,
            "request_id": request_id,
            "block_types": block_types,
            "message": final.model_dump(mode="json"),
            "stop_reason": final.stop_reason,
            "usage": final.usage.model_dump(mode="json") if final.usage else None,
        }

    async def _stream_responses(
        self,
        spec: LLMModel,
        params: dict,
        on_thinking: Callable[[str], Awaitable[None]],
        on_text: Callable[[str], Awaitable[None]],
        marks: dict,
    ) -> dict:
        env_key, base_env, default_base = RESPONSES_PROVIDERS[spec.provider]
        api_key = self._key(env_key)
        if not api_key:
            raise ValueError(f"{env_key} is not set")
        base_url = (self._key(base_env) or default_base).rstrip("/")
        url = f"{base_url}/responses"
        client = self._get_http(spec.provider)
        block_types: list[str] = []
        final_response = None
        refusal = False

        marks["request"] = time.perf_counter()
        async with client.stream(
            "POST",
            url,
            json=params,
            headers={"Authorization": f"Bearer {api_key}", "Accept": "text/event-stream"},
        ) as resp:
            marks["headers"] = time.perf_counter()
            if req_id := resp.headers.get("x-request-id"):
                marks["request_id"] = req_id
            if resp.status_code >= 400:
                detail = _error_detail(await resp.aread())
                raise RuntimeError(f"{spec.provider} HTTP {resp.status_code}: {detail}")

            async for event_name, payload in _iter_sse(resp.aiter_lines()):
                ev = json.loads(payload)
                typ = ev.get("type") or event_name
                if typ == "response.created":
                    marks.setdefault("message_start", time.perf_counter())
                    if resp_id := (ev.get("response") or {}).get("id"):
                        marks.setdefault("request_id", resp_id)
                elif typ == "response.output_item.added":
                    if item_type := (ev.get("item") or {}).get("type"):
                        block_types.append(item_type)
                        if item_type == "reasoning":
                            marks.setdefault("thinking_start", time.perf_counter())
                elif typ in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                    if delta := ev.get("delta"):
                        marks.setdefault("first_thinking", time.perf_counter())
                        await on_thinking(delta)
                elif typ == "response.output_text.delta":
                    if delta := ev.get("delta"):
                        marks.setdefault("first_text", time.perf_counter())
                        await on_text(delta)
                elif typ == "response.refusal.delta":
                    refusal = True
                elif typ in ("response.completed", "response.incomplete"):
                    final_response = ev.get("response") or {}
                    break
                elif typ == "response.failed":
                    err = (ev.get("response") or {}).get("error") or ev
                    raise RuntimeError(f"{spec.provider} response failed: {_error_detail(err)}")
                elif typ == "error":
                    raise RuntimeError(f"{spec.provider} stream error: {_error_detail(ev)}")

        marks["done"] = time.perf_counter()
        if final_response is None:
            raise RuntimeError(f"{spec.provider} stream ended before a terminal response event")
        status = final_response.get("status")
        if refusal:
            stop_reason = "refusal"
        elif status == "incomplete":
            stop_reason = (final_response.get("incomplete_details") or {}).get("reason") or "incomplete"
        else:
            stop_reason = status or "completed"

        return {
            "fallback_enabled": False,
            "request_id": marks.get("request_id"),
            "block_types": block_types,
            "message": final_response,
            "stop_reason": stop_reason,
            "usage": final_response.get("usage"),
        }

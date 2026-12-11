import asyncio
import json

import httpx
import pytest

from app.catalog import LLM_MODELS
from app.llm import DEFAULT_SYSTEM, LLMClient, build_params

MSGS = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    "model",
    [m for m in LLM_MODELS if m.api == "anthropic" and "off" in m.reasoning],
    ids=lambda m: m.id,
)
def test_off_uses_the_models_own_off_switch_and_no_effort(model):
    p = build_params(model.id, "off", True, "", MSGS)
    assert p["thinking"] == model.off_thinking
    assert "output_config" not in p


def test_effort_uses_adaptive_thinking_with_display():
    p = build_params("claude-sonnet-5-5", "high", False, "be brief", MSGS)
    assert p["thinking"] == {"type": "adaptive", "display": "omitted"}
    assert p["output_config"] == {"effort": "high"}
    assert p["system"] == "be brief"
    assert build_params("claude-sonnet-5-5", "high", True, "", MSGS)["thinking"]["display"] == "summarized"


def test_empty_system_prompt_falls_back_to_default():
    assert build_params("claude-haiku-5-5", "off", False, "", MSGS)["system"] == DEFAULT_SYSTEM


def test_opus_cannot_turn_thinking_off():
    with pytest.raises(ValueError, match="not a valid reasoning option"):
        build_params("claude-opus-5-5", "off", False, "", MSGS)


def test_prompt_caching_is_on():
    assert build_params("claude-haiku-5-5", "low", False, "", MSGS)["cache_control"] == {"type": "ephemeral"}


def test_responses_params_for_openai_and_deepseek():
    off = build_params("gpt-5.4", "off", True, "", MSGS)
    assert off == {
        "model": "gpt-5.4",
        "instructions": DEFAULT_SYSTEM,
        "input": MSGS,
        "max_output_tokens": 4096,
        "store": False,
        "stream": True,
        "reasoning": {"effort": "none"},
    }

    oai_sum = build_params("gpt-5.4-mini", "high", True, "stay concise", MSGS)
    assert oai_sum["instructions"] == "stay concise"
    assert oai_sum["reasoning"] == {"effort": "high", "summary": "auto"}

    oai_nosum = build_params("gpt-5.4-nano", "medium", False, "", MSGS)
    assert oai_nosum["reasoning"] == {"effort": "medium"}

    ds_high = build_params("deepseek-flash", "high", True, "", MSGS)
    assert ds_high["reasoning"] == {"effort": "high"}  # DeepSeek doesn't take summary="auto"

    with pytest.raises(ValueError, match="not a valid reasoning option"):
        build_params("deepseek-v4-pro", "medium", False, "", MSGS)


def _sse(events: list[tuple[str, dict]]) -> bytes:
    chunks = []
    for name, payload in events:
        chunks.append(f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode())
    chunks.append(b"data: [DONE]\n\n")
    return b"".join(chunks)


def test_responses_stream_openai_and_deepseek():
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if request.url.host == "api.openai.com":
            body = _sse(
                [
                    ("response.created", {"type": "response.created", "response": {"id": "resp_oai"}}),
                    (
                        "response.output_item.added",
                        {"type": "response.output_item.added", "item": {"type": "reasoning"}},
                    ),
                    (
                        "response.reasoning_summary_text.delta",
                        {"type": "response.reasoning_summary_text.delta", "delta": "plan "},
                    ),
                    ("response.output_item.added", {"type": "response.output_item.added", "item": {"type": "message"}}),
                    ("response.output_text.delta", {"type": "response.output_text.delta", "delta": "Hello "}),
                    ("response.output_text.delta", {"type": "response.output_text.delta", "delta": "world."}),
                    (
                        "response.completed",
                        {
                            "type": "response.completed",
                            "response": {
                                "id": "resp_oai",
                                "status": "completed",
                                "usage": {"input_tokens": 10, "output_tokens": 5},
                            },
                        },
                    ),
                ]
            )
            return httpx.Response(200, content=body, headers={"x-request-id": "req_oai_hdr"})

        body = _sse(
            [
                ("response.created", {"type": "response.created", "response": {"id": "resp_ds"}}),
                ("response.output_item.added", {"type": "response.output_item.added", "item": {"type": "reasoning"}}),
                ("response.reasoning_text.delta", {"type": "response.reasoning_text.delta", "delta": "thinking..."}),
                ("response.output_item.added", {"type": "response.output_item.added", "item": {"type": "message"}}),
                ("response.output_text.delta", {"type": "response.output_text.delta", "delta": "DeepSeek hi"}),
                (
                    "response.completed",
                    {
                        "type": "response.completed",
                        "response": {"id": "resp_ds", "status": "completed", "usage": {"total_tokens": 20}},
                    },
                ),
            ]
        )
        return httpx.Response(200, content=body)

    async def go():
        client = LLMClient(
            keys={
                "OPENAI_API_KEY": "sk-oai-test",
                "DEEPSEEK_API_KEY": "sk-ds-test",
                "DEEPSEEK_BASE_URL": "https://ds.example.test/v1",
            },
            http_transport=httpx.MockTransport(handler),
        )
        try:
            th, tx, marks = [], [], {}

            async def on_th(d):
                th.append(d)

            async def on_tx(d):
                tx.append(d)

            res = await client.stream(build_params("gpt-5.4-mini", "low", True, "", MSGS), on_th, on_tx, marks)
            assert str(seen_requests[0].url) == "https://api.openai.com/v1/responses"
            assert seen_requests[0].headers["authorization"] == "Bearer sk-oai-test"
            assert th == ["plan "] and tx == ["Hello ", "world."]
            assert res["request_id"] == "req_oai_hdr"
            assert res["block_types"] == ["reasoning", "message"]
            assert res["stop_reason"] == "completed"
            assert res["usage"] == {"input_tokens": 10, "output_tokens": 5}
            assert {
                "request",
                "headers",
                "message_start",
                "thinking_start",
                "first_thinking",
                "first_text",
                "done",
            } <= marks.keys()

            th2, tx2, marks2 = [], [], {}

            async def on_th2(d):
                th2.append(d)

            async def on_tx2(d):
                tx2.append(d)

            res2 = await client.stream(build_params("deepseek-flash", "high", False, "", MSGS), on_th2, on_tx2, marks2)
            assert str(seen_requests[1].url) == "https://ds.example.test/v1/responses"
            assert seen_requests[1].headers["authorization"] == "Bearer sk-ds-test"
            assert th2 == ["thinking..."] and tx2 == ["DeepSeek hi"]
            assert res2["request_id"] == "resp_ds"
            assert res2["stop_reason"] == "completed"
        finally:
            await client.close()

    asyncio.run(go())


def test_responses_refusal_and_incomplete():
    def handler(request: httpx.Request) -> httpx.Response:
        if b"gpt-5.4-nano" in request.content:
            body = _sse(
                [
                    ("response.refusal.delta", {"type": "response.refusal.delta", "delta": "No."}),
                    ("response.completed", {"type": "response.completed", "response": {"status": "completed"}}),
                ]
            )
        else:
            body = _sse(
                [
                    (
                        "response.incomplete",
                        {
                            "type": "response.incomplete",
                            "response": {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
                        },
                    ),
                ]
            )
        return httpx.Response(200, content=body)

    async def go():
        client = LLMClient(
            keys={"OPENAI_API_KEY": "sk-oai-test"},
            http_transport=httpx.MockTransport(handler),
        )
        try:
            noop = lambda d: asyncio.sleep(0)  # noqa: E731
            r1 = await client.stream(build_params("gpt-5.4-nano", "off", False, "", MSGS), noop, noop, {})
            assert r1["stop_reason"] == "refusal"

            r2 = await client.stream(build_params("gpt-5.4", "low", False, "", MSGS), noop, noop, {})
            assert r2["stop_reason"] == "max_output_tokens"
        finally:
            await client.close()

    asyncio.run(go())


def test_responses_errors_missing_key_http_status_and_sse_failed(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        if b"gpt-5.4-mini" in request.content:
            return httpx.Response(401, json={"error": {"message": "bad api key"}})
        body = _sse(
            [
                (
                    "response.failed",
                    {"type": "response.failed", "response": {"error": {"message": "server exploded"}}},
                )
            ]
        )
        return httpx.Response(200, content=body)

    async def go():
        noop = lambda d: asyncio.sleep(0)  # noqa: E731
        no_key = LLMClient(keys={}, http_transport=httpx.MockTransport(handler))
        try:
            with pytest.raises(ValueError, match="OPENAI_API_KEY is not set"):
                await no_key.stream(build_params("gpt-5.4", "off", False, "", MSGS), noop, noop, {})
        finally:
            await no_key.close()

        client = LLMClient(keys={"OPENAI_API_KEY": "sk-oai"}, http_transport=httpx.MockTransport(handler))
        try:
            with pytest.raises(RuntimeError, match="openai HTTP 401: bad api key"):
                await client.stream(build_params("gpt-5.4-mini", "off", False, "", MSGS), noop, noop, {})

            with pytest.raises(RuntimeError, match="openai response failed: server exploded"):
                await client.stream(build_params("gpt-5.4", "off", False, "", MSGS), noop, noop, {})
        finally:
            await client.close()

    asyncio.run(go())


def test_responses_clean_eof_without_terminal_event_is_a_failure():
    def handler(request):
        body = _sse([("response.output_text.delta", {"delta": "Half an answer"})])
        return httpx.Response(200, content=body)

    async def go():
        client = LLMClient({"OPENAI_API_KEY": "unused"}, http_transport=httpx.MockTransport(handler))
        text = []

        async def collect(delta):
            text.append(delta)

        try:
            with pytest.raises(RuntimeError, match="terminal response"):
                await client.stream(build_params("gpt-5.4", "off", False, "", MSGS), collect, collect, {})
            assert text == ["Half an answer"]
        finally:
            await client.close()

    asyncio.run(go())

import pytest

from app.catalog import LLM_MODELS
from app.llm import DEFAULT_SYSTEM, build_params

MSGS = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("model", [m for m in LLM_MODELS if "off" in m["reasoning"]], ids=lambda m: m["id"])
def test_off_uses_the_models_own_off_switch_and_no_effort(model):
    p = build_params(model["id"], "off", True, "", MSGS)
    assert p["thinking"] == model["off_thinking"]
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

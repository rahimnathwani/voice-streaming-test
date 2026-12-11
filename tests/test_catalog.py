from dataclasses import FrozenInstanceError

import pytest

from app.catalog import LLM_MODELS, REASONING_LABELS, STT_ENGINES, TTS_ENGINES, public_catalog

STT_KINDS = {"deepgram", "mlx_session", "mlx_redecode"}
TTS_KINDS = {"deepgram", "kokoro", "qwen3"}
LLM_PROVIDERS = {"anthropic", "openai", "deepseek"}
LLM_APIS = {"anthropic", "responses"}


def test_ids_are_unique():
    for engines in (LLM_MODELS, STT_ENGINES, TTS_ENGINES):
        ids = [e.id for e in engines]
        assert len(ids) == len(set(ids))


def test_every_reasoning_option_has_a_label():
    for m in LLM_MODELS:
        assert m.provider in LLM_PROVIDERS
        assert m.api in LLM_APIS
        assert set(m.reasoning) <= REASONING_LABELS.keys()
        if m.api == "anthropic":
            assert ("off" in m.reasoning) == (m.off_thinking is not None)


def test_engines_are_complete():
    for e in STT_ENGINES:
        assert e.kind in STT_KINDS
        assert e.kind == "deepgram" or e.repo
    for e in TTS_ENGINES:
        assert e.kind in TTS_KINDS and e.voices
    for e in (*STT_ENGINES, *TTS_ENGINES):
        for opt in e.options.values():
            assert opt.default in opt.values


def test_specs_are_frozen():
    with pytest.raises(FrozenInstanceError):
        LLM_MODELS[0].id = "other"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        STT_ENGINES[0].kind = "other"  # type: ignore[misc]


def test_public_catalog_has_no_internal_fields():
    cat = public_catalog()
    assert all("repo" not in e and "kind" not in e for e in cat["stt"] + cat["tts"])
    assert all("provider" in m and "api" in m for m in cat["llm_models"])

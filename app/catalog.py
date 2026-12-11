"""Everything the UI can choose from: LLM models + reasoning, STT engines, TTS engines, voices.

`method` strings are shown verbatim in the UI so the streaming technique is always visible.
"""

from dataclasses import asdict, dataclass, field
from functools import cached_property

from .turn import TURN_BOUNDS, TurnParams

# ---------------------------------------------------------------- Claude
# Reasoning options per model, verified against the live API (scripts/probe_claude.py):
#  - Opus 5.5 rejects any form of thinking-off (400 at every effort).
#  - Sonnet 5.5 turns thinking off with {"type": "between_tools"} (effort <= high).
#  - Haiku 5.5 turns thinking off with {"type": "disabled"} (effort <= high).
EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")

REASONING_LABELS: dict[str, str] = {
    "off": "Off (no thinking)",
    "low": "Low effort",
    "medium": "Medium effort",
    "high": "High effort",
    "xhigh": "Extra-high effort",
    "max": "Max effort",
}


@dataclass(frozen=True)
class OptionSpec:
    label: str
    values: tuple[int | float | str, ...]
    default: int | float | str

    def to_public(self) -> dict:
        return {"label": self.label, "values": list(self.values), "default": self.default}


@dataclass(frozen=True)
class VoiceSpec:
    id: str
    label: str

    def to_public(self) -> dict:
        return {"id": self.id, "label": self.label}


@dataclass(frozen=True)
class LLMModel:
    id: str
    label: str
    provider: str
    api: str
    reasoning: tuple[str, ...]
    off_thinking: dict | None = None
    fallbacks: bool = False

    def to_public(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "provider": self.provider,
            "api": self.api,
            "reasoning": [{"id": r, "label": REASONING_LABELS[r]} for r in self.reasoning],
        }


@dataclass(frozen=True)
class STTEngineSpec:
    id: str
    label: str
    kind: str
    method: str
    options: dict[str, OptionSpec] = field(default_factory=dict)
    model: str | None = None
    repo: str | None = None
    processor_repo: str | None = None
    gen_kwargs: dict[str, object] = field(default_factory=dict)

    def default_option(self, name: str) -> int | float | str:
        return self.options[name].default

    def to_public(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "method": self.method,
            "options": {k: opt.to_public() for k, opt in self.options.items()},
        }


@dataclass(frozen=True)
class TTSEngineSpec:
    id: str
    label: str
    kind: str
    method: str
    voices: tuple[VoiceSpec, ...]
    options: dict[str, OptionSpec] = field(default_factory=dict)
    repo: str | None = None

    @cached_property
    def voice_ids(self) -> frozenset[str]:
        return frozenset(v.id for v in self.voices)

    @property
    def default_voice(self) -> str:
        return self.voices[0].id

    def default_option(self, name: str) -> int | float | str:
        return self.options[name].default

    def to_public(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "method": self.method,
            "options": {k: opt.to_public() for k, opt in self.options.items()},
            "voices": [v.to_public() for v in self.voices],
        }


LLM_MODELS: tuple[LLMModel, ...] = (
    LLMModel(
        id="claude-opus-5-5",
        label="Claude Opus 5.5",
        provider="anthropic",
        api="anthropic",
        reasoning=EFFORTS,
        off_thinking=None,
        fallbacks=True,
    ),
    LLMModel(
        id="claude-sonnet-5-5",
        label="Claude Sonnet 5.5",
        provider="anthropic",
        api="anthropic",
        reasoning=("off", *EFFORTS),
        off_thinking={"type": "between_tools"},
        fallbacks=True,
    ),
    LLMModel(
        id="claude-haiku-5-5",
        label="Claude Haiku 5.5",
        provider="anthropic",
        api="anthropic",
        reasoning=("off", *EFFORTS),
        off_thinking={"type": "disabled"},
        fallbacks=False,  # no server-side refusal fallback for Haiku
    ),
    LLMModel(
        id="gpt-5.4",
        label="OpenAI GPT-5.4",
        provider="openai",
        api="responses",
        reasoning=("off", "low", "medium", "high", "xhigh"),
    ),
    LLMModel(
        id="gpt-5.4-mini",
        label="OpenAI GPT-5.4 mini",
        provider="openai",
        api="responses",
        reasoning=("off", "low", "medium", "high", "xhigh"),
    ),
    LLMModel(
        id="gpt-5.4-nano",
        label="OpenAI GPT-5.4 nano",
        provider="openai",
        api="responses",
        reasoning=("off", "low", "medium", "high", "xhigh"),
    ),
    LLMModel(
        id="deepseek-flash",
        label="DeepSeek Flash (V4.1)",
        provider="deepseek",
        api="responses",
        reasoning=("off", "low", "high", "max"),
    ),
    LLMModel(
        id="deepseek-v4-pro",
        label="DeepSeek V4 Pro",
        provider="deepseek",
        api="responses",
        reasoning=("off", "low", "high", "max"),
    ),
)
LLM_BY_ID: dict[str, LLMModel] = {m.id: m for m in LLM_MODELS}

# ---------------------------------------------------------------- STT
STT_ENGINES: tuple[STTEngineSpec, ...] = (
    STTEngineSpec(
        id="deepgram-nova-3",
        label="Deepgram Nova-3 (cloud)",
        kind="deepgram",
        model="nova-3",
        method="Native streaming: audio streamed over WebSocket, interim + final results",
    ),
    STTEngineSpec(
        id="nemotron-3.5-streaming",
        label="NVIDIA Nemotron 3.5 streaming ASR 0.6B (local, MLX 8-bit)",
        kind="mlx_session",
        repo="mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit",
        method="Native streaming: cache-aware FastConformer-RNNT, incremental decode every 80 ms",
        options={
            "transcription_delay_ms": OptionSpec(
                label="Lookahead / latency",
                values=(80, 320, 560, 1120),
                default=320,
            ),
        },
    ),
    STTEngineSpec(
        id="parakeet-tdt-0.6b-v3",
        label="NVIDIA Parakeet TDT 0.6B v3 (local, MLX)",
        kind="mlx_redecode",
        repo="mlx-community/parakeet-tdt-0.6b-v3",
        method="Pseudo-streaming: re-transcribes the whole utterance so far every N ms",
        options={
            "redecode_ms": OptionSpec(label="Re-decode interval", values=(250, 400, 600, 1000), default=400),
        },
    ),
    STTEngineSpec(
        id="cohere-transcribe-2-nano",
        label="Cohere Transcribe 2 Nano 0.45B (local, MLX)",
        kind="mlx_redecode",
        repo="CohereLabs/cohere-transcribe-2.0-nano",  # mlx-audio cohere_asr_v2 loads it directly
        gen_kwargs={"language": "en", "transcript_mode": "clean"},  # clean drops "uh"/"um"
        method="Pseudo-streaming: re-transcribes the whole utterance so far every N ms",
        options={
            "redecode_ms": OptionSpec(label="Re-decode interval", values=(150, 250, 400, 600), default=250),
        },
    ),
    STTEngineSpec(
        id="cohere-transcribe-2-full",
        label="Cohere Transcribe 2 Full 2B (local, MLX bf16, ~4.3 GB)",
        kind="mlx_redecode",
        repo="CohereLabs/cohere-transcribe-2.0",
        gen_kwargs={"language": "en", "transcript_mode": "clean"},
        method="Pseudo-streaming: re-transcribes the whole utterance so far every N ms",
        options={
            "redecode_ms": OptionSpec(label="Re-decode interval", values=(250, 400, 600, 1000), default=400),
        },
    ),
    STTEngineSpec(
        id="qwen3-asr-0.6b",
        label="Qwen3-ASR 0.6B (local, MLX 8-bit)",
        kind="mlx_redecode",
        repo="mlx-community/Qwen3-ASR-0.6B-8bit",
        gen_kwargs={"language": "English"},
        method="Pseudo-streaming: re-transcribes the whole utterance so far every N ms",
        options={
            "redecode_ms": OptionSpec(label="Re-decode interval", values=(400, 600, 1000), default=600),
        },
    ),
    STTEngineSpec(
        id="qwen3-asr-1.7b",
        label="Qwen3-ASR 1.7B (local, MLX 8-bit)",
        kind="mlx_redecode",
        repo="mlx-community/Qwen3-ASR-1.7B-8bit",
        gen_kwargs={"language": "English"},
        method="Pseudo-streaming: re-transcribes the whole utterance so far every N ms",
        options={
            "redecode_ms": OptionSpec(label="Re-decode interval", values=(600, 1000, 1500), default=1000),
        },
    ),
    STTEngineSpec(
        id="whisper-large-v3-turbo",
        label="Whisper large-v3-turbo (local, MLX)",
        kind="mlx_redecode",
        repo="mlx-community/whisper-large-v3-turbo",
        processor_repo="openai/whisper-large-v3-turbo",  # cached MLX repo lacks tokenizer files
        gen_kwargs={"language": "en"},
        method="Pseudo-streaming: re-transcribes the whole utterance so far every N ms",
        options={
            "redecode_ms": OptionSpec(label="Re-decode interval", values=(600, 1000, 1500), default=1000),
        },
    ),
)
STT_BY_ID: dict[str, STTEngineSpec] = {e.id: e for e in STT_ENGINES}

# ---------------------------------------------------------------- TTS
DEEPGRAM_VOICES: tuple[VoiceSpec, ...] = (
    VoiceSpec("aura-2-thalia-en", "Thalia: F, US, clear, energetic"),
    VoiceSpec("aura-2-andromeda-en", "Andromeda: F, US, casual, expressive"),
    VoiceSpec("aura-2-helena-en", "Helena: F, US, caring, natural"),
    VoiceSpec("aura-2-asteria-en", "Asteria: F, US, clear, knowledgeable"),
    VoiceSpec("aura-2-athena-en", "Athena: F, US, calm, professional"),
    VoiceSpec("aura-2-pandora-en", "Pandora: F, British, smooth, calm"),
    VoiceSpec("aura-2-theia-en", "Theia: F, Australian, expressive"),
    VoiceSpec("aura-2-apollo-en", "Apollo: M, US, confident, casual"),
    VoiceSpec("aura-2-arcas-en", "Arcas: M, US, natural, smooth"),
    VoiceSpec("aura-2-orion-en", "Orion: M, US, approachable, calm"),
    VoiceSpec("aura-2-orpheus-en", "Orpheus: M, US, professional, clear"),
    VoiceSpec("aura-2-zeus-en", "Zeus: M, US, deep, trustworthy"),
    VoiceSpec("aura-2-draco-en", "Draco: M, British, warm baritone"),
    VoiceSpec("aura-2-hyperion-en", "Hyperion: M, Australian, caring"),
)
KOKORO_VOICES: tuple[VoiceSpec, ...] = (
    VoiceSpec("af_heart", "Heart: F, US"),
    VoiceSpec("af_bella", "Bella: F, US"),
    VoiceSpec("af_nicole", "Nicole: F, US, whispery"),
    VoiceSpec("af_sarah", "Sarah: F, US"),
    VoiceSpec("af_nova", "Nova: F, US"),
    VoiceSpec("am_michael", "Michael: M, US"),
    VoiceSpec("am_fenrir", "Fenrir: M, US"),
    VoiceSpec("am_puck", "Puck: M, US"),
    VoiceSpec("am_onyx", "Onyx: M, US"),
    VoiceSpec("bf_emma", "Emma: F, British"),
    VoiceSpec("bf_isabella", "Isabella: F, British"),
    VoiceSpec("bm_george", "George: M, British"),
    VoiceSpec("bm_fable", "Fable: M, British"),
)
QWEN3_VOICES: tuple[VoiceSpec, ...] = (
    VoiceSpec("ryan", "Ryan: M, English native"),
    VoiceSpec("aiden", "Aiden: M, English native"),
    VoiceSpec("vivian", "Vivian: F (Chinese native)"),
    VoiceSpec("serena", "Serena: F (Chinese native)"),
    VoiceSpec("ono_anna", "Ono Anna: F (Japanese native)"),
    VoiceSpec("sohee", "Sohee: F (Korean native)"),
    VoiceSpec("uncle_fu", "Uncle Fu: M (Chinese native)"),
    VoiceSpec("dylan", "Dylan: M (Beijing dialect)"),
    VoiceSpec("eric", "Eric: M (Sichuan dialect)"),
)

TTS_ENGINES: tuple[TTSEngineSpec, ...] = (
    TTSEngineSpec(
        id="deepgram-aura-2",
        label="Deepgram Aura-2 (cloud)",
        kind="deepgram",
        method="Native streaming: first clause, then whole sentences, pushed over WebSocket; audio streamed back",
        voices=DEEPGRAM_VOICES,
    ),
    TTSEngineSpec(
        id="kokoro-82m",
        label="Kokoro 82M (local, MLX)",
        kind="kokoro",
        repo="mlx-community/Kokoro-82M-bf16",
        method="Segment-chunked (first clause, then whole sentences): each segment synthesized whole, then sent",
        voices=KOKORO_VOICES,
    ),
    TTSEngineSpec(
        id="qwen3-tts-1.7b",
        label="Qwen3-TTS 1.7B CustomVoice (local, MLX)",
        kind="qwen3",
        repo="mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
        method="Segment-chunked (first clause, then whole sentences), audio streamed every N s within each segment",
        voices=QWEN3_VOICES,
        options={
            "streaming_interval": OptionSpec(
                label="Audio chunk interval (s)",
                values=(0.32, 0.48, 0.64, 0.96),
                default=0.32,
            ),
        },
    ),
)
TTS_BY_ID: dict[str, TTSEngineSpec] = {e.id: e for e in TTS_ENGINES}

# ---------------------------------------------------------------- turn-taking
TURN_TAKING: dict[str, str] = {
    "vad": "Silero VAD v5 (ONNX, CPU), 32 ms frames, runs off the GPU thread so it never lags",
    "end_of_turn": "Smart Turn v3.2 (pipecat-ai, ONNX, CPU, ~26 ms): semantic end-of-turn check on each pause",
    "fallback": "Max-silence timer forces end of turn if Smart Turn keeps saying 'not done'",
    "barge_in": "Silero VAD with stricter threshold + minimum speech duration while the assistant is responding",
}

TURN_DEFAULTS: dict[str, int | float] = asdict(TurnParams())


def public_catalog() -> dict:
    """Shape sent to the browser."""
    return {
        "llm_models": [m.to_public() for m in LLM_MODELS],
        "stt": [e.to_public() for e in STT_ENGINES],
        "tts": [e.to_public() for e in TTS_ENGINES],
        "turn_taking": TURN_TAKING,
        "turn_defaults": TURN_DEFAULTS,
        "turn_bounds": {k: list(bounds) for k, bounds in TURN_BOUNDS.items()},
    }


def validate_config(cfg: dict, keys: dict[str, str]) -> TurnParams:
    """Validate the entire selection before changing any live engine."""
    for key in ("llm", "stt", "tts", "turn"):
        if not isinstance(cfg.get(key, {}), dict):
            raise ValueError(f"Expected an object for {key}.")
    if not isinstance(cfg.get("system_prompt", ""), str):
        raise ValueError("Expected text for system_prompt.")
    llm = cfg.get("llm", {})
    model = llm.get("model")
    if not isinstance(model, str) or model not in LLM_BY_ID:
        raise ValueError("Choose an LLM model.")
    if llm.get("reasoning") not in LLM_BY_ID[model].reasoning:
        raise ValueError(f"Choose a reasoning level valid for {model}.")
    if not isinstance(llm.get("show_thinking", False), bool):
        raise ValueError("Expected a boolean for show_thinking.")

    required = [f"{LLM_BY_ID[model].provider.upper()}_API_KEY"]
    for kind, engines in (("stt", STT_BY_ID), ("tts", TTS_BY_ID)):
        if kind not in cfg:
            continue
        selection = cfg[kind]
        engine = selection.get("id")
        if not isinstance(engine, str) or engine not in engines:
            raise ValueError(f"Unknown {kind.upper()} engine: {engine!r}.")
        spec = engines[engine]
        if spec.kind == "deepgram" and "DEEPGRAM_API_KEY" not in required:
            required.append("DEEPGRAM_API_KEY")
        options = selection.get("options", {})
        if not isinstance(options, dict):
            raise ValueError(f"Expected an object for {kind} options.")
        for name, value in options.items():
            option = spec.options.get(name)
            if option is None or isinstance(value, bool) or value not in option.values:
                raise ValueError(f"Invalid {name} for {engine}: {value!r}.")
        if isinstance(spec, TTSEngineSpec):
            voice = selection.get("voice")
            if voice is not None and (not isinstance(voice, str) or voice not in spec.voice_ids):
                raise ValueError(f"Unknown voice {voice!r} for {engine}.")
    params = TurnParams.from_dict(cfg.get("turn"))
    missing = [name for name in required if not keys.get(name)]
    if missing:
        raise ValueError(f"Set {' and '.join(missing)} in .env and restart the server.")
    return params

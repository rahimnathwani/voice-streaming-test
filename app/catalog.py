"""Everything the UI can choose from: Claude models + reasoning, STT engines, TTS engines, voices.

`method` strings are shown verbatim in the UI so the streaming technique is always visible.
"""

# ---------------------------------------------------------------- Claude
# Reasoning options per model, verified against the live API (scripts/probe_claude.py):
#  - Opus 5.5 rejects any form of thinking-off (400 at every effort).
#  - Sonnet 5.5 turns thinking off with {"type": "between_tools"} (effort <= high).
#  - Haiku 5.5 turns thinking off with {"type": "disabled"} (effort <= high).
EFFORTS = ["low", "medium", "high", "xhigh", "max"]

LLM_MODELS = [
    {
        "id": "claude-opus-5-5",
        "label": "Claude Opus 5.5",
        "reasoning": EFFORTS,
        "off_thinking": None,
        "fallbacks": True,
    },
    {
        "id": "claude-sonnet-5-5",
        "label": "Claude Sonnet 5.5",
        "reasoning": ["off", *EFFORTS],
        "off_thinking": {"type": "between_tools"},
        "fallbacks": True,
    },
    {
        "id": "claude-haiku-5-5",
        "label": "Claude Haiku 5.5",
        "reasoning": ["off", *EFFORTS],
        "off_thinking": {"type": "disabled"},
        "fallbacks": False,  # no server-side refusal fallback for Haiku
    },
]
LLM_BY_ID = {m["id"]: m for m in LLM_MODELS}

REASONING_LABELS = {
    "off": "Off (no thinking)",
    "low": "Low effort",
    "medium": "Medium effort",
    "high": "High effort",
    "xhigh": "Extra-high effort",
    "max": "Max effort",
}

# ---------------------------------------------------------------- STT
STT_ENGINES = [
    {
        "id": "deepgram-nova-3",
        "label": "Deepgram Nova-3 (cloud)",
        "kind": "deepgram",
        "model": "nova-3",
        "method": "Native streaming: audio streamed over WebSocket, interim + final results",
        "options": {},
    },
    {
        "id": "nemotron-3.5-streaming",
        "label": "NVIDIA Nemotron 3.5 streaming ASR 0.6B (local, MLX 8-bit)",
        "kind": "mlx_session",
        "repo": "mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit",
        "method": "Native streaming: cache-aware FastConformer-RNNT, incremental decode every 80 ms",
        "options": {
            "transcription_delay_ms": {
                "label": "Lookahead / latency",
                "values": [80, 320, 560, 1120],
                "default": 320,
            }
        },
    },
    {
        "id": "parakeet-tdt-0.6b-v3",
        "label": "NVIDIA Parakeet TDT 0.6B v3 (local, MLX)",
        "kind": "mlx_redecode",
        "repo": "mlx-community/parakeet-tdt-0.6b-v3",
        "method": "Pseudo-streaming: re-transcribes the whole utterance so far every N ms",
        "options": {"redecode_ms": {"label": "Re-decode interval", "values": [250, 400, 600, 1000], "default": 400}},
    },
    {
        "id": "cohere-transcribe-2-nano",
        "label": "Cohere Transcribe 2 Nano 0.45B (local, MLX)",
        "kind": "mlx_redecode",
        "repo": "CohereLabs/cohere-transcribe-2.0-nano",  # mlx-audio cohere_asr_v2 loads it directly
        "gen_kwargs": {"language": "en", "transcript_mode": "clean"},  # clean drops "uh"/"um"
        "method": "Pseudo-streaming: re-transcribes the whole utterance so far every N ms",
        "options": {"redecode_ms": {"label": "Re-decode interval", "values": [150, 250, 400, 600], "default": 250}},
    },
    {
        "id": "cohere-transcribe-2-full",
        "label": "Cohere Transcribe 2 Full 2B (local, MLX bf16, ~4.3 GB)",
        "kind": "mlx_redecode",
        "repo": "CohereLabs/cohere-transcribe-2.0",
        "gen_kwargs": {"language": "en", "transcript_mode": "clean"},
        "method": "Pseudo-streaming: re-transcribes the whole utterance so far every N ms",
        "options": {"redecode_ms": {"label": "Re-decode interval", "values": [250, 400, 600, 1000], "default": 400}},
    },
    {
        "id": "qwen3-asr-0.6b",
        "label": "Qwen3-ASR 0.6B (local, MLX 8-bit)",
        "kind": "mlx_redecode",
        "repo": "mlx-community/Qwen3-ASR-0.6B-8bit",
        "gen_kwargs": {"language": "English"},
        "method": "Pseudo-streaming: re-transcribes the whole utterance so far every N ms",
        "options": {"redecode_ms": {"label": "Re-decode interval", "values": [400, 600, 1000], "default": 600}},
    },
    {
        "id": "qwen3-asr-1.7b",
        "label": "Qwen3-ASR 1.7B (local, MLX 8-bit)",
        "kind": "mlx_redecode",
        "repo": "mlx-community/Qwen3-ASR-1.7B-8bit",
        "gen_kwargs": {"language": "English"},
        "method": "Pseudo-streaming: re-transcribes the whole utterance so far every N ms",
        "options": {"redecode_ms": {"label": "Re-decode interval", "values": [600, 1000, 1500], "default": 1000}},
    },
    {
        "id": "whisper-large-v3-turbo",
        "label": "Whisper large-v3-turbo (local, MLX)",
        "kind": "mlx_redecode",
        "repo": "mlx-community/whisper-large-v3-turbo",
        "processor_repo": "openai/whisper-large-v3-turbo",  # cached MLX repo lacks tokenizer files
        "gen_kwargs": {"language": "en"},
        "method": "Pseudo-streaming: re-transcribes the whole utterance so far every N ms",
        "options": {"redecode_ms": {"label": "Re-decode interval", "values": [600, 1000, 1500], "default": 1000}},
    },
]
STT_BY_ID = {e["id"]: e for e in STT_ENGINES}

# ---------------------------------------------------------------- TTS
DEEPGRAM_VOICES = [
    ("aura-2-thalia-en", "Thalia: F, US, clear, energetic"),
    ("aura-2-andromeda-en", "Andromeda: F, US, casual, expressive"),
    ("aura-2-helena-en", "Helena: F, US, caring, natural"),
    ("aura-2-asteria-en", "Asteria: F, US, clear, knowledgeable"),
    ("aura-2-athena-en", "Athena: F, US, calm, professional"),
    ("aura-2-pandora-en", "Pandora: F, British, smooth, calm"),
    ("aura-2-theia-en", "Theia: F, Australian, expressive"),
    ("aura-2-apollo-en", "Apollo: M, US, confident, casual"),
    ("aura-2-arcas-en", "Arcas: M, US, natural, smooth"),
    ("aura-2-orion-en", "Orion: M, US, approachable, calm"),
    ("aura-2-orpheus-en", "Orpheus: M, US, professional, clear"),
    ("aura-2-zeus-en", "Zeus: M, US, deep, trustworthy"),
    ("aura-2-draco-en", "Draco: M, British, warm baritone"),
    ("aura-2-hyperion-en", "Hyperion: M, Australian, caring"),
]
KOKORO_VOICES = [
    ("af_heart", "Heart: F, US"),
    ("af_bella", "Bella: F, US"),
    ("af_nicole", "Nicole: F, US, whispery"),
    ("af_sarah", "Sarah: F, US"),
    ("af_nova", "Nova: F, US"),
    ("am_michael", "Michael: M, US"),
    ("am_fenrir", "Fenrir: M, US"),
    ("am_puck", "Puck: M, US"),
    ("am_onyx", "Onyx: M, US"),
    ("bf_emma", "Emma: F, British"),
    ("bf_isabella", "Isabella: F, British"),
    ("bm_george", "George: M, British"),
    ("bm_fable", "Fable: M, British"),
]
QWEN3_VOICES = [
    ("ryan", "Ryan: M, English native"),
    ("aiden", "Aiden: M, English native"),
    ("vivian", "Vivian: F (Chinese native)"),
    ("serena", "Serena: F (Chinese native)"),
    ("ono_anna", "Ono Anna: F (Japanese native)"),
    ("sohee", "Sohee: F (Korean native)"),
    ("uncle_fu", "Uncle Fu: M (Chinese native)"),
    ("dylan", "Dylan: M (Beijing dialect)"),
    ("eric", "Eric: M (Sichuan dialect)"),
]

TTS_ENGINES = [
    {
        "id": "deepgram-aura-2",
        "label": "Deepgram Aura-2 (cloud)",
        "kind": "deepgram",
        "method": "Native streaming: text clauses pushed over WebSocket, audio chunks streamed back",
        "voices": DEEPGRAM_VOICES,
        "options": {},
    },
    {
        "id": "kokoro-82m",
        "label": "Kokoro 82M (local, MLX)",
        "kind": "kokoro",
        "repo": "mlx-community/Kokoro-82M-bf16",
        "method": "Clause-chunked: each clause synthesized whole, then sent (no intra-clause streaming)",
        "voices": KOKORO_VOICES,
        "options": {},
    },
    {
        "id": "qwen3-tts-1.7b",
        "label": "Qwen3-TTS 1.7B CustomVoice (local, MLX)",
        "kind": "qwen3",
        "repo": "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
        "method": "Clause-chunked + streamed audio: codec decoder emits audio every N s within each clause",
        "voices": QWEN3_VOICES,
        "options": {
            "streaming_interval": {"label": "Audio chunk interval (s)", "values": [0.32, 0.48, 0.64, 0.96], "default": 0.32}
        },
    },
]
TTS_BY_ID = {e["id"]: e for e in TTS_ENGINES}

# ---------------------------------------------------------------- turn-taking
TURN_TAKING = {
    "vad": "Silero VAD v5 (ONNX, CPU), 32 ms frames, runs off the GPU thread so it never lags",
    "end_of_turn": "Smart Turn v3.2 (pipecat-ai, ONNX, CPU, ~26 ms): semantic end-of-turn check on each pause",
    "fallback": "Max-silence timer forces end of turn if Smart Turn keeps saying 'not done'",
    "barge_in": "Silero VAD with stricter threshold + minimum speech duration while the assistant is responding",
}

TURN_DEFAULTS = {
    "vad_threshold": 0.5,  # speech probability to count a frame as speech
    "min_speech_ms": 128,  # speech needed to open a user turn
    "pause_ms": 224,  # silence before asking Smart Turn whether the turn is over
    "smart_turn_threshold": 0.5,
    "max_silence_ms": 1600,  # end the turn regardless after this much silence
    "barge_in_threshold": 0.7,  # stricter VAD threshold while assistant is active (echo safety)
    "barge_in_ms": 288,  # speech needed to interrupt the assistant
    "preroll_ms": 320,  # audio before the detected speech start that is sent to STT
}


def public_catalog() -> dict:
    """Shape sent to the browser."""
    return {
        "llm_models": [
            {"id": m["id"], "label": m["label"], "reasoning": [{"id": r, "label": REASONING_LABELS[r]} for r in m["reasoning"]]}
            for m in LLM_MODELS
        ],
        "stt": [{k: e[k] for k in ("id", "label", "method", "options")} for e in STT_ENGINES],
        "tts": [
            {
                "id": e["id"],
                "label": e["label"],
                "method": e["method"],
                "options": e["options"],
                "voices": [{"id": v, "label": l} for v, l in e["voices"]],
            }
            for e in TTS_ENGINES
        ],
        "turn_taking": TURN_TAKING,
        "turn_defaults": TURN_DEFAULTS,
    }

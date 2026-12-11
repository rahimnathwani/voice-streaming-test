# Voice streaming test bench

Compare speech recognition, language models and speech synthesis in a live conversation. The browser shows how long each stage takes, from the end of your speech to the first reply sample. Interrupt a reply and the next request includes only the words the bench estimates you heard.

## First conversation

You need an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/) and a browser with microphone access. To try the speech pipeline without API keys, see [Development](#development).

1. Run `cp -n .env.example .env` from the repo root. Set one of `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `DEEPSEEK_API_KEY`. Add `DEEPGRAM_API_KEY` if you want cloud transcription or speech synthesis.
2. Run `uv run --locked python -m app.server` and open [localhost:8770](http://localhost:8770). Restart the server after editing `.env`. Exported variables take precedence.
3. Choose your LLM and reasoning level. For local speech, select **Nemotron** and **Kokoro**. The turn detectors and local models download from Hugging Face on first use. Some models take several GB.
4. When the page says **Ready to start**, click **Start**, allow microphone access and ask a question. Headphones help prevent echo. **Stop** releases the mic and keeps the conversation. **Reset conversation** clears the history and leaves the latency table and files intact.

**What gets recorded?** While listening, the server saves microphone audio, transcripts, requests and replies under [logs](#logs). The selected LLM provider receives conversation text. Deepgram receives speech audio for cloud transcription and reply text for cloud synthesis. Cloud calls can incur charges. Keep the server on loopback and treat the logs as private.

## Comparing runs

Keep the prompt, voice and turn-taking settings fixed and change one engine at a time. Use the turn table to see where time went. The first request can include client initialization, visible in **Wait**. For medians and p90 across completed replies in the last three sessions, run `uv run python scripts/analyze.py --last 3 --by stt`. Group by `tts` or `llm` to compare those instead.

## How it works

```mermaid
graph TB
    subgraph Browser
        MIC[Mic worklet 16 kHz PCM]
        PLAY[Playback worklet 24 kHz]
    end
    subgraph Server [Server one Session per WebSocket]
        VAD[Silero VAD on CPU]
        ST[Smart Turn end of turn on CPU]
        STT[STT engine]
        LLM[LLM streaming]
        SEG[Segmenter clauses and sentences]
        TTS[TTS engine]
    end
    MLX[One MLX thread for all local STT and TTS models]
    MIC --> VAD --> ST
    VAD --> STT
    ST -- turn over --> STT --> LLM --> SEG --> TTS --> PLAY
    PLAY -- playback events --> Server
    STT -.-> MLX
    TTS -.-> MLX
```

| Module | Role |
|---|---|
| `app/server.py` | FastAPI: static page, `/api/catalog`, one WebSocket per browser tab |
| `app/session.py` | the conversation state machine: user turns, replies, barge-in |
| `app/transcript.py` | pure transcript helpers for barge-in truncation and resumed-turn merging |
| `app/micframes.py`, `app/metrics.py`, `app/sysmon.py` | mic packets to VAD frames, per-turn latency metrics, memory and load sampling |
| `app/turn.py` | Silero VAD and Smart Turn through onnxruntime, and the turn-taking parameters |
| `app/stt.py`, `app/tts.py` | engines behind small `STTEngine`/`TTSEngine` protocols, Deepgram or local MLX |
| `app/llm.py` | Anthropic Messages + OpenAI/DeepSeek Responses streaming with timing marks |
| `app/segmenter.py` | cuts the LLM stream into speakable pieces: the first one early, then whole sentences |
| `app/mlxworker.py` | the single MLX thread, with queue-wait and run time for every call |
| `app/eventlog.py` | JSONL event log and WAV recordings, written off the event loop |
| `app/catalog.py` | every model, engine, voice and option the UI offers |
| `web/` | the page, plus audio worklets for mic capture and gapless playback |

## Choices in the UI

| Part | Options | Streaming method (shown in the UI) |
|---|---|---|
| **LLM (Anthropic Messages API)** | Claude Opus 5.5, Sonnet 5.5, Haiku 5.5 | token streaming. The reasoning list is filtered per model, and switching models clears it |
| **LLM (OpenAI Responses API)** | OpenAI GPT-5.4, GPT-5.4 mini, GPT-5.4 nano | SSE streaming (`/responses`, `store=false`, `reasoning.effort` from `none` to `xhigh`) |
| **LLM (DeepSeek Responses API)** | DeepSeek Flash (V4.1), DeepSeek V4 Pro | SSE streaming (`/responses`, `store=false`, `reasoning.effort` `none`/`low`/`high`/`max`) |
| **STT: Deepgram Nova-3** | cloud | native: WebSocket, interim and final results |
| **STT: Nemotron 3.5 streaming 0.6B** | local MLX | native: cache-aware RNNT, incremental every 80 ms; lookahead 80, 320, 560 or 1120 ms |
| **STT: Parakeet TDT v3, Cohere Transcribe 2 Nano/Full, Qwen3-ASR 0.6B/1.7B, Whisper turbo** | local MLX | pseudo: re-transcribe the growing utterance every N ms |
| **TTS: Deepgram Aura-2** | cloud | native: segments pushed over WebSocket, audio streamed back |
| **TTS: Kokoro 82M** | local MLX | segment-chunked: each segment synthesized whole |
| **TTS: Qwen3-TTS 1.7B CustomVoice** | local MLX | segment-chunked, with audio streamed within each segment every N s |

Reasoning options per model, verified against the API:

| Model | Options | How "off" is sent |
|---|---|---|
| **Opus 5.5** | low to max | no off: the API rejects disabling thinking |
| **Sonnet 5.5** | off, low to max | `between_tools` |
| **Haiku 5.5** | off, low to max | `disabled` |

The **thinking summary** is off by default. Measured median time to first token, summary on vs off:

| Model | On | Off |
|---|---|---|
| **Opus** | 1.50 s | 0.77 s |
| **Sonnet** | 0.47 s | 0.46 s |
| **Haiku** | 0.68 s | 0.51 s |

## Turn-taking

These are the same for every STT engine, so comparisons are fair. All run on CPU through onnxruntime, never on the MLX thread, so GPU work can't delay them.

- **Silero VAD v5:** 32 ms frames. Opens a turn after 128 ms of speech, with 320 ms of pre-roll sent to STT.
- **Smart Turn v3.2 (pipecat-ai):** on every pause of 224 ms or more, it estimates P(turn complete) in about 26 ms. The turn ends at ≥ 0.5; otherwise it ends after 1.6 s of silence.
- **Turn resumed:** if you keep talking before any reply audio has played, the pending reply is cancelled and your words are merged into the same user message (words the pre-roll repeated at the join are dropped). If the follow-up turn turns out to be noise, the pending message is answered after all.
- **Barge-in:** from the moment a reply is pending until it has finished playing, opening a new turn takes the stricter VAD threshold (0.7) for 288 ms, so echo of the reply doesn't count as speech. Once reply audio has played, history keeps only the words actually heard, ending with `…`; before that, the turn counts as resumed (above).

Edit thresholds under **Turn-taking**. Speech and barge-in thresholds range from 0.01 to 1. Durations are evaluated on 32 ms frame boundaries.

## Logs

| Path | What |
|---|---|
| `logs/sessions/<time>_<sid>.jsonl` | one JSON event per line: config, model loads, VAD/Smart Turn decisions, every STT partial and final, the full LLM request and response (usage, request id, stop reason, thinking), TTS segment timings and real-time factor, browser playback events (start, underruns, drain, stop), barge-ins, and a `turn_summary` with all latencies |
| `logs/recordings/<time>_<sid>/` | `mic.wav` (the whole session), `turn_NNN_user.wav` (what STT received), `turn_NNN_tts.wav` (the reply audio). Turn events carry `mic_sample_*` offsets into `mic.wav`. About 115 MB per hour of mic audio. Override with `VST_RECORDINGS_DIR`, but keep it on an SSD |
| `logs/probe/` | probe output: the test utterance, sample WAVs, raw `probe_ttft.py` results (`VST_PROBE_DIR`) |

**Stall diagnostics:** all disk writes run on a background thread, so a slow disk delays only the log. These events explain a `vad_lag`:

| Event | Meaning |
|---|---|
| **`disk_stall`** | one write took over 100 ms |
| **`gc_pause`** | Python garbage collection paused every thread for 20 ms or more. Loaded models are frozen out of the collector after each load (`VST_GC_FREEZE=0` turns that off) |
| **`sys_mem`** | every 5 s: this process's major page faults, system swap-ins, compressed memory, load average, and MLX's own memory (`mlx_active_mb` live arrays, `mlx_cache_mb` freed GPU buffers kept for reuse, `mlx_peak_mb`). Page faults mean memory had been swapped or compressed away; reading it back stalls every thread. The MLX buffer cache is capped at 1 GB (`VST_MLX_CACHE_MB`) |

```
uv run python scripts/analyze.py                        # per-turn latency table
uv run python scripts/analyze.py --by stt               # median/p90 per STT engine (also: tts, llm)
uv run python scripts/analyze.py --last 1 --timeline 3  # every event of turn 3, with relative times
uv run python scripts/analyze.py --errors               # errors, warnings, stalls, paging
```

**Voice → voice** (`voice_to_voice_ms`) measures the time from the last voiced frame arriving at the server to the server receiving the browser’s playback-start event. It includes the return trip for that event and excludes speaker hardware latency. The seven stages below add up to the total within rounding.

| Column | Interval |
|---|---|
| Endpoint | Last voiced frame to end-of-turn decision |
| STT final | Decision to final transcript |
| Wait | Final transcript to LLM request, including any earlier turn still finishing |
| LLM TTFT | Request to first text token |
| Segment | First token to first text handed to TTS |
| TTS | First segment to first audio chunk |
| Playback | First audio chunk to playback acknowledgement |

## Development

The default suite uses fake engines and temporary recordings. It needs no keys, downloaded models or network after dependency installation. Install Node.js to include the client and audio worklet tests.

```sh
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

For a full local speech run, use `uv run --locked pytest -s tests/local_pipeline.py`. It synthesizes an utterance with macOS’s Samantha voice, starts a temporary server, streams audio over a WebSocket and interrupts the first reply. It runs Silero, Smart Turn, Nemotron and Kokoro, with a simulated LLM endpoint and playback acknowledgements. It checks history, recordings and latency accounting. Once the models are cached, set `HF_HUB_OFFLINE=1` to run offline.

## Scripts

Run each with `uv run python scripts/<name>.py`. The live probes use the configured provider keys and can incur charges.

- **`scripts/e2e_test.py`:** headless end-to-end test against a running server that acts like the browser. It streams `utterance_16k.wav` (made by `probe_local.py tts`) as mic audio. Pass `--matrix` for every engine or `--barge-in` to test interruption. Pass `--model gpt-5.4-mini --reasoning off` for an OpenAI run. Set `PORT` to target a second server. Missing transcripts, incomplete playback and missed interruptions cause a nonzero exit.
- **`scripts/probe_claude.py`:** checks which model and reasoning combinations the API accepts.
- **`scripts/probe_thinking_display.py`:** A/B test of thinking summary latency.
- **`scripts/probe_ttft.py`:** replays a logged Anthropic request to A/B test first-token time with prompt caching and the server-side fallback on and off.
- **`scripts/probe_local.py`:** load time and speed of each local model. Writes to `VST_PROBE_DIR` (default `logs/probe`).

## License

MIT, see [LICENSE](LICENSE).

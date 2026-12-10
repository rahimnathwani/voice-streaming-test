"""Smoke-test every local model: load time, first-chunk latency, accuracy on a synthetic utterance.

Usage: uv run python scripts/probe_local.py [tts|stt|vad|all]

`tts` also writes utterance_16k.wav, the test utterance scripts/e2e_test.py streams as mic audio.
Output goes to $VST_PROBE_DIR (default logs/probe).
"""

import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf

OUT = Path(os.environ.get("VST_PROBE_DIR", Path(__file__).resolve().parent.parent / "logs" / "probe"))
OUT.mkdir(parents=True, exist_ok=True)
TEXT = "Hello there. Can you tell me what the weather will be like in Paris tomorrow afternoon?"
WAV16 = OUT / "utterance_16k.wav"


def t():
    return time.perf_counter()


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    from mlx_audio.stt.utils import resample_audio

    return resample_audio(x, sr_in, sr_out)


def probe_tts():
    from mlx_audio.tts import load

    # Kokoro
    t0 = t()
    k = load("mlx-community/Kokoro-82M-bf16")
    print(f"kokoro load {t() - t0:.2f}s")
    for run in range(2):
        t0 = t()
        first = None
        chunks = []
        for r in k.generate(TEXT, voice="af_heart", split_pattern=r"[.?!]\s+"):
            first = first or t() - t0
            chunks.append(np.array(r.audio))
            sr = r.sample_rate
        audio = np.concatenate(chunks)
        print(
            f"kokoro run{run}: first={first:.3f}s total={t() - t0:.3f}s dur={len(audio) / sr:.2f}s sr={sr} chunks={len(chunks)}"
        )
    sf.write(OUT / "kokoro.wav", audio, sr)
    sf.write(WAV16, resample(audio, sr, 16000), 16000)

    # Qwen3-TTS CustomVoice
    t0 = t()
    q = load("mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16")
    print(f"qwen3-tts load {t() - t0:.2f}s speakers={q.get_supported_speakers()}")
    for interval in (0.48, 0.96):
        t0 = t()
        first = None
        chunks = []
        for r in q.generate(
            TEXT, voice=q.get_supported_speakers()[0], lang_code="english", stream=True, streaming_interval=interval
        ):
            first = first or t() - t0
            chunks.append(np.array(r.audio))
            sr = r.sample_rate
        audio = np.concatenate(chunks)
        print(
            f"qwen3-tts interval={interval}: first={first:.3f}s total={t() - t0:.3f}s dur={len(audio) / sr:.2f}s sr={sr} chunks={len(chunks)}"
        )
    sf.write(OUT / "qwen3tts.wav", audio, sr)
    mx.clear_cache()


def probe_stt():
    from mlx_audio.stt import load

    audio, sr = sf.read(WAV16, dtype="float32")
    assert sr == 16000
    for repo in [
        "mlx-community/parakeet-tdt-0.6b-v3",
        "CohereLabs/cohere-transcribe-2.0-nano",
        "CohereLabs/cohere-transcribe-2.0",
        "mlx-community/Qwen3-ASR-0.6B-8bit",
        "mlx-community/Qwen3-ASR-1.7B-8bit",
        "mlx-community/whisper-large-v3-turbo",
    ]:
        t0 = t()
        m = load(repo)
        load_s = t() - t0
        times = []
        for _ in range(2):
            t0 = t()
            kw = (
                {"language": "en"}
                if "whisper" in repo
                else (
                    {"language": "en", "transcript_mode": "clean"}
                    if "cohere" in repo
                    else ({"language": "English"} if "Qwen3" in repo else {})
                )
            )
            res = m.generate(mx.array(audio), **kw)
            times.append(t() - t0)
        print(f"{repo}: load={load_s:.2f}s decode={[f'{x:.3f}' for x in times]} text={res.text.strip()!r}")
        del m
        mx.clear_cache()

    # Nemotron true streaming
    repo = "mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit"
    t0 = t()
    m = load(repo)
    print(f"{repo}: load={t() - t0:.2f}s")
    for kw in ({"language": "en-US"}, {}):
        try:
            s = m.create_streaming_session(**kw)
        except Exception as e:  # noqa: BLE001
            print("  session kw", kw, "failed:", e)
            continue
        print("  input_sample_rate", s.input_sample_rate, "kw", kw)
        chunk = int(0.08 * 16000)
        out = []
        first = None
        t0 = t()
        step_times = []
        for i in range(0, len(audio), chunk):
            s.feed(audio[i : i + chunk])
            ts = t()
            d = s.step(max_decode_tokens=8)
            step_times.append(t() - ts)
            if d and first is None:
                first = (i + chunk) / 16000
            out.extend(d)
        s.close()
        tail0 = t()
        while not s.done:
            out.extend(s.step(max_decode_tokens=8))
        print(
            f"  first text after {first}s of audio, mean step {1000 * np.mean(step_times):.1f}ms max {1000 * np.max(step_times):.1f}ms, close-drain {1000 * (t() - tail0):.0f}ms"
        )
        print("  text:", "".join(out).strip())
        break


def probe_vad():
    from mlx_audio.vad import load

    audio, _sr = sf.read(WAV16, dtype="float32")
    v = load("mlx-community/silero-vad")
    st = v.initial_state(sample_rate=16000)
    probs = []
    t0 = t()
    for i in range(0, len(audio) - 512, 512):
        p, st = v.feed(audio[i : i + 512], st, sample_rate=16000)
        mx.eval(p)
        probs.append(float(np.array(p).reshape(-1)[0]))
    print(f"silero: {len(probs)} frames in {1000 * (t() - t0):.0f}ms; speech frames={sum(p > 0.5 for p in probs)}")
    s = load("mlx-community/smart-turn-v3")
    half = audio[: len(audio) // 2]
    for name, a in (("full", audio), ("half", half)):
        t0 = t()
        r = s.predict_endpoint(a, sample_rate=16000)
        print(f"smart-turn {name}: p={r.probability:.3f} in {1000 * (t() - t0):.0f}ms")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("tts", "all"):
        probe_tts()
    if what in ("stt", "all"):
        probe_stt()
    if what in ("vad", "all"):
        probe_vad()

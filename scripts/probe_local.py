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
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.catalog import STT_ENGINES, TTS_BY_ID  # noqa: E402
from app.turn import FRAME, SileroOnnx, SmartTurnOnnx  # noqa: E402

load_dotenv(ROOT / ".env")
OUT = Path(os.environ.get("VST_PROBE_DIR", ROOT / "logs" / "probe"))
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
    kokoro_spec = TTS_BY_ID["kokoro-82m"]
    assert kokoro_spec.repo is not None
    t0 = t()
    k = load(kokoro_spec.repo)
    print(f"kokoro load {t() - t0:.2f}s")
    for run in range(2):
        t0 = t()
        first = None
        chunks = []
        for r in k.generate(TEXT, voice=kokoro_spec.default_voice, split_pattern=r"[.?!]\s+"):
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
    qwen_spec = TTS_BY_ID["qwen3-tts-1.7b"]
    assert qwen_spec.repo is not None
    t0 = t()
    q = load(qwen_spec.repo)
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
    for spec in STT_ENGINES:
        if spec.kind != "mlx_redecode" or not spec.repo:
            continue
        t0 = t()
        m = load(spec.repo)
        if spec.processor_repo:
            from transformers import WhisperProcessor

            m._processor = WhisperProcessor.from_pretrained(spec.processor_repo)
        load_s = t() - t0
        times = []
        for _ in range(2):
            t0 = t()
            res = m.generate(mx.array(audio), **spec.gen_kwargs)
            times.append(t() - t0)
        print(f"{spec.repo}: load={load_s:.2f}s decode={[f'{x:.3f}' for x in times]} text={res.text.strip()!r}")
        del m
        mx.clear_cache()

    # Nemotron true streaming
    for spec in STT_ENGINES:
        if spec.kind != "mlx_session" or not spec.repo:
            continue
        t0 = t()
        m = load(spec.repo)
        print(f"{spec.repo}: load={t() - t0:.2f}s")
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
    audio, sr = sf.read(WAV16, dtype="float32")
    assert sr == 16000
    vad = SileroOnnx()
    probs = []
    t0 = t()
    for i in range(0, len(audio) - FRAME, FRAME):
        probs.append(vad.prob(audio[i : i + FRAME]))
    print(f"silero: {len(probs)} frames in {1000 * (t() - t0):.0f}ms; speech frames={sum(p > 0.5 for p in probs)}")
    smart = SmartTurnOnnx()
    half = audio[: len(audio) // 2]
    for name, a in (("full", audio), ("half", half)):
        t0 = t()
        p = smart.predict(a)
        print(f"smart-turn {name}: p={p:.3f} in {1000 * (t() - t0):.0f}ms")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("tts", "all"):
        probe_tts()
    if what in ("stt", "all"):
        probe_stt()
    if what in ("vad", "all"):
        probe_vad()

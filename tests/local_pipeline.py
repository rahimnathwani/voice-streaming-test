"""Opt-in integration test. Run with uv run pytest -s tests/local_pipeline.py.

Use real speech models and a real WebSocket. Only the Responses endpoint and
speaker are simulated. No API keys, running server or microphone required.
"""

import asyncio
import json
import socket
import subprocess
from pathlib import Path

import httpx
import soundfile as sf
import uvicorn

from app import server, session
from app.llm import LLMClient
from scripts import e2e_test


def test_local_pipeline(tmp_path, monkeypatch):
    source = tmp_path / "speech.aiff"
    wav = tmp_path / "test.wav"
    subprocess.run(
        ["say", "-v", "Samantha", "-o", source, "Can you tell me about Paris tomorrow afternoon?"], check=True
    )
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", source, wav], check=True)
    requests = []

    def respond(request):
        requests.append(json.loads(request.content)["input"])
        events = [
            {"type": "response.output_text.delta", "delta": "I can hear you clearly. "},
            {"type": "response.output_text.delta", "delta": "This is a local test of the speech pipeline."},
            {"type": "response.completed", "response": {"status": "completed"}},
        ]
        return httpx.Response(200, content="".join(f"data: {json.dumps(e)}\n\n" for e in events))

    monkeypatch.setattr(
        server, "_keys", lambda: {"OPENAI_API_KEY": "unused", "OPENAI_BASE_URL": "https://test.invalid"}
    )
    monkeypatch.setattr(session, "LLMClient", lambda keys: LLMClient(keys, http_transport=httpx.MockTransport(respond)))

    async def run():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            monkeypatch.setattr(e2e_test, "URL", f"ws://127.0.0.1:{sock.getsockname()[1]}/ws")
            app = uvicorn.Server(uvicorn.Config(server.app, log_level="warning"))
            task = asyncio.create_task(app.serve(sockets=[sock]))
            try:
                async with asyncio.timeout(180):
                    while not app.started:
                        if task.done():
                            await task
                            raise RuntimeError("Server exited during startup")
                        await asyncio.sleep(0.05)
                    return await e2e_test.run(wav, "nemotron-3.5-streaming", "kokoro-82m", "gpt-5.4-mini", "off", True)
            finally:
                app.should_exit = True
                await task

    result = asyncio.run(run())
    assert not result["errors"]
    assert len(requests) == 2
    assert "paris" in requests[0][0]["content"].lower()
    interrupted, completed = result["metrics"]
    assert interrupted["outcome"] == "interrupted"
    assert interrupted["heard_text"].endswith("…")
    assert requests[1][1] == {"role": "assistant", "content": interrupted["heard_text"]}
    assert completed["outcome"] == "completed"
    events = [json.loads(line) for line in Path(result["log"]).read_text().splitlines()]
    assert events[-1]["ev"] == "session_end"
    summaries = [e for e in events if e["ev"] == "turn_summary"]
    assert len(summaries) == 2
    for summary in summaries:
        info = sf.info(summary["tts_wav"])
        assert info.samplerate == 24000 and info.frames > 0
        metrics = summary["metrics"]
        stages = (
            "endpoint",
            "stt_finalize",
            "request_wait",
            "llm_ttft",
            "first_segment",
            "tts_first_audio",
            "playback_start_lag",
        )
        assert abs(sum(metrics[f"{stage}_ms"] for stage in stages) - metrics["voice_to_voice_ms"]) <= 4

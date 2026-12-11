"""FastAPI server endpoints and WebSocket message validation."""

from fastapi.testclient import TestClient

from app import server as server_mod
from app.catalog import public_catalog
from app.llm import DEFAULT_SYSTEM


def test_http_routes_and_websocket_validation(monkeypatch):
    async def noop_load():
        return None

    monkeypatch.setattr(server_mod, "load_shared_models", noop_load)

    with TestClient(server_mod.app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "Voice streaming test bench" in r.text

        cat = client.get("/api/catalog")
        assert cat.status_code == 200
        body = cat.json()
        assert body == {**public_catalog(), "default_system_prompt": DEFAULT_SYSTEM}
        ids = {m["id"] for m in body["llm_models"]}
        assert {"claude-haiku-5-5", "gpt-5.4-mini", "deepseek-flash"} <= ids

        with client.websocket_connect("/ws") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello" and hello["sid"]

            ws.send_json({"type": "ping", "t": 123})
            assert ws.receive_json() == {"type": "pong", "t": 123}

            ws.send_text("not json{")
            assert "Invalid JSON" in ws.receive_json()["message"]

            ws.send_json([1, 2, 3])
            assert "JSON object" in ws.receive_json()["message"]

            ws.send_json({"type": "config", "config": "bad"})
            assert "Invalid config" in ws.receive_json()["message"]

            ws.send_json({"type": "config", "config": {"llm": {"model": "unknown", "reasoning": "off"}}})
            assert "Choose an LLM model" in ws.receive_json()["message"]


def test_browser_origin_and_protocol_errors(monkeypatch):
    import pytest
    from fastapi import WebSocketDisconnect

    monkeypatch.setattr(server_mod, "_keys", lambda: {})
    client = TestClient(server_mod.app)
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws", headers={"origin": "https://other.test"}):
        pass

    with client.websocket_connect("/ws", headers={"origin": "http://testserver"}) as ws:
        assert ws.receive_json()["type"] == "hello"
        ws.send_json({"type": "start"})
        assert ws.receive_json()["type"] == "error"
        assert ws.receive_json()["state"] == "idle"
        llm = {"model": "gpt-5.4-mini", "reasoning": "off"}
        for revision, (cfg, message) in enumerate(
            [
                ({"llm": []}, "object"),
                ({"llm": {"model": {}}}, "Choose"),
                (
                    {"llm": llm, "stt": {"id": "nemotron-3.5-streaming", "options": {"transcription_delay_ms": 0}}},
                    "Invalid",
                ),
                ({"llm": llm, "stt": {"id": "deepgram-nova-3"}, "tts": {"id": "kokoro-82m"}}, "OPENAI_API_KEY"),
            ]
        ):
            ws.send_json({"type": "config", "revision": revision, "config": cfg})
            error = ws.receive_json()
            assert error["type"] == "error" and error["revision"] == revision and message in error["message"]
        ws.send_json({"type": "client_event", "event": "underrun", "gap_ms": "bad"})
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "client_log", "ev": "override"})
        ws.send_json({"type": "ping", "t": 456})
        assert ws.receive_json() == {"type": "pong", "t": 456}

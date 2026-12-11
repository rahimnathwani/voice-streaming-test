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

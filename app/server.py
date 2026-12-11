"""FastAPI app: static UI, catalog endpoint, one WebSocket per browser session.

Run: uv run python -m app.server     (http://localhost:8770)
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
# Engine and recording defaults are computed when their modules load.
load_dotenv(ROOT / ".env")

from . import catalog  # noqa: E402
from .llm import DEFAULT_SYSTEM  # noqa: E402
from .session import Session  # noqa: E402
from .turn import load_shared_models  # noqa: E402


def _keys() -> dict[str, str]:
    keys = (
        "DEEPGRAM_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENAI_BASE_URL",
        "DEEPSEEK_BASE_URL",
    )
    return {k: os.environ.get(k, "") for k in keys}


@asynccontextmanager
async def lifespan(app: FastAPI):
    await load_shared_models()  # Silero VAD + Smart Turn, so the first turn isn't slow
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.get("/")
async def index():
    return FileResponse(ROOT / "web" / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/catalog")
async def get_catalog():
    return JSONResponse({**catalog.public_catalog(), "default_system_prompt": DEFAULT_SYSTEM})


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    origin = ws.headers.get("origin")
    scheme = "https" if ws.url.scheme == "wss" else "http"
    if origin is not None and origin != f"{scheme}://{ws.headers.get('host')}":
        await ws.close(code=1008)
        return
    await ws.accept()
    s = Session(ws, _keys())
    await s.send({"type": "hello", "sid": s.sid, "log": str(s.log.path), "recordings": str(s.log.rec_dir)})
    pending: set[asyncio.Task] = set()

    def spawn(fn, *args):
        async def guarded():
            try:
                await fn(*args)
            except Exception as e:  # noqa: BLE001
                s.log.error("ws_task_error", e)
                await s.send({"type": "error", "message": f"Server error: {e!r}"})

        t = asyncio.create_task(guarded())
        pending.add(t)
        t.add_done_callback(pending.discard)

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                s.on_mic(msg["bytes"])
                continue
            text = msg.get("text")
            if text is None:
                continue
            try:
                data = json.loads(text)
            except (ValueError, RecursionError):
                await s.send({"type": "error", "message": "Invalid JSON message."})
                continue
            if not isinstance(data, dict):
                await s.send({"type": "error", "message": "Message must be a JSON object."})
                continue
            typ = data.get("type")
            if typ == "config":
                cfg = data.get("config")
                if not isinstance(cfg, dict):
                    await s.send({"type": "error", "message": "Invalid config payload."})
                    continue
                spawn(s.apply_config, cfg, data.get("revision"))  # model loads can take seconds
            elif typ == "start":
                spawn(s.start)
            elif typ == "stop":
                spawn(s.stop)
            elif typ == "reset":
                spawn(s.reset_conversation)
            elif typ == "client_event":
                await s.on_client_event(data)
            elif typ == "ping":
                await s.send({"type": "pong", "t": data.get("t")})
            elif typ == "client_log":
                s.log.log(
                    "client_log",
                    **{k: v for k, v in data.items() if k not in ("type", "ev", "turn", "sid", "ts", "t_ms")},
                )
    except WebSocketDisconnect:
        pass
    finally:
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await s.close()


def main():
    import uvicorn

    port = int(os.environ.get("PORT", "8770"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info", ws_max_size=16 * 1024 * 1024)


if __name__ == "__main__":
    main()

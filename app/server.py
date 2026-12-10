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

from . import catalog
from .llm import DEFAULT_SYSTEM
from .session import Session, load_shared_models

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
KEYS = {"DEEPGRAM_API_KEY": os.environ.get("DEEPGRAM_API_KEY", "")}  # the Anthropic SDK reads its own key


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
    await ws.accept()
    s = Session(ws, KEYS)
    await s.send({"type": "hello", "sid": s.sid, "log": str(s.log.path), "recordings": str(s.log.rec_dir)})
    pending: set[asyncio.Task] = set()

    def spawn(coro):
        t = asyncio.create_task(coro)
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
            data = json.loads(msg["text"])
            typ = data.get("type")
            if typ == "config":
                spawn(s.apply_config(data["config"]))  # model loads can take seconds
            elif typ == "start":
                spawn(s.start())
            elif typ == "stop":
                spawn(s.stop())
            elif typ == "reset":
                spawn(s.reset_conversation())
            elif typ == "client_event":
                await s.on_client_event(data)
            elif typ == "ping":
                await s.send({"type": "pong", "t": data.get("t")})
            elif typ == "client_log":
                s.log.log("client_log", **{k: v for k, v in data.items() if k != "type"})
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
    uvicorn.run("app.server:app", host="127.0.0.1", port=port, log_level="info", ws_max_size=16 * 1024 * 1024)


if __name__ == "__main__":
    main()

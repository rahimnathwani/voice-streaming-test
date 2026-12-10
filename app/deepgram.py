"""Opening a Deepgram streaming WebSocket (shared by the STT and TTS engines)."""

import time

from websockets.asyncio.client import ClientConnection, connect

from .eventlog import EventLog


async def open_socket(url: str, api_key: str, log: EventLog, ev: str) -> ClientConnection:
    """Connect and log `ev` with the connect time and Deepgram's request id."""
    t0 = time.perf_counter()
    ws = await connect(url, additional_headers={"Authorization": f"Token {api_key}"}, max_size=None)
    log.log(
        ev,
        provider="deepgram",
        url=url,
        connect_ms=round((time.perf_counter() - t0) * 1000, 1),
        request_id=ws.response.headers.get("dg-request-id") if ws.response else None,
    )
    return ws

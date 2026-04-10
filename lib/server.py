#****************************************************************************
# main.py - Forbidden Island websocket display/input adapter
# v1
# Boise State University CS 497
# Dr. Henderson
# Spring 2026
#
# Architecture
# ------------
# - One FastAPI app with a single WebSocket endpoint (/ws)
# - On connect, the full observation is pushed as a "state" message
# - All subsequent GameEvents are forwarded to every connected client as JSON
# - Clients send JSON action messages which are translated to GameAction and
#   submitted to the engine
#
# Message protocol (browser → server)
# -------------------------------------
# { "action": "move",  "player": "explorer", "args": { "direction": "up" } }
# { "action": "shore", "player": "explorer", "args": { "row": 2, "col": 3 } }
# { "action": "skip",  "player": "pilot" }
# ... (any ActionType value)
#
# Message protocol (server → browser)
# -------------------------------------
# { "type": "state",   "payload": { ...full get_observation() snapshot... } }
# { "type": "move",    "payload": { "move": "explorer", "tile": "..." } }
# { "type": "flood",   "payload": { ... } }
# { "type": "message", "payload": { "text": "..." } }
# ... (any EventType value — type field matches EventType string)
#
# Usage
# -----
# python server.py                  # 2 random agents + open browser display
# python server.py --human pilot    # pilot is human, rest are random agents
#
# Install deps:  pip install fastapi uvicorn websockets
#----------------------------------------------------------------------------
from __future__ import annotations

import asyncio
import json
import argparse
from typing import Set

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from lib.events import EventBus, EventType, GameEvent, GameAction, ActionType
from lib.game import ForbiddenIslandEngine
from lib.logger import LoggingObserver

# ---------------------------------------------------------------------------
# Connection manager
# ---------------------------------------------------------------------------

class ConnectionManager:
    """Tracks connected WebSocket clients and broadcasts events to all of them."""

    def __init__(self):
        self._clients: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket):
        self._clients.discard(ws)

    async def broadcast(self, data: dict):
        dead = set()
        for ws in self._clients:
            try:
                await ws.send_json(data)
            except Exception:
                dead.add(ws)
        self._clients -= dead

    @property
    def count(self) -> int:
        return len(self._clients)


# ---------------------------------------------------------------------------
# WebSocket adapter — subscribes to the EventBus, forwards to clients
# ---------------------------------------------------------------------------

class WebSocketAdapter:
    """
    Bridges EventBus → WebSocket clients and WebSocket input → engine actions.

    One instance is created per server process and shared across all clients.
    """

    def __init__(self, engine: ForbiddenIslandEngine, manager: ConnectionManager):
        self.engine  = engine
        self.manager = manager

    def attach(self, bus: EventBus) -> "WebSocketAdapter":
        bus.subscribe(self.handle_event)
        return self

    async def handle_event(self, event: GameEvent) -> None:
        """Forward every engine event to all connected browsers."""
        await self.manager.broadcast({
            "type":    event.type,
            "payload": event.payload,
        })

    async def handle_message(self, data: dict) -> None:
        """Translate a browser JSON message into a GameAction and submit it."""
        try:
            action = GameAction(
                type   = ActionType(data["action"]),
                player = data.get("player"),
                args   = data.get("args", {}),
            )
            self.engine.submit_action(action)
        except (KeyError, ValueError) as exc:
            # Silently drop malformed messages in production;
            # log them during development
            print(f"[server] bad message: {exc} — {data}")

    async def push_full_state(self, ws: WebSocket) -> None:
        """Send the complete current observation to a newly connected client."""
        await ws.send_json({
            "type":    "state",
            "payload": self.engine.get_observation(),
        })


# ---------------------------------------------------------------------------
# FastAPI app factory
# ---------------------------------------------------------------------------

def create_app(engine: ForbiddenIslandEngine, static_dir: str = ".") -> FastAPI:
    app     = FastAPI(title="Forbidden Island")
    manager = ConnectionManager()
    adapter = WebSocketAdapter(engine, manager)
    adapter.attach(engine.bus)

    # ── WebSocket endpoint — registered BEFORE any static mount ────────────
    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await manager.connect(ws)
        try:
            await adapter.push_full_state(ws)
            async for raw in ws.iter_text():
                try:
                    data = json.loads(raw)
                    if data["action"] == "state":
                        await adapter.push_full_state(ws)
                    else:
                        await adapter.handle_message(data)
                except json.JSONDecodeError:
                    pass
        except WebSocketDisconnect:
            pass
        finally:
            manager.disconnect(ws)

    # ── Serve index.html at / ───────────────────────────────────────────────
    import os
    from pathlib import Path
    from fastapi.responses import FileResponse

    index_path = Path(static_dir) / "index.html"

    @app.get("/")
    async def index():
       return FileResponse(str(index_path))

    # ── Static assets at /static (images, extra JS/CSS, etc.) ──────────────
    # Mount AFTER all explicit routes so /ws and / are never shadowed.
    if os.path.isdir(static_dir):
        from fastapi.staticfiles import StaticFiles
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    return app

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Forbidden Island server")
    parser.add_argument("--players",    type=int, default=2,    help="Number of players (2-4)")
    parser.add_argument("--water",      type=int, default=1,    help="Starting water level (1-9)")
    parser.add_argument("--host",       type=str, default="127.0.0.1")
    parser.add_argument("--port",       type=int, default=8000)
    parser.add_argument("--static-dir", type=str, default=".",  help="Directory containing index.html and assets")
    parser.add_argument("--verbose",    action="store_true",    help="Print trace events")
    args = parser.parse_args()

    bus    = EventBus()
    engine = ForbiddenIslandEngine(num_players=args.players, water_level=args.water, bus=bus)

    # Attach a console observer
    LoggingObserver(verbose=args.verbose).attach(bus)

    app = create_app(engine, static_dir=args.static_dir)
    print(f"\nForbidden Island server → http://{args.host}:{args.port}")
    if args.human:
        print(f"Human role: {args.human}  (connect a browser to play)")
    else:
        print("All roles are autonomous agents — browser is an observer only")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

#****************************************************************************
# events.py - Forbidden Island event bus
# v1
# Boise State University CS 497
# Dr. Henderson
# Spring 2026
#
# Event bus and typed event/action definitions for Forbidden Island.
#
# The EventBus is the single communication channel between the game engine,
# agents, and any display adapters.  The engine publishes GameEvents; agents
# and the WebSocket server subscribe to them.  Actions flow in the opposite
# direction: agents and the WebSocket server call engine.submit_action().
#----------------------------------------------------------------------------
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable, Coroutine

#---------------------------------------------------------------------------
# Event types
#---------------------------------------------------------------------------
class EventType(StrEnum):
    # Game lifecycle
    GAME_START   = "game_start"
    GAME_OVER    = "game_over"

    # Turn structure
    PHASE        = "phase"       # action / draw / flood / discard phase began

    # Board mutations
    MOVE         = "move"        # a player moved
    FLOOD        = "flood"       # a tile flooded or sank; player relocated
    SHORE        = "shore"       # a tile was shored up
    WATERS_RISE  = "waters_rise" # water level increased
    SHUFFLE      = "shuffle"     # a deck was reshuffled

    # Cards
    DRAW         = "draw"        # a treasurce card was drawn
    DISCARD      = "discard"     # a card was discarded
    GIVE         = "give"        # a card changed hands
    LIFT         = "lift"        # helicopter lift executed

    # Treasures
    TREASURE     = "treasure"    # a treasure was collected

    # Informational
    STATUS       = "status"      # status changes
    PLAYER       = "player"      # player update
    MESSAGE      = "message"     # human-readable narrative text
    TRACE        = "trace"       # debug trace line


@dataclass(frozen=True)
class GameEvent:
    """
    Immutable event published by the engine.

    `type`    — one of the EventType values
    `payload` — free-form dict whose keys depend on event type (see engine
                docstrings for the payload shape of each event).
    """
    type: EventType
    payload: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Action types (engine input)
# ---------------------------------------------------------------------------

class ActionType(StrEnum):
    MOVE       = "move"       # move one step in a direction
    MOVETO     = "moveto"     # move to explicit (row,col) — pilot/diver/navigator
    STEP       = "step"       # move to adjacent tile by name
    SHORE      = "shore"      # shore up a tile
    SANDBAG    = "sandbag"    # use sandbag action card
    GIVE       = "give"       # give a card to another player
    COLLECT    = "collect"    # collect a treasure
    HELICOPTER = "helicopter" # use helicopter lift
    SKIP       = "skip"       # end action phase early
    DRAW       = "draw"       # draw a treasure card (human-paced mode)
    DISCARD    = "discard"    # discard a card during over-limit phase
    FLOOD      = "flood"      # draw a flood card
    SAVE       = "save"       # save the game
    LOAD       = "load"       # load a saved game


@dataclass(frozen=True)
class GameAction:
    """
    An action submitted to the engine by an agent or the display adapter.

    `type`   — one of the ActionType values
    `player` — role string of the acting player (engine validates turn order)
    `args`   — dict of action-specific arguments (mirrors the existing
               execute_action args contract)
    """
    type: ActionType
    player: str | None = None
    args: dict[str, Any] = field(default_factory=dict)


#---------------------------------------------------------------------------
# EventBus
#---------------------------------------------------------------------------
# Sync handlers receive (GameEvent,) and return nothing.
SyncHandler   = Callable[[GameEvent], None]

# Async handlers receive (GameEvent,) and return a coroutine.
AsyncHandler  = Callable[[GameEvent], Coroutine]

class EventBus:
    """
    Lightweight publish/subscribe bus.

    The engine calls `publish(event)`.  Subscribers call `subscribe(handler)`
    to register a callable that will be invoked for every event.

    Both sync and async handlers are supported.  Async handlers are
    scheduled on the running event loop if one exists; otherwise they are
    run synchronously via asyncio.run().  This means the engine itself does
    not need to be async — agents and the WebSocket adapter handle their own
    async concerns.
    """

    def __init__(self):
        self._handlers: list[SyncHandler | AsyncHandler] = []

    def subscribe(self, handler: SyncHandler | AsyncHandler) -> None:
        """Register a handler.  Call again to register multiple handlers."""
        self._handlers.append(handler)

    def unsubscribe(self, handler: SyncHandler | AsyncHandler) -> None:
        self._handlers.remove(handler)

    def publish(self, event: GameEvent) -> None:
        """Publish an event to all registered handlers."""
        for handler in self._handlers:
            if asyncio.iscoroutinefunction(handler):
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(handler(event))
                except RuntimeError:
                    # No running loop — caller is synchronous (e.g. a test or agent)
                    asyncio.run(handler(event))
            else:
                handler(event)

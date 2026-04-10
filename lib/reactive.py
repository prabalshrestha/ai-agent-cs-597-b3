#****************************************************************************
# reactive.py - Forbidden Island reactive agents
# v1
# Boise State University CS 497
# Dr. Henderson
# Spring 2026
#
# Reactive agents are rule-based agents that don't use LLMs for reasoning
#----------------------------------------------------------------------------
import random

from lib.events import GameEvent, EventType, GameAction, ActionType
from lib.game import ForbiddenIslandEngine, GameTreasure
from lib.state import GameState


#--------------------------------------------------------------------------------------------------
# Discards a random treasure card from the current player's hand
#--------------------------------------------------------------------------------------------------
def _discard(state, me) -> dict :
    print(f"[DISCRD] Discarding random card")
    # If discard required just choose one at random
    actions = []
    actions.append(GameAction(type="discard", args={"card": random.choice(me.treasure_cards)}))
    return { "actions": actions }

#--------------------------------------------------------------------------------------------------
# Common code for reactive players. Processes the state and returns relevant actions
#--------------------------------------------------------------------------------------------------
def _player(state: GameState, role: str) -> dict:
    _game = state["game"]
    me = _game.get_player(role)

    if state["obs"]["phase"] == "discard":
        return _discard(state, me)

    home = _game.get_tile(me.position)
    print(f"[ TURN ] {role} on {home} with cards {me.treasure_cards + me.action_cards}")
    print(f"[ GOALS] {state["goals"]}")

    actions = []
    shored = []

    # Go through the goals in priority order
    for tile in state["goals"]["shore"]:
        if len(actions) > 2:
            break

        if tile in shored:
            continue

        if tile == home:
            actions.append(GameAction( type="shore", args={"tile":tile} ))
            print(f"[ACTION] {actions}")
            shored.append(tile)
            continue

        path = _game.get_path(home, tile)
        print(f"[ PATH] {path}")
        if (path and len(path) > 1 and len(path) <= 3):
            path = path[1:]
            if len(path) > 1:
                actions.append( GameAction( type = "step", args = {"tile": path[0]}) )
                home = path[0]
                if len(path) > 2:
                    actions.append(GameAction( type = "step", args = {"tile": path[1]}))
                    home = path[1]
            actions.append(GameAction( type = "shore", args = {"tile": tile}))
            shored.append(tile)
            print(f"[ACTION] {actions}")

    # If we end up with nothing to do just make our way here
    target = "Fools Landing"

    # Unable to help shore try cards
    for cards, role in state["goals"]["cards"].items():
        if role == me.role:
            try:
                tt = _game.get_treasure_tiles(cards)
                # Find the one closest to Fools Landing
                target = tt[0]
                if _game.get_path(tt[1], "Fools Landing") < _game.get_path(tt[0], "Fools Landing"):
                    target = tt[1]
            except:
                pass
            continue

        player = _game.get_player(role)
        if cards in me.treasure_cards and player.position == me.position:
            print(f"[ SHARE] {cards} with {role}")
            while len(actions) < 3:
                actions.append(GameAction( type = "give", args = { "role": role, "card": cards } ))

    if len(actions) < 3 and home != target:
        print(f"[ACTIONS] No actions so heading towards {target}")
        path = _game.get_path(home, target)
        print(f"[ PATH ] {path}")
        if path and len(path) > 1:
            for step in path[1:3 - len(actions)]:
                actions.append(GameAction( type="step", args={"tile":step} ))
                home = step

    # If we have any actions left over just shore anything
    if len(actions) < 3:
        for pos in _game.get_adjacent([_game.get_tile_position(home)], ["flooded"]):
            if len(actions) >= 3: break
            tile = _game.get_tile(pos)
            print(f"[ CHECK] {pos} {tile}")
            if tile not in shored:
                actions.insert(0, GameAction(type = "shore", args = { "tile":tile }))
                shored.append(tile)
    print(f"[ACTIONS] {actions}")
    return { "actions": actions }

#--------------------------------------------------------------------------------------------------
# Non-agent players (wrappers that just call _player()
#--------------------------------------------------------------------------------------------------
def messenger(state: GameState) -> dict: return _player(state, "messenger")

def navigator(state: GameState) -> dict: return _player(state, "navigator")

def engineer(state: GameState) -> dict: return _player(state, "engineer")

def explorer(state: GameState) -> dict: return _player(state, "explorer")

def diver(state: GameState) -> dict: return _player(state, "diver")

def pilot(state: GameState) -> dict: return _player(state, "pilot")

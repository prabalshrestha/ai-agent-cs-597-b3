#****************************************************************************
# graph.py - Forbidden Island multi-agent app
# v2 - Orchestrator + Sub-agent architecture
# Boise State University CS 497
# Dr. Henderson
# Spring 2026
#
# Graph flow:
#   start_game -> turn -> action (build obs) -> orchestrator (strategy brief)
#   -> [role agent] -> action_execution -> draw -> flood -> turn ...
#----------------------------------------------------------------------------
import json

from langgraph.graph import StateGraph, START, END
from typing import Literal

from lib.game import GameTreasure
from lib.events import EventType
from lib.state import GameState

from agents import messenger, navigator, engineer, pilot, diver, explorer
from agents import get_strategy_brief

# ---------------------------------------------------------------------------
# Private state
# ---------------------------------------------------------------------------
_game = None
_turns = 0
_stats = {}
_event_log: list[str] = []

def _on_event(event):
    """Collect key game events for agent history context."""
    if event.type == EventType.MESSAGE:
        _event_log.append(f"T{_turns}: {event.payload.get('text', '')}")
    elif event.type == EventType.TREASURE:
        _event_log.append(f"T{_turns}: *** TREASURE COLLECTED: {event.payload} ***")
    elif event.type == EventType.GAME_OVER:
        _event_log.append(f"T{_turns}: GAME OVER: {event.payload}")

# ---------------------------------------------------------------------------
# Function Nodes
# ---------------------------------------------------------------------------

def start_game(state: GameState) -> None:
    global _game
    _game = state["game"]
    _game.bus.subscribe(_on_event)
    _game.start()

def turn(state: GameState) -> None:
    global _turns
    _turns += 1
    if state["interactive"]:
        input(f"[TURN] ({_turns}) press any key to continue")
    else:
        print(f"[TURN] ({_turns})")

def phase(state: GameState) -> str:
    if _game.is_over():
        return "end"
    if _game.current_event == "discard":
        return "discard"
    return _game.current_event or "end"

def action(state: GameState) -> dict:
    """Build observations and goals from the current game state."""
    obs = _game.get_observation()
    print(f"[STRATEGY] {json.dumps(obs)}")

    shore = []
    if _game.is_flooded("Fools Landing"):
        shore.append("Fools Landing")

    for treasure in GameTreasure:
        if treasure not in obs["treasures"]:
            for tt in _game.get_treasure_tiles(treasure):
                if _game.is_flooded(tt):
                    shore.append(tt)

    cards = {}
    for treasure in GameTreasure:
        if treasure not in obs["treasures"]:
            max_player = None
            for p in _game.players:
                if treasure not in p.treasure_cards or p.treasure_cards.count(treasure) < 2:
                    continue
                if not max_player or (
                    p.treasure_cards.count(treasure) > max_player.treasure_cards.count(treasure)
                ):
                    max_player = p
            if max_player:
                cards[treasure] = max_player.role.value

    goals = {"shore": shore, "cards": cards}
    print(f"[GOALS] {goals}")
    recent_history = _event_log[-40:]
    return {"obs": obs, "goals": goals, "game_history": recent_history}


def orchestrator(state: GameState) -> dict:
    """Orchestrator node: produces a strategy brief for the current player."""
    obs = state["obs"]
    goals = state["goals"]
    history = state.get("game_history", [])
    player = _game.players[_game.current_player]
    role = player.role

    brief = get_strategy_brief(_game, obs, goals, role, history)
    print(f"[BRIEF ] {role}:\n{brief}")
    return {"strategy_brief": brief}


def take_turn(state: GameState) -> str:
    """Route to the correct role agent."""
    player = _game.players[_game.current_player]
    _stats[player.role] = _stats.get(player.role, 0) + 1
    return player.role

def action_execution(state: GameState):
    """Execute the actions returned by the agent."""
    actions = state.get("actions", [])
    print(f"[ACTIONS] {actions}")
    for act in actions:
        _game.submit_action(act)

    if _game.get_num_actions() > 0:
        print("[ SKIP ] remaining actions")
        _game.execute_action("skip")

def draw(state) -> None:
    print("[ DRAW ] Drawing 2 treasure cards")
    _game.draw_treasure(2)

def flood(state) -> None:
    print(f"[ FLOOD] Drawing flood cards")
    _game.draw_flood()

def status(state) -> str:
    if _game.is_over():
        print("[======== Game over =========]")
        print(f"Turns: {_turns}")
        for key, val in _stats.items():
            print(f"  {key}: {val}")
        print("Treasures captured:", end=" ")
        for treasure in GameTreasure:
            if getattr(_game.treasures, treasure.name.lower()):
                print(f"{treasure.value}", end=" ")
        print()
        print(f"Victory: {_game.final_result}")
        return END
    else:
        return "turn"

# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------
def build_graph():
    graph = StateGraph(GameState)

    # Nodes
    graph.add_node("start_game", start_game)
    graph.add_node("turn", turn)
    graph.add_node("action", action)
    graph.add_node("orchestrator", orchestrator)
    graph.add_node("messenger", messenger)
    graph.add_node("navigator", navigator)
    graph.add_node("engineer", engineer)
    graph.add_node("pilot", pilot)
    graph.add_node("diver", diver)
    graph.add_node("explorer", explorer)
    graph.add_node("action_execution", action_execution)
    graph.add_node("draw", draw)
    graph.add_node("flood", flood)

    # START -> start_game -> phase routing
    graph.add_edge(START, "start_game")

    graph.add_conditional_edges("start_game", phase, {
        "action":  "turn",
        "draw":    "draw",
        "flood":   "flood",
        "discard": "action",
        "end":     END,
    })

    # turn -> action (build obs/goals) -> orchestrator (strategy brief)
    graph.add_edge("turn", "action")
    graph.add_edge("action", "orchestrator")

    # orchestrator -> route to role agent
    graph.add_conditional_edges("orchestrator", take_turn, {
        "messenger": "messenger",
        "navigator": "navigator",
        "engineer":  "engineer",
        "pilot":     "pilot",
        "diver":     "diver",
        "explorer":  "explorer",
    })

    # All agents -> action_execution
    for role in ["messenger", "navigator", "engineer", "pilot", "diver", "explorer"]:
        graph.add_edge(role, "action_execution")

    # action_execution -> phase routing
    graph.add_conditional_edges("action_execution", phase, {
        "action":  "turn",
        "draw":    "draw",
        "flood":   "flood",
        "discard": "action",
        "end":     END,
    })

    # draw -> phase routing
    graph.add_conditional_edges("draw", phase, {
        "action":  "turn",
        "draw":    "draw",
        "flood":   "flood",
        "discard": "action",
        "end":     END,
    })

    # flood -> status check
    graph.add_conditional_edges("flood", status, {
        "turn": "turn",
        END:    END,
    })

    return graph.compile()

# ---------------------------------------------------------------------------
if __name__ == "__main__":
    graph = build_graph()

    png_data = graph.get_graph().draw_mermaid_png()
    with open("graph.png", "wb") as f:
        f.write(png_data)

    print("Graph visualization created at graph.png")

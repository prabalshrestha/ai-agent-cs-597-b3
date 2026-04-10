#****************************************************************************
# agents.py - Forbidden Island multi-agent app llm agents
# v2 - Orchestrator + Sub-agent architecture
# Boise State University CS 497
# Dr. Henderson
# Spring 2026
#
# Two-tier agent system:
#   1. Orchestrator: sees full game state, produces strategy brief
#   2. Sub-agent: receives strategy brief, picks exact game actions
#----------------------------------------------------------------------------
import random
from typing import List, Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_core.messages import SystemMessage, HumanMessage

import lib.chatlib as chatlib
import prompts

from lib.state import GameState
from lib.events import GameAction

# ---------------------------------------------------------------------------
# Pydantic models for structured LLM output
# ---------------------------------------------------------------------------

class StrategyBrief(BaseModel):
    """The orchestrator's strategy assessment and instructions."""
    situation: str = Field(description="1-2 sentence assessment of the current game situation")
    priority: str = Field(description="The single most important objective this turn")
    actions: List[str] = Field(description="Ordered list of specific actions to take, e.g. 'step to Cave of Embers', 'collect The Crystal of Fire'")
    reasoning: str = Field(description="Why these actions matter for winning the game")


class ActionItem(BaseModel):
    """A single game action the agent wants to take."""
    type: Literal["step", "moveto", "shore", "give", "discard", "collect"] = Field(
        description="Action type: step (adjacent move), moveto (special move), shore (fix flooded tile), give (give card), collect (capture treasure)"
    )
    tile: Optional[str] = Field(default=None, description="Tile name for step/moveto/shore")
    role: Optional[str] = Field(default=None, description="Target player role for give/navigator moveto")
    card: Optional[str] = Field(default=None, description="Card name for give actions")
    treasure: Optional[str] = Field(default=None, description="Treasure name for collect actions")
    row: Optional[int] = Field(default=None, description="Row for collect actions")
    col: Optional[int] = Field(default=None, description="Col for collect actions")


class ActionResponse(BaseModel):
    """The sub-agent's chosen actions for this turn."""
    actions: List[ActionItem] = Field(description="List of 1-3 actions to take this turn")


class DiscardResponse(BaseModel):
    """The agent's choice of which card to discard."""
    card: str = Field(description="The exact name of the card to discard")


# ---------------------------------------------------------------------------
# LLM setup
# ---------------------------------------------------------------------------
load_dotenv()
_chat = chatlib.get_chat_model()
_orchestrator_llm = _chat.llm.with_structured_output(StrategyBrief)
_action_llm = _chat.llm.with_structured_output(ActionResponse)
_discard_llm = _chat.llm.with_structured_output(DiscardResponse)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TREASURE_NAMES = {
    "The Crystal of Fire", "The Statue of Wind",
    "The Earth Stone", "The Ocean's Chalice",
}


def _to_game_actions(response: ActionResponse, role: str) -> list:
    """Convert Pydantic ActionResponse into a list of GameAction objects."""
    game_actions = []
    for item in response.actions:
        args = {}
        if item.tile is not None:
            args["tile"] = item.tile
        if item.card is not None:
            args["card"] = item.card
        if item.treasure is not None:
            args["treasure"] = item.treasure
        if item.row is not None:
            args["row"] = item.row
        if item.col is not None:
            args["col"] = item.col

        action_type = item.type
        action_player = role

        if role == "pilot" and action_type == "step":
            action_type = "moveto"

        if role == "navigator" and action_type == "moveto" and item.role:
            action_player = item.role
        elif item.role is not None:
            args["role"] = item.role

        if action_type in ("step", "moveto", "shore") and "tile" not in args:
            print(f"[GUARD ] Skipping invalid {action_type}: no tile specified")
            continue
        if action_type == "give":
            # Recovery: LLM sometimes puts card name in tile field
            if "card" not in args and item.tile and item.tile in TREASURE_NAMES:
                args["card"] = item.tile
            # Recovery: LLM sometimes puts card in treasure field
            if "card" not in args and item.treasure and item.treasure in TREASURE_NAMES:
                args["card"] = item.treasure
            if "card" not in args or "role" not in args:
                print(f"[GUARD ] Skipping invalid give: missing card={args.get('card')} or role={args.get('role')} (raw: tile={item.tile}, card={item.card}, role={item.role}, treasure={item.treasure})")
                continue
        if action_type == "collect" and "treasure" not in args:
            print(f"[GUARD ] Skipping invalid collect: no treasure specified")
            continue

        game_actions.append(GameAction(type=action_type, player=action_player, args=args))
    return game_actions


def _fix_collect_positions(actions, me, obs=None):
    """Fill in row/col for collect actions using effective position after movement."""
    tile_pos = {}
    if obs:
        for t in obs.get("tiles", []):
            tile_pos[t["name"]] = tuple(t["position"])

    fixed = []
    eff_row, eff_col = me.position
    for a in actions:
        if a.type in ("step", "moveto") and "tile" in a.args:
            pos = tile_pos.get(a.args["tile"])
            if pos:
                eff_row, eff_col = pos
        if a.type == "collect" and ("row" not in a.args or "col" not in a.args):
            fixed_args = dict(a.args)
            fixed_args["row"] = eff_row
            fixed_args["col"] = eff_col
            fixed.append(GameAction(type=a.type, player=a.player, args=fixed_args))
        else:
            fixed.append(a)
    return fixed


def _count_cards(cards):
    """Count cards by treasure type name."""
    counts = {}
    for c in cards:
        name = str(c)
        if name in TREASURE_NAMES:
            counts[name] = counts.get(name, 0) + 1
    return counts


def _safe_discard_choice(me, obs) -> str:
    """Hard-coded fallback discard logic."""
    all_cards = list(me.treasure_cards) + list(me.action_cards)
    counts = _count_cards(me.treasure_cards)

    collected_treasures = {t for t, v in obs["treasures"].items() if v}

    # 1) Already-collected treasure cards
    for card in me.treasure_cards:
        name = str(card)
        key = prompts.TREASURE_KEY_MAP.get(name)
        if key and key in collected_treasures:
            return name

    # 2) Singleton treasure cards
    if counts:
        min_type = min(counts, key=counts.get)
        if counts[min_type] <= 1:
            return min_type

    # 3) Action cards before breaking treasure sets
    if me.action_cards:
        for ac in me.action_cards:
            if ac not in ("helicopter", "sandbags"):
                return str(ac)
    for ac in me.action_cards:
        if ac == "sandbags":
            return "sandbags"
    for ac in me.action_cards:
        if ac == "helicopter":
            return "helicopter"

    # 4) Fewest treasure type
    if counts:
        below_four = {t: c for t, c in counts.items() if c < 4}
        if below_four:
            return min(below_four, key=below_four.get)
        return min(counts, key=counts.get)

    return str(all_cards[0]) if all_cards else None


def _validate_discard(llm_choice: str, me, obs) -> str:
    """Override LLM discard if it would throw away a near-complete set."""
    counts = _count_cards(me.treasure_cards)
    choice = str(llm_choice)

    if choice in counts and counts[choice] >= 4:
        safe = _safe_discard_choice(me, obs)
        if safe and safe != choice:
            print(f"[GUARD ] Blocked discard of {choice} ({counts[choice]}x, ready to collect!). Using {safe}.")
            return safe

    if choice in counts and counts[choice] >= 3:
        safe = _safe_discard_choice(me, obs)
        if safe and safe != choice:
            print(f"[GUARD ] Blocked discard of {choice} ({counts[choice]}x). Using {safe}.")
            return safe

    return choice


# ---------------------------------------------------------------------------
# Orchestrator: produces strategy brief
# ---------------------------------------------------------------------------

def get_strategy_brief(game, obs, goals, role, history) -> str:
    """Call the orchestrator LLM to get a strategy brief for the current player."""
    try:
        system, human = prompts.build_orchestrator_prompt(role, obs, goals, history)
        brief: StrategyBrief = _orchestrator_llm.invoke([
            SystemMessage(content=system),
            HumanMessage(content=human),
        ])
        formatted = (
            f"SITUATION: {brief.situation}\n"
            f"PRIORITY: {brief.priority}\n"
            f"ACTIONS:\n" + "\n".join(f"  {i+1}. {a}" for i, a in enumerate(brief.actions)) + "\n"
            f"REASONING: {brief.reasoning}"
        )
        print(f"[STRAT ] {role} strategy: {brief.priority}")
        return formatted
    except Exception as e:
        print(f"[STRAT ] Orchestrator error for {role}: {e}")
        return "No strategy available. Use your best judgment: prioritize collecting treasures, shoring critical tiles, and consolidating cards."


# ---------------------------------------------------------------------------
# Sub-agent: picks actions based on strategy brief
# ---------------------------------------------------------------------------

def _handle_action(game, obs, goals, role, strategy_brief, history=None) -> dict:
    """Sub-agent uses the strategy brief to pick exact actions."""
    try:
        system, human = prompts.build_action_prompt(role, obs, strategy_brief, history)
        result: ActionResponse = _action_llm.invoke([
            SystemMessage(content=system),
            HumanMessage(content=human),
        ])
        actions = _to_game_actions(result, role)
        me = game.get_player(role)
        actions = _fix_collect_positions(actions, me, obs)
        if actions:
            print(f"[  AI  ] {role} planned {len(actions)} actions: {actions}")
            return {"actions": actions}
        print(f"[  AI  ] {role} returned empty actions, will skip")
        return {"actions": []}
    except Exception as e:
        print(f"[  AI  ] {role} action LLM error: {e}")
    print(f"[  AI  ] {role} using fallback (skip)")
    return {"actions": []}


def _handle_discard(game, obs, role, history=None) -> dict:
    """Handle the discard phase via LLM with validation."""
    me = game.get_player(role)
    try:
        system, human = prompts.build_discard_prompt(role, obs, history)
        result: DiscardResponse = _discard_llm.invoke([
            SystemMessage(content=system),
            HumanMessage(content=human),
        ])
        safe_card = _validate_discard(result.card, me, obs)
        print(f"[  AI  ] {role} discarding: {safe_card}")
        return {"actions": [GameAction(type="discard", args={"card": safe_card})]}
    except Exception as e:
        print(f"[  AI  ] {role} discard LLM error: {e}")

    card = _safe_discard_choice(me, obs)
    print(f"[  AI  ] {role} using fallback discard: {card}")
    return {"actions": [GameAction(type="discard", args={"card": card})]}


# ---------------------------------------------------------------------------
# Main agent entry point
# ---------------------------------------------------------------------------

def _agent(state: GameState, role: str) -> dict:
    """Shared agent logic for all roles."""
    game = state["game"]
    obs = state["obs"]
    goals = state["goals"]
    history = state.get("game_history", [])
    strategy_brief = state.get("strategy_brief", "")
    me = game.get_player(role)

    home = game.get_tile(me.position)
    print(f"[  AI  ] {role} on {home} with cards {me.treasure_cards + me.action_cards}")

    if obs["phase"] == "discard":
        return _handle_discard(game, obs, role, history)

    return _handle_action(game, obs, goals, role, strategy_brief, history)


# ---------------------------------------------------------------------------
# AI Agent functions (called from graph.py)
# ---------------------------------------------------------------------------
def messenger(state: GameState) -> dict:
    return _agent(state, "messenger")

def navigator(state: GameState) -> dict:
    return _agent(state, "navigator")

def explorer(state: GameState) -> dict:
    return _agent(state, "explorer")

def pilot(state: GameState) -> dict:
    return _agent(state, "pilot")

def diver(state: GameState) -> dict:
    return _agent(state, "diver")

def engineer(state: GameState) -> dict:
    return _agent(state, "engineer")

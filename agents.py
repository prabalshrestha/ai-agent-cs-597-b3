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
    tile: Optional[str] = Field(default=None, description="Tile name, REQUIRED for step/moveto/shore")
    target_player: Optional[str] = Field(default=None, description="REQUIRED for give: the teammate to give the card to, e.g. 'pilot', 'engineer', 'diver', 'navigator', 'messenger', 'explorer'. Also the teammate to move for navigator moveto.")
    card: Optional[str] = Field(default=None, description="REQUIRED for give: the exact card name to give, e.g. 'The Crystal of Fire'")
    treasure: Optional[str] = Field(default=None, description="REQUIRED for collect: the treasure name")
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


_VALID_ROLES = {"messenger", "navigator", "engineer", "pilot", "diver", "explorer"}


def _extract_give_recipient(card: str, strategy_brief: str) -> Optional[str]:
    """Parse 'give <card> to <role>' from the strategy brief text."""
    import re
    if not strategy_brief:
        return None
    for line in strategy_brief.splitlines():
        line_l = line.lower()
        if "give" not in line_l:
            continue
        m = re.search(r"\bto\s+(\w+)\b", line_l)
        if m and m.group(1) in _VALID_ROLES:
            return m.group(1)
    return None


def _extract_nav_moveto(strategy_brief: str) -> tuple:
    """Parse 'moveto <role> to <tile>' or 'move <role> to <tile>' from brief."""
    import re
    if not strategy_brief:
        return None, None
    for line in strategy_brief.splitlines():
        line_l = line.lower()
        if "moveto" not in line_l and "move" not in line_l:
            continue
        # Match patterns like "moveto engineer to Gold Gate" or "move the engineer to Gold Gate"
        for role in _VALID_ROLES:
            if role in line_l:
                # Extract tile name after "to" following the role
                m = re.search(rf"{role}\s+to\s+(.+?)(?:\s*$|\s*,|\s*\.)", line_l)
                if not m:
                    m = re.search(r"\bto\s+([A-Z][A-Za-z ]+?)(?:\s*$|\s*,|\s*\.)", line)
                if m:
                    tile = m.group(1).strip().title()
                    return role, tile
    return None, None


def _to_game_actions(response: ActionResponse, role: str, strategy_brief: str = "",
                     obs: dict = None) -> list:
    """Convert Pydantic ActionResponse into a list of GameAction objects."""
    # Build a map of player location for co-location checks
    player_tiles: dict = {}
    if obs:
        for p in obs.get("players", []):
            player_tiles[p["role"]] = p["tile"]
    my_tile = player_tiles.get(role, "")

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

        # navigator moveto moves another player; target_player holds who to move
        if role == "navigator" and action_type == "moveto":
            nav_target = item.target_player
            if not nav_target:
                # Recovery: parse "moveto <role> to <tile>" from the brief
                nav_target, nav_tile = _extract_nav_moveto(strategy_brief)
                if nav_target:
                    print(f"[GUARD ] Recovered navigator moveto target from brief: {nav_target} -> {nav_tile}")
                    if nav_tile and "tile" not in args:
                        args["tile"] = nav_tile
            if nav_target:
                action_player = nav_target
            else:
                print(f"[GUARD ] Skipping invalid navigator moveto: no target player")
                continue
        elif item.target_player is not None:
            args["role"] = item.target_player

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
            # Recovery: LLM sometimes puts recipient role in tile field
            if "role" not in args and item.tile and item.tile.lower() in _VALID_ROLES:
                args["role"] = item.tile.lower()
            # Recovery: parse "give X to ROLE" from the strategy brief text
            if "role" not in args and "card" in args:
                inferred = _extract_give_recipient(args["card"], strategy_brief)
                if inferred:
                    args["role"] = inferred
                    print(f"[GUARD ] Recovered give recipient from brief: {inferred}")
            if "card" not in args or "role" not in args:
                print(f"[GUARD ] Skipping invalid give: missing card={args.get('card')} or role={args.get('role')} (raw: tile={item.tile}, card={item.card}, target_player={item.target_player}, treasure={item.treasure})")
                continue
            # Co-location check: messenger can give remotely, others cannot
            recipient = args["role"]
            if role != "messenger" and obs:
                recipient_tile = player_tiles.get(recipient, "")
                if recipient_tile and recipient_tile != my_tile:
                    print(f"[GUARD ] Skipping give to {recipient}: not on same tile ({my_tile} vs {recipient_tile})")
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
# Movement validation: redirect non-adjacent step targets
# ---------------------------------------------------------------------------

def _fix_step_targets(actions, role, obs):
    """If a step/shore targets a non-adjacent tile, redirect to the best adjacent tile toward it."""
    me = next(p for p in obs["players"] if p["role"] == role)
    tile_map = {t["name"]: t for t in obs["tiles"]}
    pos_map = {t["name"]: tuple(t["position"]) for t in obs["tiles"]}

    if role == "pilot":
        return actions

    effective_pos = tuple(me["position"])
    fixed = []
    for a in actions:
        if a.type in ("step", "moveto") and "tile" in a.args:
            target_name = a.args["tile"]
            target_tile = tile_map.get(target_name)
            if not target_tile or target_tile["state"] == "sunk":
                print(f"[GUARD ] Dropping {a.type} to {target_name} (tile sunk or missing)")
                continue

            target_pos = tuple(target_tile["position"])
            adj = _get_adjacent_positions(effective_pos, role)
            adj_tiles = {pos_map.get(t["name"]): t for t in obs["tiles"]
                         if t["state"] != "sunk" and tuple(t["position"]) in adj}

            if target_pos in adj or a.type == "moveto":
                fixed.append(a)
                effective_pos = target_pos
            else:
                best = _closest_adjacent(effective_pos, target_pos, adj_tiles)
                if best:
                    print(f"[GUARD ] Redirecting step from {target_name} to {best['name']} (toward target)")
                    from lib.events import GameAction as GA
                    fixed.append(GA(type=a.type, player=a.player, args={**a.args, "tile": best["name"]}))
                    effective_pos = tuple(best["position"])
                else:
                    fixed.append(a)
        elif a.type == "shore" and "tile" in a.args:
            shore_name = a.args["tile"]
            shore_tile = tile_map.get(shore_name)
            if not shore_tile or shore_tile["state"] != "flooded":
                print(f"[GUARD ] Dropping shore of {shore_name} (not flooded)")
                continue
            shore_pos = tuple(shore_tile["position"])
            adj_plus_self = _get_adjacent_positions(effective_pos, role) | {effective_pos}
            if shore_pos in adj_plus_self:
                fixed.append(a)
            else:
                print(f"[GUARD ] Dropping shore of {shore_name} (not adjacent from {effective_pos})")
        else:
            fixed.append(a)
    return fixed


def _get_adjacent_positions(pos, role):
    """Return set of positions adjacent to pos for a given role."""
    r, c = pos
    moves = {(r+1, c), (r-1, c), (r, c+1), (r, c-1)}
    if role == "explorer":
        moves |= {(r+1, c+1), (r+1, c-1), (r-1, c+1), (r-1, c-1)}
    return moves


def _closest_adjacent(current_pos, target_pos, adj_tiles):
    """Pick the adjacent tile that minimizes Manhattan distance to target."""
    best = None
    best_dist = float("inf")
    for pos, tile in adj_tiles.items():
        if pos is None:
            continue
        dist = abs(pos[0] - target_pos[0]) + abs(pos[1] - target_pos[1])
        if dist < best_dist:
            best_dist = dist
            best = tile
    return best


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
        actions = _to_game_actions(result, role, strategy_brief, obs)
        actions = _fix_step_targets(actions, role, obs)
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

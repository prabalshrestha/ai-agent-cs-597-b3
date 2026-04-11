#****************************************************************************
# prompts.py - Forbidden Island multi-agent app llm prompts
# v2 - Orchestrator + Sub-agent architecture
# Boise State University CS 497
# Dr. Henderson
# Spring 2026
#----------------------------------------------------------------------------

TREASURE_TILES = {
    "The Crystal of Fire": ["Cave of Embers", "Cave of Shadows"],
    "The Statue of Wind":  ["Howling Garden", "Whispering Garden"],
    "The Earth Stone":     ["Temple of the Moon", "Temple of the Sun"],
    "The Ocean's Chalice": ["Coral Palace", "Tidal Palace"],
}

TREASURE_KEY_MAP = {
    "The Crystal of Fire": "fire", "The Statue of Wind": "wind",
    "The Earth Stone": "stone", "The Ocean's Chalice": "ocean",
}

ROLE_ABILITIES = {
    "messenger": "Can GIVE cards to any player regardless of location.",
    "navigator": "Can use moveto to move another player up to 2 tiles (must specify role AND tile).",
    "engineer":  "Can shore up 2 tiles per action instead of 1.",
    "pilot":     "Can fly to ANY non-sunk tile once per turn using moveto.",
    "diver":     "Can swim through flooded/sunk tiles using moveto.",
    "explorer":  "Can move and shore diagonally.",
}

# ---------------------------------------------------------------------------
# Orchestrator prompt: sees entire game, produces strategy brief
# ---------------------------------------------------------------------------
ORCHESTRATOR_SYSTEM = """You are the strategic coordinator for a team playing Forbidden Island.

GAME RULES SUMMARY:
- Team must collect all 4 treasures, then everyone reaches Fools Landing and uses a helicopter card to escape.
- Collect a treasure: a player must hold 4 matching treasure cards AND stand on one of that treasure's tiles, then use "collect".
- Each treasure has exactly 2 tiles. If BOTH sink before collection, the game is lost instantly.
- If Fools Landing sinks, the game is lost instantly.
- If the water level exceeds 9, the game is lost.
- Each player gets 3 actions per turn. Actions: step, moveto, shore, give, collect.
- Players can hold at most 5 cards. Excess cards must be discarded.
- Helicopter cards are needed to win (escape at the end). Sandbag cards let you shore any tile instantly.

TREASURE TILES:
- "The Crystal of Fire": Cave of Embers, Cave of Shadows
- "The Statue of Wind": Howling Garden, Whispering Garden
- "The Earth Stone": Temple of the Moon, Temple of the Sun
- "The Ocean's Chalice": Coral Palace, Tidal Palace

Your job: analyze the full game state and produce a CONCRETE strategy brief for the current player. Be specific. Name exact tiles, exact cards, exact teammates. The sub-agent will follow your instructions."""

ORCHESTRATOR_HUMAN = """GAME STATE:

Water level: {water_level} (floods {flood_cards_per_turn} tiles per turn)
Treasures collected: {collected_treasures}
Treasures remaining: {remaining_treasures}

PLAYERS:
{players_info}

TILE STATUS (non-dry tiles):
{board_state}

TREASURE TILE STATUS:
{treasure_tile_status}

CARD DISTRIBUTION:
{card_distribution}

CRITICAL THREATS:
{threats}

DISTANCES FROM {current_role} (steps needed to reach key tiles):
{distance_info}

RECENT EVENTS:
{game_history}

---

Current player: {current_role} (on {current_tile})
{role_ability}
Actions remaining: {actions_remaining}

MOVEMENT CONSTRAINT: Each "step" costs 1 action and moves to an ADJACENT tile only.
Check the DISTANCES table above. If a tile is N steps away, it takes N actions to walk there.
With {actions_remaining} action(s), the player can walk at most {actions_remaining} step(s) and have 0 left for other actions.
Plan actions that FIT within {actions_remaining} total. Do not suggest walking to a tile that takes more steps than available.

Produce a strategy brief for {current_role}. Be SPECIFIC:
1. What is the single most important thing this player should do right now?
2. List exactly which actions to take (up to {actions_remaining}), in order, with tile names and card names.
3. Explain WHY each action matters.

If the player has 4+ cards of a treasure type, collecting that treasure MUST be action #1 (move to tile if needed, then collect). This overrides everything else.
If Fools Landing is flooded, shoring it MUST be the top priority unless collecting is possible.
"""

# ---------------------------------------------------------------------------
# Sub-agent prompt: receives orchestrator brief, picks exact actions
# ---------------------------------------------------------------------------
SUB_AGENT_SYSTEM = """You are the {role} in a game of Forbidden Island. You must choose {actions_remaining} action(s).

{role_ability}

AVAILABLE ACTIONS:
- step: Move to an adjacent tile. Requires: tile
- moveto: Special movement. Requires: tile (and target_player for navigator moving another player)
- shore: Shore up a flooded tile (your tile or adjacent). Requires: tile
- give: Give a treasure card to a teammate. Requires: BOTH card AND target_player
- collect: Capture a treasure (need 4 matching cards on a matching tile). Requires: treasure

CRITICAL FORMAT RULES:
- For "give" you MUST set BOTH card="exact card name" AND target_player="teammate_role". Example: type="give", card="The Crystal of Fire", target_player="pilot". A give without BOTH card and target_player will FAIL.
- For "step" you can ONLY move to tiles in YOUR ADJACENT TILES list.
- For "shore" you can ONLY shore tiles in YOUR SHORABLE TILES list.
- For "collect" you MUST be on a matching treasure tile with 4 matching cards.
{extra_rules}"""

SUB_AGENT_HUMAN = """YOUR STATE:
Position: {current_tile} at {position}
Treasure cards: {my_treasure_cards}
Action cards: {my_action_cards}

YOUR ADJACENT TILES (valid step targets):
{adjacent_tiles}

YOUR SHORABLE TILES (flooded tiles you can shore):
{shorable_tiles}

{collect_alert}

TEAMMATES ON YOUR TILE (you can "give" cards to these players):
{teammates_on_tile}

ALL PLAYERS:
{players_info}

{navigator_targets}

STRATEGY BRIEF FROM COORDINATOR:
{strategy_brief}

---

Follow the coordinator's strategy. Choose exactly {actions_remaining} action(s).
If the coordinator says to "give", you MUST set BOTH card and target_player fields. Example: type="give", card="The Crystal of Fire", target_player="pilot"
If the coordinator says to move somewhere, use the exact tile name from YOUR ADJACENT TILES.
If the coordinator's suggested tile isn't in your adjacent list, pick the closest one that moves you in the right direction."""

# ---------------------------------------------------------------------------
# Discard prompts
# ---------------------------------------------------------------------------
DISCARD_SYSTEM = """You must discard 1 card. Choose wisely.

DISCARD PRIORITY (discard the FIRST match):
1. Cards for already-collected treasures (worthless)
2. Cards for treasures where BOTH tiles have sunk (impossible to collect)
3. The treasure type you have the fewest of (keep the type closest to 4)
4. Non-critical action cards

NEVER DISCARD:
- Cards you have 3+ of (almost ready to collect!)
- Helicopter cards (needed to win)
- Sandbag cards (emergency shore)

Return the EXACT card name to discard."""

DISCARD_HUMAN = """Your role: {role}
Your treasure cards: {my_treasure_cards}
Your action cards: {my_action_cards}

YOUR CARD COUNTS:
{my_card_counts}

TEAM CARD COUNTS:
{team_card_counts}

TREASURES ALREADY COLLECTED: {collected_treasures}

SUNKEN TREASURE TILES:
{sunken_treasure_info}

Choose which card to discard."""


# ---------------------------------------------------------------------------
# Builder functions
# ---------------------------------------------------------------------------

def _format_history(history):
    if not history:
        return "  (Game just started)"
    return "\n".join(f"  {evt}" for evt in history[-20:])


def _get_adjacent_tiles(obs, position, role):
    row, col = position
    tile_map = {tuple(t["position"]): t for t in obs["tiles"]}

    if role == "pilot":
        return [f"{t['name']} ({t['state']}) [moveto]"
                for t in obs["tiles"] if t["state"] != "sunk"
                and tuple(t["position"]) != tuple(position)]

    if role == "diver":
        # Diver can swim through adjacent flooded/sunk chains and land on dry/flooded
        ortho = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        # First add normal adjacent tiles
        result = []
        normal_names = set()
        for dr, dc in ortho:
            nb = tile_map.get((row + dr, col + dc))
            if nb and nb["state"] != "sunk":
                result.append(f"{nb['name']} ({nb['state']}) [step]")
                normal_names.add(nb["name"])
        # Then compute tiles reachable through water chains
        reachable = [(row, col)]
        checked = []
        while True:
            wet = []
            for r, c in reachable:
                for dr, dc in ortho:
                    pos = (r + dr, c + dc)
                    if pos not in checked and pos not in reachable:
                        t = tile_map.get(pos)
                        if t and t["state"] in ("flooded", "sunk"):
                            wet.append(pos)
            if not wet:
                break
            # Tiles adjacent to wet tiles that are dry/flooded are reachable endpoints
            for wr, wc in wet:
                for dr, dc in ortho:
                    ep = tile_map.get((wr + dr, wc + dc))
                    if ep and ep["state"] in ("dry", "flooded") and ep["name"] not in normal_names:
                        if tuple(ep["position"]) != (row, col):
                            result.append(f"{ep['name']} ({ep['state']}) [moveto, through water]")
                            normal_names.add(ep["name"])
            checked += reachable
            reachable = [w for w in wet if w not in checked]
        return result

    result = []
    moves = [(0, 1), (0, -1), (1, 0), (-1, 0)]
    if role == "explorer":
        moves += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for dr, dc in moves:
        neighbor = tile_map.get((row + dr, col + dc))
        if neighbor and neighbor["state"] != "sunk":
            result.append(f"{neighbor['name']} ({neighbor['state']}) [step]")
    return result


def _get_shorable_tiles(obs, position, role):
    tile_map = {tuple(t["position"]): t for t in obs["tiles"]}
    row, col = position
    shore_moves = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]
    if role == "explorer":
        shore_moves += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    result = []
    for dr, dc in shore_moves:
        t = tile_map.get((row + dr, col + dc))
        if t and t["state"] == "flooded":
            result.append(t["name"])
    return result


def _compute_distances(obs, position, role):
    """BFS to find shortest step count from position to every non-sunk tile."""
    tile_map = {tuple(t["position"]): t for t in obs["tiles"]}
    start = tuple(position)
    distances = {start: 0}
    queue = [start]

    moves = [(0, 1), (0, -1), (1, 0), (-1, 0)]
    if role == "explorer":
        moves += [(1, 1), (1, -1), (-1, 1), (-1, -1)]

    while queue:
        cur = queue.pop(0)
        for dr, dc in moves:
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt in distances:
                continue
            t = tile_map.get(nxt)
            if t and t["state"] != "sunk":
                distances[nxt] = distances[cur] + 1
                queue.append(nxt)

    result = {}
    for pos, dist in distances.items():
        t = tile_map.get(pos)
        if t:
            result[t["name"]] = dist
    return result


def _build_distance_info(obs, role, position):
    """Build a text section showing step distances to important tiles."""
    distances = _compute_distances(obs, position, role)

    key_tiles = set()
    key_tiles.add("Fools Landing")
    for t_name, tile_names in TREASURE_TILES.items():
        key = TREASURE_KEY_MAP[t_name]
        if not obs["treasures"].get(key, False):
            for tn in tile_names:
                tile = next((t for t in obs["tiles"] if t["name"] == tn), None)
                if tile and tile["state"] != "sunk":
                    key_tiles.add(tn)

    for p in obs["players"]:
        if p["role"] != role:
            key_tiles.add(p["tile"])

    lines = []
    for tile_name in sorted(key_tiles):
        d = distances.get(tile_name)
        if d is not None:
            tag = "(HERE)" if d == 0 else f"{d} step(s)"
            lines.append(f"  {tile_name}: {tag}")
        else:
            lines.append(f"  {tile_name}: UNREACHABLE")

    if role == "pilot":
        lines.append("  (Pilot can fly to any non-sunk tile in 1 action)")

    return "\n".join(lines)


def _build_card_distribution(obs):
    treasure_names = list(TREASURE_TILES.keys())
    lines = []
    for t_name in treasure_names:
        key = TREASURE_KEY_MAP[t_name]
        if obs["treasures"].get(key, False):
            lines.append(f"  {t_name}: COLLECTED")
            continue
        holders = {}
        for p in obs["players"]:
            count = sum(1 for c in p["treasure_cards"] if str(c) == t_name)
            if count > 0:
                holders[p["role"]] = count
        if holders:
            parts = [f"{r}={c}" for r, c in sorted(holders.items(), key=lambda x: -x[1])]
            total = sum(holders.values())
            lines.append(f"  {t_name}: {', '.join(parts)} (total {total}/4)")
        else:
            lines.append(f"  {t_name}: no cards held by anyone")
    return "\n".join(lines)


def _build_treasure_tile_status(obs):
    lines = []
    for t_name, tile_names in TREASURE_TILES.items():
        key = TREASURE_KEY_MAP[t_name]
        if obs["treasures"].get(key, False):
            lines.append(f"  {t_name}: COLLECTED")
            continue
        statuses = []
        for tn in tile_names:
            tile = next((t for t in obs["tiles"] if t["name"] == tn), None)
            if tile:
                statuses.append(f"{tn}={tile['state']}")
            else:
                statuses.append(f"{tn}=MISSING")
        lines.append(f"  {t_name}: {', '.join(statuses)}")
    return "\n".join(lines)


def _build_threats(obs):
    threats = []
    # Fools Landing
    fl = next((t for t in obs["tiles"] if t["name"] == "Fools Landing"), None)
    if fl and fl["state"] == "flooded":
        threats.append("CRITICAL: Fools Landing is FLOODED. Shore it or risk instant loss!")
    elif fl and fl["state"] == "sunk":
        threats.append("FATAL: Fools Landing has SUNK. Game is lost.")

    # Treasure tiles at risk
    for t_name, tile_names in TREASURE_TILES.items():
        key = TREASURE_KEY_MAP[t_name]
        if obs["treasures"].get(key, False):
            continue
        states = []
        for tn in tile_names:
            tile = next((t for t in obs["tiles"] if t["name"] == tn), None)
            states.append(tile["state"] if tile else "sunk")
        if states.count("sunk") == 2:
            threats.append(f"FATAL: Both tiles for {t_name} have SUNK. Cannot collect!")
        elif states.count("sunk") == 1:
            remaining = tile_names[0] if states[1] == "sunk" else tile_names[1]
            threats.append(f"DANGER: Only 1 tile left for {t_name}: {remaining}. Protect it!")
        elif "flooded" in states:
            flooded = [tile_names[i] for i, s in enumerate(states) if s == "flooded"]
            threats.append(f"WARNING: {', '.join(flooded)} flooded ({t_name} at risk)")

    # Water level
    if obs["water_level"] >= 7:
        threats.append(f"CRITICAL: Water level at {obs['water_level']}. Drawing {_flood_cards(obs['water_level'])} flood cards per turn!")
    elif obs["water_level"] >= 5:
        threats.append(f"HIGH: Water level at {obs['water_level']}. Accelerating flood rate.")

    # Players with 4+ cards ready to collect
    for p in obs["players"]:
        counts = {}
        for c in p["treasure_cards"]:
            name = str(c)
            if name in TREASURE_KEY_MAP:
                counts[name] = counts.get(name, 0) + 1
        for card_name, count in counts.items():
            if count >= 4:
                key = TREASURE_KEY_MAP[card_name]
                if not obs["treasures"].get(key, False):
                    tiles = TREASURE_TILES[card_name]
                    valid = [tn for tn in tiles if any(
                        t["name"] == tn and t["state"] != "sunk" for t in obs["tiles"])]
                    if valid:
                        threats.append(
                            f"OPPORTUNITY: {p['role']} has {count}x {card_name}. "
                            f"Can collect at {' or '.join(valid)}!")

    if not threats:
        threats.append("No immediate threats. Focus on card consolidation and treasure collection.")

    return "\n".join(f"  {t}" for t in threats)


def _flood_cards(water_level):
    if water_level <= 2: return 2
    if water_level <= 5: return 3
    if water_level <= 7: return 4
    return 5


def _build_collect_alert(obs, me):
    alerts = []
    counts = {}
    for c in me["treasure_cards"]:
        name = str(c)
        if name in TREASURE_KEY_MAP:
            counts[name] = counts.get(name, 0) + 1
    for card_name, count in counts.items():
        if count >= 4:
            tiles = TREASURE_TILES.get(card_name, [])
            valid = [t for t in tiles if any(
                tile["name"] == t and tile["state"] != "sunk" for tile in obs["tiles"])]
            if valid:
                on_tile = me["tile"] in valid
                if on_tile:
                    alerts.append(
                        f"*** COLLECT NOW: You have {count}x {card_name} and are ON {me['tile']}! Use collect immediately! ***")
                else:
                    alerts.append(
                        f"*** COLLECT READY: You have {count}x {card_name}. Move to {' or '.join(valid)} and collect! ***")
    return "\n".join(alerts)


def build_orchestrator_prompt(role, obs, goals, history=None):
    me = next(p for p in obs["players"] if p["role"] == role)

    players_lines = []
    for p in obs["players"]:
        cards = [str(c) for c in p["treasure_cards"]]
        actions = [str(c) for c in p["action_cards"]]
        players_lines.append(
            f"  {p['role']}: on {p['tile']} at {p['position']}, "
            f"cards={cards}, action_cards={actions}"
        )

    non_dry = []
    for t in obs["tiles"]:
        if t["state"] != "dry":
            non_dry.append(f"  {t['name']}: {t['state']}")
    board_str = "\n".join(non_dry) if non_dry else "  All tiles are dry"

    collected = [k for k, v in obs["treasures"].items() if v]
    remaining = [k for k, v in obs["treasures"].items() if not v]

    actions_remaining = obs.get("phase_state", {}).get("action", 0)

    dist_info = _build_distance_info(obs, role, me["position"])

    system = ORCHESTRATOR_SYSTEM
    human = ORCHESTRATOR_HUMAN.format(
        water_level=obs["water_level"],
        flood_cards_per_turn=_flood_cards(obs["water_level"]),
        collected_treasures=", ".join(collected) if collected else "None",
        remaining_treasures=", ".join(remaining) if remaining else "None (WIN CONDITION: escape!)",
        players_info="\n".join(players_lines),
        board_state=board_str,
        treasure_tile_status=_build_treasure_tile_status(obs),
        card_distribution=_build_card_distribution(obs),
        threats=_build_threats(obs),
        distance_info=dist_info,
        game_history=_format_history(history),
        current_role=role,
        current_tile=me["tile"],
        role_ability=ROLE_ABILITIES.get(role, ""),
        actions_remaining=actions_remaining,
    )
    return system, human


def build_action_prompt(role, obs, strategy_brief, history=None):
    me = next(p for p in obs["players"] if p["role"] == role)

    adjacent = _get_adjacent_tiles(obs, me["position"], role)
    adjacent_str = "\n".join(f"  - {t}" for t in adjacent) if adjacent else "  None (stranded!)"

    shorable = _get_shorable_tiles(obs, me["position"], role)
    shorable_str = ", ".join(shorable) if shorable else "None"

    collect_str = _build_collect_alert(obs, me)

    players_lines = []
    for p in obs["players"]:
        players_lines.append(
            f"  {p['role']}: on {p['tile']}, cards={[str(c) for c in p['treasure_cards']]}, "
            f"action_cards={[str(c) for c in p['action_cards']]}"
        )

    actions_remaining = obs.get("phase_state", {}).get("action", 0)

    # Navigator moveto targets
    nav_targets_str = ""
    if role == "navigator":
        nav_lines = []
        tile_map = {tuple(t["position"]): t for t in obs["tiles"]}
        for p in obs["players"]:
            if p["role"] == role:
                continue
            pr, pc = p["position"]
            reachable = []
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    dist = abs(dr) + abs(dc)
                    if dist == 0 or dist > 2:
                        continue
                    t = tile_map.get((pr + dr, pc + dc))
                    if t and t["state"] != "sunk":
                        reachable.append(t["name"])
            if reachable:
                nav_lines.append(f"  {p['role']} (on {p['tile']}): can moveto -> {', '.join(reachable)}")
        if nav_lines:
            nav_targets_str = "NAVIGATOR MOVETO TARGETS (must include tile= in action):\n" + "\n".join(nav_lines)

    # Role-specific extra rules
    extra_rules = ""
    if role == "navigator":
        extra_rules = (
            "- YOUR OWN movement uses 'step' (adjacent only). "
            "Do NOT use 'moveto' to move yourself.\n"
            "- 'moveto' is ONLY for moving OTHER players. "
            "You MUST specify target_player (the teammate role) AND tile (their destination)."
        )
    elif role == "diver":
        extra_rules = (
            "- You can 'step' to adjacent tiles normally.\n"
            "- You can 'moveto' tiles reachable through water chains (marked [moveto, through water] in your adjacent list).\n"
            "- Only use tile names that appear in YOUR ADJACENT TILES list."
        )
    elif role == "pilot":
        extra_rules = (
            "- You can fly to ANY non-sunk tile using 'step' or 'moveto' (both work for you).\n"
            "- Use this to reach distant treasure tiles or critical locations."
        )
    elif role == "messenger":
        extra_rules = (
            "- You can 'give' cards to ANY teammate regardless of location (your special ability).\n"
            "- Prioritize distributing cards to designated collectors."
        )

    # Teammates on same tile (for give actions)
    teammates_on_tile = []
    for p in obs["players"]:
        if p["role"] != role and p["tile"] == me["tile"]:
            teammates_on_tile.append(f"  {p['role']} (cards: {[str(c) for c in p['treasure_cards']]})")
    if role == "messenger":
        # Messenger can give to anyone
        for p in obs["players"]:
            if p["role"] != role and p["tile"] != me["tile"]:
                teammates_on_tile.append(f"  {p['role']} on {p['tile']} (cards: {[str(c) for c in p['treasure_cards']]}) [messenger: remote give OK]")
    teammates_str = "\n".join(teammates_on_tile) if teammates_on_tile else "  None (no one here to give cards to)"

    system = SUB_AGENT_SYSTEM.format(
        role=role,
        actions_remaining=actions_remaining,
        role_ability=ROLE_ABILITIES.get(role, ""),
        extra_rules=extra_rules,
    )
    human = SUB_AGENT_HUMAN.format(
        current_tile=me["tile"],
        position=me["position"],
        my_treasure_cards=[str(c) for c in me["treasure_cards"]],
        my_action_cards=[str(c) for c in me["action_cards"]],
        adjacent_tiles=adjacent_str,
        shorable_tiles=shorable_str,
        collect_alert=collect_str,
        teammates_on_tile=teammates_str,
        players_info="\n".join(players_lines),
        navigator_targets=nav_targets_str,
        strategy_brief=strategy_brief,
        actions_remaining=actions_remaining,
    )
    return system, human


def build_discard_prompt(role, obs, history=None):
    me = next(p for p in obs["players"] if p["role"] == role)

    collected = [k for k, v in obs["treasures"].items() if v]
    collected_str = ", ".join(collected) if collected else "None"

    my_counts = {}
    for card in me["treasure_cards"]:
        name = str(card)
        my_counts[name] = my_counts.get(name, 0) + 1
    my_counts_str = "\n".join(f"  {name}: {cnt}" for name, cnt in
                              sorted(my_counts.items(), key=lambda x: -x[1]))
    if not my_counts_str:
        my_counts_str = "  (no treasure cards)"

    team_lines = []
    for t_name in TREASURE_TILES:
        key = TREASURE_KEY_MAP[t_name]
        if obs["treasures"].get(key, False):
            team_lines.append(f"  {t_name}: COLLECTED")
            continue
        holders = {}
        for p in obs["players"]:
            count = sum(1 for c in p["treasure_cards"] if str(c) == t_name)
            if count > 0:
                holders[p["role"]] = count
        if holders:
            parts = [f"{r}={c}" for r, c in sorted(holders.items(), key=lambda x: -x[1])]
            total = sum(holders.values())
            team_lines.append(f"  {t_name}: {', '.join(parts)} (total {total}/4)")
        else:
            team_lines.append(f"  {t_name}: no cards held")
    team_counts_str = "\n".join(team_lines)

    # Sunken treasure tile info
    sunken_lines = []
    for t_name, tile_names in TREASURE_TILES.items():
        key = TREASURE_KEY_MAP[t_name]
        if obs["treasures"].get(key, False):
            continue
        sunk = [tn for tn in tile_names if any(
            t["name"] == tn and t["state"] == "sunk" for t in obs["tiles"])]
        if len(sunk) == 2:
            sunken_lines.append(f"  {t_name}: BOTH tiles sunk (IMPOSSIBLE to collect, discard these!)")
        elif len(sunk) == 1:
            sunken_lines.append(f"  {t_name}: {sunk[0]} sunk (1 tile left, be careful)")
    sunken_str = "\n".join(sunken_lines) if sunken_lines else "  None"

    system = DISCARD_SYSTEM
    human = DISCARD_HUMAN.format(
        role=role,
        my_treasure_cards=[str(c) for c in me["treasure_cards"]],
        my_action_cards=[str(c) for c in me["action_cards"]],
        my_card_counts=my_counts_str,
        team_card_counts=team_counts_str,
        collected_treasures=collected_str,
        sunken_treasure_info=sunken_str,
    )
    return system, human

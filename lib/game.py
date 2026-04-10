#****************************************************************************
# game.py - Forbidden Island game engine
# v1
# Boise State University CS 497
# Dr. Henderson
# Spring 2026
#
# All game logic lives here.  The engine has no knowledge of display,
# networking, or agents.  It communicates exclusively through an EventBus:
#
# - Outbound: engine.bus.publish(GameEvent(...))
# - Inbound:  engine.submit_action(GameAction(...))
#
# To attach a display, an agent, or a logger, subscribe a handler to the bus
# before (or after) construction.
#----------------------------------------------------------------------------
# TODO:
# - pilot cannot fly to flooded tiles
# - engineer actions aren't counted properly
# - diver cannot swim to tiles
#----------------------------------------------------------------------------
from __future__ import annotations

from datetime import datetime
import json
import random
from collections import deque
from dataclasses import dataclass, field, asdict
from enum import StrEnum
from typing import List, Literal, Tuple

from pydantic import BaseModel

from lib.events import EventBus, EventType, GameEvent, GameAction, ActionType

#---------------------------------------------------------------------------
# Constants
#---------------------------------------------------------------------------
TILES = (
    "Breakers Bridge",
    "Bronze Gate",
    "Cave of Embers",
    "Cave of Shadows",
    "Cliffs of Abandon",
    "Copper Gate",
    "Coral Palace",
    "Crimson Forest",
    "Dunes of Deception",
    "Fools Landing",
    "Gold Gate",
    "Howling Garden",
    "Iron Gate",
    "Lost Lagoon",
    "Misty Marsh",
    "Observatory",
    "Phantom Rock",
    "Silver Gate",
    "Temple of the Moon",
    "Temple of the Sun",
    "Tidal Palace",
    "Twilight Hollow",
    "Watchtower",
    "Whispering Garden",
)

TREASURE_FIRE  = ["Cave of Embers",   "Cave of Shadows"]
TREASURE_WIND  = ["Howling Garden",   "Whispering Garden"]
TREASURE_OCEAN = ["Coral Palace",     "Tidal Palace"]
TREASURE_STONE = ["Temple of the Moon", "Temple of the Sun"]

STARTING_POSITIONS = {
    "Copper Gate":   "explorer",
    "Bronze Gate":   "engineer",
    "Silver Gate":   "messenger",
    "Fools Landing": "pilot",
    "Iron Gate":     "diver",
    "Gold Gate":     "navigator",
}

BOARD_ROWS = 6
BOARD_COLS = 6
MAX_CARDS  = 5

#---------------------------------------------------------------------------
# Data structures
#---------------------------------------------------------------------------
class GameRole(StrEnum):
    EXPLORER  = "explorer"
    ENGINEER  = "engineer"
    MESSENGER = "messenger"
    PILOT     = "pilot"
    DIVER     = "diver"
    NAVIGATOR = "navigator"

class GameTreasure(StrEnum):
    FIRE  = "The Crystal of Fire"
    WIND  = "The Statue of Wind"
    STONE = "The Earth Stone"
    OCEAN = "The Ocean's Chalice"

class GamePlayer(BaseModel):
    role:           GameRole
    position:       Tuple[int, int] = field(default_factory=tuple)
    treasure_cards: List[str]       = field(default_factory=list)
    action_cards:   List[str]       = field(default_factory=list)

class GameTile(BaseModel):
    name:    str
    position: Tuple[int, int]                                      = field(default_factory=tuple)
    treasure: Literal["fire", "wind", "ocean", "stone"] | None     = None
    players:  List[GameRole]                                        = field(default_factory=list)
    state:    Literal["dry", "flooded", "sunk"]                    = "dry"

@dataclass
class GameTreasures:
    fire:  bool = False
    wind:  bool = False
    ocean: bool = False
    stone: bool = False

#---------------------------------------------------------------------------
# Helper functions
#---------------------------------------------------------------------------
def _is_adjacent(pos1, pos2, hops=1):
    return (abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])) <= hops

def _tile_distance(pos1, pos2):
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

#---------------------------------------------------------------------------
# Engine
#---------------------------------------------------------------------------
class ForbiddenIslandEngine:

    def __init__(self, num_players: int, water_level: int = 1, bus: EventBus | None = None):
        self.bus = bus if bus is not None else EventBus()

        roles = random.sample([role.value for role in GameRole], num_players)

        self.players:             List[GamePlayer] = [GamePlayer(role=roles[i]) for i in range(num_players)]
        self.current_player:      int  = -1
        self.current_event:       str  = "setup"
        self.current_event_state: dict = {}
        self.final_result              = None
        self.treasures:           GameTreasures = GameTreasures()

        self._trace(f"Starting game with {len(self.players)} players: {[p.role for p in self.players]}")

        # Place tiles and players
        self.tiles: List[GameTile] = [GameTile(name=n) for n in TILES]
        random.shuffle(self.tiles)
        for tile in self.tiles:
            if STARTING_POSITIONS.get(tile.name) in roles:
                for p in self.players:
                    if STARTING_POSITIONS[tile.name] == p.role:
                        tile.players.append(p.role)
                        self._trace(f"Placing {p.role} on {tile.name}")
                        break
            if tile.name in TREASURE_OCEAN: tile.treasure = "ocean"
            if tile.name in TREASURE_STONE: tile.treasure = "stone"
            if tile.name in TREASURE_FIRE: tile.treasure = "fire"
            if tile.name in TREASURE_WIND: tile.treasure = "wind"

        self._create_board()

        # Flood 6 tiles to start
        self.water_level:    int       = water_level
        self.flood_discard:  List[str] = list(TILES)
        self.flood_deck:     List[str] = []
        self.shuffle_flood_deck()
        self.draw_flood(6)

        # Deal two treasure cards to each player
        self.treasure_deck: List[str] = (
            [GameTreasure.FIRE, GameTreasure.WIND, GameTreasure.STONE, GameTreasure.OCEAN] * 5
            + ["helicopter"] * 3
            + ["sandbags"] * 2
        )
        self.treasure_discard: List[str] = []
        random.shuffle(self.treasure_deck)
        for p in self.players:
            self.draw_treasure(2, p)
        self.treasure_deck += ["waters_rise"] * 3
        random.shuffle(self.treasure_deck)
        self.current_event = "ready"

    def start(self):
        if self.current_event == "ready":
            self.bus.publish(GameEvent(EventType.GAME_START, {}))
            self.events = None
            self.next_event()

    #-----------------------------------------------------------------------
    # Public action interface
    #-----------------------------------------------------------------------
    def submit_action(self, action: GameAction) -> None:
        self._trace(f"{action}")
        if action.type == 'save': self.save()
        elif action.type == 'load': self.load(action.player)
        else: self.execute_action(action.type, action.args, action.player)

    #-----------------------------------------------------------------------
    # Turn / phase management
    #-----------------------------------------------------------------------
    def next_event(self):
        self.check_game_over()
        if self.is_over():
            self.events = []
            self.current_event = None
            return

        if not self.events:
            self.events = ["flood", "draw", "action"]
        self._trace(f"next event: {self.events[-1]}")
        self.current_event = self.events.pop()
        cp = self.players[self.current_player]

        if self.current_event == "action":
            self.current_player = (self.current_player + 1) % len(self.players)
            self.current_event_state = {"action": 3}
            cp = self.players[self.current_player]
            self._publish(EventType.PHASE, {"phase": "action", "state": self.current_event_state, "player": cp.role})
            self._message(f"It is now the {cp.role}'s turn")

        elif self.current_event == "draw":
            self.current_event_state = {"treasure": 2}
            self._message("Draw 2 treasure cards")
            self._publish(EventType.PHASE, {"phase": "draw", "state": self.current_event_state, "player": self.players[self.current_player].role})

        elif self.current_event == "discard":
            self.current_event_state = {}
            remaining = len(cp.treasure_cards) + len(cp.action_cards)
            self._message(f"Discard {remaining - MAX_CARDS} treasure cards")
            self._publish(EventType.PHASE, {"phase": "discard", "state": self.current_event_state})

        elif self.current_event == "flood":
            self.current_event_state = {"flood": self.flood_cards()}
            self._message(f"Draw {self.flood_cards()} flood cards")
            self._publish(EventType.PHASE, {"phase": "flood", "state": self.current_event_state, "player": self.players[self.current_player].role})

    #-----------------------------------------------------------------------
    # Board setup
    #-----------------------------------------------------------------------

    def _create_board(self):
        self.board = [[None] * BOARD_COLS for _ in range(BOARD_ROWS)]
        self.board[0][2] = self.tiles[0]
        self.board[0][3] = self.tiles[1]
        for i in range(1, 5):  self.board[1][i] = self.tiles[i + 1]
        for i in range(0, 6):  self.board[2][i] = self.tiles[i + 6]
        for i in range(0, 6):  self.board[3][i] = self.tiles[i + 12]
        for i in range(1, 5):  self.board[4][i] = self.tiles[i + 17]
        self.board[5][2] = self.tiles[22]
        self.board[5][3] = self.tiles[23]

        for row in range(len(self.board)):
            for col in range(len(self.board[row])):
                tile = self.board[row][col]
                if tile:
                    tile.position = (row, col)
                    if tile.players:
                        for p in self.players:
                            if p.role in tile.players:
                                p.position = tile.position
                                break

    #-----------------------------------------------------------------------
    # Deck operations
    #-----------------------------------------------------------------------
    def shuffle_flood_deck(self):
        if not self.flood_deck:
            self._trace(f"Flood deck {len(self.flood_deck)} discard {len(self.flood_discard)}")
            self.flood_deck    = self.flood_discard
            self.flood_discard = []
            random.shuffle(self.flood_deck)
            self._message("Shuffling flood deck")
            self._publish(EventType.SHUFFLE, {"shuffle": "flood"})

    def shuffle_treasure_deck(self):
        self._trace(f"Treasure deck {len(self.treasure_deck)} discard {len(self.treasure_discard)}")
        self.treasure_deck    = self.treasure_discard
        self.treasure_discard = []
        random.shuffle(self.treasure_deck)
        self._message("Shuffling treasure deck")
        self._publish(EventType.SHUFFLE, {"shuffle": "treasure"})

    def draw_flood(self, num_cards=5):
        """Draw flood cards. Returns list of changed tiles."""
        self._check_discard(self.players[self.current_player])

        self._trace(f"draw up to {num_cards} flood cards")
        changed = []

        for _ in range(num_cards):
            if self.current_event not in ("setup", "flood"):
                self._message("Cannot draw flood cards now")
                return changed
            if not self.flood_deck:
                self.shuffle_flood_deck()
            if not self.flood_deck:
                self._message("There are no flood cards!")
                return changed

            card = self.flood_deck.pop()
            self._trace(f"{card}")
            tile = next((t for t in self.tiles if t.name == card), None)
            if tile:
                if tile.state == "dry":
                    tile.state = "flooded"
                    self.flood_discard.append(card)
                    self._message(f"Flooding {card}")
                    self._publish(EventType.FLOOD, {"flood": card})
                elif tile.state == "flooded":
                    tile.state = "sunk"
                    self._trace(f"Sink {tile.name} players {tile.players}")
                    safe = self.get_adjacent([tile.position], ["dry", "flooded"])
                    for p in self.players:
                        if p.position == tile.position:
                            if not safe:
                                if p.role in (GameRole.DIVER, GameRole.PILOT):
                                    self._dive_to_safe(p, tile)
                                else:
                                    p.position = None
                                    self._message(f"{p.role} is lost")
                                    self._publish(EventType.FLOOD, {"sunk": p.role})
                            else:
                                p.position = safe[0]
                                tile.players.remove(p.role)
                                for st in self.tiles:
                                    if st.position == p.position:
                                        st.players.append(p.role)
                                        self._publish(EventType.FLOOD, {"relocate": p.role, "from": tile.name, "to": st.name})
                                        break
                                self._message(f"{p.role} moved to {p.position}")
                    self._message(f"{card} is lost")
                    self._publish(EventType.FLOOD, {"sunk": card})

                changed.append(tile)
                self._trace(f"Checking {self.current_event}")
                if self.current_event == "flood":
                    self._trace(f"Checking {self.current_event}  {self.current_event_state['flood']}")
                    self.current_event_state["flood"] -= 1
                    if self.current_event_state["flood"] <= 0:
                        self.next_event()
                        return changed

            self.check_game_over()

        return changed

    def draw_treasure(self, num_cards, p=None):
        player = p if p else self.players[self.current_player]
        for _ in range(num_cards):
            if self.current_event not in ("setup", "draw"):
                self._message("No more treasure cards allowed")
                return
            if not self.treasure_deck:
                self.shuffle_treasure_deck()
            card = self.treasure_deck.pop()
            self._message(f"{player.role} drew card {card}")

            if card in ("helicopter", "sandbags"):
                player.action_cards.append(card)
                self._publish(EventType.DRAW, {"draw": card})
                self._publish(EventType.PLAYER, {"player": self.players[self.current_player].model_dump()})
            elif card == "waters_rise":
                self.treasure_discard.append(card)
                self.waters_rise()
            else:
                player.treasure_cards.append(card)
                self._publish(EventType.DRAW, {"draw": card})
                self._publish(EventType.PLAYER, {"player": self.players[self.current_player].model_dump()})

            if player == self.players[self.current_player] and self.current_event == "draw":
                self.current_event_state["treasure"] -= 1
                if self.current_event_state["treasure"] <= 0:
                    self.next_event()
                    self._check_discard(player)

    def discard_treasure(self, card: str, player: GamePlayer):
        if card not in player.treasure_cards and card not in player.action_cards:
            self._message(f"{player.role} does not hold card {card}")
            return
        if card in player.treasure_cards:
            player.treasure_cards.remove(card)
        else:
            player.action_cards.remove(card)
        self.treasure_discard.append(card)
        self._message(f"{player.role} discarded {card}")
        self._publish(EventType.DISCARD, {"discard": card, "player": player.role})
        self._publish(EventType.PLAYER,  { "player": player.model_dump() })
        self._check_discard(player)

    #-----------------------------------------------------------------------
    # Action execution
    #-----------------------------------------------------------------------
    def execute_action(self, action: str, args: dict | str | None = None, player: GameRole = None):
        """Execute a named action. Called internally by submit_action()."""
        if self.is_over():
            self._publish(EventType.GAME_OVER, {"result": self.final_result})
            return

        cp = self.players[self.current_player]
        if player and cp.role != player and action not in ("moveto", "sandbag"):
            self._message(f"Action not allowed - current player is {cp.role}")
            return

        self._trace(f"action({action}) player({player}) args({args})")

        if action == "draw":
            self.draw_treasure(1)
            return

        if action == "flood":
            self.draw_flood(1)
            return

        if action not in ("sandbag", "helicopter", "skip", "discard") and (
            self.current_event != "action" or self.current_event_state.get("action", 0) <= 0
        ):
            self._message("No more actions allowed")
            return

        if action == "skip":
            self.next_event()
            return

        if action == "discard":
            card = args.get("card") if isinstance(args, dict) else args
            player_obj = self._player_from_role(player) if player else cp
            self.discard_treasure(card, player_obj)
            return

        if (cp.role == "engineer" and (action in ["move", "moveto", "give" ])):
            eng_actions = self.current_event_state.get("action", 0)
            eng_shore = self.current_event_state.get("shore", 0)
            if (eng_actions == 2 and eng_shore == 1):
                self._message("Only shore action allowed")
                return

        match action:
            case "move":
                if "direction" not in args:
                    self._message(f"Invalid move: {args}")
                    return
                if not self._move(cp, args["direction"]):
                    return
            case "moveto":
                piece = cp
                for p in self.players:
                    if p.role == player:
                        piece = p
                if not self._moveto(piece, args):
                    return
            case "step":
                if not self._step(args):
                    return
            case "shore":
                if not self._shore(cp, args):
                    return
            case "sandbag":
                holder = self._player_from_role(player) if player else cp
                self._shore(holder, args, sandbag=True)
                return
            case "give":
                if not self._give(cp, args):
                    return
            case "collect":
                if not self._collect(cp, args):
                    return
            case "helicopter":
                self._helicopter(args)
                return
            case _:
                self._message("Unknown action type")
                return

        # Consume one action (engineer gets two shores per action)
        if cp.role == "engineer" and action == "shore":
            self.current_event_state["shore"] = self.current_event_state.get("shore", 0) + 1
            if self.current_event_state["shore"] == 2:
                self.current_event_state["action"] -= 1
                self.current_event_state["shore"] = 0
        else:
            self.current_event_state["action"] -= 1

        if self.current_event == "action" and self.current_event_state["action"] <= 0:
            self.next_event()
        else:
            self._publish(EventType.STATUS, {"actions": self.current_event_state["action"] })


    #-----------------------------------------------------------------------
    # Query interface (used by agents and display)
    #-----------------------------------------------------------------------
    def get_observation(self) -> dict:
        return {
            "phase":          self.current_event,
            "phase_state":    self.current_event_state,
            "current_player": self.players[self.current_player].role if self.current_player >= 0 else None,
            "current_position":self.players[self.current_player].position if self.current_player >= 0 else None,
            "water_level":    self.water_level,
            "players": [
                {
                    "role":           p.role,
                    "position":       p.position,
                    "tile":           self._tile_at(p.position).name if p.position else None,
                    "treasure_cards": p.treasure_cards,
                    "action_cards":   p.action_cards,
                }
                for p in self.players
            ],
            "tiles": [
                {
                    "name":     t.name,
                    "position": t.position,
                    "state":    t.state,
                    "treasure": t.treasure,
                    "players":  list(t.players),
                }
                for t in self.tiles
            ],
            "treasures": {
                "fire":  self.treasures.fire,
                "wind":  self.treasures.wind,
                "stone": self.treasures.stone,
                "ocean": self.treasures.ocean,
            },
            "treasure_deck_size":  len(self.treasure_deck),
            "treasure_discard":    list(self.treasure_discard),
            "flood_deck_size":     len(self.flood_deck),
            "flood_discard":       list(self.flood_discard),
            "is_over":             self.is_over(),
            "final_result":        self.final_result,
        }

    def get_players(self):               return self.players
    def get_player(self, role):          return self._player_from_role(role)
    def get_tile(self, pos):             t = self._tile_at(pos); return t.name if t else None
    def get_tile_position(self, name):   t = self._tile_from(name); return t.position if t else None
    def get_num_actions(self, role = None):
        if (role and role != self.players[self.current_player].role): return 0
        return self.current_event_state.get("action", 0) if self.current_event == "action" else 0

    def get_legal_actions(self, player_id: int) -> List[dict]:
        """TODO: What can this player do right now?"""
        pass

    def get_adjacent(self, tiles, state):
        adjacent = []
        for row, col in tiles:
            for dr, dc in [(-1, 0), (1, 0), (0, 1), (0, -1)]:
                nr, nc = row + dr, col + dc
                if 0 <= nr < BOARD_ROWS and 0 <= nc < BOARD_COLS:
                    t = self.board[nr][nc]
                    if t and t.state in state:
                        adjacent.append((nr, nc))
        return adjacent

    def get_hops(self, label, steps=1):
        tile = self._tile_from(label)
        if not tile:
            return []
        return [t.name for t in self.tiles if _is_adjacent(tile.position, t.position, steps)]

    def get_path(self, tile1: str, tile2: str, diagonals=False) -> List[tuple[int, int]] | None:
        start = self._tile_from(tile1)
        end   = self._tile_from(tile2)
        if not start or not end:
            return None

        queue  = deque([start])
        visited = {start.position}
        parent  = {start.name: None}
        moves   = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        if diagonals:
            moves += [(1, 1), (1, -1), (-1, 1), (-1, -1)]

        def reconstruct(parent, end):
            path, cur = [], end
            while cur is not None:
                path.append(cur.name)
                cur = parent[cur.name]
            return path[::-1]

        while queue:
            current = queue.popleft()
            if current == end:
                return reconstruct(parent, end)
            x, y = current.position
            for dx, dy in moves:
                nb = self._tile_at((x + dx, y + dy))
                if nb and nb.state != "sunk" and nb.position not in visited:
                    visited.add(nb.position)
                    parent[nb.name] = current
                    queue.append(nb)
        return None

    def get_treasure_tiles(self, treasure: GameTreasure):
        match treasure:
            case GameTreasure.FIRE:  return TREASURE_FIRE
            case GameTreasure.WIND:  return TREASURE_WIND
            case GameTreasure.STONE: return TREASURE_STONE
            case GameTreasure.OCEAN: return TREASURE_OCEAN
        return []

    #-----------------------------------------------------------------------
    # Game state checks
    #-----------------------------------------------------------------------

    def is_over(self):
        return self.final_result is not None

    def waters_rise(self):
        self.water_level += 1
        if self.water_level > 9:
            self._message("GAME OVER! Water level rose above 9")
            self.final_result = False
            return
        if self.flood_discard:
            random.shuffle(self.flood_discard)
            self.flood_deck += self.flood_discard
            self.flood_discard = []
        self._message(f"Waters rise to level {self.water_level}!")
        self._publish(EventType.WATERS_RISE, {"waters_rise": self.water_level})

    def flood_cards(self):
        match self.water_level:
            case 1 | 2:       return 2
            case 3 | 4 | 5:   return 3
            case 6 | 7:       return 4
            case 8 | 9:       return 5
        return 5

    def check_game_over(self):
        if self.is_over():
            return
        if not self.treasures.fire  and self._are_tiles_sunk(TREASURE_FIRE):
            self._message("GAME OVER: Both fire treasure locations sank")
            self.final_result = False
        elif not self.treasures.stone and self._are_tiles_sunk(TREASURE_STONE):
            self._message("GAME OVER: Both stone treasure locations sank")
            self.final_result = False
        elif not self.treasures.wind  and self._are_tiles_sunk(TREASURE_WIND):
            self._message("GAME OVER: Both wind treasure locations sank")
            self.final_result = False
        elif not self.treasures.ocean and self._are_tiles_sunk(TREASURE_OCEAN):
            self._message("GAME OVER: Both ocean treasure locations sank")
            self.final_result = False
        elif self._is_tile_sunk("Fools Landing"):
            self._message("GAME OVER: Fools Landing sank")
            self.final_result = False
        elif self.water_level > 9:
            self._message("GAME OVER: Water reached critical level")
            self.final_result = False
        else:
            for p in self.players:
                if not p.position:
                    self._message(f"GAME OVER: {p.role} sank into the abyss")
                    self.final_result = False
                    break
        if self.is_over():
            self._publish(EventType.GAME_OVER, {"result": self.final_result})

    def is_flooded(self, name):
        tile = next((t for t in self.tiles if t.name == name), None)
        return tile and tile.state == "flooded"

    #-----------------------------------------------------------------------
    # Save / load
    #-----------------------------------------------------------------------

    def save(self) -> str:
        now = datetime.now()
        filename = now.strftime("board-%Y-%m-%d-%H-%M.fig")
        self._trace(f"Saving to {filename}")
        with open(filename, "w") as f:
            f.write(json.dumps({
            "players":             [p.model_dump_json() for p in self.players],
            "current_player":      self.current_player,
            "current_event":       self.current_event,
            "current_event_state": self.current_event_state,
            "final_result":        self.final_result,
            "water_level":         self.water_level,
            "treasures":           asdict(self.treasures),
            "tiles":               [t.model_dump_json() for t in self.tiles],
            "treasure_deck":       self.treasure_deck,
            "treasure_discard":    self.treasure_discard,
            "flood_deck":          self.flood_deck,
            "flood_discard":       self.flood_discard,
            "events":              self.events,
        }))

    def load(self, fname: str):
        with open(fname) as f:
            g = json.loads(f.read())
        self.players             = [GamePlayer(**json.loads(p)) for p in g["players"]]
        self.current_player      = g["current_player"]
        self.current_event       = g["current_event"]
        self.current_event_state = g["current_event_state"]
        self.final_result        = g["final_result"]
        self.water_level         = g["water_level"]
        self.treasures           = GameTreasures(**g["treasures"])
        self.tiles               = [GameTile(**json.loads(t)) for t in g["tiles"]]
        self.treasure_deck       = g["treasure_deck"]
        self.treasure_discard    = g["treasure_discard"]
        self.flood_deck          = g["flood_deck"]
        self.flood_discard       = g["flood_discard"]
        self.events              = g["events"]
        self._create_board()

    #-----------------------------------------------------------------------
    # Internal helpers
    #-----------------------------------------------------------------------
    def _publish(self, event_type: EventType, payload: dict):
        self.bus.publish(GameEvent(event_type, payload))

    def _message(self, text: str):
        self._publish(EventType.MESSAGE, {"text": text})

    def _trace(self, text: str):
        self._publish(EventType.TRACE, {"text": f"[{self.current_event}] {text}"})

    def _tile_at(self, pos: Tuple[int, int]) -> GameTile | None:
        if pos is None:
            return None
        for t in self.tiles:
            if t.position == pos:
                return t
        return None

    def _tile_from(self, name: str) -> GameTile | None:
        for t in self.tiles:
            if t.name == name:
                return t
        return None

    def _player_from_role(self, role: str) -> GamePlayer | None:
        for p in self.players:
            if p.role == role:
                return p
        return None

    def _is_tile_sunk(self, name: str) -> bool:
        t = self._tile_from(name)
        return t.state == "sunk" if t else False

    def _are_tiles_sunk(self, names) -> bool:
        return all(self._is_tile_sunk(n) for n in names)

    def _get_collected_treasures(self):
        out = []
        if self.treasures.fire:  out.append(GameTreasure.FIRE)
        if self.treasures.wind:  out.append(GameTreasure.WIND)
        if self.treasures.stone: out.append(GameTreasure.STONE)
        if self.treasures.ocean: out.append(GameTreasure.OCEAN)
        return out

    def _check_discard(self, player: GamePlayer):
        remaining = len(player.treasure_cards) + len(player.action_cards)
        self._trace(f"state {self.current_event_state}")
        if self.current_event == "discard":
            if remaining <= MAX_CARDS:
                if "current_event" in self.current_event_state:
                    self.current_player  = self.current_event_state["current_player"]
                    self.current_event   = self.current_event_state["current_event"]
                    del self.current_event_state["current_player"]
                    del self.current_event_state["current_event"]
                    if self.current_event == "action" and self.current_event_state.get("action", 0) == 0:
                        self.next_event()
                else:
                    self.next_event()
        else:
            if remaining > MAX_CARDS:
                self.current_event_state["current_event"]  = self.current_event
                self.current_event_state["current_player"] = self.current_player
                self.current_event = "discard"
                for i, p in enumerate(self.players):
                    if p.role == player.role:
                        self.current_player = i
                        break
        if remaining > MAX_CARDS:
            self._message(f"{player.role} must discard {remaining - MAX_CARDS} card(s)")

    def _move_player(self, player: GamePlayer, new_tile: GameTile):
        old_row, old_col = player.position
        new_tile.players.append(player.role)
        self.board[old_row][old_col].players.remove(player.role)
        player.position = new_tile.position
        self._message(f"Moving {player.role} to {new_tile.name}")
        self._publish(EventType.MOVE, {"move": player.role, "tile": new_tile.name})

    def _moveto(self, player: GamePlayer, args: dict) -> bool:
        row, col   = args.get("row"), args.get("col")
        if "tile" in args:
            tile = self._tile_from(args["tile"])
            row, col = tile.position

        if row == None or col == None:
            self._trace(f"Invalid moveto: player {player} {args}")
            return False

        oldrow, oldcol = player.position
        new_tile   = None
        is_self    = player == self.players[self.current_player]

        if is_self and player.role == "pilot":
            new_tile = self.board[row][col]
        elif is_self:
            delta = abs(row - oldrow) + abs(col - oldcol)
            if delta <= 1:
                new_tile = self.board[row][col]
            elif player.role == "diver":
                reachable, checked = [player.position], []
                while True:
                    wet = [w for w in self.get_adjacent(reachable, ["flooded", "sunk"]) if w not in checked]
                    if not wet:
                        break
                    if (row, col) in self.get_adjacent(wet, ["dry", "flooded"]):
                        new_tile = self.board[row][col]
                        break
                    checked  += reachable
                    reachable = [w for w in wet if w not in checked]
        elif not is_self and self.players[self.current_player].role == "navigator":
            delta = abs(row - oldrow) + abs(col - oldcol)
            if 0 < delta <= 2:
                new_tile = self.board[row][col]

        if new_tile and new_tile.state != "sunk":
            self._move_player(player, new_tile)
            return True
        self._message(f"Invalid move for {player.role}")
        self._trace(f"Invalid move for {player.role} ({row}, {col})")
        return False

    def _move(self, player: GamePlayer, direction: str) -> bool:
        row, col       = player.position
        is_explorer    = player.role == "explorer"
        new_tile       = None
        match direction:
            case "up":        new_tile = self.board[row-1][col]   if row > 0 else None
            case "down":      new_tile = self.board[row+1][col]   if row < BOARD_ROWS-1 else None
            case "right":     new_tile = self.board[row][col+1]   if col < BOARD_COLS-1 else None
            case "left":      new_tile = self.board[row][col-1]   if col > 0 else None
            case "upleft":    new_tile = self.board[row-1][col-1] if is_explorer and col > 0 and row > 0 else None
            case "upright":   new_tile = self.board[row-1][col+1] if is_explorer and col < BOARD_COLS-1 and row > 0 else None
            case "downleft":  new_tile = self.board[row+1][col-1] if is_explorer and row < BOARD_ROWS-1 and col > 0 else None
            case "downright": new_tile = self.board[row+1][col+1] if is_explorer and row < BOARD_ROWS-1 and col < BOARD_COLS-1 else None
        if new_tile and new_tile.state != "sunk":
            self._move_player(player, new_tile)
            return True
        self._message(f"Invalid move for {player.role}")
        return False

    def _step(self, args: dict) -> bool:
        tile = args.get("tile")
        if not tile:
            self._message(f"Invalid step: 'tile' is not defined")
            return False
        if self._is_tile_sunk(tile):
            self._message(f"Invalid step: {tile} is sunk")
            return False
        newtile = self._tile_from(tile)
        cp      = self.players[self.current_player]
        if newtile and _is_adjacent(cp.position, newtile.position):
            oldtile = self._tile_at(cp.position)
            oldtile.players.remove(cp.role)
            newtile.players.append(cp.role)
            cp.position = newtile.position
            self._message(f"Stepping {cp.role} to {newtile.name}")
            self._publish(EventType.MOVE, {"move": cp.role, "tile": newtile.name})
            return True
        self._message(f"Invalid step: {tile} not adjacent")
        return False

    def _shore(self, player: GamePlayer, args, sandbag=False) -> bool:
        if isinstance(args, str):
            tile = self._tile_from(args)
        elif "tile" in args:
            tile = self._tile_from(args["tile"])
        else:
            if "row" not in args or "col" not in args:
                self._message(f"Invalid shore: {args}")
                return False
            tile = self.board[args["row"]][args["col"]]
        if not tile or tile.state != "flooded":
            self._message(f"Can't shore up {tile.name if tile else '?'}: {tile.state if tile else 'missing'}")
            return False
        limit = 2 if player.role == "explorer" else 1
        if sandbag or _is_adjacent(player.position, tile.position, limit):
            if sandbag:
                try:
                    player.action_cards.remove("sandbags")
                    self.treasure_discard.append("sandbags")
                except:
                    self._message("Player does not hold sandbags")
                    return False

            tile.state = "dry"
            self._message(f"Shore up {tile.name}")
            self._publish(EventType.SHORE, {"shore": tile.name})
            if sandbag:
                self._publish(EventType.PLAYER, { "player": player.model_dump() })
                self._check_discard(player)
            return True
        self._message("Tile is not adjacent — cannot shore up")
        return False

    def _give(self, player: GamePlayer, args: dict) -> bool:
        role, item = args.get("role"), args.get("item")
        if not item: item = args.get("card")
        if not role or not item:
            self._message(f"Invalid give: {role}, {item}")
            return False
        receiver = self._player_from_role(role)
        if not receiver:
            self._message(f"Invalid give: player {role} not found")
            return False
        if player.position != receiver.position and player.role != "messenger":
            self._message(f"Must be on the same tile to give")
            return False
        if item in player.action_cards:
            receiver.action_cards.append(item)
            player.action_cards.remove(item)
        elif item in player.treasure_cards:
            receiver.treasure_cards.append(item)
            player.treasure_cards.remove(item)
        else:
            self._message(f"Invalid give: {item} not held by {player.role}")
            return False
        self._message(f"Giving {item} to {role}")
        self._publish(EventType.GIVE, {"give": role, "item": item})
        self._publish(EventType.PLAYER, { "player": receiver.model_dump() })
        self._publish(EventType.PLAYER, { "player": player.model_dump() })
        self._check_discard(receiver)
        return True

    def _collect(self, player: GamePlayer, args: dict) -> bool:
        treasure, row, col = args["treasure"], args["row"], args["col"]
        if treasure not in player.treasure_cards or player.treasure_cards.count(treasure) < 4:
            self._message(f"Not enough cards to collect {treasure}")
            return False
        tile = self.board[row][col]
        if not tile or tile.state == "sunk":
            self._message(f"Can't collect from sunken tile")
            return False
        if player.role not in tile.players:
            self._message(f"Must be on {tile.name} to collect {treasure}")
            return False
        match treasure:
            case GameTreasure.FIRE:  self.treasures.fire  = True
            case GameTreasure.STONE: self.treasures.stone = True
            case GameTreasure.OCEAN: self.treasures.ocean = True
            case GameTreasure.WIND:  self.treasures.wind  = True
            case _:
                self._message(f"Invalid treasure {treasure}")
                return False
        for _ in range(4):
            player.treasure_cards.remove(treasure)
            self.treasure_discard.append(treasure)
        self._message(f"Collected treasure {treasure}")
        self._publish(EventType.TREASURE, {"collect": treasure})
        self._publish(EventType.STATUS, {"treasures": asdict(self.treasures) })
        self._publish(EventType.PLAYER, { 'player': player.model_dump()})
        return True

    def _helicopter(self, args: dict) -> bool:
        pilot, roles, position = args["pilot"], args["players"], args["tile"]
        player = self._player_from_role(pilot)
        if not player or "helicopter" not in player.action_cards:
            self._message(f"{pilot} does not hold a helicopter card")
            return False
        if not roles:
            self._message("No players selected for helicopter lift")
            return False
        players = [p for p in self.players if p.role in roles]
        start   = players[0].position
        if any(p.position != start for p in players):
            self._message("Players must all be on the same tile")
            return False
        tile    = self._tile_at(tuple(position))
        oldtile = self._tile_at(start)
        if not tile:
            self._message("Invalid tile for helicopter lift")
            return False

        # Victory check
        if len(players) == len(self.players) and oldtile.name == "Fools Landing":
            if all([self.treasures.fire, self.treasures.wind, self.treasures.stone, self.treasures.ocean]):
                self._message("VICTORY!! You have escaped Forbidden Island with all the treasure!")
                self.final_result = True
                self._publish(EventType.GAME_OVER, {"result": True})
                return True

        for p in players:
            p.position = tile.position
            tile.players.append(p.role)
            oldtile.players.remove(p.role)

        player.action_cards.remove("helicopter")
        self.treasure_discard.append("helicopter")
        lifted = ", ".join(roles)
        self._message(f"Helicopter lifted {lifted} to {tile.name}")
        self._publish(EventType.LIFT, {"lift": lifted, "tile": tile.name})
        self._publish(EventType.PLAYER, {"player": player.model_dump()})

        self._check_discard(player)
        return True

    def _dive_to_safe(self, player: GamePlayer, origin: GameTile):
        reachable, checked = [player.position], []
        while len(checked) < len(self.tiles):
            wet = [w for w in self.get_adjacent(reachable, ["dry", "flooded", "sunk"]) if w not in checked]
            for pos in wet:
                tile = self._tile_at(pos)
                if tile and tile.position != player.position and tile.state != "sunk":
                    self._move_player(player, tile)
                    self._publish(EventType.FLOOD, {"relocate": player.role, "from": origin.name, "to": tile.name})
                    return
            checked  += reachable
            reachable = [w for w in wet if w not in checked]

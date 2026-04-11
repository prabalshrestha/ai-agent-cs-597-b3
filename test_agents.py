"""Tests for _to_game_actions and related guard/validation functions in agents.py.

Run with: python -m pytest test_agents.py -v
"""
import sys
import types
from unittest.mock import MagicMock

# Stub out modules that require API keys / heavy imports so we can test
# the pure logic without needing the LLM or game engine running.
_stub_chatlib = types.ModuleType("lib.chatlib")
_stub_chatlib.get_chat_model = MagicMock(return_value=MagicMock(
    llm=MagicMock(with_structured_output=MagicMock(return_value=MagicMock()))
))
sys.modules["lib.chatlib"] = _stub_chatlib

from agents import (
    ActionItem, ActionResponse,
    _to_game_actions, _extract_give_recipient,
    _count_cards, _safe_discard_choice, _validate_discard,
    _fix_collect_positions,
)
from lib.events import GameAction


# ---------------------------------------------------------------------------
# _to_game_actions: basic action conversion
# ---------------------------------------------------------------------------

class TestToGameActionsBasic:
    """Verify basic step/shore/give/collect conversions."""

    def test_step_action(self):
        resp = ActionResponse(actions=[
            ActionItem(type="step", tile="Cave of Embers"),
        ])
        result = _to_game_actions(resp, "engineer")
        assert len(result) == 1
        assert result[0].type == "step"
        assert result[0].player == "engineer"
        assert result[0].args == {"tile": "Cave of Embers"}

    def test_shore_action(self):
        resp = ActionResponse(actions=[
            ActionItem(type="shore", tile="Fools Landing"),
        ])
        result = _to_game_actions(resp, "diver")
        assert len(result) == 1
        assert result[0].type == "shore"
        assert result[0].args == {"tile": "Fools Landing"}

    def test_give_action(self):
        resp = ActionResponse(actions=[
            ActionItem(type="give", target_player="pilot", card="The Crystal of Fire"),
        ])
        result = _to_game_actions(resp, "messenger")
        assert len(result) == 1
        assert result[0].type == "give"
        assert result[0].player == "messenger"
        assert result[0].args == {"role": "pilot", "card": "The Crystal of Fire"}

    def test_collect_action(self):
        resp = ActionResponse(actions=[
            ActionItem(type="collect", treasure="The Earth Stone", row=5, col=2),
        ])
        result = _to_game_actions(resp, "navigator")
        assert len(result) == 1
        assert result[0].type == "collect"
        assert result[0].args == {"treasure": "The Earth Stone", "row": 5, "col": 2}

    def test_multiple_actions(self):
        resp = ActionResponse(actions=[
            ActionItem(type="shore", tile="Fools Landing"),
            ActionItem(type="step", tile="Bronze Gate"),
            ActionItem(type="give", target_player="diver", card="The Earth Stone"),
        ])
        result = _to_game_actions(resp, "engineer")
        assert len(result) == 3
        assert result[0].type == "shore"
        assert result[1].type == "step"
        assert result[2].type == "give"


# ---------------------------------------------------------------------------
# _to_game_actions: pilot step-to-moveto conversion
# ---------------------------------------------------------------------------

class TestPilotConversion:
    """Pilot's step actions should be converted to moveto."""

    def test_pilot_step_becomes_moveto(self):
        resp = ActionResponse(actions=[
            ActionItem(type="step", tile="Coral Palace"),
        ])
        result = _to_game_actions(resp, "pilot")
        assert len(result) == 1
        assert result[0].type == "moveto"
        assert result[0].player == "pilot"
        assert result[0].args == {"tile": "Coral Palace"}

    def test_pilot_explicit_moveto_stays_moveto(self):
        resp = ActionResponse(actions=[
            ActionItem(type="moveto", tile="Temple of the Sun"),
        ])
        result = _to_game_actions(resp, "pilot")
        assert len(result) == 1
        assert result[0].type == "moveto"
        assert result[0].args == {"tile": "Temple of the Sun"}

    def test_pilot_shore_not_converted(self):
        resp = ActionResponse(actions=[
            ActionItem(type="shore", tile="Fools Landing"),
        ])
        result = _to_game_actions(resp, "pilot")
        assert result[0].type == "shore"

    def test_non_pilot_step_stays_step(self):
        resp = ActionResponse(actions=[
            ActionItem(type="step", tile="Bronze Gate"),
        ])
        result = _to_game_actions(resp, "engineer")
        assert result[0].type == "step"


# ---------------------------------------------------------------------------
# _to_game_actions: navigator moveto routing
# ---------------------------------------------------------------------------

class TestNavigatorMoveto:
    """Navigator moveto should set player to the target role."""

    def test_navigator_moveto_with_role_and_tile(self):
        resp = ActionResponse(actions=[
            ActionItem(type="moveto", target_player="engineer", tile="Cave of Embers"),
        ])
        result = _to_game_actions(resp, "navigator")
        assert len(result) == 1
        assert result[0].type == "moveto"
        assert result[0].player == "engineer"
        assert result[0].args == {"tile": "Cave of Embers"}
        assert "role" not in result[0].args

    def test_navigator_moveto_without_tile_is_filtered(self):
        """moveto with role but no tile should be rejected by the guard."""
        resp = ActionResponse(actions=[
            ActionItem(type="moveto", target_player="diver"),
        ])
        result = _to_game_actions(resp, "navigator")
        assert len(result) == 0

    def test_navigator_moveto_without_role_is_filtered(self):
        """moveto without target_player and no brief is filtered: navigator must
        always specify who to move via moveto."""
        resp = ActionResponse(actions=[
            ActionItem(type="moveto", tile="Gold Gate"),
        ])
        result = _to_game_actions(resp, "navigator")
        assert len(result) == 0

    def test_navigator_step_is_not_converted(self):
        """Navigator's own step should stay as step, unlike pilot."""
        resp = ActionResponse(actions=[
            ActionItem(type="step", tile="Iron Gate"),
        ])
        result = _to_game_actions(resp, "navigator")
        assert result[0].type == "step"
        assert result[0].player == "navigator"

    def test_navigator_multiple_moveto_targets(self):
        resp = ActionResponse(actions=[
            ActionItem(type="moveto", target_player="pilot", tile="Fools Landing"),
            ActionItem(type="moveto", target_player="diver", tile="Coral Palace"),
            ActionItem(type="step", tile="Bronze Gate"),
        ])
        result = _to_game_actions(resp, "navigator")
        assert len(result) == 3
        assert result[0].player == "pilot"
        assert result[0].args == {"tile": "Fools Landing"}
        assert result[1].player == "diver"
        assert result[1].args == {"tile": "Coral Palace"}
        assert result[2].player == "navigator"
        assert result[2].type == "step"


# ---------------------------------------------------------------------------
# _to_game_actions: validation guards (filtering invalid actions)
# ---------------------------------------------------------------------------

class TestActionValidation:
    """Actions missing required fields should be filtered out."""

    def test_step_without_tile_filtered(self):
        resp = ActionResponse(actions=[
            ActionItem(type="step"),
        ])
        result = _to_game_actions(resp, "diver")
        assert len(result) == 0

    def test_moveto_without_tile_filtered(self):
        resp = ActionResponse(actions=[
            ActionItem(type="moveto"),
        ])
        result = _to_game_actions(resp, "pilot")
        assert len(result) == 0

    def test_shore_without_tile_filtered(self):
        resp = ActionResponse(actions=[
            ActionItem(type="shore"),
        ])
        result = _to_game_actions(resp, "engineer")
        assert len(result) == 0

    def test_give_without_card_filtered(self):
        resp = ActionResponse(actions=[
            ActionItem(type="give", target_player="pilot"),
        ])
        result = _to_game_actions(resp, "messenger")
        assert len(result) == 0

    def test_give_without_role_filtered(self):
        resp = ActionResponse(actions=[
            ActionItem(type="give", card="The Earth Stone"),
        ])
        result = _to_game_actions(resp, "messenger")
        assert len(result) == 0

    def test_collect_without_treasure_filtered(self):
        resp = ActionResponse(actions=[
            ActionItem(type="collect", row=2, col=3),
        ])
        result = _to_game_actions(resp, "diver")
        assert len(result) == 0

    def test_valid_actions_pass_through_invalid_filtered(self):
        """Mix of valid and invalid: only valid ones survive."""
        resp = ActionResponse(actions=[
            ActionItem(type="shore", tile="Fools Landing"),
            ActionItem(type="moveto"),  # invalid
            ActionItem(type="step", tile="Bronze Gate"),
            ActionItem(type="give", target_player="pilot"),  # invalid (no card)
        ])
        result = _to_game_actions(resp, "navigator")
        assert len(result) == 2
        assert result[0].type == "shore"
        assert result[1].type == "step"


# ---------------------------------------------------------------------------
# _extract_give_recipient: strategy brief parsing recovery
# ---------------------------------------------------------------------------

class TestExtractGiveRecipient:
    def test_extracts_role_from_brief(self):
        brief = "ACTIONS:\n  1. give The Statue of Wind to diver\n  2. shore Fools Landing"
        assert _extract_give_recipient("The Statue of Wind", brief) == "diver"

    def test_extracts_pilot_from_brief(self):
        brief = "PRIORITY: Give The Crystal of Fire to pilot"
        assert _extract_give_recipient("The Crystal of Fire", brief) == "pilot"

    def test_returns_none_when_no_give_line(self):
        brief = "ACTIONS:\n  1. shore Fools Landing\n  2. step to Bronze Gate"
        assert _extract_give_recipient("The Earth Stone", brief) is None

    def test_returns_none_on_empty_brief(self):
        assert _extract_give_recipient("The Earth Stone", "") is None

    def test_give_without_role_recovers_from_brief(self):
        """When target_player is None but brief has 'give X to diver', give should succeed."""
        brief = "ACTIONS:\n  1. give The Statue of Wind to diver"
        resp = ActionResponse(actions=[
            ActionItem(type="give", card="The Statue of Wind"),
        ])
        result = _to_game_actions(resp, "engineer", strategy_brief=brief)
        assert len(result) == 1
        assert result[0].type == "give"
        assert result[0].args["role"] == "diver"
        assert result[0].args["card"] == "The Statue of Wind"

    def test_give_without_role_still_filtered_when_brief_empty(self):
        """With no brief and no target_player, give must still be dropped."""
        resp = ActionResponse(actions=[
            ActionItem(type="give", card="The Earth Stone"),
        ])
        result = _to_game_actions(resp, "messenger", strategy_brief="")
        assert len(result) == 0


# ---------------------------------------------------------------------------
# _count_cards
# ---------------------------------------------------------------------------

class TestCountCards:
    def test_counts_treasure_cards(self):
        cards = ["The Crystal of Fire", "The Crystal of Fire", "The Earth Stone"]
        counts = _count_cards(cards)
        assert counts == {"The Crystal of Fire": 2, "The Earth Stone": 1}

    def test_ignores_action_cards(self):
        cards = ["The Crystal of Fire", "helicopter", "sandbags"]
        counts = _count_cards(cards)
        assert counts == {"The Crystal of Fire": 1}

    def test_empty_list(self):
        assert _count_cards([]) == {}

    def test_all_action_cards(self):
        cards = ["helicopter", "sandbags", "helicopter"]
        assert _count_cards(cards) == {}


# ---------------------------------------------------------------------------
# _safe_discard_choice
# ---------------------------------------------------------------------------

class TestSafeDiscardChoice:
    def _make_player(self, treasure_cards, action_cards):
        p = MagicMock()
        p.treasure_cards = treasure_cards
        p.action_cards = action_cards
        return p

    def _obs(self, collected=None):
        return {"treasures": collected or {"fire": False, "wind": False, "stone": False, "ocean": False}}

    def test_discards_collected_treasure_card(self):
        me = self._make_player(["The Crystal of Fire", "The Earth Stone"], [])
        obs = self._obs({"fire": True, "wind": False, "stone": False, "ocean": False})
        assert _safe_discard_choice(me, obs) == "The Crystal of Fire"

    def test_discards_singleton_treasure(self):
        me = self._make_player(
            ["The Crystal of Fire", "The Earth Stone", "The Earth Stone", "The Earth Stone"],
            ["helicopter"]
        )
        assert _safe_discard_choice(me, self._obs()) == "The Crystal of Fire"

    def test_discards_action_card_when_all_treasures_valuable(self):
        me = self._make_player(
            ["The Crystal of Fire", "The Crystal of Fire", "The Earth Stone", "The Earth Stone"],
            ["sandbags"]
        )
        assert _safe_discard_choice(me, self._obs()) == "sandbags"

    def test_prefers_sandbags_over_helicopter(self):
        me = self._make_player(
            ["The Crystal of Fire", "The Crystal of Fire", "The Earth Stone", "The Earth Stone"],
            ["helicopter", "sandbags"]
        )
        assert _safe_discard_choice(me, self._obs()) == "sandbags"

    def test_discards_helicopter_when_all_treasures_2plus(self):
        """When all treasure types have 2+ cards, helicopter is preferred over
        breaking any treasure set."""
        me = self._make_player(
            ["The Crystal of Fire", "The Crystal of Fire", "The Earth Stone", "The Earth Stone"],
            ["helicopter"]
        )
        assert _safe_discard_choice(me, self._obs()) == "helicopter"

    def test_four_of_kind_discards_action_card_not_treasure(self):
        """When holding 4 of a kind, NEVER discard those. Discard action card."""
        me = self._make_player(
            ["The Crystal of Fire"] * 4 + ["The Earth Stone"],
            ["sandbags"]
        )
        result = _safe_discard_choice(me, self._obs())
        assert result == "The Earth Stone"


# ---------------------------------------------------------------------------
# _validate_discard
# ---------------------------------------------------------------------------

class TestValidateDiscard:
    def _make_player(self, treasure_cards, action_cards):
        p = MagicMock()
        p.treasure_cards = treasure_cards
        p.action_cards = action_cards
        return p

    def _obs(self):
        return {"treasures": {"fire": False, "wind": False, "stone": False, "ocean": False}}

    def test_allows_normal_discard(self):
        me = self._make_player(["The Crystal of Fire", "The Earth Stone"], ["helicopter"])
        result = _validate_discard("The Crystal of Fire", me, self._obs())
        assert result == "The Crystal of Fire"

    def test_blocks_discard_of_4_count_card(self):
        me = self._make_player(
            ["The Crystal of Fire"] * 4 + ["The Earth Stone"],
            ["sandbags"]
        )
        result = _validate_discard("The Crystal of Fire", me, self._obs())
        assert result != "The Crystal of Fire"

    def test_blocks_discard_of_3_count_if_alternative_exists(self):
        me = self._make_player(
            ["The Crystal of Fire"] * 3 + ["The Earth Stone"],
            ["helicopter"]
        )
        result = _validate_discard("The Crystal of Fire", me, self._obs())
        assert result == "The Earth Stone"

    def test_allows_3_count_if_no_better_option(self):
        """If ALL treasure types are 3+, the guard can't do better."""
        me = self._make_player(
            ["The Crystal of Fire"] * 3 + ["The Earth Stone"] * 3,
            []
        )
        result = _validate_discard("The Crystal of Fire", me, self._obs())
        assert result in ("The Crystal of Fire", "The Earth Stone")

    def test_allows_helicopter_discard_when_no_treasure_at_risk(self):
        """v2: helicopter/sandbag protection is handled by prompt, not guard."""
        me = self._make_player(
            ["The Crystal of Fire", "The Earth Stone"],
            ["helicopter"]
        )
        result = _validate_discard("helicopter", me, self._obs())
        assert result == "helicopter"

    def test_allows_sandbags_discard_when_no_treasure_at_risk(self):
        me = self._make_player(
            ["The Crystal of Fire", "The Earth Stone"],
            ["sandbags"]
        )
        result = _validate_discard("sandbags", me, self._obs())
        assert result == "sandbags"


# ---------------------------------------------------------------------------
# _fix_collect_positions: filling in missing row/col on collect actions
# ---------------------------------------------------------------------------

class TestFixCollectPositions:
    """Collect actions from the LLM often omit row/col. Verify they get filled."""

    def _make_player(self, position):
        p = MagicMock()
        p.position = position
        return p

    def _collect_action(self, treasure, row=None, col=None):
        args = {"treasure": treasure}
        if row is not None:
            args["row"] = row
        if col is not None:
            args["col"] = col
        return GameAction(type="collect", player="engineer", args=args)

    def _obs_with_tiles(self, tiles):
        return {"tiles": [{"name": n, "position": list(pos)} for n, pos in tiles.items()]}

    def test_fills_in_missing_row_and_col_from_current_position(self):
        me = self._make_player((3, 5))
        action = self._collect_action("The Crystal of Fire")
        result = _fix_collect_positions([action], me)
        assert result[0].args["row"] == 3
        assert result[0].args["col"] == 5
        assert result[0].args["treasure"] == "The Crystal of Fire"

    def test_fills_missing_col_only(self):
        me = self._make_player((2, 4))
        action = self._collect_action("The Earth Stone", row=2)
        result = _fix_collect_positions([action], me)
        assert result[0].args["col"] == 4
        assert result[0].args["row"] == 2

    def test_does_not_overwrite_existing_row_col(self):
        me = self._make_player((0, 0))
        action = self._collect_action("The Statue of Wind", row=5, col=3)
        result = _fix_collect_positions([action], me)
        assert result[0].args["row"] == 5
        assert result[0].args["col"] == 3

    def test_non_collect_actions_unchanged(self):
        me = self._make_player((2, 2))
        step = GameAction(type="step", player="engineer", args={"tile": "Bronze Gate"})
        shore = GameAction(type="shore", player="engineer", args={"tile": "Fools Landing"})
        result = _fix_collect_positions([step, shore], me)
        assert result[0].args == {"tile": "Bronze Gate"}
        assert result[1].args == {"tile": "Fools Landing"}

    def test_uses_pre_step_position_without_obs(self):
        """Without obs tile data, falls back to current player position."""
        me = self._make_player((4, 1))
        step = GameAction(type="step", player="pilot", args={"tile": "Coral Palace"})
        collect = self._collect_action("The Ocean's Chalice")
        result = _fix_collect_positions([step, collect], me)
        assert result[0].type == "step"
        assert result[1].args["row"] == 4
        assert result[1].args["col"] == 1

    def test_uses_step_destination_position_with_obs(self):
        """With obs, collect after a step should use the STEP destination, not current pos."""
        me = self._make_player((2, 2))  # current position: Silver Gate
        obs = self._obs_with_tiles({
            "Silver Gate": (2, 2),
            "Temple of the Sun": (1, 3),
        })
        step = GameAction(type="step", player="engineer", args={"tile": "Temple of the Sun"})
        collect = self._collect_action("The Earth Stone")
        result = _fix_collect_positions([step, collect], me, obs)
        # collect should use Temple of the Sun's position (1, 3), not Silver Gate (2, 2)
        assert result[1].args["row"] == 1
        assert result[1].args["col"] == 3

    def test_uses_moveto_destination_position_with_obs(self):
        """Same logic applies after a moveto."""
        me = self._make_player((0, 0))
        obs = self._obs_with_tiles({"Cave of Embers": (3, 4)})
        moveto = GameAction(type="moveto", player="pilot", args={"tile": "Cave of Embers"})
        collect = self._collect_action("The Crystal of Fire")
        result = _fix_collect_positions([moveto, collect], me, obs)
        assert result[1].args["row"] == 3
        assert result[1].args["col"] == 4

    def test_multiple_steps_track_final_position(self):
        """With two steps, the collect should use the LAST step's destination."""
        me = self._make_player((0, 0))
        obs = self._obs_with_tiles({
            "Bronze Gate": (4, 1),
            "Temple of the Sun": (2, 1),
        })
        step1 = GameAction(type="step", player="engineer", args={"tile": "Bronze Gate"})
        step2 = GameAction(type="step", player="engineer", args={"tile": "Temple of the Sun"})
        collect = self._collect_action("The Earth Stone")
        result = _fix_collect_positions([step1, step2, collect], me, obs)
        assert result[2].args["row"] == 2
        assert result[2].args["col"] == 1


# ---------------------------------------------------------------------------
# _safe_discard_choice: helicopter must not be discarded if other options exist
# ---------------------------------------------------------------------------

class TestSafeDiscardHelicopterProtection:
    def _make_player(self, treasure_cards, action_cards):
        p = MagicMock()
        p.treasure_cards = treasure_cards
        p.action_cards = action_cards
        return p

    def _obs(self):
        return {"treasures": {"fire": False, "wind": False, "stone": False, "ocean": False}}

    def test_helicopter_not_discarded_when_singleton_treasure_exists(self):
        """If holding a singleton treasure, discard that before helicopter."""
        me = self._make_player(
            ["The Crystal of Fire"] * 4 + ["The Earth Stone"],
            ["helicopter"]
        )
        result = _safe_discard_choice(me, self._obs())
        assert result != "helicopter"
        assert result == "The Earth Stone"

    def test_helicopter_not_discarded_when_sandbags_available(self):
        me = self._make_player(
            ["The Crystal of Fire"] * 2 + ["The Earth Stone"] * 2,
            ["helicopter", "sandbags"]
        )
        result = _safe_discard_choice(me, self._obs())
        assert result == "sandbags"

    def test_helicopter_discarded_only_as_absolute_last_resort(self):
        """Only discard helicopter when every other card is part of a 4-set."""
        me = self._make_player(
            ["The Crystal of Fire"] * 4 + ["The Earth Stone"] * 4,
            ["helicopter"]
        )
        # All treasures are in complete sets and no sandbags. Helicopter is the only option.
        result = _safe_discard_choice(me, self._obs())
        assert result == "helicopter"

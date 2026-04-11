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
    _to_game_actions, _count_cards, _safe_discard_choice, _validate_discard,
    _fix_collect_positions, _fix_step_targets,
)
from lib.events import GameAction


# ---------------------------------------------------------------------------
# _to_game_actions: basic action conversion
# ---------------------------------------------------------------------------

class TestToGameActionsBasic:
    """Verify basic step/shore/give/collect conversions."""

    def test_step_conversion(self):
        resp = ActionResponse(actions=[
            ActionItem(type="step", tile="Coral Palace"),
        ])
        result = _to_game_actions(resp, "engineer")
        assert len(result) == 1
        assert result[0].type == "step"
        assert result[0].args == {"tile": "Coral Palace"}

    def test_shore_conversion(self):
        resp = ActionResponse(actions=[
            ActionItem(type="shore", tile="Fools Landing"),
        ])
        result = _to_game_actions(resp, "diver")
        assert len(result) == 1
        assert result[0].type == "shore"
        assert result[0].args == {"tile": "Fools Landing"}

    def test_give_conversion_via_give_details(self):
        obs = {"players": [
            {"role": "messenger", "tile": "X"},
            {"role": "pilot", "tile": "X"},
        ]}
        resp = ActionResponse(actions=[
            ActionItem(type="give", give_details="The Crystal of Fire to pilot"),
        ])
        result = _to_game_actions(resp, "messenger", obs)
        assert len(result) == 1
        assert result[0].type == "give"
        assert result[0].args["card"] == "The Crystal of Fire"
        assert result[0].args["role"] == "pilot"

    def test_collect_conversion(self):
        resp = ActionResponse(actions=[
            ActionItem(type="collect", treasure="The Earth Stone", row=2, col=3),
        ])
        result = _to_game_actions(resp, "navigator")
        assert len(result) == 1
        assert result[0].type == "collect"
        assert result[0].args["treasure"] == "The Earth Stone"

    def test_multiple_actions(self):
        obs = {"players": [
            {"role": "engineer", "tile": "X"},
            {"role": "diver", "tile": "X"},
        ]}
        resp = ActionResponse(actions=[
            ActionItem(type="step", tile="Cave of Embers"),
            ActionItem(type="give", give_details="The Earth Stone to diver"),
        ])
        result = _to_game_actions(resp, "engineer", obs)
        assert len(result) == 2
        assert result[0].type == "step"
        assert result[1].type == "give"


# ---------------------------------------------------------------------------
# _to_game_actions: pilot step-to-moveto conversion
# ---------------------------------------------------------------------------

class TestPilotConversion:
    """Pilot's step should be converted to moveto (can fly anywhere)."""

    def test_pilot_step_converted_to_moveto(self):
        resp = ActionResponse(actions=[
            ActionItem(type="step", tile="Fools Landing"),
        ])
        result = _to_game_actions(resp, "pilot")
        assert len(result) == 1
        assert result[0].type == "moveto"
        assert result[0].args == {"tile": "Fools Landing"}

    def test_pilot_moveto_stays_moveto(self):
        resp = ActionResponse(actions=[
            ActionItem(type="moveto", tile="Cave of Embers"),
        ])
        result = _to_game_actions(resp, "pilot")
        assert result[0].type == "moveto"

    def test_pilot_shore_unchanged(self):
        resp = ActionResponse(actions=[
            ActionItem(type="shore", tile="Fools Landing"),
        ])
        result = _to_game_actions(resp, "pilot")
        assert result[0].type == "shore"

    def test_engineer_step_not_converted(self):
        resp = ActionResponse(actions=[
            ActionItem(type="step", tile="Gold Gate"),
        ])
        result = _to_game_actions(resp, "engineer")
        assert result[0].type == "step"


# ---------------------------------------------------------------------------
# _to_game_actions: navigator moveto routing
# ---------------------------------------------------------------------------

class TestNavigatorMoveto:

    def test_navigator_moveto_routes_to_target(self):
        resp = ActionResponse(actions=[
            ActionItem(type="moveto", target_player="engineer", tile="Cave of Embers"),
        ])
        result = _to_game_actions(resp, "navigator")
        assert len(result) == 1
        assert result[0].player == "engineer"
        assert result[0].args == {"tile": "Cave of Embers"}

    def test_navigator_moveto_without_target_filtered(self):
        """moveto without target_player is filtered for navigator."""
        resp = ActionResponse(actions=[
            ActionItem(type="moveto", tile="Gold Gate"),
        ])
        result = _to_game_actions(resp, "navigator")
        assert len(result) == 0

    def test_navigator_step_is_not_converted(self):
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
        ])
        result = _to_game_actions(resp, "navigator")
        assert len(result) == 2
        assert result[0].player == "pilot"
        assert result[1].player == "diver"


# ---------------------------------------------------------------------------
# _to_game_actions: validation guards (filtering invalid actions)
# ---------------------------------------------------------------------------

class TestActionGuards:

    def test_step_without_tile_filtered(self):
        resp = ActionResponse(actions=[ActionItem(type="step")])
        result = _to_game_actions(resp, "diver")
        assert len(result) == 0

    def test_moveto_without_tile_filtered(self):
        resp = ActionResponse(actions=[ActionItem(type="moveto")])
        result = _to_game_actions(resp, "pilot")
        assert len(result) == 0

    def test_shore_without_tile_filtered(self):
        resp = ActionResponse(actions=[ActionItem(type="shore")])
        result = _to_game_actions(resp, "engineer")
        assert len(result) == 0

    def test_give_without_details_filtered(self):
        resp = ActionResponse(actions=[
            ActionItem(type="give"),
        ])
        result = _to_game_actions(resp, "messenger")
        assert len(result) == 0

    def test_give_details_missing_role_filtered(self):
        resp = ActionResponse(actions=[
            ActionItem(type="give", give_details="The Earth Stone"),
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
        resp = ActionResponse(actions=[
            ActionItem(type="shore", tile="Fools Landing"),
            ActionItem(type="moveto"),  # invalid
            ActionItem(type="step", tile="Bronze Gate"),
            ActionItem(type="give"),  # invalid (no give_details)
        ])
        result = _to_game_actions(resp, "engineer")
        assert len(result) == 2
        assert result[0].type == "shore"
        assert result[1].type == "step"


# ---------------------------------------------------------------------------
# Co-location guard for give
# ---------------------------------------------------------------------------

class TestGiveCoLocation:

    def test_give_blocked_when_not_on_same_tile(self):
        obs = {"players": [
            {"role": "engineer", "tile": "Gold Gate"},
            {"role": "pilot", "tile": "Fools Landing"},
        ]}
        resp = ActionResponse(actions=[
            ActionItem(type="give", give_details="The Earth Stone to pilot"),
        ])
        result = _to_game_actions(resp, "engineer", obs)
        assert len(result) == 0

    def test_give_allowed_when_on_same_tile(self):
        obs = {"players": [
            {"role": "engineer", "tile": "Gold Gate"},
            {"role": "pilot", "tile": "Gold Gate"},
        ]}
        resp = ActionResponse(actions=[
            ActionItem(type="give", give_details="The Earth Stone to pilot"),
        ])
        result = _to_game_actions(resp, "engineer", obs)
        assert len(result) == 1

    def test_messenger_can_give_remotely(self):
        obs = {"players": [
            {"role": "messenger", "tile": "Gold Gate"},
            {"role": "pilot", "tile": "Fools Landing"},
        ]}
        resp = ActionResponse(actions=[
            ActionItem(type="give", give_details="The Earth Stone to pilot"),
        ])
        result = _to_game_actions(resp, "messenger", obs)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# _count_cards
# ---------------------------------------------------------------------------

class TestCountCards:
    def test_counts_treasure_cards(self):
        cards = ["The Crystal of Fire", "The Crystal of Fire", "The Earth Stone"]
        counts = _count_cards(cards)
        assert counts == {"The Crystal of Fire": 2, "The Earth Stone": 1}

    def test_ignores_action_cards(self):
        cards = ["helicopter", "sandbags", "The Crystal of Fire"]
        counts = _count_cards(cards)
        assert counts == {"The Crystal of Fire": 1}

    def test_empty_cards(self):
        assert _count_cards([]) == {}


# ---------------------------------------------------------------------------
# _safe_discard_choice
# ---------------------------------------------------------------------------

class TestSafeDiscardChoice:
    def _make_player(self, treasure_cards, action_cards=None):
        class P:
            pass
        p = P()
        p.treasure_cards = list(treasure_cards)
        p.action_cards = list(action_cards or [])
        return p

    def test_discards_already_collected_treasure(self):
        me = self._make_player(["The Crystal of Fire", "The Earth Stone"])
        obs = {"treasures": {"fire": True, "stone": False}}
        assert _safe_discard_choice(me, obs) == "The Crystal of Fire"

    def test_discards_singleton_treasure(self):
        me = self._make_player(["The Crystal of Fire", "The Earth Stone", "The Earth Stone"])
        obs = {"treasures": {}}
        assert _safe_discard_choice(me, obs) == "The Crystal of Fire"


# ---------------------------------------------------------------------------
# _validate_discard
# ---------------------------------------------------------------------------

class TestValidateDiscard:
    def _make_player(self, treasure_cards, action_cards=None):
        class P:
            pass
        p = P()
        p.treasure_cards = list(treasure_cards)
        p.action_cards = list(action_cards or [])
        return p

    def test_allows_normal_discard(self):
        me = self._make_player(["The Crystal of Fire", "The Earth Stone"])
        obs = {"treasures": {}}
        assert _validate_discard("The Crystal of Fire", me, obs) == "The Crystal of Fire"

    def test_blocks_4x_discard(self):
        me = self._make_player([
            "The Crystal of Fire", "The Crystal of Fire",
            "The Crystal of Fire", "The Crystal of Fire",
            "The Earth Stone",
        ])
        obs = {"treasures": {}}
        result = _validate_discard("The Crystal of Fire", me, obs)
        assert result == "The Earth Stone"

    def test_blocks_3x_discard(self):
        me = self._make_player([
            "The Crystal of Fire", "The Crystal of Fire",
            "The Crystal of Fire", "The Earth Stone",
        ])
        obs = {"treasures": {}}
        result = _validate_discard("The Crystal of Fire", me, obs)
        assert result == "The Earth Stone"

    def test_allows_helicopter_discard_when_no_treasure_at_risk(self):
        me = self._make_player(["The Crystal of Fire"], ["helicopter"])
        obs = {"treasures": {}}
        result = _validate_discard("helicopter", me, obs)
        assert result == "helicopter"

    def test_allows_sandbags_discard_when_no_treasure_at_risk(self):
        me = self._make_player(["The Crystal of Fire"], ["sandbags"])
        obs = {"treasures": {}}
        result = _validate_discard("sandbags", me, obs)
        assert result == "sandbags"


# ---------------------------------------------------------------------------
# _fix_collect_positions
# ---------------------------------------------------------------------------

class TestFixCollectPositions:
    def _make_player(self, position):
        class P:
            pass
        p = P()
        p.position = position
        return p

    def test_fills_missing_row_col(self):
        me = self._make_player((2, 3))
        actions = [GameAction(type="collect", player="eng", args={"treasure": "The Earth Stone"})]
        fixed = _fix_collect_positions(actions, me)
        assert fixed[0].args["row"] == 2
        assert fixed[0].args["col"] == 3

    def test_preserves_existing_row_col(self):
        me = self._make_player((2, 3))
        actions = [GameAction(type="collect", player="eng", args={"treasure": "The Earth Stone", "row": 5, "col": 6})]
        fixed = _fix_collect_positions(actions, me)
        assert fixed[0].args["row"] == 5
        assert fixed[0].args["col"] == 6

    def test_uses_effective_position_after_movement(self):
        me = self._make_player((0, 0))
        obs = {"tiles": [
            {"name": "Cave of Embers", "position": [2, 3]},
        ]}
        actions = [
            GameAction(type="step", player="eng", args={"tile": "Cave of Embers"}),
            GameAction(type="collect", player="eng", args={"treasure": "fire"}),
        ]
        fixed = _fix_collect_positions(actions, me, obs)
        assert fixed[1].args["row"] == 2
        assert fixed[1].args["col"] == 3

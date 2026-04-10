#****************************************************************************
# state.py - Forbidden Island multi-agent app state definitiions
# v1
# Boise State University CS 497
# Dr. Henderson
# Spring 2026
#
#----------------------------------------------------------------------------
from langchain.agents import AgentState
from langchain_core.messages import AnyMessage
from typing import Annotated, Literal, List, Tuple, Union, Optional
import operator

from pydantic import BaseModel, Field, model_validator

from lib.game import ForbiddenIslandEngine, GameTreasure

#--------------------------------------------------------------------------------------------------
# Agents state
#--------------------------------------------------------------------------------------------------
class GameState(AgentState):
    game: ForbiddenIslandEngine
    messages: Annotated[list[AnyMessage], operator.add]
    obs: dict
    goals: dict
    proposed_actions: str
    actions: list
    team_discussion: list
    actions_taken_this_turn: int
    interactive: bool
    game_history: list
    strategy_brief: str

#--------------------------------------------------------------------------------------------------
# Schema structure for model responses
#--------------------------------------------------------------------------------------------------
class DirectionAction(BaseModel):
    direction: Literal[ "up", "down", "left", "right", "upright", "upleft", "downright", "downleft" ]

class GiveAction(BaseModel):
    action: Literal["give"]
    role: Literal["messenger", "explorer", "navigator", "pilot", "diver", "engineer" ]
    card: str

class DiscardAction(BaseModel):
    action: Literal["discard"]
    card: str

class ShoreAction(BaseModel):
    action: Literal["shore"]
    tile: Optional[str] = None
    position: Optional[ Tuple[int, int] ] = None

    @model_validator(mode="after")
    def check_at_least_one_exists(self) -> "ShoreAction":
        if self.position is None and self.tile is None:
            raise ValueError("At least one of 'position' or 'tile' must be provided.")
        return self


class MoveAction(BaseModel):
    action: Literal["move"]
    position: Optional[Tuple[int, int]] = None
    direction: Optional[ Literal[ "up", "down", "left", "right", "upright", "upleft", "downright", "downleft" ] ] = None
    tile: Optional[str] = None

    @model_validator(mode="after")
    def check_at_least_one_exists(self) -> "MoveAction":
        if self.position is None and self.direction is None and self.tile is None:
            raise ValueError("At least one of 'position', 'tile', or 'direction' must be provided.")
        return self

class ActionResponse(BaseModel):
    actions: List[Union[ShoreAction, MoveAction, GiveAction, DiscardAction]] = Field(
        default_factory=list,
        description="List of player's actions"
    )


"""Structured output schemas returned by Gemini 4 Hydrogen for each screen."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


ScreenState = Literal[
    "loading",
    "home_menu",
    "multiplayer_menu",
    "ranked_lobby",
    "matchmaking",
    "mulligan",
    "plant_play",
    "zombie_play",
    "zombie_tricks",
    "superpower_choice",
    "combat_animation",
    "opponent_turn",
    "match_result",
    "reward_popup",
    "dialog_popup",
    "reconnect_popup",
    "other",
]

ActionType = Literal["tap", "drag", "wait", "back"]
SideType = Literal["plants", "zombies", "unknown"]
MatchOutcome = Literal["victory", "defeat", "ongoing"]


class GameAction(BaseModel):
    """A single input action in normalized 0..1000 screen coordinates."""

    action: ActionType = Field(
        description="Input type: 'tap' a point, 'drag' a card/object from (x,y) to (end_x,end_y), 'wait' without input, or 'back' for Android back key."
    )
    x: Optional[int] = Field(
        default=None,
        description="Normalized X coordinate (0=left edge, 1000=right edge). Required for 'tap' and 'drag'.",
    )
    y: Optional[int] = Field(
        default=None,
        description="Normalized Y coordinate (0=top edge, 1000=bottom edge). Required for 'tap' and 'drag'.",
    )
    end_x: Optional[int] = Field(
        default=None,
        description="Normalized destination X coordinate (0..1000). Required for 'drag'.",
    )
    end_y: Optional[int] = Field(
        default=None,
        description="Normalized destination Y coordinate (0..1000). Required for 'drag'.",
    )
    duration_ms: Optional[int] = Field(
        default=None,
        description="Drag duration in milliseconds (typically 450-750ms). Only used for 'drag'.",
    )
    wait_seconds: Optional[float] = Field(
        default=None,
        description="Seconds to wait when action is 'wait' (0.5 to 10.0).",
    )
    reason: str = Field(
        description="Short explanation of what this action accomplishes (e.g., 'Drag Peashooter to lane 2' or 'Tap Fight button')."
    )

    @field_validator("x", "y", "end_x", "end_y")
    @classmethod
    def _clamp_coord(cls, value: Optional[int]) -> Optional[int]:
        if value is None:
            return None
        return max(0, min(1000, int(value)))

    @field_validator("duration_ms")
    @classmethod
    def _clamp_duration(cls, value: Optional[int]) -> Optional[int]:
        if value is None:
            return None
        return max(150, min(2500, int(value)))

    @field_validator("wait_seconds")
    @classmethod
    def _clamp_wait(cls, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        return max(0.3, min(10.0, float(value)))


class TurnDecision(BaseModel):
    """Structured gameplay decision produced by Gemini 4 Hydrogen for a single screenshot."""

    screen_state: ScreenState = Field(
        description="Current Plants vs. Zombies Heroes screen or turn phase."
    )
    side: SideType = Field(
        default="unknown",
        description="Which side the bot is playing ('plants', 'zombies', or 'unknown' on menus).",
    )
    turn_number: Optional[int] = Field(
        default=None,
        description="Current match turn number if visible.",
    )
    resources: Optional[int] = Field(
        default=None,
        description="Current available Sun (plants) or Brains (zombies) if visible.",
    )
    player_hp: Optional[int] = Field(
        default=None,
        description="Bot hero's remaining HP if visible.",
    )
    opponent_hp: Optional[int] = Field(
        default=None,
        description="Opponent hero's remaining HP if visible.",
    )
    board_summary: str = Field(
        description="Concise summary of cards in hand, lane state (lanes 1-5 left to right), block meter, or menu buttons."
    )
    strategy: str = Field(
        description="Brief tactical plan for this screen/turn explaining why these actions were chosen."
    )
    actions: list[GameAction] = Field(
        description="1 to 3 concrete actions to execute immediately in order. Prefer 1-2 reliable actions per frame."
    )
    next_poll_seconds: float = Field(
        default=2.0,
        description="Recommended delay in seconds after executing actions before capturing the next screenshot (0.5 to 10.0).",
    )
    match_outcome: MatchOutcome = Field(
        default="ongoing",
        description="Set to 'victory' or 'defeat' ONLY when on a post-match Victory or Defeat screen; otherwise 'ongoing'.",
    )

    @field_validator("next_poll_seconds")
    @classmethod
    def _clamp_poll(cls, value: float) -> float:
        return max(0.5, min(10.0, float(value)))


def decision_json_schema() -> dict[str, Any]:
    """Return a clean JSON schema for Gemini Interactions structured output."""
    return TurnDecision.model_json_schema()

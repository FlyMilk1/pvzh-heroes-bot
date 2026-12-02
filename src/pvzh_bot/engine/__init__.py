"""Local CV, OCR, card knowledge base, and expectimax tactical solver for PvZ Heroes."""

from pvzh_bot.engine.cards import (
    KNOWN_PLANT_CARDS,
    CardArtCache,
    CardSpec,
    compute_art_signature,
    lookup_card_by_name,
    parse_card_from_tooltip_ocr,
)
from pvzh_bot.engine.perception import (
    GameObservation,
    HandCardObservation,
    LaneObservation,
    MulliganSlot,
    PerceptionEngine,
    ScreenKind,
    UnitObservation,
)
from pvzh_bot.engine.solver import (
    ActionKind,
    CombatOutcome,
    PlannedAction,
    TacticalSolver,
    simulate_combat,
)

__all__ = [
    "ActionKind",
    "CardArtCache",
    "CardSpec",
    "CombatOutcome",
    "GameObservation",
    "HandCardObservation",
    "KNOWN_PLANT_CARDS",
    "LaneObservation",
    "MulliganSlot",
    "PerceptionEngine",
    "PlannedAction",
    "ScreenKind",
    "TacticalSolver",
    "UnitObservation",
    "compute_art_signature",
    "lookup_card_by_name",
    "parse_card_from_tooltip_ocr",
    "simulate_combat",
]

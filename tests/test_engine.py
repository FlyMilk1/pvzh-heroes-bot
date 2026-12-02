"""Tests for the PvZ Heroes Card Knowledge Base, PerceptionEngine, and TacticalSolver."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from pvzh_bot.engine.cards import (
    KNOWN_PLANT_CARDS,
    KNOWN_ZOMBIE_CARDS,
    lookup_card_by_name,
    parse_card_from_tooltip_ocr,
)
from pvzh_bot.engine.perception import (
    GameObservation,
    HandCardObservation,
    LaneObservation,
    PerceptionEngine,
    ScreenKind,
    UnitObservation,
)
from pvzh_bot.engine.solver import TacticalSolver


def test_known_cards_and_tooltip_ocr_parser() -> None:
    pea_pod = lookup_card_by_name("Pea Pod")
    assert pea_pod is not None
    assert pea_pod.cost == 1
    assert pea_pod.scaling_priority >= 2

    parsed = parse_card_from_tooltip_ocr(
        ["Custom Amphibious Pea", "Amphibious. Team-Up. When played: Freeze a Zombie."],
        fallback_cost=2,
        fallback_attack=2,
        fallback_health=2,
        is_unit_hint=True,
    )
    assert parsed.amphibious is True
    assert parsed.team_up is True
    assert parsed.freeze_on_play is True


def test_solver_prioritizes_guaranteed_lethal_and_respects_water_lane() -> None:
    solver = TacticalSolver()
    lanes = [LaneObservation(i) for i in range(5)]
    # Opponent at 3 HP; Lane 0 has a 2/2 Zombie blocking, Lanes 1-3 are open, Lane 4 is Water
    lanes[0].zombie = UnitObservation(attack=2, health=2)

    obs = GameObservation(
        screen=ScreenKind.PLANT_PLAY_TURN,
        width=720,
        height=1280,
        player_sun=3,
        player_hp=20,
        opponent_hp=3,
        opponent_blocks_remaining=0,
        lanes=lanes,
        hand=[
            HandCardObservation(
                index=0,
                center_x=380,
                center_y=945,
                badge_x=480,
                badge_y=905,
                cost=2,
                is_playable=True,
                is_unit_card=True,
                attack=3,
                health=2,
                spec=KNOWN_PLANT_CARDS["fire peashooter"],
            )
        ],
    )

    plan = solver.choose_play(obs)
    assert plan.kind == "DRAG"
    assert plan.target_lane in (1, 2, 3)  # Must NOT play non-amphibious in Water (lane 4) or blocked lane 0
    assert plan.score >= 9000.0


def test_solver_prefers_developing_pea_pod_over_wasting_whirlwind_turn_1() -> None:
    solver = TacticalSolver()
    lanes = [LaneObservation(i) for i in range(5)]
    lanes[1].zombie = UnitObservation(attack=2, health=2)  # Buried Treasure 2/2

    obs = GameObservation(
        screen=ScreenKind.PLANT_PLAY_TURN,
        width=720,
        height=1280,
        player_sun=1,
        player_hp=20,
        opponent_hp=20,
        lanes=lanes,
        hand=[
            HandCardObservation(
                index=0,
                center_x=380,
                center_y=945,
                badge_x=480,
                badge_y=905,
                cost=1,
                is_playable=True,
                is_unit_card=True,
                attack=1,
                health=1,
                spec=KNOWN_PLANT_CARDS["pea pod"],
            ),
            HandCardObservation(
                index=1,
                center_x=615,
                center_y=945,
                badge_x=715,
                badge_y=905,
                cost=1,
                is_playable=True,
                is_unit_card=False,
                spec=KNOWN_PLANT_CARDS["whirlwind"],
            ),
        ],
    )

    plan = solver.choose_play(obs)
    assert plan.kind == "DRAG"
    assert plan.card_index == 0  # Play Pea Pod, do not waste Whirlwind on a 2/2!


def test_solver_prevents_opponent_lethal() -> None:
    solver = TacticalSolver()
    lanes = [LaneObservation(i) for i in range(5)]
    lanes[2].zombie = UnitObservation(attack=5, health=3)

    obs = GameObservation(
        screen=ScreenKind.PLANT_PLAY_TURN,
        width=720,
        height=1280,
        player_sun=2,
        player_hp=4,
        opponent_hp=20,
        lanes=lanes,
        hand=[
            HandCardObservation(
                index=0,
                center_x=380,
                center_y=945,
                badge_x=480,
                badge_y=905,
                cost=2,
                is_playable=True,
                is_unit_card=True,
                attack=2,
                health=2,
                spec=KNOWN_PLANT_CARDS["black-eyed pea"],
            )
        ],
    )

    plan = solver.choose_play(obs)
    assert plan.kind == "DRAG"
    assert plan.target_lane == 2  # Must chump-block lane 2 to survive!


def test_perception_on_real_saved_screenshots_if_present() -> None:
    engine = PerceptionEngine()
    live = Path("runs/live.png")
    if live.exists():
        img = Image.open(live)
        obs = engine.observe(img)
        assert obs.screen != ScreenKind.UNKNOWN


def test_perception_detects_landscape_ad_and_corner_x() -> None:
    engine = PerceptionEngine(enable_ocr=False)
    ad = Path("runs/check_screen.png")
    if ad.exists():
        obs = engine.observe(Image.open(ad))
        assert obs.screen == ScreenKind.AD_OR_POPUP
        assert "ad_close" in obs.action_buttons
        cx, cy = obs.action_buttons["ad_close"]
        assert cx >= 920 and cy <= 110


def test_solver_enforces_zombie_play_vs_zombie_tricks_phases() -> None:
    solver = TacticalSolver()
    lanes = [LaneObservation(i) for i in range(5)]
    lanes[2].zombie = UnitObservation(attack=3, health=2)  # Enemy Plant in Lane 3

    hand = [
        HandCardObservation(
            index=0,
            center_x=250,
            center_y=860,
            badge_x=340,
            badge_y=830,
            cost=1,
            is_playable=True,
            is_unit_card=True,
            attack=1,
            health=3,
            spec=KNOWN_ZOMBIE_CARDS["quickdraw con man"],
        ),
        HandCardObservation(
            index=1,
            center_x=500,
            center_y=860,
            badge_x=590,
            badge_y=830,
            cost=1,
            is_playable=True,
            is_unit_card=False,
            spec=KNOWN_ZOMBIE_CARDS["bungee plumber"],
        ),
    ]

    # During Zombie Play Phase: only Zombie units are legal (Bungee Plumber trick must NOT be played)
    obs_play = GameObservation(
        screen=ScreenKind.ZOMBIE_PLAY_TURN,
        active_side="zombies",
        width=720,
        height=1280,
        player_sun=1,
        player_hp=20,
        opponent_hp=20,
        lanes=lanes,
        hand=hand,
    )
    plan_play = solver.choose_play(obs_play)
    assert plan_play.kind == "DRAG"
    assert plan_play.card_index == 0  # Quickdraw Con Man

    # During Zombie Tricks Phase: only Tricks/Environments are legal (Bungee Plumber targets enemy in Lane 3!)
    obs_tricks = GameObservation(
        screen=ScreenKind.ZOMBIE_TRICKS_TURN,
        active_side="zombies",
        width=720,
        height=1280,
        player_sun=1,
        player_hp=20,
        opponent_hp=20,
        lanes=lanes,
        hand=hand,
    )
    plan_tricks = solver.choose_play(obs_tricks)
    assert plan_tricks.kind == "DRAG"
    assert plan_tricks.card_index == 1  # Bungee Plumber
    assert plan_tricks.target_lane == 2
    assert plan_tricks.y2 == 265  # Enemy unit target Y


def test_solver_superpower_block_play_vs_keep() -> None:
    solver = TacticalSolver()

    # 1. Whirlwind with zombies on board -> PLAY (drag up to board, not down to keep)
    lanes_with_z = [LaneObservation(i) for i in range(5)]
    lanes_with_z[2].zombie = UnitObservation(attack=2, health=4)
    obs_z = GameObservation(
        screen=ScreenKind.SUPERPOWER_BLOCK_CHOICE,
        width=720,
        height=1280,
        player_sun=0,
        player_hp=17,
        opponent_hp=15,
        lanes=lanes_with_z,
    )
    play_whirl = solver.choose_superpower_block_action(obs_z, KNOWN_PLANT_CARDS["whirlwind"])
    assert play_whirl.kind == "DRAG"
    assert play_whirl.y2 < 500  # Dragged onto board to play

    # 2. Whirlwind with NO zombies -> KEEP (drag down to hand y=885)
    lanes_empty = [LaneObservation(i) for i in range(5)]
    obs_empty = GameObservation(
        screen=ScreenKind.SUPERPOWER_BLOCK_CHOICE,
        width=720,
        height=1280,
        player_sun=0,
        player_hp=17,
        opponent_hp=15,
        lanes=lanes_empty,
    )
    keep_whirl = solver.choose_superpower_block_action(obs_empty, KNOWN_PLANT_CARDS["whirlwind"])
    assert keep_whirl.kind == "DRAG"
    assert keep_whirl.y2 >= 850  # Dragged down to keep

    # 3. Embiggen with NO plants -> KEEP; with plant -> PLAY on plant lane
    keep_emb = solver.choose_superpower_block_action(obs_z, KNOWN_PLANT_CARDS["embiggen"])
    assert keep_emb.y2 >= 850

    lanes_with_p = [LaneObservation(i) for i in range(5)]
    lanes_with_p[1].plants = [UnitObservation(attack=2, health=2)]
    obs_p = GameObservation(
        screen=ScreenKind.SUPERPOWER_BLOCK_CHOICE,
        width=720,
        height=1280,
        player_sun=0,
        player_hp=17,
        opponent_hp=15,
        lanes=lanes_with_p,
    )
    play_emb = solver.choose_superpower_block_action(obs_p, KNOWN_PLANT_CARDS["embiggen"])
    assert play_emb.y2 == 630
    assert play_emb.target_lane == 1


def test_card_cache_rejects_numeric_poison(tmp_path: Path) -> None:
    import numpy as np
    from pvzh_bot.engine.cards import CardArtCache, CardSpec

    cache = CardArtCache(tmp_path / "cache.json")
    crop = np.full((32, 32, 3), 120, dtype=np.uint8)
    cache.put(crop, CardSpec(name="17", cost=3, kind="trick", target_type="untargeted_trick"))
    assert cache.lookup(crop) is None

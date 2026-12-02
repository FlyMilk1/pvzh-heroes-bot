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


def test_solver_zombie_tricks_legality_beam_me_up_and_hero_burn() -> None:
    solver = TacticalSolver()
    lanes = [LaneObservation(i) for i in range(5)]
    # Enemy Plant 5/5 in lane 1 (cannot be hit by Rolling Stone, CAN be hit by Cut Down to Size)
    lanes[1].zombie = UnitObservation(attack=5, health=5)

    hand = [
        HandCardObservation(
            index=0, center_x=200, center_y=860, badge_x=290, badge_y=830,
            cost=1, is_playable=True, is_unit_card=False,
            spec=KNOWN_ZOMBIE_CARDS["rolling stone"],
        ),
        HandCardObservation(
            index=1, center_x=400, center_y=860, badge_x=490, badge_y=830,
            cost=2, is_playable=True, is_unit_card=False,
            spec=KNOWN_ZOMBIE_CARDS["beam me up"],
        ),
        HandCardObservation(
            index=2, center_x=600, center_y=860, badge_x=690, badge_y=830,
            cost=1, is_playable=True, is_unit_card=False,
            spec=KNOWN_ZOMBIE_CARDS["bungee plumber"],
        ),
    ]

    # Rolling Stone must NOT target 5/5 Plant; Beam Me Up must play in a lane during Zombie Tricks!
    obs = GameObservation(
        screen=ScreenKind.ZOMBIE_TRICKS_TURN,
        active_side="zombies",
        width=720,
        height=1280,
        player_sun=2,
        player_hp=20,
        opponent_hp=18,
        lanes=lanes,
        hand=hand,
    )
    plan = solver.choose_play(obs)
    assert plan.kind == "DRAG"
    assert plan.card_index == 1  # Beam Me Up
    assert plan.target_lane in (0, 1, 2, 3)

    # With Opponent at 2 HP and Bungee Plumber, go straight to Opponent Hero for guaranteed lethal!
    obs_lethal = GameObservation(
        screen=ScreenKind.ZOMBIE_TRICKS_TURN,
        active_side="zombies",
        width=720,
        height=1280,
        player_sun=1,
        player_hp=20,
        opponent_hp=2,
        opponent_blocks_remaining=0,
        lanes=lanes,
        hand=[hand[2]],
    )
    plan_lethal = solver.choose_play(obs_lethal)
    assert plan_lethal.kind == "DRAG"
    assert plan_lethal.target_lane == -1
    assert plan_lethal.y2 == 85
    assert plan_lethal.score >= 9000.0


def test_solver_zombie_bad_moon_rising_and_superpower_summoning() -> None:
    solver = TacticalSolver()
    lanes = [LaneObservation(i) for i in range(5)]
    lanes[0].plants = [UnitObservation(attack=1, health=1)]
    lanes[2].plants = [UnitObservation(attack=2, health=1)]

    obs_bmr = GameObservation(
        screen=ScreenKind.ZOMBIE_TRICKS_TURN,
        active_side="zombies",
        width=720,
        height=1280,
        player_sun=7,
        player_hp=20,
        opponent_hp=20,
        lanes=lanes,
        hand=[
            HandCardObservation(
                index=0, center_x=350, center_y=860, badge_x=440, badge_y=830,
                cost=7, is_playable=True, is_unit_card=False,
                spec=KNOWN_ZOMBIE_CARDS["bad moon rising"],
            )
        ],
    )
    plan_bmr = solver.choose_play(obs_bmr)
    assert plan_bmr.kind == "DRAG"
    assert plan_bmr.card_index == 0

    # Superpower Summoning during block should play onto board rather than keep
    lanes_block = [LaneObservation(i) for i in range(5)]
    lanes_block[3].zombie = UnitObservation(attack=4, health=3)
    obs_block = GameObservation(
        screen=ScreenKind.SUPERPOWER_BLOCK_CHOICE,
        active_side="zombies",
        width=720,
        height=1280,
        player_sun=0,
        player_hp=12,
        opponent_hp=18,
        lanes=lanes_block,
    )
    plan_summon = solver.choose_superpower_block_action(obs_block, KNOWN_ZOMBIE_CARDS["summoning"])
    assert plan_summon.kind == "DRAG"
    assert plan_summon.y2 == 630


def test_perception_detects_zombie_hand_brains_walls_and_searching_overlay() -> None:
    engine = PerceptionEngine()
    sample = Path("runs/local_20261202_184947/frames/step_0075_zombie_play.jpg")
    if sample.exists():
        obs = engine.observe(Image.open(sample))
        assert obs.screen == ScreenKind.ZOMBIE_PLAY_TURN
        assert obs.player_sun == 4
        assert len(obs.hand) >= 6
        playable = [c for c in obs.hand if c.is_playable]
        assert len(playable) == 4
        # Lane 2 (Wall-Nut 0/6) and Lane 3 (Twin Sunflower 0/2) must have 0 attack (not hallucinated 7)
        assert obs.lanes[2].zombie is not None and obs.lanes[2].zombie.attack == 0 and obs.lanes[2].zombie.health == 6
        assert obs.lanes[3].zombie is not None and obs.lanes[3].zombie.attack == 0 and obs.lanes[3].zombie.health == 2

    searching = Path("runs/local_20261202_184947/frames/step_0003_ranked_lobby.jpg")
    if searching.exists():
        obs_s = engine.observe(Image.open(searching))
        assert obs_s.screen == ScreenKind.MATCHMAKING_OR_LOADING


def test_zombie_card_tooltip_disambiguation_and_board_perception() -> None:
    imp_throw = parse_card_from_tooltip_ocr(
        ["Imp-Throwing Imp", "When hurt: Make a Swabbie in a random lane."],
        fallback_cost=2,
        fallback_attack=1,
        fallback_health=3,
        is_unit_hint=True,
    )
    assert imp_throw.name == "Imp-Throwing Imp"
    assert imp_throw.cost == 2

    cut = parse_card_from_tooltip_ocr(
        ["DRAG TO PLAY", "Destroy a Plant that has or more."],
        fallback_cost=1,
        is_unit_hint=False,
    )
    assert cut.name == "Cut Down to Size"
    assert cut.min_target_attack == 5

    frosty = parse_card_from_tooltip_ocr(
        ["Mustache Trick", "Freeze a Plant. Conjure a Mustache."],
        fallback_cost=2,
        is_unit_hint=False,
    )
    assert frosty.name == "Frosty Mustache"
    assert frosty.freeze_on_play is True

    engine = PerceptionEngine()
    f117 = Path("runs/local_20261202_190236/frames/step_0117_zombie_play.jpg")
    if f117.exists():
        obs117 = engine.observe(Image.open(f117))
        assert obs117.player_sun == 5
        assert len(obs117.hand) == 4

    f136 = Path("runs/local_20261202_190236/frames/step_0136_zombie_play.jpg")
    if f136.exists():
        obs136 = engine.observe(Image.open(f136))
        # Lane 2 has enemy Primal Wall-Nut in front of Black-Eyed Pea -> must NOT be in friendly lane.plants!
        assert obs136.lanes[1].plants == []
        # Lane 3 has friendly Gravestone in bottom row and 7/7 Armored Gravitree on top
        assert len(obs136.lanes[2].plants) == 1
        assert obs136.lanes[2].plants[0].is_gravestone is True
        assert obs136.lanes[2].zombie is not None and obs136.lanes[2].zombie.health == 7
        # Lane 1 & 5 have Deadly Zombies (attack > 0, deadly=True)
        assert obs136.lanes[0].plants and obs136.lanes[0].plants[0].deadly is True and obs136.lanes[0].plants[0].attack == 2
        assert obs136.lanes[4].plants and obs136.lanes[4].plants[0].deadly is True and obs136.lanes[4].plants[0].attack == 2


def test_session3_zombie_perception_deadly_5th_col_defeat_and_ad_centroid() -> None:
    # Tooltip regression: Imp-Throwing Imp mentions Swabbie in ability text, longest-first should match Imp-Throwing Imp
    imp_thrower = parse_card_from_tooltip_ocr(
        ["Imp-Throwing Imp", "When hurt: Make a Swabbie in a random Lane."],
        fallback_cost=2,
        fallback_attack=1,
        fallback_health=2,
        is_unit_hint=True,
    )
    assert imp_thrower.name == "Imp-Throwing Imp"

    # Solver regression: Super Stench adds draw_cards bonus on top of Deadly team buff
    stench = KNOWN_ZOMBIE_CARDS["super stench"]
    lanes_st = [LaneObservation(i) for i in range(5)]
    lanes_st[0].plants = [UnitObservation(attack=1, health=3, deadly=False)]
    obs_tricks = GameObservation(
        screen=ScreenKind.ZOMBIE_TRICKS_TURN,
        active_side="zombies",
        width=720,
        height=1280,
        player_sun=1,
        player_hp=20,
        opponent_hp=20,
        lanes=lanes_st,
        hand=[
            HandCardObservation(
                index=0,
                center_x=300,
                center_y=860,
                badge_x=380,
                badge_y=830,
                cost=1,
                is_playable=True,
                is_unit_card=False,
                spec=stench,
            )
        ],
    )
    plan = TacticalSolver().choose_play(obs_tricks)
    assert plan.kind == "DRAG"
    assert plan.card_index == 0

    engine = PerceptionEngine(preferred_side="zombies")

    f78 = Path("runs/local_20261202_193031/frames/step_0078_zombie_play.jpg")
    if f78.exists():
        obs78 = engine.observe(Image.open(f78))
        assert obs78.player_sun == 5

    f86 = Path("runs/local_20261202_193031/frames/step_0086_zombie_tricks.jpg")
    if f86.exists():
        obs86 = engine.observe(Image.open(f86))
        assert obs86.screen == ScreenKind.ZOMBIE_TRICKS_TURN
        assert obs86.player_sun == 3
        assert len(obs86.hand) == 7
        assert len([c for c in obs86.hand if c.is_playable and c.cost == 2]) == 1
        assert obs86.lanes[1].plants
        assert obs86.lanes[1].plants[0].deadly is True
        assert obs86.lanes[1].plants[0].attack == 1
        assert obs86.lanes[1].plants[0].health == 4

    f104 = Path("runs/local_20261202_193031/frames/step_0104_zombie_play.jpg")
    if f104.exists():
        obs104 = engine.observe(Image.open(f104))
        assert obs104.player_sun == 6
        assert any(c.center_x >= 900 or c.badge_x >= 935 for c in obs104.hand)

    f112 = Path("runs/local_20261202_193031/frames/step_0112_unknown.jpg")
    if f112.exists():
        obs112_zombie = engine.observe(Image.open(f112))
        assert obs112_zombie.screen == ScreenKind.DEFEAT_SCREEN
        obs112_plant = PerceptionEngine(preferred_side="plants").observe(Image.open(f112))
        assert obs112_plant.screen == ScreenKind.VICTORY_SCREEN

    f113 = Path("runs/local_20261202_193031/frames/step_0113_ad_after_5s.jpg")
    if f113.exists():
        obs113 = engine.observe(Image.open(f113))
        assert obs113.screen == ScreenKind.AD_OR_POPUP
        assert "ad_close" in obs113.action_buttons
        cx, cy = obs113.action_buttons["ad_close"]
        assert cx >= 940
        assert cy <= 58


def test_side_scoped_cards_tooltip_fusion_and_synergy_parsing() -> None:
    yeti = lookup_card_by_name("Cosmic Yeti", side="zombies")
    assert yeti is not None
    assert yeti.kind == "zombie"
    assert yeti.conjures is True

    mystery_zombie = parse_card_from_tooltip_ocr(
        ["Cosmic Nebula Yeti", "3", "Pet Monster Zombie", "When played: Conjure a Pet card."],
        fallback_cost=3,
        fallback_attack=3,
        fallback_health=3,
        is_unit_hint=True,
        side="zombies",
    )
    assert mystery_zombie.kind == "zombie"
    assert mystery_zombie.name != "Cosmic Pea"
    assert mystery_zombie.conjures is True
    assert "pet" in mystery_zombie.tribes

    custom_fusion = parse_card_from_tooltip_ocr(
        ["Ancient Relic", "3", "History Zombie", "Fusion: A Zombie played on this gets +2/+3 and Frenzy."],
        fallback_cost=3,
        fallback_attack=2,
        fallback_health=3,
        is_unit_hint=True,
        side="zombies",
    )
    assert custom_fusion.fusion is True
    assert custom_fusion.fusion_buff_attack == 2
    assert custom_fusion.fusion_buff_health == 3
    assert custom_fusion.fusion_frenzy is True
    assert "history" in custom_fusion.tribes


def test_solver_fusion_legality_and_synergies() -> None:
    solver = TacticalSolver()

    # 1. Buried Treasure (Lane 2) + Dr. Spacetime (Lane 1) -> Imposter fuses onto Buried Treasure!
    lanes_bt = [LaneObservation(i) for i in range(5)]
    lanes_bt[0].plants = [UnitObservation(attack=1, health=5, spec=KNOWN_ZOMBIE_CARDS["dr. spacetime"])]
    lanes_bt[1].plants = [UnitObservation(attack=2, health=2, spec=KNOWN_ZOMBIE_CARDS["buried treasure"])]
    obs_bt = GameObservation(
        screen=ScreenKind.ZOMBIE_PLAY_TURN,
        active_side="zombies",
        width=720,
        height=1280,
        player_sun=1,
        player_hp=20,
        opponent_hp=20,
        lanes=lanes_bt,
        hand=[
            HandCardObservation(
                index=0, center_x=400, center_y=860, badge_x=480, badge_y=830,
                cost=1, is_playable=True, is_unit_card=True, attack=2, health=1,
                spec=KNOWN_ZOMBIE_CARDS["imposter"],
            )
        ],
    )
    plan_bt = solver.choose_play(obs_bt)
    assert plan_bt.kind == "DRAG"
    assert plan_bt.target_lane == 1

    # 2. Mustache Monument Fusion Bonus Attack wins immediately at 4 enemy HP
    lanes_mm = [LaneObservation(i) for i in range(5)]
    lanes_mm[0].plants = [UnitObservation(attack=1, health=5, spec=KNOWN_ZOMBIE_CARDS["mustache monument"])]
    obs_mm = GameObservation(
        screen=ScreenKind.ZOMBIE_PLAY_TURN,
        active_side="zombies",
        width=720,
        height=1280,
        player_sun=4,
        player_hp=20,
        opponent_hp=4,
        lanes=lanes_mm,
        hand=[
            HandCardObservation(
                index=0, center_x=400, center_y=860, badge_x=480, badge_y=830,
                cost=4, is_playable=True, is_unit_card=True, attack=4, health=4,
                spec=KNOWN_ZOMBIE_CARDS["drum major"],
            )
        ],
    )
    plan_mm = solver.choose_play(obs_mm)
    assert plan_mm.kind == "DRAG"
    assert plan_mm.target_lane == 0
    assert plan_mm.score >= 9000.0

    # 3. Plant Water Lily Pad Fusion allows non-Amphibious Plant in Lane 5 (Water)
    water_lane = LaneObservation(lane_index=4, plants=[UnitObservation(attack=0, health=1, spec=KNOWN_PLANT_CARDS["lily pad"])])
    assert solver._can_play_unit_in_lane(KNOWN_PLANT_CARDS["bonk choy"], water_lane) is True
    assert solver._can_play_unit_in_lane(KNOWN_PLANT_CARDS["bonk choy"], LaneObservation(lane_index=4)) is False

    # 4. Headstone Carver prioritizes before Gravestone when both affordable
    obs_hc = GameObservation(
        screen=ScreenKind.ZOMBIE_PLAY_TURN,
        active_side="zombies",
        width=720,
        height=1280,
        player_sun=3,
        player_hp=20,
        opponent_hp=20,
        lanes=[LaneObservation(i) for i in range(5)],
        hand=[
            HandCardObservation(
                index=0, center_x=300, center_y=860, badge_x=380, badge_y=830,
                cost=2, is_playable=True, is_unit_card=True, attack=2, health=2,
                spec=KNOWN_ZOMBIE_CARDS["swashbuckler zombie"],
            ),
            HandCardObservation(
                index=1, center_x=500, center_y=860, badge_x=580, badge_y=830,
                cost=1, is_playable=True, is_unit_card=True, attack=1, health=3,
                spec=KNOWN_ZOMBIE_CARDS["headstone carver"],
            ),
        ],
    )
    plan_hc = solver.choose_play(obs_hc)
    assert plan_hc.card_index == 1


def test_match1_moon_arena_phantom_fixes() -> None:
    engine = PerceptionEngine(preferred_side="zombies")

    f19 = Path("runs/local_20261202_195138/frames/step_0019_zombie_play.jpg")
    if f19.exists():
        obs19 = engine.observe(Image.open(f19))
        assert not any(l.zombie or l.plants for l in obs19.lanes)
        assert not any(845 <= c.badge_x <= 875 and 880 <= c.badge_y <= 905 for c in obs19.hand)

    f45 = Path("runs/local_20261202_195138/frames/step_0045_zombie_play.jpg")
    if f45.exists():
        obs45 = engine.observe(Image.open(f45))
        assert len(obs45.hand) == 5
        assert obs45.lanes[0].zombie is not None and obs45.lanes[0].plants
        assert obs45.lanes[1].zombie is None and obs45.lanes[1].plants
        assert not any(l.zombie or l.plants for l in obs45.lanes[2:])

    f86 = Path("runs/local_20261202_195138/frames/step_0086_zombie_play.jpg")
    if f86.exists():
        obs86 = engine.observe(Image.open(f86))
        assert obs86.lanes[4].zombie is None
        assert obs86.lanes[4].plants and obs86.lanes[4].plants[0].frozen is True

    f136 = Path("runs/local_20261202_195138/frames/step_0136_zombie_tricks.jpg")
    if f136.exists():
        obs136 = engine.observe(Image.open(f136))
        assert len(obs136.hand) == 3
        assert obs136.lanes[4].zombie is None
        assert obs136.lanes[4].plants and obs136.lanes[4].plants[0].attack == 3

    f137 = Path("runs/local_20261202_195138/frames/step_0137_zombie_tricks.jpg")
    if f137.exists():
        obs137 = engine.observe(Image.open(f137))
        assert len(obs137.hand) == 1
        assert obs137.hand[0].cost == 4

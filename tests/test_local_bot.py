"""Tests for LocalPvzhBot closed-loop navigation, ranked lobby, and matchmaking safety."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from pvzh_bot.config import BotConfig
from pvzh_bot.device.base import DeviceInfo
from pvzh_bot.engine.cards import KNOWN_ZOMBIE_CARDS
from pvzh_bot.engine.perception import (
    GameObservation,
    HandCardObservation,
    LaneObservation,
    OcrBox,
    PerceptionEngine,
    ScreenKind,
)
from pvzh_bot.local_bot import LocalPvzhBot, classify_screen
from pvzh_bot.vision import norm_to_pixel


def _paint_norm_rect(
    img: Image.Image,
    nx1: int,
    ny1: int,
    nx2: int,
    ny2: int,
    color: tuple[int, int, int],
) -> None:
    draw = ImageDraw.Draw(img)
    x1, y1 = norm_to_pixel(nx1, ny1, img.width, img.height)
    x2, y2 = norm_to_pixel(nx2, ny2, img.width, img.height)
    draw.rectangle([x1, y1, x2, y2], fill=color)


def test_classify_screen_recognizes_ranked_lobby_even_with_white_play_text() -> None:
    lobby = Image.new("RGB", (720, 1280), (20, 40, 80))
    _paint_norm_rect(lobby, 250, 890, 750, 968, (30, 200, 50))
    # Simulate white "PLAY" text right over the center (500, 930) where single-pixel sampling failed!
    _paint_norm_rect(lobby, 450, 910, 550, 950, (255, 255, 255))
    assert classify_screen(lobby) == "ranked_lobby"


def test_classify_screen_recognizes_home_mulligan_and_plant_play() -> None:
    home = Image.new("RGB", (720, 1280), (20, 40, 80))
    _paint_norm_rect(home, 100, 695, 900, 850, (240, 200, 30))
    assert classify_screen(home) == "home_menu"

    mulligan = Image.new("RGB", (720, 1280), (20, 40, 80))
    _paint_norm_rect(mulligan, 305, 742, 695, 842, (30, 200, 50))
    _paint_norm_rect(mulligan, 220, 395, 295, 450, (30, 200, 50))
    assert classify_screen(mulligan) == "mulligan"

    plant_play = Image.new("RGB", (720, 1280), (20, 40, 80))
    _paint_norm_rect(plant_play, 215, 710, 305, 775, (220, 30, 40))  # Player heart
    _paint_norm_rect(plant_play, 810, 720, 895, 798, (240, 185, 40))  # Active End Turn wheel
    _paint_norm_rect(plant_play, 792, 682, 842, 718, (40, 200, 60))   # Active Plant wedge
    assert classify_screen(plant_play) == "plant_play"


def test_matchmaking_and_loading_never_presses_back(tmp_path: Path) -> None:
    black_loading = Image.new("RGB", (720, 1280), (5, 5, 5))
    actions: list[str] = []

    class FakeDevice:
        def connect(self) -> DeviceInfo:
            return DeviceInfo(backend="adb", identifier="emulator-5554", width=720, height=1280)

        def capture_screen(self) -> Image.Image:
            return black_loading

        def tap(self, x: int, y: int) -> None:
            actions.append(f"tap:{x},{y}")

        def tap_and_hold(self, x: int, y: int, duration_ms: int = 350) -> None:
            actions.append("hold")

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 650) -> None:
            actions.append("drag")

        def press_back(self) -> None:
            actions.append("back")

        def ensure_game_running(self, package_name: str) -> bool:
            return True

        def health_check(self) -> dict[str, object]:
            return {"ok": True}

    cfg = BotConfig()
    cfg.logging.runs_dir = str(tmp_path)
    cfg.vision.save_screenshots = False
    bot = LocalPvzhBot(
        cfg,
        FakeDevice(),
        sleep_fn=lambda _s: None,
        perception=PerceptionEngine(enable_ocr=False),
    )

    for _ in range(15):
        res = bot.step()
        assert res.screen_state == "matchmaking_or_loading"

    assert actions == []


def test_closed_loop_drag_failure_skips_failed_slot_and_ends_turn(tmp_path: Path) -> None:
    static_frame = Image.new("RGB", (720, 1280), (30, 60, 90))
    actions: list[str] = []

    class FakeDevice:
        def connect(self) -> DeviceInfo:
            return DeviceInfo(backend="adb", identifier="emulator-5554", width=720, height=1280)

        def capture_screen(self) -> Image.Image:
            return static_frame

        def tap(self, x: int, y: int) -> None:
            actions.append(f"tap:{x},{y}")

        def tap_and_hold(self, x: int, y: int, duration_ms: int = 350) -> None:
            pass

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 650) -> None:
            actions.append(f"drag:{x1},{y1}->{x2},{y2}")

        def press_back(self) -> None:
            actions.append("back")

        def ensure_game_running(self, package_name: str) -> bool:
            return True

        def health_check(self) -> dict[str, object]:
            return {"ok": True}

    class StubPerception:
        def observe(self, _img: Image.Image) -> GameObservation:
            return GameObservation(
                screen=ScreenKind.PLANT_PLAY_TURN,
                width=720,
                height=1280,
                player_sun=2,
                player_hp=20,
                opponent_hp=20,
                lanes=[LaneObservation(i) for i in range(5)],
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
                        attack=2,
                        health=2,
                    )
                ],
            )

    cfg = BotConfig()
    cfg.logging.runs_dir = str(tmp_path)
    cfg.vision.save_screenshots = False
    bot = LocalPvzhBot(
        cfg,
        FakeDevice(),
        sleep_fn=lambda _s: None,
        perception=StubPerception(),  # type: ignore[arg-type]
    )

    # First two steps attempt drag on slot 0 and detect unchanged frame; 3rd step gives up on slot 0 and Ends Turn!
    bot.step()
    bot.step()
    res3 = bot.step()
    assert "End Turn" in res3.action_summary
    assert any(a.startswith("tap:") for a in actions)


def test_zombie_drag_failure_detection_and_win_streak_stop(tmp_path: Path) -> None:
    static_frame = Image.new("RGB", (720, 1280), (30, 60, 90))
    actions: list[str] = []

    class FakeDevice:
        def connect(self) -> DeviceInfo:
            return DeviceInfo(backend="adb", identifier="emulator-5554", width=720, height=1280)

        def capture_screen(self) -> Image.Image:
            return static_frame

        def tap(self, x: int, y: int) -> None:
            actions.append(f"tap:{x},{y}")

        def tap_and_hold(self, x: int, y: int, duration_ms: int = 350) -> None:
            pass

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 650) -> None:
            actions.append(f"drag:{x1},{y1}->{x2},{y2}")

        def press_back(self) -> None:
            actions.append("back")

        def ensure_game_running(self, package_name: str) -> bool:
            return True

        def health_check(self) -> dict[str, object]:
            return {"ok": True}

    screens = [
        ScreenKind.ZOMBIE_PLAY_TURN,
        ScreenKind.ZOMBIE_PLAY_TURN,
        ScreenKind.ZOMBIE_PLAY_TURN,
        ScreenKind.ZOMBIE_PLAY_TURN,
        ScreenKind.ZOMBIE_PLAY_TURN,
        ScreenKind.VICTORY_SCREEN,
        ScreenKind.RANKED_LOBBY,
        ScreenKind.DEFEAT_SCREEN,
        ScreenKind.RANKED_LOBBY,
        ScreenKind.VICTORY_SCREEN,
        ScreenKind.RANKED_LOBBY,
        ScreenKind.VICTORY_SCREEN,
    ]
    idx = {"i": 0}

    class SequencePerception:
        def observe(self, _img: Image.Image) -> GameObservation:
            sc = screens[min(idx["i"], len(screens) - 1)]
            if sc == ScreenKind.ZOMBIE_PLAY_TURN:
                return GameObservation(
                    screen=sc,
                    active_side="zombies",
                    width=720,
                    height=1280,
                    player_sun=2,
                    player_hp=20,
                    opponent_hp=20,
                    lanes=[LaneObservation(i) for i in range(5)],
                    hand=[
                        HandCardObservation(
                            index=0, center_x=380, center_y=860, badge_x=470, badge_y=830,
                            cost=1, is_playable=True, is_unit_card=True, attack=2, health=2,
                            spec=KNOWN_ZOMBIE_CARDS["buried treasure"],
                        )
                    ],
                )
            return GameObservation(screen=sc, width=720, height=1280, is_ranked_tab_active=True)

    cfg = BotConfig()
    cfg.logging.runs_dir = str(tmp_path)
    cfg.vision.save_screenshots = False
    cfg.device.auto_launch_game = False
    bot = LocalPvzhBot(
        cfg,
        FakeDevice(),
        sleep_fn=lambda _s: None,
        perception=SequencePerception(),  # type: ignore[arg-type]
        preferred_side="zombies",
        target_win_streak=2,
    )

    # First 3 steps verify failed drag detection in ZOMBIE_PLAY_TURN -> End Turn
    r1 = bot.step()
    assert "FAILED drag" in r1.action_summary
    idx["i"] = 2
    r2 = bot.step()
    assert "FAILED drag" in r2.action_summary
    idx["i"] = 4
    r3 = bot.step()
    assert "End Turn" in r3.action_summary

    # Now simulate Victory (streak=1) -> Defeat (streak=0) -> Victory (streak=1) -> Victory (streak=2, stop!)
    def _advance_step() -> None:
        idx["i"] += 1
        bot.step()

    for step_idx in range(5, len(screens)):
        idx["i"] = step_idx
        bot.step()

    assert bot._wins == 3
    assert bot._losses == 1
    assert bot._win_streak == 2


def test_max_matches_pauses_immediately_on_lobby_without_tapping_play(tmp_path: Path) -> None:
    dummy = Image.new("RGB", (720, 1280), (20, 40, 80))
    taps: list[tuple[int, int]] = []

    class FakeDevice:
        def connect(self) -> DeviceInfo:
            return DeviceInfo(backend="adb", identifier="emulator-5554", width=720, height=1280)

        def capture_screen(self) -> Image.Image:
            return dummy

        def tap(self, x: int, y: int) -> None:
            taps.append((x, y))

        def tap_and_hold(self, x: int, y: int, duration_ms: int = 350) -> None:
            pass

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 650) -> None:
            pass

        def press_back(self) -> None:
            pass

        def ensure_game_running(self, package_name: str) -> bool:
            return True

        def is_game_in_foreground(self, package_name: str) -> bool:
            return True

        def health_check(self) -> dict[str, object]:
            return {"ok": True}

    screens = [
        GameObservation(
            screen=ScreenKind.ZOMBIE_PLAY_TURN,
            width=720,
            height=1280,
            active_side="zombies",
            player_sun=0,
            player_hp=20,
            opponent_hp=20,
        ),
        GameObservation(screen=ScreenKind.RANKED_LOBBY, width=720, height=1280),
        GameObservation(screen=ScreenKind.RANKED_LOBBY, width=720, height=1280),
    ]
    idx = {"i": 0}

    class SequencePerception:
        def observe(self, _img: Image.Image) -> GameObservation:
            return screens[min(idx["i"], len(screens) - 1)]

    cfg = BotConfig()
    cfg.logging.runs_dir = str(tmp_path)
    cfg.vision.save_screenshots = False

    bot = LocalPvzhBot(
        cfg,
        FakeDevice(),
        sleep_fn=lambda _s: None,
        perception=SequencePerception(),  # type: ignore[arg-type]
        preferred_side="zombies",
        max_matches=1,
    )

    r1 = bot.step()
    assert "No playable cards" in r1.action_summary or "End Turn" in r1.action_summary
    idx["i"] = 1
    bot.run(max_steps=5, max_matches=1)

    assert bot._matches_completed == 1
    assert (500, 930) not in taps


def test_out_of_app_recovery_calls_ensure_game_running(tmp_path: Path) -> None:
    dummy = Image.new("RGB", (720, 1280), (20, 40, 80))
    events: list[str] = []

    class FakeDevice:
        def connect(self) -> DeviceInfo:
            return DeviceInfo(backend="adb", identifier="emulator-5554", width=720, height=1280)

        def capture_screen(self) -> Image.Image:
            return dummy

        def tap(self, x: int, y: int) -> None:
            events.append(f"tap:{x},{y}")

        def tap_and_hold(self, x: int, y: int, duration_ms: int = 350) -> None:
            pass

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 650) -> None:
            pass

        def press_back(self) -> None:
            events.append("back")

        def ensure_game_running(self, package_name: str) -> bool:
            events.append(f"launch:{package_name}")
            return True

        def is_game_in_foreground(self, package_name: str) -> bool:
            return False

        def health_check(self) -> dict[str, object]:
            return {"ok": True}

    state = {"store": False}

    class AdPerception:
        def observe(self, _img: Image.Image) -> GameObservation:
            boxes = (
                [OcrBox(text="Google Play", score=0.99, nx=200, ny=100, x1=100, y1=80, x2=300, y2=120)]
                if state["store"]
                else []
            )
            return GameObservation(screen=ScreenKind.AD_OR_POPUP, width=720, height=1280, ocr_boxes=boxes)

    cfg = BotConfig()
    cfg.logging.runs_dir = str(tmp_path)
    cfg.vision.save_screenshots = False

    bot = LocalPvzhBot(
        cfg,
        FakeDevice(),
        sleep_fn=lambda _s: None,
        perception=AdPerception(),  # type: ignore[arg-type]
        preferred_side="zombies",
    )

    res = bot.step()
    assert "refocused" in res.action_summary.lower() or "recover" in res.action_summary.lower()
    assert "launch:com.ea.gp.pvzheroes" in events

    events.clear()
    state["store"] = True
    res2 = bot.step()
    assert "refocused" in res2.action_summary.lower() or "recover" in res2.action_summary.lower()
    assert "back" in events
    assert "launch:com.ea.gp.pvzheroes" in events


def test_board_memory_tracks_fusion_and_leftover_victory_dismissal(tmp_path: Path) -> None:
    frames = [Image.new("RGB", (720, 1280), (c, c + 10, c + 20)) for c in (10, 40, 70, 100)]
    f_idx = {"i": 0}
    taps: list[tuple[int, int]] = []

    class FakeDevice:
        def connect(self) -> DeviceInfo:
            return DeviceInfo(backend="adb", identifier="emulator-5554", width=720, height=1280)

        def capture_screen(self) -> Image.Image:
            val = frames[min(f_idx["i"], len(frames) - 1)]
            return val

        def tap(self, x: int, y: int) -> None:
            taps.append((x, y))

        def tap_and_hold(self, x: int, y: int, duration_ms: int = 350) -> None:
            pass

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 650) -> None:
            f_idx["i"] = min(f_idx["i"] + 1, len(frames) - 1)

        def press_back(self) -> None:
            pass

        def ensure_game_running(self, package_name: str) -> bool:
            return True

        def is_game_in_foreground(self, package_name: str) -> bool:
            return True

        def health_check(self) -> dict[str, object]:
            return {"ok": True}

    from pvzh_bot.engine.perception import UnitObservation

    turn_num = {"t": 0}

    class FusionPerception:
        def observe(self, _img: Image.Image) -> GameObservation:
            t = turn_num["t"]
            if t == 0:
                return GameObservation(
                    screen=ScreenKind.VICTORY_SCREEN,
                    width=720,
                    height=1280,
                    ocr_boxes=[OcrBox(text="Tap to Continue", score=0.99, nx=500, ny=880, x1=400, y1=860, x2=600, y2=900)],
                    action_buttons={"continue": (500, 880)},
                )
            if t == 1:
                return GameObservation(
                    screen=ScreenKind.ZOMBIE_PLAY_TURN,
                    width=720,
                    height=1280,
                    active_side="zombies",
                    player_sun=1,
                    player_hp=20,
                    opponent_hp=20,
                    lanes=[LaneObservation(i) for i in range(5)],
                    hand=[
                        HandCardObservation(
                            index=0, center_x=300, center_y=860, badge_x=380, badge_y=830,
                            cost=1, is_playable=True, is_unit_card=True, attack=2, health=2,
                            spec=KNOWN_ZOMBIE_CARDS["buried treasure"],
                        )
                    ],
                )
            lanes = [LaneObservation(i) for i in range(5)]
            lanes[0].plants = [UnitObservation(attack=1, health=5)]
            lanes[1].plants = [UnitObservation(attack=2, health=2)]
            return GameObservation(
                screen=ScreenKind.ZOMBIE_PLAY_TURN,
                width=720,
                height=1280,
                active_side="zombies",
                player_sun=1,
                player_hp=20,
                opponent_hp=20,
                lanes=lanes,
                hand=[
                    HandCardObservation(
                        index=0, center_x=300, center_y=860, badge_x=380, badge_y=830,
                        cost=1, is_playable=True, is_unit_card=True, attack=2, health=1,
                        spec=KNOWN_ZOMBIE_CARDS["imposter"],
                    )
                ],
            )

    cfg = BotConfig()
    cfg.logging.runs_dir = str(tmp_path)
    cfg.vision.save_screenshots = False

    bot = LocalPvzhBot(
        cfg,
        FakeDevice(),
        sleep_fn=lambda _s: None,
        perception=FusionPerception(),  # type: ignore[arg-type]
        preferred_side="zombies",
        max_matches=1,
    )

    # Booting on leftover VICTORY_SCREEN dismisses it instead of counting a match or pausing
    r0 = bot.step()
    assert bot._matches_completed == 0
    assert "pausing" not in r0.action_summary.lower()
    assert len(taps) == 1

    # Play Buried Treasure into Lane 1 (recorded into _board_friendly_specs[0])
    turn_num["t"] = 1
    r1 = bot.step()
    assert "Buried Treasure" in r1.action_summary
    recorded_lane = next(iter(bot._board_friendly_specs.keys()))
    assert bot._board_friendly_specs[recorded_lane][0].name == "Buried Treasure"

    # Inject Dr. Spacetime memory in Lane 1 and Buried Treasure in Lane 2, then watch Imposter fuse onto Lane 2
    bot._board_friendly_specs[0] = [KNOWN_ZOMBIE_CARDS["dr. spacetime"]]
    bot._board_friendly_specs[1] = [KNOWN_ZOMBIE_CARDS["buried treasure"]]
    turn_num["t"] = 2
    r2 = bot.step()
    assert "Imposter" in r2.action_summary
    assert "Lane 2" in r2.action_summary
    assert [s.name for s in bot._board_friendly_specs[1]] == ["Imposter"]

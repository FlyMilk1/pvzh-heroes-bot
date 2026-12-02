"""Tests for LocalPvzhBot closed-loop navigation, ranked lobby, and matchmaking safety."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from pvzh_bot.config import BotConfig
from pvzh_bot.device.base import DeviceInfo
from pvzh_bot.engine.perception import (
    GameObservation,
    HandCardObservation,
    LaneObservation,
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

"""Tests for RankedBotRunner match lifecycle, dry-run safety, and telemetry files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from pvzh_bot.agent import AgentStepResult, TokenUsage
from pvzh_bot.config import BotConfig
from pvzh_bot.device.base import DeviceController, DeviceInfo
from pvzh_bot.runner import RankedBotRunner
from pvzh_bot.schemas import GameAction, TurnDecision


class _FakeDevice(DeviceController):
    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self.width = width
        self.height = height
        self.taps: list[tuple[int, int]] = []
        self.drags: list[tuple[int, int, int, int, int]] = []
        self.backs: int = 0
        self.launched: list[str] = []
        self._frame_counter = 0

    def connect(self) -> DeviceInfo:
        return DeviceInfo(backend="adb", identifier="fake-emulator:5555", width=self.width, height=self.height)

    def capture_screen(self) -> Image.Image:
        self._frame_counter += 1
        val = (self._frame_counter * 40) % 255
        return Image.new("RGB", (self.width, self.height), color=(val, 40, 80))

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))

    def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 550) -> None:
        self.drags.append((x1, y1, x2, y2, duration_ms))

    def press_back(self) -> None:
        self.backs += 1

    def ensure_game_running(self, package_name: str) -> bool:
        self.launched.append(package_name)
        return True

    def health_check(self) -> dict[str, Any]:
        return {"backend": "adb", "ok": True}


class _ScriptedAgent:
    def __init__(self, decisions: list[TurnDecision]) -> None:
        self._decisions = list(decisions)
        self.resets = 0

    def reset_context(self) -> None:
        self.resets += 1

    def decide(self, screenshot: Image.Image, **_kwargs: Any) -> AgentStepResult:
        decision = self._decisions.pop(0)
        return AgentStepResult(
            decision=decision,
            interaction_id=f"int_{len(self._decisions)}",
            latency_seconds=0.45,
            usage=TokenUsage(input_tokens=500, output_tokens=100, thought_tokens=200, total_tokens=800),
            model_image=screenshot.resize((640, 360)),
            raw_text=decision.model_dump_json(),
        )


def test_runner_executes_match_and_stops_at_max_matches(tmp_path: Path) -> None:
    cfg = BotConfig()
    cfg.logging.runs_dir = str(tmp_path / "runs")
    cfg.gameplay.max_matches = 1
    cfg.gameplay.dry_run = False
    cfg.vision.save_screenshots = True

    decisions = [
        TurnDecision(
            screen_state="ranked_lobby",
            board_summary="Ranked screen",
            strategy="Queue ranked battle",
            actions=[GameAction(action="tap", x=500, y=800, reason="Tap Ranked Battle")],
        ),
        TurnDecision(
            screen_state="plant_play",
            side="plants",
            turn_number=1,
            resources=1,
            player_hp=20,
            opponent_hp=20,
            board_summary="Peashooter in hand",
            strategy="Drag Peashooter to lane 2",
            actions=[
                GameAction(
                    action="drag",
                    x=400,
                    y=900,
                    end_x=400,
                    end_y=500,
                    duration_ms=600,
                    reason="Play Peashooter",
                )
            ],
        ),
        TurnDecision(
            screen_state="match_result",
            side="plants",
            match_outcome="victory",
            board_summary="Victory screen",
            strategy="Collect star and continue",
            actions=[GameAction(action="tap", x=500, y=850, reason="Tap Continue")],
        ),
    ]

    device = _FakeDevice(1920, 1080)
    agent = _ScriptedAgent(decisions)
    runner = RankedBotRunner(cfg, device, agent, sleep_fn=lambda _: None)  # type: ignore[arg-type]

    stats = runner.run()
    assert stats.status == "completed"
    assert stats.matches_completed == 1
    assert stats.wins == 1
    assert stats.losses == 0
    assert stats.total_steps == 3
    assert stats.total_tokens == 2400
    assert agent.resets == 1
    assert len(device.taps) == 2
    assert len(device.drags) == 1
    assert device.launched == ["com.ea.gp.pvzheroes"]

    summary_data = json.loads(runner.summary_path.read_text(encoding="utf-8"))
    assert summary_data["wins"] == 1
    assert summary_data["win_rate"] == 1.0
    events = [json.loads(line) for line in runner.events_path.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 3
    assert len(list(runner.frames_dir.glob("*.jpg"))) == 3


def test_runner_dry_run_never_sends_device_input(tmp_path: Path) -> None:
    cfg = BotConfig()
    cfg.logging.runs_dir = str(tmp_path / "runs")
    cfg.gameplay.dry_run = True

    decision = TurnDecision(
        screen_state="plant_play",
        side="plants",
        board_summary="Test board",
        strategy="Would play card",
        actions=[
            GameAction(action="tap", x=500, y=500, reason="Tap test"),
            GameAction(action="drag", x=300, y=900, end_x=500, end_y=500, reason="Drag test"),
        ],
    )
    device = _FakeDevice()
    agent = _ScriptedAgent([decision])
    runner = RankedBotRunner(cfg, device, agent, sleep_fn=lambda _: None)  # type: ignore[arg-type]

    step = runner.run_single_step()
    assert device.taps == []
    assert device.drags == []
    assert all(line.startswith("[DRY-RUN]") for line in step.executed_actions)

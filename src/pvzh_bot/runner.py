"""Main autonomous ranked gameplay loop with telemetry, safety checks, and recovery."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from PIL import Image
from rich.console import Console

from pvzh_bot.agent import AgentStepResult, HydrogenPvzhAgent
from pvzh_bot.config import BotConfig
from pvzh_bot.device.base import DeviceController, DeviceInfo
from pvzh_bot.schemas import GameAction, TurnDecision
from pvzh_bot.vision import annotate_decision, frames_are_similar, norm_to_pixel


logger = logging.getLogger(__name__)


@dataclass
class SessionStats:
    """Cumulative metrics for a ranked bot session."""

    session_id: str
    model: str
    thinking_level: str
    backend: str
    dry_run: bool
    started_at: str
    updated_at: str = ""
    matches_completed: int = 0
    wins: int = 0
    losses: int = 0
    total_steps: int = 0
    total_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    total_tokens: int = 0
    status: str = "running"

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["win_rate"] = (
            round(self.wins / self.matches_completed, 4) if self.matches_completed > 0 else None
        )
        return data


@dataclass
class ExecutedStep:
    """Result of one complete observe -> decide -> act cycle."""

    step_index: int
    match_number: int
    decision: TurnDecision
    executed_actions: list[str]
    agent_result: AgentStepResult
    frame_path: Optional[Path] = None


class RankedBotRunner:
    """Orchestrates continuous ranked Plants vs. Zombies Heroes matches."""

    def __init__(
        self,
        config: BotConfig,
        device: DeviceController,
        agent: HydrogenPvzhAgent,
        *,
        console: Optional[Console] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.device = device
        self.agent = agent
        self.console = console or Console()
        self._sleep = sleep_fn

        now = datetime.now(timezone.utc)
        self.session_id = now.strftime("%Y%m%d_%H%M%S")
        self.session_dir = Path(config.logging.runs_dir) / self.session_id
        self.frames_dir = self.session_dir / "frames"
        self.events_path = self.session_dir / "events.jsonl"
        self.summary_path = self.session_dir / "summary.json"
        self.log_path = self.session_dir / "session.log"

        self.stats = SessionStats(
            session_id=self.session_id,
            model=config.model.name,
            thinking_level=config.model.thinking_level,
            backend=config.device.backend,
            dry_run=config.gameplay.dry_run,
            started_at=now.isoformat(),
            updated_at=now.isoformat(),
        )

        self.device_info: Optional[DeviceInfo] = None
        self._step_index: int = 0
        self._match_number: int = 1
        self._match_result_recorded: bool = False
        self._last_frame: Optional[Image.Image] = None
        self._stuck_frames: int = 0
        self._last_action_summary: Optional[str] = None
        self._file_handler: Optional[logging.FileHandler] = None

    def _prepare_session_dir(self) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        if self.config.vision.save_screenshots:
            self.frames_dir.mkdir(parents=True, exist_ok=True)
        if self._file_handler is None:
            handler = logging.FileHandler(self.log_path, encoding="utf-8")
            handler.setFormatter(
                logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
            )
            logging.getLogger("pvzh_bot").addHandler(handler)
            self._file_handler = handler

    def _close_logging(self) -> None:
        if self._file_handler is not None:
            logging.getLogger("pvzh_bot").removeHandler(self._file_handler)
            self._file_handler.close()
            self._file_handler = None

    def close(self) -> None:
        """Flush and detach any per-session log handlers."""
        self._close_logging()

    def _write_summary(self) -> None:
        self.stats.updated_at = datetime.now(timezone.utc).isoformat()
        self.summary_path.write_text(
            json.dumps(self.stats.to_dict(), indent=2),
            encoding="utf-8",
        )

    def _append_event(self, payload: dict[str, object]) -> None:
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _format_action(self, act: GameAction, width: int, height: int) -> str:
        if act.action == "tap" and act.x is not None and act.y is not None:
            px, py = norm_to_pixel(act.x, act.y, width, height)
            return f"tap({act.x},{act.y} -> px {px},{py}): {act.reason}"
        if (
            act.action == "drag"
            and act.x is not None
            and act.y is not None
            and act.end_x is not None
            and act.end_y is not None
        ):
            sx, sy = norm_to_pixel(act.x, act.y, width, height)
            ex, ey = norm_to_pixel(act.end_x, act.end_y, width, height)
            dur = act.duration_ms or self.config.gameplay.default_drag_duration_ms
            return f"drag({act.x},{act.y}->{act.end_x},{act.end_y} px {sx},{sy}->{ex},{ey} {dur}ms): {act.reason}"
        if act.action == "wait":
            secs = act.wait_seconds or self.config.gameplay.poll_interval_seconds
            return f"wait({secs:.1f}s): {act.reason}"
        if act.action == "back":
            return f"back(): {act.reason}"
        return f"{act.action}(invalid): {act.reason}"

    def _execute_actions(
        self,
        actions: list[GameAction],
        width: int,
        height: int,
    ) -> list[str]:
        executed: list[str] = []
        dry_run = self.config.gameplay.dry_run
        actions_to_run = actions[:4]

        for idx, act in enumerate(actions_to_run):
            desc = self._format_action(act, width, height)
            if dry_run:
                executed.append(f"[DRY-RUN] {desc}")
                continue

            if act.action == "tap":
                if act.x is not None and act.y is not None:
                    px, py = norm_to_pixel(act.x, act.y, width, height)
                    self.device.tap(px, py)
                    executed.append(desc)
                else:
                    logger.warning("Skipping tap action with missing coordinates: %s", act)
            elif act.action == "drag":
                if (
                    act.x is not None
                    and act.y is not None
                    and act.end_x is not None
                    and act.end_y is not None
                ):
                    sx, sy = norm_to_pixel(act.x, act.y, width, height)
                    ex, ey = norm_to_pixel(act.end_x, act.end_y, width, height)
                    dur = act.duration_ms or self.config.gameplay.default_drag_duration_ms
                    self.device.drag(sx, sy, ex, ey, duration_ms=dur)
                    executed.append(desc)
                else:
                    logger.warning("Skipping drag action with missing coordinates: %s", act)
            elif act.action == "back":
                self.device.press_back()
                executed.append(desc)
            elif act.action == "wait":
                wait_s = act.wait_seconds or self.config.gameplay.poll_interval_seconds
                executed.append(desc)
                self._sleep(wait_s)

            if idx < len(actions_to_run) - 1 and act.action != "wait":
                self._sleep(self.config.gameplay.action_delay_seconds)

        return executed

    def _update_match_tracking(self, decision: TurnDecision) -> bool:
        """Track match completion & reset model context between matches.

        Returns True if a match just finished on this step.
        """
        just_finished = False
        if decision.match_outcome in ("victory", "defeat") and not self._match_result_recorded:
            self._match_result_recorded = True
            self.stats.matches_completed += 1
            if decision.match_outcome == "victory":
                self.stats.wins += 1
            else:
                self.stats.losses += 1
            just_finished = True
            self.console.print(
                f"[bold green]Match #{self._match_number} finished: {decision.match_outcome.upper()}[/bold green] "
                f"(Record: {self.stats.wins}W-{self.stats.losses}L)"
            )
            self.agent.reset_context()
        elif self._match_result_recorded and decision.match_outcome == "ongoing":
            if decision.screen_state in (
                "home_menu",
                "multiplayer_menu",
                "ranked_lobby",
                "matchmaking",
                "mulligan",
            ):
                self._match_result_recorded = False
                self._match_number += 1
                self.agent.reset_context()
        return just_finished

    def run_single_step(self) -> ExecutedStep:
        """Capture one frame, query Gemini 4 Hydrogen (Medium), execute actions, and record telemetry."""
        self._prepare_session_dir()
        if self.device_info is None:
            self.device_info = self.device.connect()

        self._step_index += 1
        screenshot = self.device.capture_screen()

        if self._last_frame is not None and frames_are_similar(self._last_frame, screenshot):
            self._stuck_frames += 1
        else:
            self._stuck_frames = 0
        self._last_frame = screenshot

        stuck_warning = self._stuck_frames >= self.config.gameplay.stuck_frame_threshold
        if (
            self._stuck_frames >= self.config.gameplay.stuck_frame_threshold * 2
            and not self.config.gameplay.dry_run
            and self.config.device.auto_launch_game
        ):
            logger.warning(
                "Screen unchanged for %d frames; verifying game is foregrounded.",
                self._stuck_frames,
            )
            self.device.ensure_game_running(self.config.device.package_name)

        agent_result = self.agent.decide(
            screenshot,
            step_index=self._step_index,
            match_number=self._match_number,
            last_action_summary=self._last_action_summary,
            stuck_warning=stuck_warning,
        )
        decision = agent_result.decision

        # Update token counters
        self.stats.total_steps += 1
        self.stats.input_tokens += agent_result.usage.input_tokens
        self.stats.output_tokens += agent_result.usage.output_tokens
        self.stats.thought_tokens += agent_result.usage.thought_tokens
        self.stats.total_tokens += agent_result.usage.total_tokens

        frame_path: Optional[Path] = None
        if self.config.vision.save_screenshots:
            annotated = annotate_decision(
                agent_result.model_image,
                decision,
                step_index=self._step_index,
                dry_run=self.config.gameplay.dry_run,
            )
            frame_name = f"step_{self._step_index:04d}_{decision.screen_state}.jpg"
            frame_path = self.frames_dir / frame_name
            annotated.save(frame_path, format="JPEG", quality=85)

        executed = self._execute_actions(
            decision.actions,
            width=screenshot.width,
            height=screenshot.height,
        )
        self._last_action_summary = "; ".join(executed) if executed else "none"

        self._update_match_tracking(decision)

        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step_index": self._step_index,
            "match_number": self._match_number,
            "screen_state": decision.screen_state,
            "side": decision.side,
            "turn_number": decision.turn_number,
            "resources": decision.resources,
            "player_hp": decision.player_hp,
            "opponent_hp": decision.opponent_hp,
            "match_outcome": decision.match_outcome,
            "board_summary": decision.board_summary,
            "strategy": decision.strategy,
            "executed_actions": executed,
            "next_poll_seconds": decision.next_poll_seconds,
            "latency_seconds": round(agent_result.latency_seconds, 3),
            "interaction_id": agent_result.interaction_id,
            "usage": asdict(agent_result.usage),
            "stuck_frames": self._stuck_frames,
            "dry_run": self.config.gameplay.dry_run,
            "frame_path": str(frame_path) if frame_path else None,
        }
        self._append_event(event)
        self._write_summary()

        self.console.print(
            f"[cyan]Step {self._step_index:04d}[/cyan] "
            f"[bold]{decision.screen_state}[/bold] "
            f"(side={decision.side}, res={decision.resources}, hp={decision.player_hp}/{decision.opponent_hp}) "
            f"[dim]{agent_result.latency_seconds:.2f}s | {agent_result.usage.total_tokens} tok[/dim]"
        )
        self.console.print(f"  [white]Plan:[/white] {decision.strategy}")
        for line in executed:
            self.console.print(f"  [green]->[/green] {line}")

        return ExecutedStep(
            step_index=self._step_index,
            match_number=self._match_number,
            decision=decision,
            executed_actions=executed,
            agent_result=agent_result,
            frame_path=frame_path,
        )

    def run(self) -> SessionStats:
        """Run the continuous ranked loop until `max_matches` is met or interrupted."""
        self._prepare_session_dir()
        self.device_info = self.device.connect()

        self.console.print(
            f"[bold cyan]PvZ Heroes Ranked Bot[/bold cyan] | "
            f"Model: [bold]{self.config.model.name}[/bold] "
            f"(thinking=[bold]{self.config.model.thinking_level}[/bold]) | "
            f"Device: {self.device_info.backend}:{self.device_info.identifier} "
            f"({self.device_info.width}x{self.device_info.height}) | "
            f"Dry-Run: {self.config.gameplay.dry_run}"
        )
        self.console.print(f"[dim]Session artifacts: {self.session_dir.resolve()}[/dim]")

        if self.config.device.auto_launch_game and not self.config.gameplay.dry_run:
            self.device.ensure_game_running(self.config.device.package_name)
            self._sleep(1.5)

        consecutive_errors = 0
        try:
            while True:
                if (
                    self.config.gameplay.max_matches > 0
                    and self.stats.matches_completed >= self.config.gameplay.max_matches
                ):
                    self.stats.status = "completed"
                    self.console.print(
                        f"[bold green]Reached max_matches={self.config.gameplay.max_matches}. Stopping cleanly.[/bold green]"
                    )
                    break

                try:
                    step = self.run_single_step()
                    consecutive_errors = 0

                    # Respect max_matches immediately after the final match result is recorded
                    if (
                        self.config.gameplay.max_matches > 0
                        and self.stats.matches_completed >= self.config.gameplay.max_matches
                    ):
                        self.stats.status = "completed"
                        self.console.print(
                            f"[bold green]Completed {self.stats.matches_completed} ranked match(es). Stopping cleanly.[/bold green]"
                        )
                        break

                    # If the only action was already a `wait`, don't double-sleep full poll interval
                    all_waits = bool(step.decision.actions) and all(
                        a.action == "wait" for a in step.decision.actions
                    )
                    if not all_waits or self.config.gameplay.dry_run:
                        delay = max(
                            0.5,
                            step.decision.next_poll_seconds
                            or self.config.gameplay.poll_interval_seconds,
                        )
                        self._sleep(delay)

                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    consecutive_errors += 1
                    self.stats.total_errors += 1
                    logger.exception("Error during step #%d: %s", self._step_index + 1, exc)
                    self.console.print(
                        f"[bold red]Step error ({consecutive_errors}/{self.config.gameplay.max_consecutive_errors}):[/bold red] {exc}"
                    )
                    self._write_summary()
                    if consecutive_errors >= self.config.gameplay.max_consecutive_errors:
                        self.stats.status = "aborted_errors"
                        raise RuntimeError(
                            f"Aborting after {consecutive_errors} consecutive errors."
                        ) from exc
                    self._sleep(min(10.0, self.config.gameplay.poll_interval_seconds * 2))

        except KeyboardInterrupt:
            self.stats.status = "interrupted"
            self.console.print("\n[yellow]Interrupted by user (Ctrl+C). Saving session summary...[/yellow]")
        finally:
            self._write_summary()
            self._close_logging()

        return self.stats

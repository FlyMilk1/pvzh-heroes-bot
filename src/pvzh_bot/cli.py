"""Command-line interface (`pvzh-bot`) for running and managing the PvZ Heroes Hydrogen bot."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import google.genai as genai_pkg
import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from pvzh_bot import __version__
from pvzh_bot.agent import HydrogenPvzhAgent
from pvzh_bot.config import (
    BackendType,
    BotConfig,
    PreferredSide,
    ThinkingLevel,
    default_config_path,
    load_config,
    resolve_api_key,
)
from pvzh_bot.device import create_device
from pvzh_bot.device.adb import AdbDeviceController
from pvzh_bot.device.bluestacks import inspect_bluestacks, launch_bluestacks
from pvzh_bot.device.window import list_matching_windows
from pvzh_bot.local_bot import LocalPvzhBot
from pvzh_bot.runner import RankedBotRunner
from pvzh_bot.vision import draw_coordinate_grid, norm_to_pixel


app = typer.Typer(
    name="pvzh-bot",
    help="Play Plants vs. Zombies Heroes ranked online using Gemini 4 Hydrogen (Medium).",
    no_args_is_help=True,
)
console = Console()


def _configure_logging(level_name: str) -> None:
    root = logging.getLogger("pvzh_bot")
    root.setLevel(getattr(logging, level_name.upper(), logging.INFO))
    if not any(isinstance(h, RichHandler) for h in root.handlers):
        handler = RichHandler(console=console, show_path=False, markup=True)
        handler.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(handler)


def _build_overrides(
    *,
    backend: Optional[BackendType] = None,
    serial: Optional[str] = None,
    connect: Optional[str] = None,
    window_title: Optional[str] = None,
    side: Optional[PreferredSide] = None,
    max_matches: Optional[int] = None,
    thinking_level: Optional[ThinkingLevel] = None,
    dry_run: Optional[bool] = None,
    overlay_grid: Optional[bool] = None,
    save_screenshots: Optional[bool] = None,
) -> dict[str, dict[str, object]]:
    return {
        "model": {
            "thinking_level": thinking_level,
        },
        "device": {
            "backend": backend,
            "adb_serial": serial,
            "adb_connect_address": connect,
            "window_title": window_title,
        },
        "gameplay": {
            "preferred_side": side,
            "max_matches": max_matches,
            "dry_run": dry_run,
        },
        "vision": {
            "overlay_grid": overlay_grid,
            "save_screenshots": save_screenshots,
        },
    }


def _load_or_exit(
    config_path: Optional[Path],
    overrides: Optional[dict[str, dict[str, object]]] = None,
) -> BotConfig:
    try:
        cfg = load_config(config_path=config_path, cli_overrides=overrides)
        _configure_logging(cfg.logging.level)
        return cfg
    except Exception as exc:
        console.print(f"[bold red]Configuration error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def doctor(
    config: Optional[Path] = typer.Option(
        None, "--config", "-c", help="Path to YAML config file (defaults to config/bot.yaml)."
    ),
    backend: Optional[BackendType] = typer.Option(None, "--backend", help="Override device backend."),
    serial: Optional[str] = typer.Option(None, "--serial", help="Override ADB device serial."),
    connect: Optional[str] = typer.Option(None, "--connect", help="ADB TCP address (host:port)."),
    window_title: Optional[str] = typer.Option(None, "--window-title", help="Window title substring."),
    ping_model: bool = typer.Option(
        False,
        "--ping-model",
        help="Send a tiny live test request to Gemini 4 Hydrogen (Medium) to verify API access.",
    ),
) -> None:
    """Verify API key, SDK version, ADB/Windows device connectivity, and model access."""
    cfg = _load_or_exit(
        config,
        overrides=_build_overrides(
            backend=backend,
            serial=serial,
            connect=connect,
            window_title=window_title,
        ),
    )
    api_key = resolve_api_key()
    device = create_device(cfg.device)
    health = device.health_check()

    table = Table(title=f"PvZ Heroes Bot Doctor (v{__version__})")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Details")

    table.add_row(
        "Config file",
        "[green]OK[/green]",
        str((config or default_config_path()).resolve()),
    )
    table.add_row(
        "Model",
        "[green]OK[/green]",
        f"{cfg.model.name} (thinking_level={cfg.model.thinking_level}, resolution={cfg.model.image_resolution})",
    )
    table.add_row(
        "google-genai SDK",
        "[green]OK[/green]",
        getattr(genai_pkg, "__version__", "installed"),
    )
    table.add_row(
        "GEMINI_API_KEY",
        "[green]OK[/green]" if api_key else "[red]MISSING[/red]",
        "Configured" if api_key else "Copy .env.example to .env and set GEMINI_API_KEY",
    )

    if health.get("backend") == "adb":
        table.add_row(
            "ADB Binary",
            "[green]OK[/green]" if health.get("adb_found") else "[red]MISSING[/red]",
            str(health.get("adb_path") or health.get("error") or "not found"),
        )
        online = health.get("online_devices") or []
        table.add_row(
            "ADB Device",
            "[green]OK[/green]" if health.get("ok") else "[yellow]NOT READY[/yellow]",
            ", ".join(online) if online else str(health.get("error") or "No online device"),
        )
        bs = health.get("bluestacks") or {}
        if bs.get("installed"):
            adb_flag = bs.get("adb_enabled")
            bs_state = "[green]OK[/green]" if adb_flag is True else "[yellow]ADB OFF[/yellow]" if adb_flag is False else "[cyan]DETECTED[/cyan]"
            inst_summary = ", ".join(
                f"{i['display_name']}({i['adb_address'] or 'no-port'})" for i in (bs.get("instances") or [])
            ) or "no instances parsed"
            table.add_row("BlueStacks 5", bs_state, f"adb_enabled={adb_flag} | {inst_summary}")
        else:
            table.add_row(
                "BlueStacks 5",
                "[yellow]NOT FOUND[/yellow]",
                "Install BlueStacks 5 (Pie 64-bit) & enable ADB in Settings -> Advanced",
            )

        pkg_installed = health.get("package_installed")
        if pkg_installed is not None:
            table.add_row(
                "PvZ Heroes App",
                "[green]INSTALLED[/green]" if pkg_installed else "[yellow]NOT FOUND[/yellow]",
                cfg.device.package_name,
            )
    else:
        matches = health.get("matches") or []
        details = (
            "; ".join(f"{m['title']} ({m['size']})" for m in matches)
            if matches
            else str(health.get("error") or "No matching window")
        )
        table.add_row(
            "Game Window",
            "[green]OK[/green]" if health.get("ok") else "[yellow]NOT READY[/yellow]",
            details,
        )

    ping_ok = True
    if ping_model:
        if not api_key:
            ping_ok = False
            table.add_row("Hydrogen API Ping", "[red]SKIPPED[/red]", "GEMINI_API_KEY missing")
        else:
            try:
                agent = HydrogenPvzhAgent(cfg, api_key=api_key)
                reply, latency, usage = agent.ping()
                table.add_row(
                    "Hydrogen API Ping",
                    "[green]OK[/green]",
                    f"reply='{reply}' ({latency:.2f}s, {usage.total_tokens} tokens)",
                )
            except Exception as exc:
                ping_ok = False
                table.add_row("Hydrogen API Ping", "[red]FAILED[/red]", str(exc))

    console.print(table)
    if not api_key or not ping_ok:
        raise typer.Exit(code=1)


@app.command()
def devices(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    window_title: Optional[str] = typer.Option(
        None, "--window-title", help="Filter Windows titles by substring."
    ),
) -> None:
    """List connected ADB devices and matching Windows game windows."""
    cfg = _load_or_exit(config)

    adb_ctrl = AdbDeviceController(cfg.device)
    adb_table = Table(title="ADB Devices")
    adb_table.add_column("Serial", style="cyan")
    adb_table.add_column("State")
    adb_table.add_column("Details")

    if adb_ctrl.adb_path:
        try:
            for entry in adb_ctrl.list_devices():
                state_style = "green" if entry.state == "device" else "yellow"
                adb_table.add_row(entry.serial, f"[{state_style}]{entry.state}[/{state_style}]", entry.details)
            if adb_table.row_count == 0:
                adb_table.add_row("-", "[yellow]none[/yellow]", f"ADB binary: {adb_ctrl.adb_path}")
        except Exception as exc:
            adb_table.add_row("-", "[red]error[/red]", str(exc))
    else:
        adb_table.add_row("-", "[red]adb not found[/red]", "Install platform-tools or set PVZH_ADB_PATH")
    console.print(adb_table)

    if sys.platform == "win32":
        win_table = Table(title="Windows Capture Candidates")
        win_table.add_column("HWND", style="cyan")
        win_table.add_column("Title")
        win_table.add_column("Client Size")
        needle = window_title if window_title is not None else cfg.device.window_title
        try:
            for match in list_matching_windows(needle):
                win_table.add_row(str(match.hwnd), match.title, f"{match.width}x{match.height}")
            if win_table.row_count == 0:
                win_table.add_row("-", f"No visible window matching '{needle}'", "-")
        except Exception as exc:
            win_table.add_row("-", f"[red]{exc}[/red]", "-")
        console.print(win_table)


@app.command()
def capture(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    out: Path = typer.Option(
        Path("runs/calibration_capture.png"),
        "--out",
        "-o",
        help="Destination image path.",
    ),
    grid: bool = typer.Option(
        True, "--grid/--no-grid", help="Overlay the 0-1000 coordinate grid on the saved capture."
    ),
    backend: Optional[BackendType] = typer.Option(None, "--backend", help="Override device backend."),
    serial: Optional[str] = typer.Option(None, "--serial", help="Override ADB device serial."),
    connect: Optional[str] = typer.Option(None, "--connect", help="ADB TCP address (host:port)."),
    window_title: Optional[str] = typer.Option(None, "--window-title", help="Window title substring."),
) -> None:
    """Capture a single screenshot to verify device connection and coordinate grid alignment."""
    cfg = _load_or_exit(
        config,
        overrides=_build_overrides(
            backend=backend,
            serial=serial,
            connect=connect,
            window_title=window_title,
        ),
    )
    device = create_device(cfg.device)
    info = device.connect()
    img = device.capture_screen()
    if grid:
        img = draw_coordinate_grid(img)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    console.print(
        f"[green]Saved screenshot[/green] ({info.width}x{info.height} from {info.backend}:{info.identifier}) -> {out.resolve()}"
    )


@app.command()
def tap(
    x: int = typer.Argument(..., help="Normalized X coordinate (0-1000) or pixels with --pixels."),
    y: int = typer.Argument(..., help="Normalized Y coordinate (0-1000) or pixels with --pixels."),
    pixels: bool = typer.Option(False, "--pixels", help="Interpret x, y as raw pixel coordinates instead of 0-1000."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    backend: Optional[BackendType] = typer.Option(None, "--backend", help="Override device backend."),
    serial: Optional[str] = typer.Option(None, "--serial", help="Override ADB device serial."),
    connect: Optional[str] = typer.Option(None, "--connect", help="ADB TCP address (host:port)."),
    window_title: Optional[str] = typer.Option(None, "--window-title", help="Window title substring."),
) -> None:
    """Send a single tap/click at normalized 0-1000 coordinates (or raw pixels)."""
    cfg = _load_or_exit(
        config,
        overrides=_build_overrides(
            backend=backend,
            serial=serial,
            connect=connect,
            window_title=window_title,
        ),
    )
    device = create_device(cfg.device)
    info = device.connect()
    px, py = (x, y) if pixels else norm_to_pixel(x, y, info.width, info.height)
    device.tap(px, py)
    console.print(f"[green]Tapped[/green] norm=({x},{y}) -> px=({px},{py}) on {info.identifier}")


@app.command()
def drag(
    x1: int = typer.Argument(..., help="Start normalized X (0-1000) or pixels with --pixels."),
    y1: int = typer.Argument(..., help="Start normalized Y (0-1000) or pixels with --pixels."),
    x2: int = typer.Argument(..., help="End normalized X (0-1000) or pixels with --pixels."),
    y2: int = typer.Argument(..., help="End normalized Y (0-1000) or pixels with --pixels."),
    duration_ms: int = typer.Option(550, "--duration-ms", help="Drag duration in milliseconds."),
    pixels: bool = typer.Option(False, "--pixels", help="Interpret coordinates as raw pixels instead of 0-1000."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    backend: Optional[BackendType] = typer.Option(None, "--backend", help="Override device backend."),
    serial: Optional[str] = typer.Option(None, "--serial", help="Override ADB device serial."),
    connect: Optional[str] = typer.Option(None, "--connect", help="ADB TCP address (host:port)."),
    window_title: Optional[str] = typer.Option(None, "--window-title", help="Window title substring."),
) -> None:
    """Drag a card or UI element from (x1,y1) to (x2,y2) in normalized 0-1000 coordinates."""
    cfg = _load_or_exit(
        config,
        overrides=_build_overrides(
            backend=backend,
            serial=serial,
            connect=connect,
            window_title=window_title,
        ),
    )
    device = create_device(cfg.device)
    info = device.connect()
    if pixels:
        sx, sy, ex, ey = x1, y1, x2, y2
    else:
        sx, sy = norm_to_pixel(x1, y1, info.width, info.height)
        ex, ey = norm_to_pixel(x2, y2, info.width, info.height)
    device.drag(sx, sy, ex, ey, duration_ms=duration_ms)
    console.print(
        f"[green]Dragged[/green] norm=({x1},{y1})->({x2},{y2}) px=({sx},{sy})->({ex},{ey}) {duration_ms}ms on {info.identifier}"
    )


@app.command()
def back(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    backend: Optional[BackendType] = typer.Option(None, "--backend", help="Override device backend."),
    serial: Optional[str] = typer.Option(None, "--serial", help="Override ADB device serial."),
    connect: Optional[str] = typer.Option(None, "--connect", help="ADB TCP address (host:port)."),
    window_title: Optional[str] = typer.Option(None, "--window-title", help="Window title substring."),
) -> None:
    """Send Android Back key (or Escape in window mode) to dismiss popups."""
    cfg = _load_or_exit(
        config,
        overrides=_build_overrides(
            backend=backend,
            serial=serial,
            connect=connect,
            window_title=window_title,
        ),
    )
    device = create_device(cfg.device)
    info = device.connect()
    device.press_back()
    console.print(f"[green]Sent Back[/green] to {info.identifier}")


@app.command()
def launch(
    emulator: bool = typer.Option(
        False, "--emulator", help="Launch BlueStacks 5 if no ADB device is currently online."
    ),
    instance: Optional[str] = typer.Option(
        None, "--instance", help="Optional BlueStacks 5 instance name (e.g. Pie64)."
    ),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    backend: Optional[BackendType] = typer.Option(None, "--backend", help="Override device backend."),
    serial: Optional[str] = typer.Option(None, "--serial", help="Override ADB device serial."),
    connect: Optional[str] = typer.Option(None, "--connect", help="ADB TCP address (host:port)."),
) -> None:
    """Launch BlueStacks 5 (optional) and bring Plants vs. Zombies Heroes to the foreground."""
    cfg = _load_or_exit(
        config,
        overrides=_build_overrides(backend=backend, serial=serial, connect=connect),
    )
    if emulator:
        bs_status = inspect_bluestacks()
        if not bs_status.installed:
            console.print("[red]BlueStacks 5 not found.[/red]")
            raise typer.Exit(code=1)
        cmd = launch_bluestacks(instance_name=instance)
        console.print(f"[cyan]Launched BlueStacks 5:[/cyan] {cmd}")
        return

    device = create_device(cfg.device)
    info = device.connect()
    ok = device.ensure_game_running(cfg.device.package_name)
    if ok:
        console.print(f"[green]Launched {cfg.device.package_name}[/green] on {info.identifier}")
    else:
        console.print(
            f"[yellow]Could not launch {cfg.device.package_name}[/yellow] on {info.identifier} (check if installed)."
        )
        raise typer.Exit(code=1)


@app.command()
def step(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    dry_run: bool = typer.Option(
        True,
        "--dry-run/--live",
        help="Defaults to --dry-run for safety; pass --live to actually tap/drag.",
    ),
    backend: Optional[BackendType] = typer.Option(None, "--backend", help="Override device backend."),
    serial: Optional[str] = typer.Option(None, "--serial", help="Override ADB device serial."),
    connect: Optional[str] = typer.Option(None, "--connect", help="ADB TCP address (host:port)."),
    window_title: Optional[str] = typer.Option(None, "--window-title", help="Window title substring."),
    side: Optional[PreferredSide] = typer.Option(None, "--side", help="Preferred side: auto, plants, or zombies."),
    thinking_level: Optional[ThinkingLevel] = typer.Option(
        None, "--thinking-level", help="Gemini 4 Hydrogen thinking level (low/medium/high/xhigh)."
    ),
) -> None:
    """Run a single observe -> Hydrogen Medium think -> act cycle on the current game screen."""
    cfg = _load_or_exit(
        config,
        overrides=_build_overrides(
            backend=backend,
            serial=serial,
            connect=connect,
            window_title=window_title,
            side=side,
            thinking_level=thinking_level,
            dry_run=dry_run,
        ),
    )
    device = create_device(cfg.device)
    agent = HydrogenPvzhAgent(cfg)
    runner = RankedBotRunner(cfg, device, agent, console=console)
    try:
        executed = runner.run_single_step()
    finally:
        runner.close()
    if executed.frame_path:
        console.print(f"[dim]Annotated frame saved to: {executed.frame_path.resolve()}[/dim]")


@app.command()
def run(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    backend: Optional[BackendType] = typer.Option(None, "--backend", help="Device backend: adb or window."),
    serial: Optional[str] = typer.Option(None, "--serial", help="ADB device serial."),
    connect: Optional[str] = typer.Option(None, "--connect", help="ADB TCP address (e.g. 127.0.0.1:5555)."),
    window_title: Optional[str] = typer.Option(None, "--window-title", help="Window title substring."),
    side: Optional[PreferredSide] = typer.Option(None, "--side", help="Preferred side: auto, plants, or zombies."),
    max_matches: Optional[int] = typer.Option(
        None, "--max-matches", "-n", help="Stop after N ranked matches (0 = unlimited)."
    ),
    thinking_level: Optional[ThinkingLevel] = typer.Option(
        None, "--thinking-level", help="Hydrogen thinking level (default: medium)."
    ),
    dry_run: Optional[bool] = typer.Option(
        None, "--dry-run/--live", help="Observe and plan without sending taps/drags."
    ),
    overlay_grid: Optional[bool] = typer.Option(
        None, "--grid/--no-grid", help="Toggle 0-1000 coordinate grid overlay."
    ),
    save_screenshots: Optional[bool] = typer.Option(
        None, "--save-frames/--no-save-frames", help="Save annotated frames to runs/<session>/frames/."
    ),
    gemini: bool = typer.Option(
        False, "--gemini", help="Use Gemini 4 Hydrogen API instead of the default Local CV + Solver bot."
    ),
    deck: Optional[str] = typer.Option(
        None, "--deck", help="Optional deck name substring to verify/select (Local CV mode)."
    ),
) -> None:
    """Start the continuous Plants vs. Zombies Heroes ranked online bot (Local CV + Solver by default)."""
    cfg = _load_or_exit(
        config,
        overrides=_build_overrides(
            backend=backend,
            serial=serial,
            connect=connect,
            window_title=window_title,
            side=side,
            max_matches=max_matches,
            thinking_level=thinking_level,
            dry_run=dry_run,
            overlay_grid=overlay_grid,
            save_screenshots=save_screenshots,
        ),
    )

    device = create_device(cfg.device)
    if not gemini:
        bot = LocalPvzhBot(
            cfg,
            device,
            console=console,
            preferred_side=cfg.gameplay.preferred_side,
            target_deck=deck,
        )
        bot.run()
        return

    agent = HydrogenPvzhAgent(cfg)
    runner = RankedBotRunner(cfg, device, agent, console=console)
    stats = runner.run()

    summary_table = Table(title=f"Session Summary ({stats.session_id})")
    summary_table.add_column("Metric", style="bold")
    summary_table.add_column("Value")
    summary_table.add_row("Status", stats.status)
    summary_table.add_row("Model", f"{stats.model} ({stats.thinking_level})")
    summary_table.add_row("Matches", str(stats.matches_completed))
    summary_table.add_row("Record", f"{stats.wins}W - {stats.losses}L")
    summary_table.add_row("Steps", str(stats.total_steps))
    summary_table.add_row("Total Tokens", f"{stats.total_tokens:,}")
    summary_table.add_row("Errors", str(stats.total_errors))
    console.print(summary_table)


@app.command()
def local(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    backend: Optional[BackendType] = typer.Option(None, "--backend", help="Device backend: adb or window."),
    serial: Optional[str] = typer.Option(None, "--serial", help="ADB device serial."),
    connect: Optional[str] = typer.Option(None, "--connect", help="ADB TCP address (e.g. 127.0.0.1:5555)."),
    window_title: Optional[str] = typer.Option(None, "--window-title", help="Window title substring."),
    side: PreferredSide = typer.Option("plants", "--side", help="Preferred faction: plants, zombies, or auto."),
    deck: Optional[str] = typer.Option(None, "--deck", help="Optional deck name substring to verify/select (e.g. PMC)."),
    max_steps: int = typer.Option(0, "--max-steps", help="Stop after N steps (0 = unlimited)."),
    max_matches: int = typer.Option(0, "--max-matches", "-n", help="Stop after N matches (0 = unlimited)."),
    win_streak: int = typer.Option(0, "--win-streak", help="Stop after N consecutive wins (0 = unlimited)."),
    dry_run: Optional[bool] = typer.Option(
        None, "--dry-run/--live", help="Observe and log without sending taps/drags."
    ),
) -> None:
    """Run the local CV + RapidOCR + Expectimax bot (no GEMINI_API_KEY required)."""
    cfg = _load_or_exit(
        config,
        overrides=_build_overrides(
            backend=backend,
            serial=serial,
            connect=connect,
            window_title=window_title,
            side=side,
            dry_run=dry_run,
        ),
    )
    device = create_device(cfg.device)
    bot = LocalPvzhBot(
        cfg,
        device,
        console=console,
        preferred_side=side,
        target_deck=deck,
        target_win_streak=win_streak,
        max_matches=max_matches,
    )
    bot.run(max_steps=max_steps, target_win_streak=win_streak, max_matches=max_matches)


@app.command()
def stats(
    runs_dir: Path = typer.Option(Path("runs"), "--runs-dir", help="Directory containing past run folders."),
) -> None:
    """Display aggregate ranked match statistics across all recorded sessions."""
    if not runs_dir.exists():
        console.print(f"[yellow]No runs directory found at {runs_dir.resolve()}[/yellow]")
        return

    summaries = sorted(runs_dir.glob("*/summary.json"))
    if not summaries:
        console.print(f"[yellow]No session summaries found under {runs_dir.resolve()}[/yellow]")
        return

    table = Table(title="PvZ Heroes Ranked Bot Sessions")
    table.add_column("Session", style="cyan")
    table.add_column("Model")
    table.add_column("Status")
    table.add_column("Matches", justify="right")
    table.add_column("W-L", justify="right")
    table.add_column("Steps", justify="right")
    table.add_column("Tokens", justify="right")

    total_matches = 0
    total_wins = 0
    total_losses = 0
    total_tokens = 0

    for summary_file in summaries:
        try:
            data = json.loads(summary_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        matches = int(data.get("matches_completed", 0))
        wins = int(data.get("wins", 0))
        losses = int(data.get("losses", 0))
        tokens = int(data.get("total_tokens", 0))
        total_matches += matches
        total_wins += wins
        total_losses += losses
        total_tokens += tokens

        mode_label = f"{data.get('model', '?')} ({data.get('thinking_level', '?')})"
        if data.get("dry_run"):
            mode_label += " [dry]"
        table.add_row(
            str(data.get("session_id", summary_file.parent.name)),
            mode_label,
            str(data.get("status", "?")),
            str(matches),
            f"{wins}-{losses}",
            str(data.get("total_steps", 0)),
            f"{tokens:,}",
        )

    console.print(table)
    win_rate = f"{(total_wins / total_matches) * 100:.1f}%" if total_matches > 0 else "N/A"
    console.print(
        f"[bold]Totals:[/bold] {total_matches} matches | {total_wins}W-{total_losses}L "
        f"(Win rate: {win_rate}) | {total_tokens:,} total tokens"
    )


if __name__ == "__main__":
    app()

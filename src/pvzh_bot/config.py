"""Configuration models and loader for the PvZ Heroes Hydrogen bot."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator


ThinkingLevel = Literal["low", "medium", "high", "xhigh"]
ImageResolution = Literal["low", "medium", "high", "ultra_high"]
BackendType = Literal["adb", "window"]
PreferredSide = Literal["auto", "plants", "zombies"]


class ModelConfig(BaseModel):
    """Gemini 4 Hydrogen model and Interactions API settings."""

    name: str = "gemini-4-hydrogen"
    thinking_level: ThinkingLevel = "medium"
    image_resolution: ImageResolution = "high"
    temperature: Optional[float] = None
    max_output_tokens: int = Field(default=2048, ge=256, le=65536)
    store_interactions: bool = True
    max_context_turns: int = Field(default=14, ge=1, le=100)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_backoff_seconds: float = Field(default=2.0, ge=0.1, le=30.0)


class DeviceConfig(BaseModel):
    """Game capture and input backend configuration."""

    backend: BackendType = "adb"
    adb_path: Optional[str] = None
    adb_serial: Optional[str] = None
    adb_connect_address: Optional[str] = None
    package_name: str = "com.ea.gp.pvzheroes"
    auto_launch_game: bool = True
    window_title: str = "Plants vs. Zombies"


class GameplayConfig(BaseModel):
    """Ranked match loop timing and safety settings."""

    preferred_side: PreferredSide = "auto"
    max_matches: int = Field(default=0, ge=0)
    poll_interval_seconds: float = Field(default=2.5, ge=0.2, le=30.0)
    action_delay_seconds: float = Field(default=0.9, ge=0.1, le=10.0)
    default_drag_duration_ms: int = Field(default=550, ge=150, le=2500)
    stuck_frame_threshold: int = Field(default=8, ge=2, le=100)
    max_consecutive_errors: int = Field(default=10, ge=1, le=100)
    dry_run: bool = False


class VisionConfig(BaseModel):
    """Screenshot preprocessing and annotation settings."""

    max_image_dimension: int = Field(default=1280, ge=320, le=4096)
    jpeg_quality: int = Field(default=85, ge=30, le=100)
    overlay_grid: bool = True
    save_screenshots: bool = True


class LoggingConfig(BaseModel):
    """Session logging and output directory settings."""

    runs_dir: str = "runs"
    level: str = "INFO"

    @field_validator("level")
    @classmethod
    def _normalize_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if normalized not in valid:
            raise ValueError(f"Invalid log level '{value}'. Expected one of {sorted(valid)}.")
        return normalized


class BotConfig(BaseModel):
    """Top-level bot configuration."""

    model: ModelConfig = Field(default_factory=ModelConfig)
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    gameplay: GameplayConfig = Field(default_factory=GameplayConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def _parse_bool(raw: str) -> bool:
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean value from '{raw}'.")


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        elif value is not None:
            merged[key] = value
    return merged


def default_config_path() -> Path:
    """Return the default config/bot.yaml path relative to the workspace or CWD."""
    cwd_path = Path.cwd() / "config" / "bot.yaml"
    if cwd_path.exists():
        return cwd_path
    pkg_root = Path(__file__).resolve().parents[2]
    return pkg_root / "config" / "bot.yaml"


def resolve_api_key() -> Optional[str]:
    """Resolve the Gemini API key from environment variables (loading .env first)."""
    load_dotenv(override=False)
    for var_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(var_name, "").strip()
        if val and val != "your_gemini_api_key_here":
            return val
    return None


def _env_overrides() -> dict[str, Any]:
    overrides: dict[str, Any] = {
        "model": {},
        "device": {},
        "gameplay": {},
        "vision": {},
        "logging": {},
    }

    env_map: list[tuple[str, str, str, Any]] = [
        ("PVZH_MODEL_NAME", "model", "name", str),
        ("PVZH_THINKING_LEVEL", "model", "thinking_level", lambda v: v.strip().lower()),
        ("PVZH_IMAGE_RESOLUTION", "model", "image_resolution", lambda v: v.strip().lower()),
        ("PVZH_BACKEND", "device", "backend", lambda v: v.strip().lower()),
        ("PVZH_ADB_PATH", "device", "adb_path", str),
        ("PVZH_ADB_SERIAL", "device", "adb_serial", str),
        ("PVZH_ADB_CONNECT_ADDRESS", "device", "adb_connect_address", str),
        ("PVZH_WINDOW_TITLE", "device", "window_title", str),
        ("PVZH_AUTO_LAUNCH_GAME", "device", "auto_launch_game", _parse_bool),
        ("PVZH_PREFERRED_SIDE", "gameplay", "preferred_side", lambda v: v.strip().lower()),
        ("PVZH_MAX_MATCHES", "gameplay", "max_matches", int),
        ("PVZH_POLL_INTERVAL", "gameplay", "poll_interval_seconds", float),
        ("PVZH_DRY_RUN", "gameplay", "dry_run", _parse_bool),
        ("PVZH_OVERLAY_GRID", "vision", "overlay_grid", _parse_bool),
        ("PVZH_SAVE_SCREENSHOTS", "vision", "save_screenshots", _parse_bool),
        ("PVZH_RUNS_DIR", "logging", "runs_dir", str),
        ("PVZH_LOG_LEVEL", "logging", "level", str),
    ]

    for env_key, section, field_name, caster in env_map:
        raw = os.getenv(env_key)
        if raw is not None and raw.strip() != "":
            overrides[section][field_name] = caster(raw)

    return {section: values for section, values in overrides.items() if values}


def load_config(
    config_path: Optional[Path] = None,
    cli_overrides: Optional[dict[str, Any]] = None,
    *,
    load_env_file: bool = True,
) -> BotConfig:
    """Load BotConfig with precedence: defaults < YAML < .env/env vars < CLI overrides."""
    if load_env_file:
        load_dotenv(override=False)

    path = Path(config_path) if config_path is not None else default_config_path()
    yaml_data: dict[str, Any] = {}
    if path.exists():
        raw_text = path.read_text(encoding="utf-8")
        loaded = yaml.safe_load(raw_text)
        if isinstance(loaded, dict):
            yaml_data = loaded
    elif config_path is not None:
        raise FileNotFoundError(f"Configuration file not found: {path}")

    merged = _deep_merge(yaml_data, _env_overrides())
    if cli_overrides:
        merged = _deep_merge(merged, cli_overrides)

    return BotConfig.model_validate(merged)

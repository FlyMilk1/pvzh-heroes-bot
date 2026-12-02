"""Tests for configuration loading and override precedence."""

from __future__ import annotations

from pathlib import Path

import pytest

from pvzh_bot.config import load_config


def test_load_default_yaml_uses_hydrogen_medium() -> None:
    cfg = load_config(config_path=Path("config/bot.yaml"), load_env_file=False)
    assert cfg.model.name == "gemini-4-hydrogen"
    assert cfg.model.thinking_level == "medium"
    assert cfg.model.image_resolution == "high"
    assert cfg.device.backend == "adb"
    assert cfg.device.package_name == "com.ea.gp.pvzheroes"


def test_env_and_cli_override_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    yaml_file = tmp_path / "bot.yaml"
    yaml_file.write_text(
        "\n".join(
            [
                "model:",
                "  name: gemini-4-hydrogen",
                "  thinking_level: medium",
                "device:",
                "  backend: adb",
                "gameplay:",
                "  dry_run: false",
                "  max_matches: 3",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("PVZH_THINKING_LEVEL", "high")
    monkeypatch.setenv("PVZH_DRY_RUN", "true")
    monkeypatch.setenv("PVZH_BACKEND", "window")

    cfg_env = load_config(config_path=yaml_file, load_env_file=False)
    assert cfg_env.model.thinking_level == "high"
    assert cfg_env.gameplay.dry_run is True
    assert cfg_env.device.backend == "window"
    assert cfg_env.gameplay.max_matches == 3

    cfg_cli = load_config(
        config_path=yaml_file,
        cli_overrides={
            "model": {"thinking_level": "medium"},
            "gameplay": {"dry_run": False, "max_matches": 10},
        },
        load_env_file=False,
    )
    assert cfg_cli.model.thinking_level == "medium"
    assert cfg_cli.gameplay.dry_run is False
    assert cfg_cli.gameplay.max_matches == 10
    assert cfg_cli.device.backend == "window"


def test_missing_explicit_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(config_path=tmp_path / "does_not_exist.yaml", load_env_file=False)

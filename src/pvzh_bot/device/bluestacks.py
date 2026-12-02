"""BlueStacks 5 discovery, configuration parsing, and instance launching helpers."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


DEFAULT_BLUESTACKS_CONF_PATHS = (
    r"C:\ProgramData\BlueStacks_nxt\bluestacks.conf",
    r"D:\ProgramData\BlueStacks_nxt\bluestacks.conf",
)

DEFAULT_BLUESTACKS_PLAYER_PATHS = (
    r"C:\Program Files\BlueStacks_nxt\HD-Player.exe",
    r"D:\Program Files\BlueStacks_nxt\HD-Player.exe",
)

_CONF_LINE_RE = re.compile(r'^\s*([^=\s]+)\s*=\s*"?(.*?)"?\s*$')
_INSTANCE_PORT_RE = re.compile(r"^bst\.instance\.([^.]+)\.status\.adb_port$")
_INSTANCE_NAME_RE = re.compile(r"^bst\.instance\.([^.]+)\.display_name$")


@dataclass(frozen=True)
class BlueStacksInstance:
    """Discovered BlueStacks 5 instance metadata from bluestacks.conf."""

    name: str
    display_name: str
    adb_port: Optional[int] = None

    @property
    def adb_address(self) -> Optional[str]:
        if self.adb_port is None:
            return None
        return f"127.0.0.1:{self.adb_port}"


@dataclass(frozen=True)
class BlueStacksStatus:
    """Summary of local BlueStacks 5 installation and ADB readiness."""

    installed: bool
    player_path: Optional[str]
    conf_path: Optional[str]
    adb_enabled: Optional[bool]
    instances: tuple[BlueStacksInstance, ...]

    def preferred_adb_address(self, instance_name: Optional[str] = None) -> Optional[str]:
        if instance_name:
            for inst in self.instances:
                if inst.name == instance_name or inst.display_name == instance_name:
                    return inst.adb_address
        for inst in self.instances:
            if inst.adb_address:
                return inst.adb_address
        return "127.0.0.1:5555" if self.installed else None


def find_bluestacks_player(configured_path: Optional[str] = None) -> Optional[str]:
    """Locate HD-Player.exe for BlueStacks 5."""
    if configured_path:
        candidate = Path(configured_path).expanduser()
        if candidate.is_file():
            return str(candidate)
    for path_str in DEFAULT_BLUESTACKS_PLAYER_PATHS:
        if os.path.isfile(path_str):
            return path_str
    return None


def find_bluestacks_conf(configured_path: Optional[str] = None) -> Optional[Path]:
    """Locate bluestacks.conf on Windows."""
    if configured_path:
        candidate = Path(configured_path).expanduser()
        if candidate.is_file():
            return candidate
    for path_str in DEFAULT_BLUESTACKS_CONF_PATHS:
        candidate = Path(path_str)
        if candidate.is_file():
            return candidate
    return None


def parse_bluestacks_conf(conf_text: str) -> tuple[Optional[bool], tuple[BlueStacksInstance, ...]]:
    """Parse `bluestacks.conf` for `bst.feature.adb_access` and instance ADB ports."""
    adb_enabled: Optional[bool] = None
    ports: dict[str, int] = {}
    display_names: dict[str, str] = {}

    for raw_line in conf_text.splitlines():
        match = _CONF_LINE_RE.match(raw_line)
        if not match:
            continue
        key, value = match.group(1), match.group(2)
        if key == "bst.feature.adb_access":
            adb_enabled = value.strip() == "1"
            continue

        port_match = _INSTANCE_PORT_RE.match(key)
        if port_match:
            inst_name = port_match.group(1)
            try:
                port = int(value)
                if port > 0:
                    ports[inst_name] = port
            except ValueError:
                pass
            continue

        name_match = _INSTANCE_NAME_RE.match(key)
        if name_match:
            display_names[name_match.group(1)] = value

    all_names = sorted(set(ports.keys()) | set(display_names.keys()))
    instances = tuple(
        BlueStacksInstance(
            name=name,
            display_name=display_names.get(name, name),
            adb_port=ports.get(name),
        )
        for name in all_names
    )
    return adb_enabled, instances


def inspect_bluestacks(
    *,
    player_path: Optional[str] = None,
    conf_path: Optional[str] = None,
) -> BlueStacksStatus:
    """Inspect local BlueStacks 5 installation and ADB settings."""
    resolved_player = find_bluestacks_player(player_path)
    resolved_conf = find_bluestacks_conf(conf_path)
    adb_enabled: Optional[bool] = None
    instances: tuple[BlueStacksInstance, ...] = ()

    if resolved_conf is not None:
        try:
            text = resolved_conf.read_text(encoding="utf-8", errors="replace")
            adb_enabled, instances = parse_bluestacks_conf(text)
        except OSError:
            pass

    return BlueStacksStatus(
        installed=resolved_player is not None or resolved_conf is not None,
        player_path=resolved_player,
        conf_path=str(resolved_conf) if resolved_conf is not None else None,
        adb_enabled=adb_enabled,
        instances=instances,
    )


def launch_bluestacks(
    *,
    instance_name: Optional[str] = None,
    player_path: Optional[str] = None,
) -> str:
    """Start BlueStacks 5 (`HD-Player.exe`) in the background and return the launched command."""
    exe = find_bluestacks_player(player_path)
    if not exe:
        raise FileNotFoundError(
            "Could not find BlueStacks 5 (HD-Player.exe). Install BlueStacks 5 first."
        )
    cmd = [exe]
    if instance_name:
        cmd.extend(["--instance", instance_name])
    subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return " ".join(cmd)

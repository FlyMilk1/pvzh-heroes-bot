"""Tests for BlueStacks 5 discovery, ADB auto-connect, and direct CLI controls."""

from __future__ import annotations

import io
import subprocess
from typing import Any

import pytest
from PIL import Image
from typer.testing import CliRunner

from pvzh_bot.cli import app
from pvzh_bot.config import DeviceConfig
from pvzh_bot.device.adb import AdbDeviceController
from pvzh_bot.device.base import DeviceError, DeviceInfo
from pvzh_bot.device.bluestacks import BlueStacksInstance, BlueStacksStatus, parse_bluestacks_conf


def test_parse_bluestacks_conf_extracts_adb_flag_and_instances() -> None:
    sample_conf = """
bst.feature.adb_access="1"
bst.instance.Pie64.display_name="Pie 64-bit"
bst.instance.Pie64.status.adb_port="5555"
bst.instance.Nougat32.display_name="Nougat 32-bit"
bst.instance.Nougat32.status.adb_port="5565"
"""
    adb_enabled, instances = parse_bluestacks_conf(sample_conf)
    assert adb_enabled is True
    assert len(instances) == 2
    assert instances[0] == BlueStacksInstance(name="Nougat32", display_name="Nougat 32-bit", adb_port=5565)
    assert instances[1] == BlueStacksInstance(name="Pie64", display_name="Pie 64-bit", adb_port=5555)
    assert instances[1].adb_address == "127.0.0.1:5555"


def test_adb_connect_auto_connects_to_bluestacks_when_no_device_listed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (1280, 720), color=(20, 40, 60)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    connected = {"done": False}
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[Any]:
        recorded_cmds.append(cmd)
        if "connect" in cmd and "127.0.0.1:5555" in cmd:
            connected["done"] = True
            return subprocess.CompletedProcess(cmd, 0, stdout="connected to 127.0.0.1:5555", stderr="")
        if "devices" in cmd:
            stdout = (
                "List of devices attached\n127.0.0.1:5555 device model:BlueStacks\n"
                if connected["done"]
                else "List of devices attached\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
        if "screencap" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=png_bytes, stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        "pvzh_bot.device.adb.inspect_bluestacks",
        lambda: BlueStacksStatus(
            installed=True,
            player_path=r"C:\Program Files\BlueStacks_nxt\HD-Player.exe",
            conf_path=r"C:\ProgramData\BlueStacks_nxt\bluestacks.conf",
            adb_enabled=True,
            instances=(BlueStacksInstance(name="Pie64", display_name="Pie 64-bit", adb_port=5555),),
        ),
    )

    ctrl = AdbDeviceController(DeviceConfig(backend="adb", adb_path="adb"))
    ctrl.adb_path = "adb"
    info = ctrl.connect()

    assert info.identifier == "127.0.0.1:5555"
    assert ["adb", "connect", "127.0.0.1:5555"] in recorded_cmds


def test_adb_connect_reports_disabled_bluestacks_adb(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[Any]:
        return subprocess.CompletedProcess(cmd, 0, stdout="List of devices attached\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        "pvzh_bot.device.adb.inspect_bluestacks",
        lambda: BlueStacksStatus(
            installed=True,
            player_path=r"C:\Program Files\BlueStacks_nxt\HD-Player.exe",
            conf_path=r"C:\ProgramData\BlueStacks_nxt\bluestacks.conf",
            adb_enabled=False,
            instances=(BlueStacksInstance(name="Pie64", display_name="Pie 64-bit", adb_port=5555),),
        ),
    )

    ctrl = AdbDeviceController(DeviceConfig(backend="adb", adb_path="adb"))
    ctrl.adb_path = "adb"

    with pytest.raises(DeviceError, match="ADB access is disabled"):
        ctrl.connect()


def test_cli_tap_drag_and_back_convert_normalized_coords(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, ...]] = []

    class FakeDevice:
        def connect(self) -> DeviceInfo:
            return DeviceInfo(backend="adb", identifier="127.0.0.1:5555", width=1600, height=900)

        def tap(self, x: int, y: int) -> None:
            calls.append(("tap", x, y))

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 550) -> None:
            calls.append(("drag", x1, y1, x2, y2, duration_ms))

        def press_back(self) -> None:
            calls.append(("back",))

    monkeypatch.setattr("pvzh_bot.cli.create_device", lambda _cfg: FakeDevice())
    runner = CliRunner()

    res_tap = runner.invoke(app, ["tap", "500", "500"])
    assert res_tap.exit_code == 0

    res_drag = runner.invoke(app, ["drag", "250", "900", "500", "500", "--duration-ms", "600"])
    assert res_drag.exit_code == 0

    res_back = runner.invoke(app, ["back"])
    assert res_back.exit_code == 0

    assert calls == [
        ("tap", 800, 450),
        ("drag", 400, 809, 800, 450, 600),
        ("back",),
    ]

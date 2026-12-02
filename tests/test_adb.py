"""Tests for ADB parsing, device selection, and command formatting."""

from __future__ import annotations

import io
import subprocess
from typing import Any

import pytest
from PIL import Image

from pvzh_bot.config import DeviceConfig
from pvzh_bot.device.adb import (
    AdbDeviceController,
    TouchScreenDevice,
    parse_adb_devices,
    parse_touch_screen_device,
)
from pvzh_bot.device.base import DeviceError


def test_parse_adb_devices_handles_multiple_states() -> None:
    sample = """\
* daemon not running; starting now at tcp:5037
* daemon started successfully
List of devices attached
127.0.0.1:5555         device product:OnePlus model:OnePlus_8 device:OnePlus8 transport_id:1
emulator-5554          offline transport_id:2
R58M123456A            unauthorized usb:1-2 transport_id:3
"""
    entries = parse_adb_devices(sample)
    assert len(entries) == 3
    assert entries[0].serial == "127.0.0.1:5555"
    assert entries[0].state == "device"
    assert entries[1].state == "offline"
    assert entries[2].state == "unauthorized"


def test_adb_connect_capture_and_input_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (1280, 720), color=(100, 150, 200)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        recorded_cmds.append(cmd)
        if "devices" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="List of devices attached\n127.0.0.1:5555 device model:Pixel\n", stderr=""
            )
        if "screencap" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=png_bytes, stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    cfg = DeviceConfig(backend="adb", adb_path="adb")
    ctrl = AdbDeviceController(cfg)
    ctrl.adb_path = "adb"

    info = ctrl.connect()
    assert info.identifier == "127.0.0.1:5555"
    assert (info.width, info.height) == (1280, 720)

    ctrl.tap(640, 360)
    ctrl.drag(400, 650, 640, 360, duration_ms=550)
    ctrl.press_back()

    assert ["adb", "-s", "127.0.0.1:5555", "shell", "input", "tap", "640", "360"] in recorded_cmds
    assert ["adb", "-s", "127.0.0.1:5555", "shell", "input", "draganddrop", "400", "650", "640", "360", "600"] in recorded_cmds
    assert ["adb", "-s", "127.0.0.1:5555", "shell", "input", "keyevent", "4"] in recorded_cmds


def test_touch_screen_device_bluestacks_orientation_and_script() -> None:
    sample_dumpsys = """
    6: BlueStacks Virtual Touch
      Classes: 0x00000014
      Path: /dev/input/event4
  Device 6: BlueStacks Virtual Touch
    Touch Input Mapper (mode - direct):
      Parameters:
        DeviceType: touchScreen
      Raw Touch Axes:
        X: min=0, max=32767, flat=0, fuzz=0, resolution=0
        Y: min=0, max=32767, flat=0, fuzz=0, resolution=0
      Viewport: displayId=0, orientation=1, logicalFrame=[0, 0, 720, 1280], physicalFrame=[0, 0, 720, 1280], deviceSize=[720, 1280]
      SurfaceWidth: 1280px
      SurfaceHeight: 720px
      SurfaceOrientation: 1
"""
    dev = parse_touch_screen_device(sample_dumpsys, arch="x86_64")
    assert dev is not None
    assert dev.path == "/dev/input/event4"
    assert dev.surface_orientation == 1
    assert dev.is_64bit is True

    # Center (360, 640) maps near (16371, 16384)
    rx, ry = dev.logical_to_raw(360, 640)
    assert 16300 <= rx <= 16450
    assert 16300 <= ry <= 16450

    # Bottom-left (0, 1279) maps to (0, 0) in ROTATION_90
    assert dev.logical_to_raw(0, 1279) == (0, 0)

    script = dev.build_drag_shell_script(360, 1150, 360, 600, duration_ms=650)
    assert "base64 -d > /dev/input/event4" in script
    assert "sleep 0.180" in script
    assert "sleep 0.220" in script


def test_adb_drag_falls_back_to_swipe_when_draganddrop_prints_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[Any]:
        recorded_cmds.append(cmd)
        if "draganddrop" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="Error: Unknown command: draganddrop", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    ctrl = AdbDeviceController(DeviceConfig(backend="adb", adb_path="adb"))
    ctrl.adb_path = "adb"
    ctrl.serial = "127.0.0.1:5555"

    ctrl.drag(100, 200, 300, 400, duration_ms=600)
    assert ["adb", "-s", "127.0.0.1:5555", "shell", "input", "swipe", "100", "200", "300", "400", "600"] in recorded_cmds


def test_adb_connect_raises_when_multiple_devices_and_no_serial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[Any]:
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="List of devices attached\n127.0.0.1:5555 device\nemulator-5554 device\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    ctrl = AdbDeviceController(DeviceConfig(backend="adb"))
    ctrl.adb_path = "adb"

    with pytest.raises(DeviceError, match="Multiple ADB devices"):
        ctrl.connect()

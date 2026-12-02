"""Android ADB controller for phones and Android emulators (BlueStacks, LDPlayer, Nox, etc.)."""

from __future__ import annotations

import base64
import glob
import io
import logging
import os
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from pvzh_bot.config import DeviceConfig
from pvzh_bot.device.base import DeviceController, DeviceError, DeviceInfo
from pvzh_bot.device.bluestacks import BlueStacksStatus, inspect_bluestacks


logger = logging.getLogger(__name__)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class AdbDeviceEntry:
    """Single row parsed from `adb devices -l`."""

    serial: str
    state: str
    details: str = ""


# Linux input_event constants for direct multi-touch injection (/dev/input/eventX)
_EV_SYN = 0
_EV_KEY = 1
_EV_ABS = 3
_SYN_REPORT = 0
_BTN_TOUCH = 330
_ABS_MT_SLOT = 47
_ABS_MT_POSITION_X = 53
_ABS_MT_POSITION_Y = 54
_ABS_MT_TRACKING_ID = 57


@dataclass(frozen=True)
class TouchScreenDevice:
    """Discovered Linux multi-touch screen device from `dumpsys input`."""

    path: str
    max_raw_x: int
    max_raw_y: int
    logical_width: int
    logical_height: int
    surface_orientation: int = 0
    is_64bit: bool = True

    def logical_to_raw(self, px: int, py: int) -> tuple[int, int]:
        """Convert Android logical display pixels to raw touchscreen coordinates."""
        w = max(1, self.logical_width)
        h = max(1, self.logical_height)
        cx = max(0.0, min(float(w - 1), float(px)))
        cy = max(0.0, min(float(h - 1), float(py)))

        if self.surface_orientation == 1:  # ROTATION_90
            raw_x = round(((h - 1 - cy) / float(h)) * self.max_raw_x)
            raw_y = round((cx / float(w)) * self.max_raw_y)
        elif self.surface_orientation == 2:  # ROTATION_180
            raw_x = round(((w - 1 - cx) / float(w)) * self.max_raw_x)
            raw_y = round(((h - 1 - cy) / float(h)) * self.max_raw_y)
        elif self.surface_orientation == 3:  # ROTATION_270
            raw_x = round((cy / float(h)) * self.max_raw_x)
            raw_y = round(((w - 1 - cx) / float(w)) * self.max_raw_y)
        else:  # ROTATION_0
            raw_x = round((cx / float(w)) * self.max_raw_x)
            raw_y = round((cy / float(h)) * self.max_raw_y)

        return (
            max(0, min(self.max_raw_x, int(raw_x))),
            max(0, min(self.max_raw_y, int(raw_y))),
        )

    def encode_events(self, events: list[tuple[int, int, int]]) -> bytes:
        fmt = "<qqHHi" if self.is_64bit else "<llHHi"
        return b"".join(struct.pack(fmt, 0, 0, ev_type, ev_code, ev_val) for ev_type, ev_code, ev_val in events)

    def _chunk_cmd(self, events: list[tuple[int, int, int]]) -> str:
        b64 = base64.b64encode(self.encode_events(events)).decode("ascii")
        return f"echo {b64} | base64 -d > {self.path}"

    def build_drag_shell_script(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 650,
    ) -> str:
        """Build a 4-phase (down+grab -> cubic move -> hover settle -> release) shell script."""
        rx1, ry1 = self.logical_to_raw(x1, y1)
        rx2, ry2 = self.logical_to_raw(x2, y2)

        cmds: list[str] = []
        # Phase 1: Finger down and brief grab-hold so Unity registers card pickup
        cmds.append(
            self._chunk_cmd(
                [
                    (_EV_ABS, _ABS_MT_SLOT, 0),
                    (_EV_ABS, _ABS_MT_TRACKING_ID, 1),
                    (_EV_KEY, _BTN_TOUCH, 1),
                    (_EV_ABS, _ABS_MT_POSITION_X, rx1),
                    (_EV_ABS, _ABS_MT_POSITION_Y, ry1),
                    (_EV_SYN, _SYN_REPORT, 0),
                ]
            )
        )
        cmds.append("sleep 0.180")

        # Phase 2: 14 cubic ease-out move steps
        steps = 14
        move_total_s = max(0.28, (max(250, int(duration_ms)) - 280) / 1000.0)
        step_sleep = max(0.018, move_total_s / steps)
        for i in range(1, steps + 1):
            t = i / float(steps)
            eased = 1.0 - (1.0 - t) ** 3
            ix = round(rx1 + (rx2 - rx1) * eased)
            iy = round(ry1 + (ry2 - ry1) * eased)
            cmds.append(
                self._chunk_cmd(
                    [
                        (_EV_ABS, _ABS_MT_POSITION_X, ix),
                        (_EV_ABS, _ABS_MT_POSITION_Y, iy),
                        (_EV_SYN, _SYN_REPORT, 0),
                    ]
                )
            )
            cmds.append(f"sleep {step_sleep:.3f}")

        # Phase 3: Stationary hover at target (1-raw-unit micro-settle + 220ms hold)
        settle_x = max(0, min(self.max_raw_x, rx2 + (1 if rx2 < self.max_raw_x else -1)))
        cmds.append(
            self._chunk_cmd(
                [
                    (_EV_ABS, _ABS_MT_POSITION_X, settle_x),
                    (_EV_ABS, _ABS_MT_POSITION_Y, ry2),
                    (_EV_SYN, _SYN_REPORT, 0),
                ]
            )
        )
        cmds.append(
            self._chunk_cmd(
                [
                    (_EV_ABS, _ABS_MT_POSITION_X, rx2),
                    (_EV_ABS, _ABS_MT_POSITION_Y, ry2),
                    (_EV_SYN, _SYN_REPORT, 0),
                ]
            )
        )
        cmds.append("sleep 0.220")

        # Phase 4: Finger release
        cmds.append(
            self._chunk_cmd(
                [
                    (_EV_ABS, _ABS_MT_TRACKING_ID, -1),
                    (_EV_KEY, _BTN_TOUCH, 0),
                    (_EV_SYN, _SYN_REPORT, 0),
                ]
            )
        )
        return " && ".join(cmds)

    def build_hold_shell_script(self, x: int, y: int, duration_ms: int = 350) -> str:
        rx, ry = self.logical_to_raw(x, y)
        hold_s = max(0.10, duration_ms / 1000.0)
        down = self._chunk_cmd(
            [
                (_EV_ABS, _ABS_MT_SLOT, 0),
                (_EV_ABS, _ABS_MT_TRACKING_ID, 2),
                (_EV_KEY, _BTN_TOUCH, 1),
                (_EV_ABS, _ABS_MT_POSITION_X, rx),
                (_EV_ABS, _ABS_MT_POSITION_Y, ry),
                (_EV_SYN, _SYN_REPORT, 0),
            ]
        )
        up = self._chunk_cmd(
            [
                (_EV_ABS, _ABS_MT_TRACKING_ID, -1),
                (_EV_KEY, _BTN_TOUCH, 0),
                (_EV_SYN, _SYN_REPORT, 0),
            ]
        )
        return f"{down} && sleep {hold_s:.3f} && {up}"


def parse_touch_screen_device(
    dumpsys_output: str,
    *,
    arch: str = "x86_64",
    fallback_width: int = 720,
    fallback_height: int = 1280,
) -> Optional[TouchScreenDevice]:
    """Parse touchscreen path, axes, logical frame, and orientation from `dumpsys input`."""
    is_64bit = any(token in arch.lower() for token in ("64", "x86_64", "aarch64"))

    # Find device Path mappings from Event Hub State (e.g. `Path: /dev/input/event4`)
    path_matches = re.findall(r"^\s*\d+:\s*(.+?)\n(?:.*\n){0,4}?\s*Path:\s*(/dev/input/event\d+)", dumpsys_output, flags=re.MULTILINE)
    device_paths = {name.strip(): path.strip() for name, path in path_matches}

    # Find Touch Input Mapper sections in Input Reader State
    block_pattern = re.compile(
        r"Device\s+\d+:\s*(.+?)\n(.*?)(?=\n\s*Device\s+-?\d+:|\n\s*Configuration:|\Z)",
        flags=re.DOTALL,
    )
    for dev_name, body in block_pattern.findall(dumpsys_output):
        if "DeviceType: touchScreen" not in body and "Touch Input Mapper" not in body:
            continue
        dev_path = device_paths.get(dev_name.strip())
        if not dev_path:
            # Try inline path or fallback if only one touch event path appeared
            inline = re.search(r"Path:\s*(/dev/input/event\d+)", body)
            if inline:
                dev_path = inline.group(1)
            elif len(device_paths) == 1:
                dev_path = next(iter(device_paths.values()))
        if not dev_path:
            continue

        x_match = re.search(r"Raw Touch Axes:.*?X:\s*min=\d+,\s*max=(\d+)", body, flags=re.DOTALL)
        y_match = re.search(r"Raw Touch Axes:.*?Y:\s*min=\d+,\s*max=(\d+)", body, flags=re.DOTALL)
        max_raw_x = int(x_match.group(1)) if x_match else 32767
        max_raw_y = int(y_match.group(1)) if y_match else 32767

        vp_match = re.search(
            r"Viewport:.*?orientation=(\d+),\s*logicalFrame=\[\d+,\s*\d+,\s*(\d+),\s*(\d+)\]",
            body,
        )
        surf_orient_match = re.search(r"SurfaceOrientation:\s*(\d+)", body)

        if vp_match:
            orientation = int(surf_orient_match.group(1)) if surf_orient_match else int(vp_match.group(1))
            logical_w = int(vp_match.group(2))
            logical_h = int(vp_match.group(3))
        else:
            orientation = int(surf_orient_match.group(1)) if surf_orient_match else 0
            logical_w = fallback_width
            logical_h = fallback_height

        return TouchScreenDevice(
            path=dev_path,
            max_raw_x=max_raw_x,
            max_raw_y=max_raw_y,
            logical_width=logical_w,
            logical_height=logical_h,
            surface_orientation=orientation,
            is_64bit=is_64bit,
        )

    return None


def discover_adb_path(configured_path: Optional[str] = None) -> Optional[str]:
    """Locate adb.exe across explicit config, PATH, Android SDK, Unity SDK, and emulators."""
    if configured_path:
        candidate = Path(configured_path).expanduser()
        if candidate.is_file():
            return str(candidate)
        found_in_path = shutil.which(configured_path)
        if found_in_path:
            return found_in_path
        return None

    in_path = shutil.which("adb")
    if in_path:
        return in_path

    env_roots = [
        os.getenv("ANDROID_HOME"),
        os.getenv("ANDROID_SDK_ROOT"),
        os.path.join(os.getenv("LOCALAPPDATA", ""), "Android", "Sdk"),
    ]
    explicit_candidates: list[str] = []
    for root in env_roots:
        if root:
            explicit_candidates.append(
                os.path.join(root, "platform-tools", "adb.exe" if os.name == "nt" else "adb")
            )

    if os.name == "nt":
        explicit_candidates.extend(
            [
                r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe",
                r"C:\Program Files\BlueStacks\HD-Adb.exe",
                r"C:\LDPlayer\LDPlayer9\adb.exe",
                r"C:\LDPlayer\LDPlayer4.0\adb.exe",
                r"D:\LDPlayer\LDPlayer9\adb.exe",
                r"C:\Program Files\Nox\bin\nox_adb.exe",
                r"C:\Program Files (x86)\Nox\bin\nox_adb.exe",
                r"C:\Program Files\Netease\MuMuPlayerGlobal-12.0\shell\adb.exe",
            ]
        )

        glob_patterns = [
            r"D:\User\Documents\Editor\*\Editor\Data\PlaybackEngines\AndroidPlayer\SDK\platform-tools\adb.exe",
            r"C:\Program Files\Unity\Hub\Editor\*\Editor\Data\PlaybackEngines\AndroidPlayer\SDK\platform-tools\adb.exe",
            r"C:\Users\*\AppData\Local\Android\Sdk\platform-tools\adb.exe",
        ]
        for pattern in glob_patterns:
            matches = sorted(glob.glob(pattern), reverse=True)
            explicit_candidates.extend(matches)

    for candidate_str in explicit_candidates:
        if candidate_str and os.path.isfile(candidate_str):
            return candidate_str

    return None


def parse_adb_devices(output: str) -> list[AdbDeviceEntry]:
    """Parse stdout from `adb devices -l` into structured entries."""
    entries: list[AdbDeviceEntry] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("List of devices") or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        serial = parts[0]
        state = parts[1]
        details = " ".join(parts[2:]) if len(parts) > 2 else ""
        entries.append(AdbDeviceEntry(serial=serial, state=state, details=details))
    return entries


class AdbDeviceController(DeviceController):
    """Controls an Android device or emulator running PvZ Heroes via ADB."""

    def __init__(self, config: DeviceConfig) -> None:
        self.config = config
        self.adb_path: Optional[str] = discover_adb_path(config.adb_path)
        self.serial: Optional[str] = config.adb_serial
        self.device_info: Optional[DeviceInfo] = None
        self.touch_device: Optional[TouchScreenDevice] = None
        self._touch_helper_ready: Optional[bool] = None

    def _require_adb(self) -> str:
        if not self.adb_path:
            self.adb_path = discover_adb_path(self.config.adb_path)
        if not self.adb_path:
            raise DeviceError(
                "Could not locate adb.exe. Install Android Platform-Tools or set "
                "`device.adb_path` in config/bot.yaml (or PVZH_ADB_PATH in .env)."
            )
        return self.adb_path

    def _run_adb(
        self,
        args: list[str],
        *,
        include_serial: bool = True,
        binary: bool = False,
        timeout: float = 20.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[Any]:
        adb_bin = self._require_adb()
        cmd = [adb_bin]
        if include_serial and self.serial:
            cmd.extend(["-s", self.serial])
        cmd.extend(args)

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=not binary,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise DeviceError(f"ADB command timed out after {timeout}s: {' '.join(cmd)}") from exc
        except OSError as exc:
            raise DeviceError(f"Failed to launch ADB ({adb_bin}): {exc}") from exc

        if check and proc.returncode != 0:
            stderr_text = (
                proc.stderr.decode("utf-8", errors="replace")
                if binary and isinstance(proc.stderr, (bytes, bytearray))
                else str(proc.stderr)
            )
            raise DeviceError(
                f"ADB command failed (exit {proc.returncode}): {' '.join(cmd)}\n{stderr_text.strip()}"
            )
        return proc

    def list_devices(self) -> list[AdbDeviceEntry]:
        """List all ADB devices currently visible to the ADB server."""
        proc = self._run_adb(["devices", "-l"], include_serial=False, timeout=15.0)
        return parse_adb_devices(str(proc.stdout))

    def _auto_connect_bluestacks(self) -> tuple[BlueStacksStatus, list[str]]:
        """Inspect BlueStacks 5 and attempt `adb connect` for any configured ADB ports."""
        status = inspect_bluestacks()
        tried: list[str] = []
        if not status.installed or status.adb_enabled is False:
            return status, tried

        targets: list[str] = []
        for inst in status.instances:
            if inst.adb_address and inst.adb_address not in targets:
                targets.append(inst.adb_address)
        if not targets:
            targets.append("127.0.0.1:5555")

        for addr in targets:
            tried.append(addr)
            logger.info("Trying BlueStacks ADB auto-connect at %s...", addr)
            self._run_adb(
                ["connect", addr],
                include_serial=False,
                timeout=8.0,
                check=False,
            )
        return status, tried

    def connect(self) -> DeviceInfo:
        """Connect to the configured ADB target (or auto-select the single online device)."""
        self._require_adb()

        if self.config.adb_connect_address:
            logger.info("Connecting ADB to %s...", self.config.adb_connect_address)
            self._run_adb(
                ["connect", self.config.adb_connect_address],
                include_serial=False,
                timeout=15.0,
                check=False,
            )

        devices = self.list_devices()
        online = [d for d in devices if d.state == "device"]

        bs_status: Optional[BlueStacksStatus] = None
        if not online and not self.config.adb_connect_address:
            bs_status, tried = self._auto_connect_bluestacks()
            if tried:
                devices = self.list_devices()
                online = [d for d in devices if d.state == "device"]

        if self.serial:
            matched = [d for d in online if d.serial == self.serial]
            if not matched:
                available = ", ".join(f"{d.serial} ({d.state})" for d in devices) or "none"
                raise DeviceError(
                    f"Configured ADB device '{self.serial}' is not online. Available: {available}"
                )
            selected = matched[0]
        else:
            if not online:
                if bs_status and bs_status.installed and bs_status.adb_enabled is False:
                    raise DeviceError(
                        "BlueStacks 5 is installed, but ADB access is disabled. "
                        "Open BlueStacks Settings -> Advanced -> enable 'Android Debug Bridge (ADB)'."
                    )
                if devices:
                    states = ", ".join(f"{d.serial}={d.state}" for d in devices)
                    raise DeviceError(
                        f"ADB devices found but none are authorized/online ({states}). "
                        "Unlock your phone and accept USB debugging, or enable ADB in BlueStacks."
                    )
                raise DeviceError(
                    "No ADB devices detected. Start BlueStacks 5 (with ADB enabled in Settings -> Advanced) "
                    "or connect an Android device via USB."
                )
            if len(online) > 1:
                serials_set = {d.serial for d in online}
                if serials_set == {"127.0.0.1:5555", "emulator-5554"}:
                    selected = next(d for d in online if d.serial == "emulator-5554")
                    self.serial = selected.serial
                else:
                    serials = ", ".join(d.serial for d in online)
                    raise DeviceError(
                        f"Multiple ADB devices online ({serials}). Specify `device.adb_serial` "
                        "in config/bot.yaml or pass `--serial <id>`."
                    )
            else:
                selected = online[0]
                self.serial = selected.serial

        screenshot = self.capture_screen()
        self.device_info = DeviceInfo(
            backend="adb",
            identifier=selected.serial,
            width=screenshot.width,
            height=screenshot.height,
            details=selected.details,
        )
        self.touch_device = self._discover_touch_device(screenshot.width, screenshot.height)
        return self.device_info

    def _discover_touch_device(self, width: int, height: int) -> Optional[TouchScreenDevice]:
        try:
            proc = self._run_adb(["shell", "uname -m && dumpsys input"], timeout=10.0, check=False)
            if proc.returncode != 0 or not proc.stdout:
                return None
            lines = str(proc.stdout).splitlines()
            arch = lines[0].strip() if lines else "x86_64"
            body = "\n".join(lines[1:])
            dev = parse_touch_screen_device(
                body,
                arch=arch,
                fallback_width=width,
                fallback_height=height,
            )
            if dev is not None:
                logger.info(
                    "Discovered touch input %s (raw=%dx%d, logical=%dx%d, orient=%d, 64bit=%s)",
                    dev.path,
                    dev.max_raw_x,
                    dev.max_raw_y,
                    dev.logical_width,
                    dev.logical_height,
                    dev.surface_orientation,
                    dev.is_64bit,
                )
            return dev
        except Exception as exc:
            logger.debug("Touch device discovery skipped: %s", exc)
            return None

    def _decode_png(self, raw_bytes: bytes) -> Image.Image:
        if not raw_bytes:
            raise DeviceError("ADB returned empty screenshot payload.")
        idx = raw_bytes.find(PNG_SIGNATURE)
        if idx > 0:
            raw_bytes = raw_bytes[idx:]
        if not raw_bytes.startswith(PNG_SIGNATURE):
            # Some older Windows ADB builds translate LF -> CRLF in shell streams.
            fixed = raw_bytes.replace(b"\r\n", b"\n")
            if fixed.startswith(PNG_SIGNATURE):
                raw_bytes = fixed
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                return img.convert("RGB")
        except Exception as exc:
            raise DeviceError(f"Failed to decode PNG screenshot from ADB: {exc}") from exc

    def capture_screen(self) -> Image.Image:
        """Capture current screen via `adb exec-out screencap -p` with file-pull fallback."""
        proc = self._run_adb(["exec-out", "screencap", "-p"], binary=True, timeout=15.0, check=False)
        if proc.returncode == 0 and proc.stdout:
            try:
                return self._decode_png(bytes(proc.stdout))
            except DeviceError:
                logger.debug("exec-out screencap decode failed; falling back to temp file pull.")

        remote_path = "/data/local/tmp/pvzh_bot_frame.png"
        self._run_adb(["shell", "screencap", "-p", remote_path], timeout=15.0)
        cat_proc = self._run_adb(["exec-out", "cat", remote_path], binary=True, timeout=15.0)
        return self._decode_png(bytes(cat_proc.stdout))

    def tap(self, x: int, y: int) -> None:
        self._run_adb(["shell", "input", "tap", str(int(x)), str(int(y))], timeout=10.0)

    def _ensure_touch_helper_pushed(self) -> bool:
        """Push bundled PvzhTouch DEX jar to /data/local/tmp/pvzh_touch.jar on real ADB devices."""
        if self._touch_helper_ready is not None:
            return self._touch_helper_ready
        jar_path = Path(__file__).resolve().parent / "assets" / "pvzh_touch.jar"
        if not self.adb_path or not os.path.isfile(self.adb_path) or not jar_path.is_file():
            self._touch_helper_ready = False
            return False

        remote_jar = "/data/local/tmp/pvzh_touch.jar"
        push_proc = self._run_adb(["push", str(jar_path), remote_jar], timeout=15.0, check=False)
        if push_proc.returncode != 0:
            self._touch_helper_ready = False
            return False

        ls_proc = self._run_adb(["shell", f"ls {remote_jar}"], timeout=8.0, check=False)
        self._touch_helper_ready = ls_proc.returncode == 0 and "pvzh_touch.jar" in str(ls_proc.stdout or "")
        return self._touch_helper_ready

    def tap_and_hold(self, x: int, y: int, duration_ms: int = 350) -> None:
        """Press and hold at (x, y) to inspect cards or trigger tooltips."""
        px, py = int(x), int(y)
        if self._ensure_touch_helper_pushed():
            cmd = f"CLASSPATH=/data/local/tmp/pvzh_touch.jar app_process /system/bin PvzhTouch hold {px} {py} {max(100, int(duration_ms))}"
            proc = self._run_adb(["shell", cmd], timeout=12.0, check=False)
            combined = f"{proc.stdout or ''}{proc.stderr or ''}"
            if proc.returncode == 0 and "Exception" not in combined and "Aborted" not in combined:
                return
            self._touch_helper_ready = False
        if self.touch_device is not None:
            script = self.touch_device.build_hold_shell_script(px, py, duration_ms=duration_ms)
            proc = self._run_adb(["shell", script], timeout=12.0, check=False)
            if proc.returncode == 0:
                return
        self._run_adb(
            ["shell", "input", "swipe", str(px), str(py), str(px), str(py), str(max(200, int(duration_ms)))],
            timeout=10.0,
        )

    def _input_command_ok(self, proc: subprocess.CompletedProcess[Any]) -> bool:
        if proc.returncode != 0:
            return False
        combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
        return "Error:" not in combined and "Unknown command" not in combined

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 650,
    ) -> None:
        """Drag from (x1, y1) to (x2, y2) via 60fps InputManager PvzhTouch with fallbacks."""
        sx, sy, ex, ey = int(x1), int(y1), int(x2), int(y2)
        dur = max(450, int(duration_ms))
        if self._ensure_touch_helper_pushed():
            cmd = f"CLASSPATH=/data/local/tmp/pvzh_touch.jar app_process /system/bin PvzhTouch drag {sx} {sy} {ex} {ey} {dur}"
            proc = self._run_adb(["shell", cmd], timeout=15.0, check=False)
            combined = f"{proc.stdout or ''}{proc.stderr or ''}"
            if proc.returncode == 0 and "Exception" not in combined and "Aborted" not in combined:
                return
            self._touch_helper_ready = False
            logger.warning("PvzhTouch drag failed (%s %s); disabling helper and falling back.", proc.stdout, proc.stderr)

        if self.touch_device is not None:
            script = self.touch_device.build_drag_shell_script(
                sx, sy, ex, ey, duration_ms=dur
            )
            proc = self._run_adb(["shell", script], timeout=15.0, check=False)
            if proc.returncode == 0 and "Permission denied" not in str(proc.stderr or ""):
                return
            logger.warning("Direct /dev/input drag failed (%s); falling back to input draganddrop.", proc.stderr)

        dnd_proc = self._run_adb(
            [
                "shell",
                "input",
                "draganddrop",
                str(sx),
                str(sy),
                str(ex),
                str(ey),
                str(max(600, dur)),
            ],
            timeout=15.0,
            check=False,
        )
        if self._input_command_ok(dnd_proc):
            return

        self._run_adb(
            [
                "shell",
                "input",
                "swipe",
                str(sx),
                str(sy),
                str(ex),
                str(ey),
                str(max(350, dur)),
            ],
            timeout=15.0,
        )

    def press_back(self) -> None:
        self._run_adb(["shell", "input", "keyevent", "4"], timeout=10.0)

    def is_package_installed(self, package_name: str) -> bool:
        proc = self._run_adb(["shell", "pm", "path", package_name], timeout=10.0, check=False)
        return proc.returncode == 0 and "package:" in str(proc.stdout)

    def is_game_in_foreground(self, package_name: str) -> bool:
        proc = self._run_adb(["shell", "dumpsys", "window", "windows"], timeout=10.0, check=False)
        if proc.returncode == 0 and package_name in str(proc.stdout):
            for line in str(proc.stdout).splitlines():
                if ("mCurrentFocus" in line or "mFocusedApp" in line) and package_name in line:
                    return True
        return False

    def ensure_game_running(self, package_name: str) -> bool:
        """Launch PvZ Heroes if it is not currently in the foreground."""
        if self.is_game_in_foreground(package_name):
            return True
        if not self.is_package_installed(package_name):
            logger.warning(
                "Package '%s' was not found via `pm path`; skipping auto-launch.",
                package_name,
            )
            return False

        logger.info("Launching %s via ADB...", package_name)
        proc = self._run_adb(
            [
                "shell",
                "monkey",
                "-p",
                package_name,
                "-c",
                "android.intent.category.LAUNCHER",
                "1",
            ],
            timeout=15.0,
            check=False,
        )
        return proc.returncode == 0

    def health_check(self) -> dict[str, Any]:
        bs_status = inspect_bluestacks()
        result: dict[str, Any] = {
            "backend": "adb",
            "adb_path": self.adb_path,
            "adb_found": bool(self.adb_path),
            "devices": [],
            "online_devices": [],
            "package_installed": None,
            "bluestacks": {
                "installed": bs_status.installed,
                "player_path": bs_status.player_path,
                "conf_path": bs_status.conf_path,
                "adb_enabled": bs_status.adb_enabled,
                "instances": [
                    {
                        "name": inst.name,
                        "display_name": inst.display_name,
                        "adb_address": inst.adb_address,
                    }
                    for inst in bs_status.instances
                ],
            },
            "ok": False,
        }
        if not self.adb_path:
            result["error"] = "adb.exe not found"
            return result

        try:
            if self.config.adb_connect_address:
                self._run_adb(
                    ["connect", self.config.adb_connect_address],
                    include_serial=False,
                    timeout=10.0,
                    check=False,
                )
            devices = self.list_devices()
            online = [d for d in devices if d.state == "device"]
            if not online and not self.config.adb_connect_address:
                _, tried = self._auto_connect_bluestacks()
                if tried:
                    devices = self.list_devices()
                    online = [d for d in devices if d.state == "device"]

            result["devices"] = [
                {"serial": d.serial, "state": d.state, "details": d.details} for d in devices
            ]
            result["online_devices"] = [d.serial for d in online]

            if self.serial:
                target_online = any(d.serial == self.serial for d in online)
                result["ok"] = target_online
                if target_online:
                    result["package_installed"] = self.is_package_installed(
                        self.config.package_name
                    )
            elif len(online) == 1:
                self.serial = online[0].serial
                result["ok"] = True
                result["package_installed"] = self.is_package_installed(self.config.package_name)
            elif len(online) > 1:
                result["error"] = "Multiple ADB devices connected; set device.adb_serial."
            elif bs_status.installed and bs_status.adb_enabled is False:
                result["error"] = (
                    "BlueStacks 5 ADB is disabled. Enable Settings -> Advanced -> Android Debug Bridge (ADB)."
                )
            else:
                result["error"] = "No online ADB devices detected."
        except DeviceError as exc:
            result["error"] = str(exc)

        return result

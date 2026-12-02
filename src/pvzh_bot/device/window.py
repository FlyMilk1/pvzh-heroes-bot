"""Windows desktop window capture and mouse input controller (mss + pywin32)."""

from __future__ import annotations

import ctypes
import logging
import sys
import time
from dataclasses import dataclass
from typing import Any, Optional

from PIL import Image

from pvzh_bot.config import DeviceConfig
from pvzh_bot.device.base import DeviceController, DeviceError, DeviceInfo


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WindowMatch:
    """Matching top-level Windows window."""

    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int


def _import_win32() -> tuple[Any, Any, Any, Any]:
    if sys.platform != "win32":
        raise DeviceError("The 'window' backend is only supported on Windows.")
    try:
        import mss
        import win32api
        import win32con
        import win32gui
    except ImportError as exc:
        raise DeviceError(
            "Windows backend requires `pywin32` and `mss`. Re-run `scripts/setup.ps1`."
        ) from exc
    return mss, win32api, win32con, win32gui


def _enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def list_matching_windows(title_substring: str = "") -> list[WindowMatch]:
    """List visible Windows windows whose title contains `title_substring` (case-insensitive)."""
    _, _, _, win32gui = _import_win32()
    _enable_dpi_awareness()

    needle = title_substring.strip().lower()
    matches: list[WindowMatch] = []

    def _callback(hwnd: int, _extra: Any) -> bool:
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd) or ""
        if not title.strip():
            return True
        if needle and needle not in title.lower():
            return True
        try:
            left, top, right, bottom = win32gui.GetClientRect(hwnd)
            width = right - left
            height = bottom - top
            if width < 100 or height < 100:
                return True
            screen_left, screen_top = win32gui.ClientToScreen(hwnd, (0, 0))
            matches.append(
                WindowMatch(
                    hwnd=hwnd,
                    title=title,
                    left=screen_left,
                    top=screen_top,
                    width=width,
                    height=height,
                )
            )
        except Exception:
            return True
        return True

    # Importing mss / pywin32 can leave a stale Win32 LastError (e.g. 126 ERROR_MOD_NOT_FOUND)
    # on the thread, which causes win32gui.EnumWindows to raise when no windows are enumerated.
    ctypes.windll.kernel32.SetLastError(0)
    try:
        win32gui.EnumWindows(_callback, None)
    except Exception as exc:
        if getattr(exc, "winerror", None) != 0:
            raise
    return matches


class WindowDeviceController(DeviceController):
    """Captures a Windows game/emulator window and injects real mouse clicks & drags."""

    def __init__(self, config: DeviceConfig) -> None:
        self.config = config
        self._hwnd: Optional[int] = None
        self._title: str = config.window_title
        self._device_info: Optional[DeviceInfo] = None

    def _get_client_bounds(self) -> tuple[int, int, int, int]:
        _, _, _, win32gui = _import_win32()
        if self._hwnd is None or not win32gui.IsWindow(self._hwnd):
            self.connect()
        assert self._hwnd is not None

        if win32gui.IsIconic(self._hwnd):
            raise DeviceError(
                f"Target window '{self._title}' is minimized. Restore it on screen before running."
            )
        left, top, right, bottom = win32gui.GetClientRect(self._hwnd)
        width = right - left
        height = bottom - top
        if width <= 0 or height <= 0:
            raise DeviceError(f"Target window '{self._title}' has invalid size {width}x{height}.")
        screen_left, screen_top = win32gui.ClientToScreen(self._hwnd, (0, 0))
        return screen_left, screen_top, width, height

    def _focus_window(self) -> None:
        _, _, _, win32gui = _import_win32()
        if self._hwnd is None:
            return
        try:
            if win32gui.GetForegroundWindow() != self._hwnd:
                win32gui.SetForegroundWindow(self._hwnd)
                time.sleep(0.08)
        except Exception:
            # Windows sometimes restricts SetForegroundWindow; clicking inside still focuses it.
            pass

    def connect(self) -> DeviceInfo:
        matches = list_matching_windows(self.config.window_title)
        if not matches:
            raise DeviceError(
                f"No visible window found matching title '{self.config.window_title}'. "
                "Open Plants vs. Zombies Heroes (or scrcpy/emulator) and verify `device.window_title`."
            )
        # Prefer the largest matching window (avoids small helper/tray windows)
        selected = max(matches, key=lambda m: m.width * m.height)
        self._hwnd = selected.hwnd
        self._title = selected.title
        self._device_info = DeviceInfo(
            backend="window",
            identifier=selected.title,
            width=selected.width,
            height=selected.height,
            details=f"hwnd={selected.hwnd} origin=({selected.left},{selected.top})",
        )
        return self._device_info

    def capture_screen(self) -> Image.Image:
        mss_mod, _, _, _ = _import_win32()
        left, top, width, height = self._get_client_bounds()
        monitor = {"left": left, "top": top, "width": width, "height": height}
        with mss_mod.mss() as sct:
            shot = sct.grab(monitor)
            return Image.frombytes("RGB", shot.size, shot.rgb)

    def tap(self, x: int, y: int) -> None:
        _, win32api, win32con, _ = _import_win32()
        left, top, width, height = self._get_client_bounds()
        abs_x = left + max(0, min(width - 1, int(x)))
        abs_y = top + max(0, min(height - 1, int(y)))
        self._focus_window()
        win32api.SetCursorPos((abs_x, abs_y))
        time.sleep(0.03)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        time.sleep(0.05)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 550,
    ) -> None:
        _, win32api, win32con, _ = _import_win32()
        left, top, width, height = self._get_client_bounds()
        sx = left + max(0, min(width - 1, int(x1)))
        sy = top + max(0, min(height - 1, int(y1)))
        ex = left + max(0, min(width - 1, int(x2)))
        ey = top + max(0, min(height - 1, int(y2)))

        self._focus_window()
        win32api.SetCursorPos((sx, sy))
        time.sleep(0.04)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        time.sleep(0.06)

        steps = max(12, min(40, int(duration_ms / 18)))
        step_sleep = max(0.008, (duration_ms / 1000.0) / steps)
        for i in range(1, steps + 1):
            frac = i / steps
            cx = int(round(sx + (ex - sx) * frac))
            cy = int(round(sy + (ey - sy) * frac))
            win32api.SetCursorPos((cx, cy))
            time.sleep(step_sleep)

        time.sleep(0.05)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

    def press_back(self) -> None:
        _, win32api, win32con, _ = _import_win32()
        self._focus_window()
        win32api.keybd_event(win32con.VK_ESCAPE, 0, 0, 0)
        time.sleep(0.04)
        win32api.keybd_event(win32con.VK_ESCAPE, 0, win32con.KEYEVENTF_KEYUP, 0)

    def ensure_game_running(self, package_name: str) -> bool:
        del package_name
        try:
            self.connect()
            self._focus_window()
            return True
        except DeviceError:
            return False

    def health_check(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "backend": "window",
            "window_title": self.config.window_title,
            "matches": [],
            "ok": False,
        }
        try:
            matches = list_matching_windows(self.config.window_title)
            result["matches"] = [
                {
                    "hwnd": m.hwnd,
                    "title": m.title,
                    "size": f"{m.width}x{m.height}",
                }
                for m in matches
            ]
            result["ok"] = len(matches) > 0
            if not matches:
                result["error"] = f"No visible window matches '{self.config.window_title}'."
        except DeviceError as exc:
            result["error"] = str(exc)
        return result

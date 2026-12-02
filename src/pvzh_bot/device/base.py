"""Abstract device controller interface for screen capture and input injection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from PIL import Image


class DeviceError(RuntimeError):
    """Raised when a device backend cannot connect, capture, or send input."""


@dataclass(frozen=True)
class DeviceInfo:
    """Metadata describing the connected capture/input target."""

    backend: str
    identifier: str
    width: int
    height: int
    details: str = ""


class DeviceController(ABC):
    """Unified interface for Android ADB and Windows desktop capture/input."""

    @abstractmethod
    def connect(self) -> DeviceInfo:
        """Connect to the target device/window and verify screenshot dimensions."""

    @abstractmethod
    def capture_screen(self) -> Image.Image:
        """Capture and return the current RGB screenshot of the game."""

    @abstractmethod
    def tap(self, x: int, y: int) -> None:
        """Send a single tap/click at pixel coordinates (x, y)."""

    def tap_and_hold(self, x: int, y: int, duration_ms: int = 350) -> None:
        """Press and hold at pixel coordinates (x, y) (defaults to tap)."""
        self.tap(x, y)

    @abstractmethod
    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 550,
    ) -> None:
        """Send a press-drag-release gesture from (x1, y1) to (x2, y2)."""

    @abstractmethod
    def press_back(self) -> None:
        """Send Android Back or Escape key."""

    @abstractmethod
    def ensure_game_running(self, package_name: str) -> bool:
        """Ensure PvZ Heroes is running and foregrounded where supported."""

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        """Return diagnostic details for the `doctor` CLI command."""

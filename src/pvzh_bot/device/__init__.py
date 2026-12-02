"""Device backend factory."""

from __future__ import annotations

from pvzh_bot.config import DeviceConfig
from pvzh_bot.device.adb import AdbDeviceController
from pvzh_bot.device.base import DeviceController, DeviceError, DeviceInfo
from pvzh_bot.device.window import WindowDeviceController


def create_device(config: DeviceConfig) -> DeviceController:
    """Instantiate the configured device controller backend."""
    if config.backend == "adb":
        return AdbDeviceController(config)
    if config.backend == "window":
        return WindowDeviceController(config)
    raise DeviceError(f"Unsupported device backend: {config.backend}")


__all__ = [
    "AdbDeviceController",
    "DeviceController",
    "DeviceError",
    "DeviceInfo",
    "WindowDeviceController",
    "create_device",
]

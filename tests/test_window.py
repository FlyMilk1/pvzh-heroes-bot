"""Tests for Windows desktop window discovery resilience."""

from __future__ import annotations

import sys

import pytest

from pvzh_bot.device.window import list_matching_windows


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only window enumeration test")
def test_list_matching_windows_handles_stale_win32_last_error() -> None:
    matches = list_matching_windows("Plants vs. Zombies")
    assert isinstance(matches, list)

"""Types for the logger component."""

from __future__ import annotations

from typing import TypedDict


class _LoggerTNSData(TypedDict, total=False):
    logs: dict[str, str]
    cameras: dict[str, str]
    default_level: str


class LoggerTNSData(_LoggerTNSData, total=False):
    """TypedDict for logger TNS data."""

    previous_config: _LoggerTNSData

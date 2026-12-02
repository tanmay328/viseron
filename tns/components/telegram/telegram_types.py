"""Types for the Telegram component."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from tns.components.telegram import TelegramEventNotifier
    from tns.components.telegram.ptz_control import TelegramPTZ


class TelegramTNSData(TypedDict, total=False):
    """TypedDict for Telegram TNS data."""

    notifier: TelegramEventNotifier
    ptz: TelegramPTZ | None

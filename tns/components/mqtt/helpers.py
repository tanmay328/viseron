"""MQTT helpers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from paho.mqtt.client import MQTTMessage


@dataclass
class PublishPayload:
    """Payload to publish to MQTT."""

    topic: str
    payload: Any
    retain: bool = False


@dataclass
class SubscribeTopic:
    """Subscribe to a topic."""

    topic: str
    callback: Callable[[MQTTMessage], None]

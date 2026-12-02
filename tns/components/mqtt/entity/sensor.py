"""MQTT sensor entity."""

from tns.helpers.entity.sensor import SensorEntity

from . import MQTTEntity


class SensorMQTTEntity(MQTTEntity[SensorEntity]):
    """Base sensor MQTT entity class."""

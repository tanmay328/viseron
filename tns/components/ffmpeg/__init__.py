"""FFmpeg component."""

from __future__ import annotations

import logging
from typing import Any

import voluptuous as vol

from tns import TNS
from tns.domains import setup_domain
from tns.domains.camera.const import DOMAIN as CAMERA_DOMAIN

from .const import COMPONENT, CONFIG_CAMERA, DESC_CAMERA, DESC_COMPONENT

CONFIG_SCHEMA = vol.Schema(
    {
        vol.Required(COMPONENT, description=DESC_COMPONENT): {
            vol.Required(CONFIG_CAMERA, description=DESC_CAMERA): {str: object},
        },
    },
    extra=vol.ALLOW_EXTRA,
)

LOGGER = logging.getLogger(__name__)


def setup_domains(vis: TNS, config: dict[str, Any]) -> None:
    """Set up ffmpeg domains."""
    config = config[COMPONENT]

    for camera_identifier, camera_config in config[CONFIG_CAMERA].items():
        pruned_config = {}
        pruned_config[camera_identifier] = camera_config
        setup_domain(
            vis, COMPONENT, CAMERA_DOMAIN, pruned_config, identifier=camera_identifier
        )

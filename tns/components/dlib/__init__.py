"""Dlib face recognition."""

import logging
import os
from typing import Any

import voluptuous as vol

from tns import TNS
from tns.const import ENV_CUDA_SUPPORTED
from tns.domains import RequireDomain, setup_domain
from tns.domains.face_recognition import (
    BASE_CONFIG_SCHEMA as FACE_RECOGNITION_BASE_CONFIG_SCHEMA,
)
from tns.domains.post_processor.const import CONFIG_CAMERAS

from .const import (
    COMPONENT,
    CONFIG_FACE_RECOGNITION,
    CONFIG_MODEL,
    DESC_COMPONENT,
    DESC_FACE_RECOGNITION,
    DESC_MODEL,
    SUPPORTED_MODELS,
)

LOGGER = logging.getLogger(__name__)


def get_default_model() -> str:
    """Return default model."""
    if os.getenv(ENV_CUDA_SUPPORTED) == "true":
        return "cnn"
    return "hog"


FACE_RECOGNITION_SCHEMA = FACE_RECOGNITION_BASE_CONFIG_SCHEMA.extend(
    {
        vol.Optional(
            CONFIG_MODEL, default=get_default_model(), description=DESC_MODEL
        ): vol.In(SUPPORTED_MODELS),
    }
)

CONFIG_SCHEMA = vol.Schema(
    {
        vol.Required(COMPONENT, description=DESC_COMPONENT): vol.Schema(
            {
                vol.Optional(
                    CONFIG_FACE_RECOGNITION, description=DESC_FACE_RECOGNITION
                ): FACE_RECOGNITION_SCHEMA,
            }
        )
    },
    extra=vol.ALLOW_EXTRA,
)


def setup(vis: TNS, _config: dict[str, Any]) -> bool:
    """Set up the dlib component."""
    vis.data[COMPONENT] = {}
    return True


def setup_domains(vis: TNS, config: dict[str, Any]) -> None:
    """Set up dlib domains."""
    config = config[COMPONENT]

    if config.get(CONFIG_FACE_RECOGNITION, None):
        for camera_identifier in config[CONFIG_FACE_RECOGNITION][CONFIG_CAMERAS]:
            setup_domain(
                vis,
                COMPONENT,
                CONFIG_FACE_RECOGNITION,
                config,
                identifier=camera_identifier,
                require_domains=[
                    RequireDomain(
                        domain="camera",
                        identifier=camera_identifier,
                    ),
                    RequireDomain(
                        domain="object_detector",
                        identifier=camera_identifier,
                    ),
                ],
            )


def unload(vis: TNS) -> None:
    """Unload dlib component."""
    if COMPONENT in vis.data:
        del vis.data[COMPONENT]

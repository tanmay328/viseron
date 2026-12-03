"""Helpers for the third-party ultralytics package."""

import logging
import os

from tns.const import TEMP_DIR

LOGGER = logging.getLogger(__name__)


def set_ultralytics_settings() -> None:
    """Update Ultralytics settings globally.

    ``sync = False`:
        Disable ultralytics' built-in analytics and crash reporting.

        The upstream ultralytics package ships Google Analytics event collection
        and Sentry crash reporting, controlled by the persisted ``sync`` setting
        which defaults to enabled. Per the ultralytics documentation, persisting
        ``sync = False`` opts out of both.

    ``runs_dir``:
        Sets a writable path so Ultralytics works when running as a non-root user.
    """
    try:
        from ultralytics import settings  # noqa: PLC0415
    except ImportError as err:
        LOGGER.debug(
            "Skipping ultralytics settings update; optional package missing: %s",
            err,
        )
        return

    settings.update(
        {
            "sync": False,
            "runs_dir": os.path.join(TEMP_DIR, "ultralytics"),
        }
    )

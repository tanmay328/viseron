"""Tests for native parity of protocol and notification components."""

# ruff: noqa: S101

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import datetime
from http import HTTPStatus
import importlib
import os
import sys
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import cv2
import numpy as np
import pytest

from tns.components import (
    gotify as gotify_component,
    mqtt as mqtt_component,
    onvif as onvif_component,
    telegram as telegram_component,
)
from tns.components.gotify.const import COMPONENT as GOTIFY_COMPONENT
from tns.components.storage.models import TriggerTypes
from tns.components.webserver import const as webserver_const
from tns.components.webserver.const import (
    COMPONENT as WEBSERVER_COMPONENT,
    PUBLIC_IMAGE_TOKENS,
)
import tns.const as tns_const
from tns.const import CONFIG_DIR
from tns.domains.camera.const import EVENT_RECORDER_COMPLETE
from tns.domains.camera.recorder import EventRecorderData, Recording
from tns.domains.object_detector.detected_object import DetectedObject
from tns.events import Event
from tns.exceptions import ComponentNotReady
from tns.helpers.config_validation import validate_config

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from tests.conftest import MockTNS

OPTIONAL_PROTOCOL_NOTIFICATION_MODULES = (
    "onvif",
    "zeep",
    "zeep.helpers",
    "paho",
    "paho.mqtt",
    "paho.mqtt.client",
    "paho.mqtt.enums",
    "telegram",
    "telegram.constants",
    "telegram.error",
    "telegram.ext",
    "telegram.request",
)


@contextmanager
def _isolated_imports(
    monkeypatch: pytest.MonkeyPatch,
    blocked_modules: tuple[str, ...],
    purge_prefixes: tuple[str, ...] = (),
) -> Iterator[None]:
    """Block optional packages and isolate sys.modules edits within a scope."""
    baseline_modules = set(sys.modules)
    tracked_parents: list[tuple[object, str]] = []

    with monkeypatch.context() as mp:
        for mod_name in blocked_modules:
            mp.setitem(sys.modules, mod_name, None)

        for prefix in purge_prefixes:
            matching = sorted(
                (
                    name
                    for name in list(sys.modules)
                    if name == prefix or name.startswith(f"{prefix}.")
                ),
                reverse=True,
            )
            for name in matching:
                parent_name, _, attr = name.rpartition(".")
                parent = sys.modules.get(parent_name)
                if parent is not None and hasattr(parent, attr):
                    mp.setattr(parent, attr, getattr(parent, attr))
                mp.delitem(sys.modules, name, raising=False)

            parent_name, _, attr = prefix.rpartition(".")
            parent = sys.modules.get(parent_name)
            if parent is not None and not hasattr(parent, attr):
                tracked_parents.append((parent, attr))

        try:
            yield
        finally:
            for name in list(sys.modules):
                if name not in baseline_modules and any(
                    name == prefix or name.startswith(f"{prefix}.")
                    for prefix in purge_prefixes
                ):
                    sys.modules.pop(name, None)
            for parent, attr in tracked_parents:
                if hasattr(parent, attr):
                    delattr(parent, attr)


def _make_telegram_event(
    *,
    camera: str = "front_cam",
    thumbnail_path: str | None = None,
    clip_path: str | None = None,
) -> Event[EventRecorderData]:
    """Build a synthetic recording complete event for Telegram tests."""
    camera_mock = MagicMock()
    camera_mock.identifier = camera
    start = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    recording = Recording(
        id=1,
        start_time=start,
        start_timestamp=start.timestamp(),
        end_time=None,
        end_timestamp=None,
        date="2026-01-01",
        thumbnail=None,
        thumbnail_path=thumbnail_path,
        clip_path=clip_path,
        objects=[
            DetectedObject("person", 0.9, 0.1, 0.1, 0.5, 0.5, frame_res=(1920, 1080))
        ],
        trigger_type=TriggerTypes.OBJECT,
    )
    return Event(
        name=EVENT_RECORDER_COMPLETE.format(camera_identifier=camera),
        data=EventRecorderData(camera=camera_mock, recording=recording),
        timestamp=0.0,
    )


def test_protocol_and_notification_modules_import_without_optional_deps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """onvif, mqtt, telegram, and tune import cleanly without optional libraries."""
    target_modules = (
        "tns.components.onvif",
        "tns.components.onvif.const",
        "tns.components.onvif.utils",
        "tns.components.mqtt",
        "tns.components.mqtt.helpers",
        "tns.components.telegram",
        "tns.components.telegram.const",
        "tns.components.telegram.utils",
        "tns.components.webserver.api.v1.tune",
    )

    with _isolated_imports(
        monkeypatch,
        OPTIONAL_PROTOCOL_NOTIFICATION_MODULES,
        purge_prefixes=target_modules,
    ):
        onvif_mod = importlib.import_module("tns.components.onvif")
        onvif_utils = importlib.import_module("tns.components.onvif.utils")
        mqtt_mod = importlib.import_module("tns.components.mqtt")
        mqtt_helpers = importlib.import_module("tns.components.mqtt.helpers")
        telegram_mod = importlib.import_module("tns.components.telegram")
        telegram_utils = importlib.import_module("tns.components.telegram.utils")
        tune_mod = importlib.import_module("tns.components.webserver.api.v1.tune")

        assert onvif_mod.CONFIG_SCHEMA is not None
        assert mqtt_mod.CONFIG_SCHEMA is not None
        assert telegram_mod.CONFIG_SCHEMA is not None
        assert mqtt_helpers.SubscribeTopic is not None
        assert telegram_utils.limit_user_access is not None
        assert tune_mod.TuneAPIHandler is not None
        assert onvif_utils.to_dict(None) == {}
        assert issubclass(onvif_utils.ONVIFOperationException, Exception)

        class _DummyService:
            def __init__(self) -> None:
                self._camera = MagicMock(identifier="cam1")

            @onvif_utils.operation()
            def fail_value(self) -> None:
                raise ValueError("bad value")

        assert asyncio.run(_DummyService().fail_value()) is False

    importlib.reload(onvif_component)
    importlib.reload(mqtt_component)
    importlib.reload(telegram_component)


def test_onvif_setup_raises_component_not_ready_when_missing(
    monkeypatch: pytest.MonkeyPatch, vis: MockTNS
) -> None:
    """onvif.setup raises ComponentNotReady when onvif-python is absent."""
    config = validate_config(
        onvif_component.CONFIG_SCHEMA,
        {
            "onvif": {
                "cameras": {
                    "cam1": {
                        "port": 80,
                        "username": "admin",
                        "password": "secret",
                    }
                }
            }
        },
    )

    with (
        _isolated_imports(monkeypatch, ("onvif",)),
        pytest.raises(ComponentNotReady, match="onvif-python"),
    ):
        onvif_component.setup(vis, config)


def test_mqtt_setup_raises_component_not_ready_when_missing(
    monkeypatch: pytest.MonkeyPatch, vis: MockTNS
) -> None:
    """mqtt.setup raises ComponentNotReady when paho-mqtt is absent."""
    config = validate_config(
        mqtt_component.CONFIG_SCHEMA,
        {"mqtt": {"broker": "127.0.0.1"}},
    )

    with (
        _isolated_imports(
            monkeypatch,
            ("paho", "paho.mqtt", "paho.mqtt.client", "paho.mqtt.enums"),
        ),
        pytest.raises(ComponentNotReady, match="paho-mqtt"),
    ):
        mqtt_component.setup(vis, config)


def test_telegram_setup_raises_component_not_ready_when_missing(
    monkeypatch: pytest.MonkeyPatch, vis: MockTNS
) -> None:
    """telegram.setup raises ComponentNotReady when python-telegram-bot is absent."""
    config = validate_config(
        telegram_component.CONFIG_SCHEMA,
        {
            "telegram": {
                "telegram_bot_token": "123456:AbCdEf",
                "telegram_chat_ids": [1001],
                "cameras": {"cam1": None},
            }
        },
    )
    vis.set_config({})

    with (
        _isolated_imports(
            monkeypatch,
            (
                "telegram",
                "telegram.constants",
                "telegram.error",
                "telegram.ext",
                "telegram.request",
            ),
        ),
        pytest.raises(ComponentNotReady, match="python-telegram-bot"),
    ):
        telegram_component.setup(vis, config)


def test_telegram_rescale_image_writes_inside_temp_dir_not_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """rescale_image_cv2 writes uniquely inside TEMP_DIR and never touches CWD."""
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    temp_dir = tmp_path / "tns_temp"
    src_image = tmp_path / "source.jpg"
    cv2.imwrite(str(src_image), np.zeros((120, 240, 3), dtype=np.uint8))

    monkeypatch.chdir(cwd_dir)
    monkeypatch.setattr(telegram_component, "TEMP_DIR", str(temp_dir))

    rescaled_path = telegram_component.rescale_image_cv2(str(src_image), max_size=60)
    assert rescaled_path is not None
    assert os.path.exists(rescaled_path)
    assert os.path.dirname(os.path.abspath(rescaled_path)) == os.path.abspath(
        str(temp_dir)
    )
    assert os.path.basename(rescaled_path).startswith("telegram_thumb_")
    assert list(cwd_dir.iterdir()) == []

    assert (
        telegram_component.rescale_image_cv2(
            str(tmp_path / "does_not_exist.jpg"), max_size=60
        )
        is None
    )


def test_telegram_send_notifications_closes_handles_and_cleans_temp_thumb(
    monkeypatch: pytest.MonkeyPatch, vis: MockTNS, tmp_path: Path
) -> None:
    """send_photo closes file handles and send_video deletes temp thumbnails."""
    temp_dir = tmp_path / "temp"
    thumbnail = tmp_path / "thumb.jpg"
    clip = tmp_path / "clip.mp4"
    cv2.imwrite(str(thumbnail), np.zeros((100, 200, 3), dtype=np.uint8))
    clip.write_bytes(b"mp4data")

    monkeypatch.setattr(telegram_component, "TEMP_DIR", str(temp_dir))

    validated = validate_config(
        telegram_component.CONFIG_SCHEMA,
        {
            "telegram": {
                "telegram_bot_token": "123456:AbCdEf",
                "telegram_chat_ids": [1001],
                "send_detection_thumbnail": True,
                "send_detection_video": True,
                "send_detection_message": False,
                "cameras": {"front_cam": None},
            }
        },
    ).telegram

    with (
        patch("tns.components.telegram.Bot") as bot_class,
        patch("tns.components.telegram.Application"),
        patch("tns.components.telegram.RestartableThread"),
    ):
        bot = bot_class.return_value
        bot.send_video = AsyncMock()
        bot.send_photo = AsyncMock()
        bot.send_message = AsyncMock()

        notifier = telegram_component.TelegramEventNotifier(vis, validated)
        try:
            event = _make_telegram_event(
                thumbnail_path=str(thumbnail),
                clip_path=str(clip),
            )
            asyncio.run(notifier._send_notifications(event))

            assert bot.send_video.await_count == 1
            video_kwargs = bot.send_video.await_args.kwargs
            assert video_kwargs["video"].closed is True
            assert video_kwargs["thumbnail"] is not None
            assert video_kwargs["thumbnail"].closed is True
            assert list(temp_dir.iterdir()) == []

            assert bot.send_photo.await_count == 1
            photo_arg = bot.send_photo.await_args.kwargs["photo"]
            assert photo_arg.closed is True

            # Handle is closed, so deletion must succeed immediately on Windows
            os.remove(thumbnail)
            assert not thumbnail.exists()

            # Recreate thumbnail and verify cleanup even when send_video fails
            cv2.imwrite(str(thumbnail), np.zeros((100, 200, 3), dtype=np.uint8))
            bot.send_video = AsyncMock(side_effect=RuntimeError("upload failed"))
            with pytest.raises(RuntimeError, match="upload failed"):
                asyncio.run(notifier._send_notifications(event))
            assert list(temp_dir.iterdir()) == []
        finally:
            notifier._loop.close()


def test_public_images_path_normalized_and_created_by_gotify(
    monkeypatch: pytest.MonkeyPatch, vis: MockTNS, tmp_path: Path
) -> None:
    """PUBLIC_IMAGES_PATH uses os.path.join and Gotify creates it before imwrite."""
    assert (
        os.path.join(CONFIG_DIR, "public_images") == webserver_const.PUBLIC_IMAGES_PATH
    )
    if sys.platform == "win32":
        assert "/" not in webserver_const.PUBLIC_IMAGES_PATH

    custom_config_dir = str(tmp_path / "tns_cfg")
    with monkeypatch.context() as mp:
        mp.setattr(tns_const, "CONFIG_DIR", custom_config_dir)
        importlib.reload(webserver_const)
        assert (
            os.path.join(custom_config_dir, "public_images")
            == webserver_const.PUBLIC_IMAGES_PATH
        )
    importlib.reload(webserver_const)

    public_dir = tmp_path / "fresh_config" / "public_images"
    assert not public_dir.exists()
    monkeypatch.setattr(gotify_component, "PUBLIC_IMAGES_PATH", str(public_dir))

    monkeypatch.setitem(vis.data, PUBLIC_IMAGE_TOKENS, {})
    monkeypatch.setitem(vis.data, WEBSERVER_COMPONENT, None)
    config: Any = validate_config(
        gotify_component.CONFIG_SCHEMA,
        {
            GOTIFY_COMPONENT: {
                "gotify_url": "https://gotify.example.com",
                "gotify_token": "AbCdEf123",
                "use_public_url": True,
                "cameras": {"front_cam": None},
            }
        },
    ).gotify

    with (
        patch("tns.components.gotify.RestartableThread"),
        patch("tns.components.gotify.requests.post") as post_mock,
    ):
        post_mock.return_value = MagicMock(status_code=HTTPStatus.OK)
        notifier = gotify_component.GotifyEventNotifier(vis, config)
        try:
            notifier._send_gotify_message_with_public_url(
                "Alert",
                "Person detected",
                np.zeros((40, 60, 3), dtype=np.uint8),
            )
        finally:
            notifier._loop.close()

    assert public_dir.is_dir()
    written_files = list(public_dir.glob("*.jpg"))
    assert len(written_files) == 1
    assert len(vis.data[PUBLIC_IMAGE_TOKENS]) == 1

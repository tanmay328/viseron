"""Tests for optional AI dependency guards and native path normalization."""

# ruff: noqa: S101

from __future__ import annotations

from contextlib import contextmanager
import importlib
import os
import sys
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tns.components import (
    codeprojectai as codeprojectai_component,
    deepstack as deepstack_component,
    dlib as dlib_component,
    fastalpr as fastalpr_component,
    yolo as yolo_component,
)
from tns.components.compreface.face_recognition import CompreFaceService
from tns.components.dlib import face_recognition as dlib_face_recognition
from tns.components.dlib.const import COMPONENT as DLIB_COMPONENT
from tns.components.fastalpr.const import (
    COMPONENT as FASTALPR_COMPONENT,
    INSTANCES as FASTALPR_INSTANCES,
    LOCK as FASTALPR_LOCK,
)
from tns.components.fastalpr.license_plate_recognition import (
    DEVICE_PROVIDERS,
    LicensePlateRecognition,
)
from tns.components.webserver.api.v1 import tune as tune_api
from tns.components.webserver.api.v1.tuning import labels as tuning_labels
from tns.components.yolo.const import COMPONENT as YOLO_COMPONENT
from tns.components.yolo.object_detector import ObjectDetector
import tns.const as tns_const
from tns.const import CONFIG_DIR, TEMP_DIR
from tns.domains.face_recognition import const as face_recognition_const
from tns.domains.object_detector.detected_object import DetectedObject
from tns.domains.post_processor import PostProcessorFrame
from tns.exceptions import ComponentNotReady, DomainNotReady
from tns.helpers import ultralytics_settings

from tests.common import MockCamera, MockComponent

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from tests.conftest import MockTNS

OPTIONAL_AI_MODULES = (
    "codeprojectai",
    "codeprojectai.core",
    "deepstack",
    "deepstack.core",
    "compreface",
    "compreface.service",
    "compreface.service.recognition_service",
    "face_recognition",
    "dlib",
    "fast_alpr",
    "ultralytics",
    "ultralytics.engine",
    "ultralytics.engine.results",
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


def test_ai_modules_import_cleanly_without_optional_packages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All guarded AI modules and API handlers import cleanly when deps are missing."""
    target_modules = (
        "tns.components.codeprojectai",
        "tns.components.deepstack",
        "tns.components.compreface",
        "tns.components.compreface.face_recognition",
        "tns.components.webserver.api.v1.compreface",
        "tns.components.dlib",
        "tns.components.dlib.face_recognition",
        "tns.components.fastalpr",
        "tns.components.fastalpr.license_plate_recognition",
        "tns.components.yolo",
        "tns.components.yolo.object_detector",
        "tns.components.webserver.api.v1.tune",
        "tns.components.webserver.api.v1.tuning.labels",
        "tns.helpers.ultralytics_settings",
    )

    with _isolated_imports(
        monkeypatch,
        OPTIONAL_AI_MODULES,
        purge_prefixes=target_modules,
    ):
        cp_mod = importlib.import_module("tns.components.codeprojectai")
        ds_mod = importlib.import_module("tns.components.deepstack")
        cf_mod = importlib.import_module("tns.components.compreface")
        cf_fr_mod = importlib.import_module(
            "tns.components.compreface.face_recognition"
        )
        cf_api_mod = importlib.import_module(
            "tns.components.webserver.api.v1.compreface"
        )
        dlib_mod = importlib.import_module("tns.components.dlib")
        dlib_fr_mod = importlib.import_module("tns.components.dlib.face_recognition")
        fa_mod = importlib.import_module("tns.components.fastalpr")
        fa_lpr_mod = importlib.import_module(
            "tns.components.fastalpr.license_plate_recognition"
        )
        yolo_mod = importlib.import_module("tns.components.yolo")
        yolo_od_mod = importlib.import_module("tns.components.yolo.object_detector")
        tune_mod = importlib.import_module("tns.components.webserver.api.v1.tune")
        labels_mod = importlib.import_module(
            "tns.components.webserver.api.v1.tuning.labels"
        )

        assert cp_mod.CONFIG_SCHEMA is not None
        assert ds_mod.CONFIG_SCHEMA is not None
        assert cf_mod.CONFIG_SCHEMA is not None
        assert cf_fr_mod.FaceRecognition is not None
        assert cf_fr_mod.CompreFaceService is not None
        assert cf_api_mod.ComprefaceAPIHandler is not None
        assert dlib_mod.CONFIG_SCHEMA is not None
        assert dlib_fr_mod.FaceRecognition is not None
        assert fa_mod.CONFIG_SCHEMA is not None
        assert fa_lpr_mod.LicensePlateRecognition is not None
        assert fa_lpr_mod.DEVICE_PROVIDERS["auto"] is None
        assert yolo_mod.CONFIG_SCHEMA is not None
        assert yolo_od_mod.ObjectDetector is not None
        assert tune_mod.TuneAPIHandler is not None
        assert labels_mod.get_available_labels is not None

    for mod_name in OPTIONAL_AI_MODULES:
        assert sys.modules.get(mod_name, "MISSING") is not None


def test_codeprojectai_setup_handles_missing_sdk(
    monkeypatch: pytest.MonkeyPatch, vis: MockTNS
) -> None:
    """codeprojectai.setup returns True if train=False and raises if train=True."""
    disabled_cfg = codeprojectai_component.CONFIG_SCHEMA(
        {
            "codeprojectai": {
                "host": "localhost",
                "face_recognition": {
                    "train": False,
                    "cameras": {"cam1": {}},
                },
            }
        }
    )
    enabled_cfg = codeprojectai_component.CONFIG_SCHEMA(
        {
            "codeprojectai": {
                "host": "localhost",
                "face_recognition": {
                    "train": True,
                    "cameras": {"cam1": {}},
                },
            }
        }
    )

    with _isolated_imports(
        monkeypatch,
        ("codeprojectai", "codeprojectai.core"),
        purge_prefixes=("tns.components.codeprojectai.face_recognition",),
    ):
        assert codeprojectai_component.setup(vis, disabled_cfg) is True

        with pytest.raises(
            ComponentNotReady,
            match="Optional dependency missing for codeprojectai",
        ):
            codeprojectai_component.setup(vis, enabled_cfg)


def test_deepstack_setup_handles_missing_sdk(
    monkeypatch: pytest.MonkeyPatch, vis: MockTNS
) -> None:
    """deepstack.setup returns True if train=False and raises if train=True."""
    disabled_cfg = deepstack_component.CONFIG_SCHEMA(
        {
            "deepstack": {
                "host": "localhost",
                "port": 5000,
                "face_recognition": {
                    "train": False,
                    "cameras": {"cam1": {}},
                },
            }
        }
    )
    enabled_cfg = deepstack_component.CONFIG_SCHEMA(
        {
            "deepstack": {
                "host": "localhost",
                "port": 5000,
                "face_recognition": {
                    "train": True,
                    "cameras": {"cam1": {}},
                },
            }
        }
    )

    with _isolated_imports(
        monkeypatch,
        ("deepstack", "deepstack.core"),
        purge_prefixes=("tns.components.deepstack.face_recognition",),
    ):
        assert deepstack_component.setup(vis, disabled_cfg) is True

        with pytest.raises(
            ComponentNotReady,
            match="Optional dependency missing for deepstack",
        ):
            deepstack_component.setup(vis, enabled_cfg)


def test_compreface_service_raises_domain_not_ready_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CompreFaceService raises DomainNotReady when compreface-sdk is absent."""
    with _isolated_imports(
        monkeypatch,
        ("compreface", "compreface.service", "compreface.service.recognition_service"),
    ):
        with pytest.raises(DomainNotReady, match="compreface-sdk"):
            CompreFaceService({})


def test_dlib_raises_domain_not_ready_when_optional_deps_missing(
    monkeypatch: pytest.MonkeyPatch, vis: MockTNS, tmp_path: Path
) -> None:
    """Dlib setup and predict raise DomainNotReady when deps are missing."""
    config = dlib_component.CONFIG_SCHEMA(
        {
            DLIB_COMPONENT: {
                "face_recognition": {
                    "face_recognition_path": str(tmp_path),
                    "model": "hog",
                    "cameras": {"cam1": {}},
                }
            }
        }
    )[DLIB_COMPONENT]
    vis.data[DLIB_COMPONENT] = {}

    with _isolated_imports(
        monkeypatch,
        ("face_recognition", "dlib", "PIL", "sklearn"),
        purge_prefixes=(
            "tns.components.dlib.train",
            "tns.components.dlib.predict",
        ),
    ):
        with pytest.raises(
            DomainNotReady,
            match="Optional dependency missing for dlib",
        ):
            dlib_face_recognition.setup(vis, config, "cam1")

        recognizer = dlib_face_recognition.FaceRecognition.__new__(
            dlib_face_recognition.FaceRecognition
        )
        recognizer._classifier = MagicMock()
        recognizer._camera = MockCamera(vis, identifier="cam1", resolution=(100, 100))
        recognizer._config = config["face_recognition"]
        frame = PostProcessorFrame(
            camera_identifier="cam1",
            shared_frame=MagicMock(),
            frame=np.zeros((100, 100, 3), dtype=np.uint8),
            detected_objects=[],
            filtered_objects=[],
        )
        detected_obj = DetectedObject(
            "person", 0.9, 0.1, 0.1, 0.5, 0.5, frame_res=(100, 100)
        )
        with pytest.raises(
            DomainNotReady,
            match="Optional dependency missing for dlib",
        ):
            recognizer.face_recognition(frame, detected_obj)


def test_fastalpr_raises_domain_not_ready_when_missing(
    monkeypatch: pytest.MonkeyPatch, vis: MockTNS
) -> None:
    """LicensePlateRecognition raises DomainNotReady when fast-alpr is absent."""
    assert DEVICE_PROVIDERS["auto"] is None

    _ = MockComponent(vis, FASTALPR_COMPONENT)
    vis.data[FASTALPR_COMPONENT] = {
        FASTALPR_LOCK: threading.Lock(),
        FASTALPR_INSTANCES: {},
    }
    _ = MockCamera(vis, identifier="cam1", resolution=(640, 480))
    config = fastalpr_component.CONFIG_SCHEMA(
        {
            FASTALPR_COMPONENT: {
                "license_plate_recognition": {
                    "device": "auto",
                    "cameras": {"cam1": {}},
                }
            }
        }
    )[FASTALPR_COMPONENT]

    with (
        _isolated_imports(monkeypatch, ("fast_alpr",)),
        patch("tns.domains.post_processor.RestartableThread"),
    ):
        with pytest.raises(DomainNotReady, match="fast-alpr"):
            LicensePlateRecognition(vis, config, "cam1")


def test_yolo_object_detector_raises_domain_not_ready_when_missing(
    monkeypatch: pytest.MonkeyPatch, vis: MockTNS, tmp_path: Path
) -> None:
    """ObjectDetector raises DomainNotReady when ultralytics is absent."""
    _ = MockComponent(vis, YOLO_COMPONENT)
    _ = MockCamera(vis, identifier="cam1", resolution=(640, 480))
    config = yolo_component.CONFIG_SCHEMA(
        {
            YOLO_COMPONENT: {
                "object_detector": {
                    "model_path": str(tmp_path / "yolov8n.pt"),
                    "cameras": {"cam1": {}},
                }
            }
        }
    )[YOLO_COMPONENT]

    with (
        _isolated_imports(
            monkeypatch,
            ("ultralytics", "ultralytics.engine", "ultralytics.engine.results"),
        ),
        patch("tns.domains.object_detector.RestartableThread"),
    ):
        with pytest.raises(DomainNotReady, match="ultralytics"):
            ObjectDetector(vis, config, "cam1")


def test_tuning_labels_and_ultralytics_settings_without_ultralytics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tune API, label helper, and settings helper tolerate missing ultralytics."""
    with _isolated_imports(
        monkeypatch,
        ("ultralytics", "ultralytics.engine", "ultralytics.engine.results"),
    ):
        importlib.reload(ultralytics_settings)
        importlib.reload(tuning_labels)
        importlib.reload(tune_api)

        assert tune_api.TuneAPIHandler is not None
        assert ultralytics_settings.set_ultralytics_settings() is None
        assert tuning_labels._load_yolo_labels("yolov8n.pt") is None
        assert (
            tuning_labels.get_available_labels("yolo", {"model_path": "yolov8n.pt"})
            is None
        )

    importlib.reload(ultralytics_settings)
    importlib.reload(tuning_labels)
    importlib.reload(tune_api)


def test_ultralytics_settings_updates_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """set_ultralytics_settings applies opt-out settings when ultralytics exists."""
    fake_settings = MagicMock()
    fake_ultralytics = SimpleNamespace(settings=fake_settings)

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "ultralytics", fake_ultralytics)
        ultralytics_settings.set_ultralytics_settings()

    fake_settings.update.assert_called_once_with(
        {
            "sync": False,
            "runs_dir": os.path.join(TEMP_DIR, "ultralytics"),
        }
    )


def test_default_face_recognition_path_uses_os_path_join(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """DEFAULT_FACE_RECOGNITION_PATH uses os.path.join with CONFIG_DIR."""
    assert (
        os.path.join(CONFIG_DIR, "face_recognition", "faces")
        == face_recognition_const.DEFAULT_FACE_RECOGNITION_PATH
    )

    custom_config_dir = str(tmp_path / "tns_cfg")
    with monkeypatch.context() as mp:
        mp.setattr(tns_const, "CONFIG_DIR", custom_config_dir)
        importlib.reload(face_recognition_const)
        assert (
            os.path.join(custom_config_dir, "face_recognition", "faces")
            == face_recognition_const.DEFAULT_FACE_RECOGNITION_PATH
        )

    importlib.reload(face_recognition_const)

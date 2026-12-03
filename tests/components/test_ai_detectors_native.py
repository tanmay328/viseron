"""Cross-platform native tests for darknet, edgetpu, and hailo components."""

# ruff: noqa: S101

from __future__ import annotations

import importlib
import os
import subprocess as sp
import sys
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from tns.components import (
    darknet as darknet_component,
    edgetpu as edgetpu_component,
    hailo as hailo_component,
)
from tns.components.darknet import (
    DarknetDNN,
    const as darknet_const,
    darknet as darknet_ctypes,
)
from tns.components.darknet.const import (
    CONFIG_MODEL_CONFIG,
    CONFIG_MODEL_PATH,
)
from tns.components.edgetpu import EdgeTPU, MakeInterpreterError, const as edgetpu_const
from tns.components.edgetpu.const import ENV_EDGETPU_PYTHON
from tns.components.hailo import Hailo8Detector, const as hailo_const
from tns.const import CONFIG_DIR
from tns.exceptions import ComponentNotReady

if TYPE_CHECKING:
    from pathlib import Path


def test_darknet_default_paths_native_and_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Darknet defaults fall back cleanly when container models are absent."""
    orig_exists = os.path.exists
    monkeypatch.setattr(
        os.path,
        "exists",
        lambda path: False if path.startswith("/detectors/") else orig_exists(path),
    )

    try:
        monkeypatch.delenv("TNS_MODELS_DIR", raising=False)
        importlib.reload(darknet_const)
        assert (
            os.path.join(CONFIG_DIR, "models", "darknet", "default.weights")
            == darknet_const.DEFAULT_MODEL_PATH
        )
        assert (
            os.path.join(CONFIG_DIR, "models", "darknet", "default.cfg")
            == darknet_const.DEFAULT_MODEL_CONFIG
        )
        assert (
            os.path.join(CONFIG_DIR, "models", "darknet", "coco.names")
            == darknet_const.DEFAULT_LABEL_PATH
        )

        monkeypatch.setenv("TNS_MODELS_DIR", str(tmp_path))
        importlib.reload(darknet_const)
        assert (
            os.path.join(str(tmp_path), "darknet", "default.weights")
            == darknet_const.DEFAULT_MODEL_PATH
        )
        assert (
            os.path.join(str(tmp_path), "darknet", "default.cfg")
            == darknet_const.DEFAULT_MODEL_CONFIG
        )
        assert (
            os.path.join(str(tmp_path), "darknet", "coco.names")
            == darknet_const.DEFAULT_LABEL_PATH
        )

        monkeypatch.setattr(
            os.path,
            "exists",
            lambda path: (
                True
                if path.startswith("/detectors/models/darknet/")
                else orig_exists(path)
            ),
        )
        importlib.reload(darknet_const)
        assert (
            darknet_const.DEFAULT_MODEL_PATH
            == "/detectors/models/darknet/default.weights"
        )
        assert (
            darknet_const.DEFAULT_MODEL_CONFIG
            == "/detectors/models/darknet/default.cfg"
        )
        assert (
            darknet_const.DEFAULT_LABEL_PATH == "/detectors/models/darknet/coco.names"
        )
    finally:
        monkeypatch.undo()
        importlib.reload(darknet_const)


def test_darknet_dnn_spawn_subprocess_uses_module_and_pythonpath(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """DarknetDNN.spawn_subprocess passes a list command with PYTHONPATH."""
    model_dir = tmp_path / "models with spaces"
    stub = MagicMock(
        _server_port=51234,
        _authkey_store=MagicMock(authkey="secretkey"),
        _config={
            CONFIG_MODEL_PATH: str(model_dir / "yolov4.weights"),
            CONFIG_MODEL_CONFIG: str(model_dir / "yolov4.cfg"),
        },
        model_width=416,
        model_height=416,
        dnn_preferable_backend=0,
        dnn_preferable_target=0,
        subprocess_name="subprocess.darknet.object_detector.process",
        _log_pipe=MagicMock(),
    )
    expected_root = os.path.abspath(
        os.path.join(os.path.dirname(darknet_component.__file__), "..", "..", "..")
    )

    monkeypatch.setenv("PYTHONPATH", "/existing/lib")
    with patch.object(darknet_component, "RestartablePopen") as mock_popen:
        DarknetDNN.spawn_subprocess(stub)

    mock_popen.assert_called_once()
    command = mock_popen.call_args.args[0]
    kwargs = mock_popen.call_args.kwargs

    assert isinstance(command, list)
    assert command[:4] == [
        sys.executable,
        "-u",
        "-m",
        "tns.components.darknet.darknet_subprocess",
    ]
    model_idx = command.index("--model-path")
    assert command[model_idx + 1] == str(model_dir / "yolov4.weights")
    cfg_idx = command.index("--model-config")
    assert command[cfg_idx + 1] == str(model_dir / "yolov4.cfg")

    pythonpath_entries = kwargs["env"]["PYTHONPATH"].split(os.pathsep)
    assert expected_root in pythonpath_entries
    assert "/existing/lib" in pythonpath_entries


def test_darknet_wrapper_library_candidates_by_os(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DarknetWrapper selects Windows .dll vs POSIX .so and errors clearly."""
    monkeypatch.delenv("TNS_DARKNET_LIB", raising=False)

    monkeypatch.setattr(sys, "platform", "win32")
    assert darknet_ctypes._darknet_library_candidates(half_precision=True) == [
        "darknet_half.dll",
        "darknet.dll",
        "libdarknet.dll",
    ]
    assert darknet_ctypes._darknet_library_candidates(half_precision=False) == [
        "darknet.dll",
        "libdarknet.dll",
    ]

    monkeypatch.setattr(sys, "platform", "linux")
    assert darknet_ctypes._darknet_library_candidates(half_precision=True) == [
        "libdarknet_half.so"
    ]
    assert darknet_ctypes._darknet_library_candidates(half_precision=False) == [
        "libdarknet.so"
    ]

    monkeypatch.setattr(sys, "platform", "win32")
    tried: list[str] = []

    def fake_cdll(name: str, mode: int) -> MagicMock:
        tried.append(name)
        if name == "darknet.dll":
            return MagicMock()
        raise OSError(f"cannot load {name} ({mode})")

    with patch.object(darknet_ctypes, "CDLL", side_effect=fake_cdll):
        wrapper = darknet_ctypes.DarknetWrapper(half_precision=True)
    assert wrapper._lib is not None
    assert tried == ["darknet_half.dll", "darknet.dll"]

    with (
        patch.object(darknet_ctypes, "CDLL", side_effect=OSError("missing dll")),
        pytest.raises(FileNotFoundError, match="TNS_DARKNET_LIB"),
    ):
        darknet_ctypes.DarknetWrapper(half_precision=False)

    monkeypatch.setenv("TNS_DARKNET_LIB", r"C:\custom\darknet_custom.dll")
    with patch.object(darknet_ctypes, "CDLL", return_value=MagicMock()) as mock_cdll:
        darknet_ctypes.DarknetWrapper(half_precision=False)
    mock_cdll.assert_called_once_with(
        r"C:\custom\darknet_custom.dll", darknet_ctypes.RTLD_GLOBAL
    )

    with (
        patch.object(darknet_ctypes, "CDLL", side_effect=OSError("bad override")),
        pytest.raises(FileNotFoundError, match="TNS_DARKNET_LIB"),
    ):
        darknet_ctypes.DarknetWrapper(half_precision=False)


def test_edgetpu_find_python_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """find_edgetpu_python respects env override, python3.9, and sys.executable."""
    orig_isfile = os.path.isfile

    # 1. Nonexistent TNS_EDGETPU_PYTHON raises ComponentNotReady
    missing_exe = str(tmp_path / "missing_python.exe")
    monkeypatch.setenv(ENV_EDGETPU_PYTHON, missing_exe)
    with pytest.raises(ComponentNotReady, match=ENV_EDGETPU_PYTHON):
        edgetpu_component.find_edgetpu_python()

    # 2. Valid TNS_EDGETPU_PYTHON wins over everything else
    custom_exe = tmp_path / "custom_python.exe"
    custom_exe.write_text("", encoding="utf-8")
    monkeypatch.setenv(ENV_EDGETPU_PYTHON, str(custom_exe))
    assert edgetpu_component.find_edgetpu_python() == str(custom_exe)

    # 3. /usr/bin/python3.9 when present
    monkeypatch.delenv(ENV_EDGETPU_PYTHON, raising=False)
    monkeypatch.setattr(
        os.path,
        "isfile",
        lambda path: True if path == "/usr/bin/python3.9" else orig_isfile(path),
    )
    assert edgetpu_component.find_edgetpu_python() == "/usr/bin/python3.9"

    # 4. shutil.which("python3.9") fallback
    monkeypatch.setattr(
        os.path,
        "isfile",
        lambda path: False if path == "/usr/bin/python3.9" else orig_isfile(path),
    )
    monkeypatch.setattr(
        edgetpu_component.shutil,
        "which",
        lambda name: "/opt/bin/python3.9" if name == "python3.9" else None,
    )
    assert edgetpu_component.find_edgetpu_python() == "/opt/bin/python3.9"

    # 5. sys.executable final fallback
    monkeypatch.setattr(edgetpu_component.shutil, "which", lambda _name: None)
    assert edgetpu_component.find_edgetpu_python() == sys.executable


def test_edgetpu_read_label_file_windows_backslashes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """read_label_file passes file_path via sys.argv instead of -c interpolation."""
    windows_path = r"C:\Users\Test User\AppData\Local\TNS\models\edgetpu\labels.txt"
    monkeypatch.setattr(
        edgetpu_component, "find_edgetpu_python", lambda: sys.executable
    )

    completed = sp.CompletedProcess(
        args=[sys.executable],
        returncode=0,
        stdout="{0: 'person', 1: 'bicycle'}\n",
        stderr="",
    )
    with patch.object(edgetpu_component.sp, "run", return_value=completed) as mock_run:
        labels = edgetpu_component.read_label_file(windows_path)

    assert labels == {0: "person", 1: "bicycle"}
    cmd = mock_run.call_args.args[0]
    assert cmd[0] == sys.executable
    assert cmd[1] == "-c"
    assert "sys.argv[1]" in cmd[2]
    assert windows_path not in cmd[2]
    assert cmd[3] == windows_path


def test_edgetpu_missing_pycoral_raises_component_not_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing pycoral reports ComponentNotReady and MakeInterpreterError."""
    monkeypatch.setattr(
        edgetpu_component, "find_edgetpu_python", lambda: sys.executable
    )
    error = sp.CalledProcessError(
        returncode=1,
        cmd=[sys.executable, "-c", "..."],
        stderr="ModuleNotFoundError: No module named 'pycoral'",
    )
    with (
        patch.object(edgetpu_component.sp, "run", side_effect=error),
        pytest.raises(ComponentNotReady, match="pycoral"),
    ):
        edgetpu_component.available_devices()

    with (
        patch.object(edgetpu_component.sp, "run", side_effect=error),
        pytest.raises(MakeInterpreterError, match="failed to initialize"),
    ):
        edgetpu_component.EdgeTPUDetection(
            MagicMock(),
            {
                edgetpu_const.CONFIG_DEVICE: None,
                edgetpu_const.CONFIG_MODEL_PATH: None,
                edgetpu_const.CONFIG_LABEL_PATH: "labels.txt",
            },
            edgetpu_const.CONFIG_OBJECT_DETECTOR,
        )


def test_edgetpu_spawn_subprocess_uses_module_and_pythonpath(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """EdgeTPU.spawn_subprocess invokes find_edgetpu_python -m with PYTHONPATH."""
    model_path = str(tmp_path / "models dir" / "mobiledet.tflite")
    stub = MagicMock(
        _server_port=51235,
        _authkey_store=MagicMock(authkey="edgetpukey"),
        _device=["usb:0", "usb:1"],
        _model=model_path,
        _domain="object_detector",
        subprocess_name="subprocess.edgetpu.object_detector.process",
        _log_pipe=MagicMock(),
    )
    expected_root = os.path.abspath(
        os.path.join(os.path.dirname(edgetpu_component.__file__), "..", "..", "..")
    )

    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(
        edgetpu_component, "find_edgetpu_python", lambda: r"C:\Python39\python.exe"
    )
    with patch.object(edgetpu_component, "RestartablePopen") as mock_popen:
        EdgeTPU.spawn_subprocess(stub)

    mock_popen.assert_called_once()
    command = mock_popen.call_args.args[0]
    kwargs = mock_popen.call_args.kwargs

    assert command[:4] == [
        r"C:\Python39\python.exe",
        "-u",
        "-m",
        "tns.components.edgetpu.edgetpu_subprocess",
    ]
    assert command[command.index("--device") + 1] == "usb:0,usb:1"
    assert command[command.index("--model") + 1] == model_path
    assert kwargs["env"]["PYTHONPATH"].split(os.pathsep)[0] == expected_root


def test_edgetpu_default_model_paths_native_and_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """EdgeTPU model and label defaults fall back to native TNS paths."""
    orig_exists = os.path.exists
    monkeypatch.setattr(
        os.path,
        "exists",
        lambda path: (
            False
            if path.startswith(("/detectors/", "/classifiers/"))
            else orig_exists(path)
        ),
    )

    try:
        monkeypatch.delenv("TNS_MODELS_DIR", raising=False)
        importlib.reload(edgetpu_const)
        assert (
            os.path.join(
                CONFIG_DIR, "models", "edgetpu", "efficientdet_lite3_cpu_model.tflite"
            )
            == edgetpu_const.DEFAULT_DETECTOR_CPU_MODEL
        )
        assert (
            os.path.join(CONFIG_DIR, "models", "edgetpu", "mobiledet_model.tflite")
            == edgetpu_const.DEFAULT_DETECTOR_EDGETPU_MODEL
        )
        assert (
            os.path.join(CONFIG_DIR, "models", "edgetpu", "labels.txt")
            == edgetpu_const.DEFAULT_DETECTOR_LABEL_PATH
        )
        assert (
            os.path.join(
                CONFIG_DIR,
                "models",
                "edgetpu",
                "classifiers",
                "tf2_mobilenet_v3_edgetpu_1.0_224_ptq_cpu.tflite",
            )
            == edgetpu_const.DEFAULT_CLASSIFIER_CPU_MODEL
        )
        assert (
            os.path.join(
                CONFIG_DIR,
                "models",
                "edgetpu",
                "classifiers",
                "tf2_mobilenet_v3_edgetpu_1.0_224_ptq_edgetpu.tflite",
            )
            == edgetpu_const.DEFAULT_CLASSIFIER_EDGETPU_MODEL
        )
        assert (
            os.path.join(CONFIG_DIR, "models", "edgetpu", "classifiers", "labels.txt")
            == edgetpu_const.DEFAULT_CLASSIFIER_LABEL_PATH
        )

        monkeypatch.setenv("TNS_MODELS_DIR", str(tmp_path))
        importlib.reload(edgetpu_const)
        assert (
            os.path.join(str(tmp_path), "edgetpu", "mobiledet_model.tflite")
            == edgetpu_const.DEFAULT_DETECTOR_EDGETPU_MODEL
        )
        assert (
            os.path.join(str(tmp_path), "edgetpu", "classifiers", "labels.txt")
            == edgetpu_const.DEFAULT_CLASSIFIER_LABEL_PATH
        )
    finally:
        monkeypatch.undo()
        importlib.reload(edgetpu_const)


def test_hailo_imports_without_hailo_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hailo imports cleanly and exposes CONFIG_SCHEMA without hailo_platform."""
    monkeypatch.setitem(sys.modules, "hailo_platform", None)
    monkeypatch.setitem(sys.modules, "hailo_platform.pyhailort", None)
    monkeypatch.setitem(sys.modules, "hailo_platform.pyhailort.pyhailort", None)
    monkeypatch.delitem(
        sys.modules, "tns.components.hailo.hailo_process", raising=False
    )

    reloaded = importlib.reload(hailo_component)
    assert reloaded.CONFIG_SCHEMA is not None


def test_hailo_detector_raises_component_not_ready_on_windows() -> None:
    """Hailo8Detector fails gracefully on Windows with ComponentNotReady."""
    with (
        patch.object(hailo_component, "is_windows", return_value=True),
        pytest.raises(ComponentNotReady, match="only supported on Linux"),
    ):
        Hailo8Detector(MagicMock(), {})


def test_hailo_detector_raises_component_not_ready_without_hailo_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hailo8Detector raises ComponentNotReady when hailo_platform is missing."""
    monkeypatch.setitem(sys.modules, "hailo_platform", None)
    monkeypatch.setitem(sys.modules, "hailo_platform.pyhailort", None)
    monkeypatch.setitem(sys.modules, "hailo_platform.pyhailort.pyhailort", None)
    monkeypatch.delitem(
        sys.modules, "tns.components.hailo.hailo_process", raising=False
    )

    with (
        patch.object(hailo_component, "is_windows", return_value=False),
        pytest.raises(ComponentNotReady, match="Optional dependency missing"),
    ):
        Hailo8Detector(MagicMock(), {})


def test_hailo_default_label_path_native_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Hailo DEFAULT_LABEL_PATH falls back to CONFIG_DIR/TNS_MODELS_DIR."""
    orig_exists = os.path.exists
    monkeypatch.setattr(
        os.path,
        "exists",
        lambda path: False if path.startswith("/detectors/") else orig_exists(path),
    )

    try:
        monkeypatch.delenv("TNS_MODELS_DIR", raising=False)
        importlib.reload(hailo_const)
        assert (
            os.path.join(CONFIG_DIR, "models", "darknet", "coco.names")
            == hailo_const.DEFAULT_LABEL_PATH
        )

        monkeypatch.setenv("TNS_MODELS_DIR", str(tmp_path))
        importlib.reload(hailo_const)
        assert (
            os.path.join(str(tmp_path), "darknet", "coco.names")
            == hailo_const.DEFAULT_LABEL_PATH
        )
    finally:
        monkeypatch.undo()
        importlib.reload(hailo_const)

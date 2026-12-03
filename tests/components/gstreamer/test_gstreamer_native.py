"""Native Windows/Ubuntu parity tests for GStreamer component."""

from __future__ import annotations

import importlib
import logging
import sys
from unittest.mock import MagicMock, patch

import pytest

import tns.components.gstreamer as gst
import tns.components.gstreamer.camera as gst_cam
import tns.components.gstreamer.const as gst_const
import tns.components.gstreamer.pipeline as gst_pipeline
import tns.components.gstreamer.stream as gst_stream
from tns.components.gstreamer import gst_process
from tns.components.gstreamer.const import ENV_GSTREAMER_PATH
from tns.components.gstreamer.pipeline import BasePipeline
from tns.const import ENV_VAAPI_SUPPORTED
from tns.exceptions import DomainNotReady


def test_gstreamer_imports_and_validates_without_gi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GStreamer component and camera schemas load and validate without PyGObject."""
    monkeypatch.setitem(sys.modules, "gi", None)
    monkeypatch.setitem(sys.modules, "gi.repository", None)

    try:
        reloaded_const = importlib.reload(gst_const)
        reloaded_process = importlib.reload(gst_process)
        importlib.reload(gst_pipeline)
        importlib.reload(gst_stream)
        reloaded_cam = importlib.reload(gst_cam)
        reloaded_gst = importlib.reload(gst)

        assert reloaded_const.GI_AVAILABLE is False
        assert reloaded_const.Gst is None
        assert reloaded_process.Gst is None
        assert reloaded_process.GI_IMPORT_ERROR is not None
        assert reloaded_gst.CONFIG_SCHEMA is not None
        assert reloaded_cam.CONFIG_SCHEMA is not None

        sample_config = {
            "gstreamer": {
                "camera": {
                    "cam_1": {
                        "name": "Front Door",
                        "host": "192.168.1.10",
                        "port": 554,
                        "path": "/stream1",
                        "gstreamer_loglevel": "warning",
                    }
                }
            }
        }
        validated = reloaded_gst.CONFIG_SCHEMA(sample_config)
        validated_cam = reloaded_cam.CONFIG_SCHEMA(validated["gstreamer"]["camera"])
        assert validated_cam["cam_1"]["host"] == "192.168.1.10"
        assert validated_cam["cam_1"]["gstreamer_loglevel"] == "warning"
    finally:
        monkeypatch.undo()
        importlib.reload(gst_const)
        importlib.reload(gst_process)
        importlib.reload(gst_pipeline)
        importlib.reload(gst_stream)
        importlib.reload(gst_cam)
        importlib.reload(gst)


def test_gstreamer_stream_raises_domain_not_ready_when_gi_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instantiating GStreamer Stream without gi raises DomainNotReady cleanly."""
    monkeypatch.setattr(gst_stream, "GI_AVAILABLE", False)

    with pytest.raises(DomainNotReady, match="PyGObject"):
        gst_stream.Stream({}, MagicMock(), "cam_1")


def test_gstreamer_create_symlink_skipped_outside_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_symlink() is a clean no-op outside containers even without env var."""
    monkeypatch.delenv(ENV_GSTREAMER_PATH, raising=False)
    monkeypatch.setattr(gst_stream, "is_container", lambda: False)

    with patch("tns.components.gstreamer.stream.os.symlink") as mock_symlink:
        gst_stream.Stream.create_symlink("gstreamer_cam_1")

    mock_symlink.assert_not_called()


def test_run_gstreamer_raises_when_gst_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_gstreamer raises a descriptive RuntimeError when Gst is unavailable."""
    monkeypatch.setattr(gst_process, "Gst", None)
    monkeypatch.setattr(
        gst_process,
        "GI_IMPORT_ERROR",
        ModuleNotFoundError("No module named 'gi'"),
    )
    config = gst_process.GstProcessConfig(
        camera_identifier="cam_1",
        alias="gstreamer_cam_1",
        pipeline="videotestsrc ! fakesink",
        gst_loglevel="warning",
        temp_segments_folder="/tmp/segments",
        extension="mp4",
        sensitive_strings=(),
        log_level=logging.INFO,
    )

    with pytest.raises(RuntimeError, match="PyGObject / GStreamer runtime unavailable"):
        gst_process.run_gstreamer(config, MagicMock(), MagicMock())


@pytest.mark.parametrize(
    ("windows", "vaapi_supported", "codec", "expected"),
    [
        (True, "true", "h264", ["avdec_h264", "!"]),
        (True, "true", "hevc", ["avdec_h265", "!"]),
        (False, "true", "h264", ["vaapih264dec", "!"]),
        (False, "true", "hevc", ["vaapih265dec", "!"]),
        (False, None, "h264", ["avdec_h264", "!"]),
    ],
)
def test_base_pipeline_decoder_element_guards_vaapi_on_windows(
    monkeypatch: pytest.MonkeyPatch,
    windows: bool,
    vaapi_supported: str | None,
    codec: str,
    expected: list[str],
) -> None:
    """Windows never selects Linux vaapi*dec elements and falls back to avdec_*."""
    monkeypatch.setattr(gst_pipeline, "is_windows", lambda: windows)
    if vaapi_supported is None:
        monkeypatch.delenv(ENV_VAAPI_SUPPORTED, raising=False)
    else:
        monkeypatch.setenv(ENV_VAAPI_SUPPORTED, vaapi_supported)

    stream_mock = MagicMock()
    stream_mock.mainstream.codec = codec
    pipeline = BasePipeline({}, stream_mock, MagicMock())

    assert pipeline.decoder_element() == expected

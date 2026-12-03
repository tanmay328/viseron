"""Native Windows/Ubuntu parity tests for FFmpeg camera and stream."""

from __future__ import annotations

import logging
import os
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from tns.components.ffmpeg.camera import get_default_hwaccel_args
from tns.components.ffmpeg.const import (
    CONFIG_AUDIO_CODEC,
    CONFIG_CODEC,
    CONFIG_FFMPEG_LOGLEVEL,
    CONFIG_FFMPEG_RECOVERABLE_ERRORS,
    CONFIG_FFPROBE_LOGLEVEL,
    CONFIG_FPS,
    CONFIG_GLOBAL_ARGS,
    CONFIG_HEIGHT,
    CONFIG_HOST,
    CONFIG_HWACCEL_ARGS,
    CONFIG_INPUT_ARGS,
    CONFIG_PASSWORD,
    CONFIG_PATH,
    CONFIG_PIX_FMT,
    CONFIG_PORT,
    CONFIG_PROTOCOL,
    CONFIG_RAW_COMMAND,
    CONFIG_RECORDER,
    CONFIG_RECORDER_AUDIO_CODEC,
    CONFIG_RECORDER_AUDIO_FILTERS,
    CONFIG_RECORDER_CODEC,
    CONFIG_RECORDER_OUPTUT_ARGS,
    CONFIG_RECORDER_VIDEO_FILTERS,
    CONFIG_RTSP_TRANSPORT,
    CONFIG_STREAM_FORMAT,
    CONFIG_SUBSTREAM,
    CONFIG_USERNAME,
    CONFIG_VIDEO_FILTERS,
    CONFIG_WIDTH,
    DEFAULT_CODEC,
    DEFAULT_FFMPEG_LOGLEVEL,
    DEFAULT_FFPROBE_LOGLEVEL,
    DEFAULT_GLOBAL_ARGS,
    DEFAULT_HWACCEL_ARGS,
    DEFAULT_INPUT_ARGS,
    DEFAULT_PROTOCOL,
    DEFAULT_RAW_COMMAND,
    DEFAULT_RECORDER_AUDIO_CODEC,
    DEFAULT_RECORDER_AUDIO_FILTERS,
    DEFAULT_RECORDER_OUTPUT_ARGS,
    DEFAULT_RECORDER_VIDEO_FILTERS,
    DEFAULT_RTSP_TRANSPORT,
    DEFAULT_STREAM_FORMAT,
    DEFAULT_VIDEO_FILTERS,
    ENV_FFMPEG_PATH,
    ENV_HWACCEL_BACKEND,
    HWACCEL_CUDA,
    HWACCEL_D3D11VA,
    HWACCEL_DXVA2,
    HWACCEL_QSV,
    HWACCEL_VAAPI,
    ORIN_RAWVIDEO_OUTPUT,
)
from tns.components.ffmpeg.pipe import FFmpegPipe
from tns.components.ffmpeg.stream import FFprobe, Stream
from tns.const import (
    ENV_CUDA_SUPPORTED,
    ENV_FFMPEG_BACKEND,
    ENV_VAAPI_SUPPORTED,
)
from tns.helpers.validators import UNDEFINED

from tests.common import MockCamera


def _build_stream_config(substream: bool = False) -> dict[str, Any]:
    config: dict[str, Any] = {
        CONFIG_HOST: "192.168.1.10",
        CONFIG_PORT: 554,
        CONFIG_PATH: "/stream1",
        CONFIG_USERNAME: "user",
        CONFIG_PASSWORD: "password",
        CONFIG_PROTOCOL: DEFAULT_PROTOCOL,
        CONFIG_STREAM_FORMAT: DEFAULT_STREAM_FORMAT,
        CONFIG_WIDTH: 1920,
        CONFIG_HEIGHT: 1080,
        CONFIG_FPS: 15,
        CONFIG_INPUT_ARGS: DEFAULT_INPUT_ARGS,
        CONFIG_HWACCEL_ARGS: DEFAULT_HWACCEL_ARGS,
        CONFIG_CODEC: "h264",
        CONFIG_AUDIO_CODEC: "aac",
        CONFIG_RTSP_TRANSPORT: DEFAULT_RTSP_TRANSPORT,
        CONFIG_VIDEO_FILTERS: list(DEFAULT_VIDEO_FILTERS),
        CONFIG_PIX_FMT: "nv12",
        CONFIG_GLOBAL_ARGS: list(DEFAULT_GLOBAL_ARGS),
        CONFIG_FFMPEG_LOGLEVEL: DEFAULT_FFMPEG_LOGLEVEL,
        CONFIG_FFMPEG_RECOVERABLE_ERRORS: [],
        CONFIG_FFPROBE_LOGLEVEL: DEFAULT_FFPROBE_LOGLEVEL,
        CONFIG_RAW_COMMAND: DEFAULT_RAW_COMMAND,
        CONFIG_RECORDER: {
            CONFIG_RECORDER_CODEC: UNDEFINED,
            CONFIG_RECORDER_AUDIO_CODEC: DEFAULT_RECORDER_AUDIO_CODEC,
            CONFIG_RECORDER_VIDEO_FILTERS: list(DEFAULT_RECORDER_VIDEO_FILTERS),
            CONFIG_RECORDER_AUDIO_FILTERS: list(DEFAULT_RECORDER_AUDIO_FILTERS),
            CONFIG_RECORDER_OUPTUT_ARGS: list(DEFAULT_RECORDER_OUTPUT_ARGS),
        },
        CONFIG_SUBSTREAM: None,
    }
    if substream:
        config[CONFIG_SUBSTREAM] = {
            CONFIG_PROTOCOL: DEFAULT_PROTOCOL,
            CONFIG_STREAM_FORMAT: DEFAULT_STREAM_FORMAT,
            CONFIG_PORT: 554,
            CONFIG_PATH: "/stream2",
            CONFIG_WIDTH: 640,
            CONFIG_HEIGHT: 360,
            CONFIG_FPS: 15,
            CONFIG_INPUT_ARGS: DEFAULT_INPUT_ARGS,
            CONFIG_HWACCEL_ARGS: DEFAULT_HWACCEL_ARGS,
            CONFIG_CODEC: "h264",
            CONFIG_AUDIO_CODEC: "aac",
            CONFIG_RTSP_TRANSPORT: DEFAULT_RTSP_TRANSPORT,
            CONFIG_PIX_FMT: "nv12",
            CONFIG_RAW_COMMAND: DEFAULT_RAW_COMMAND,
        }
    return config


def test_stream_resolves_native_executables_without_symlinks(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Native runs use find_ffmpeg_binary() and skip /home/abc/bin symlinks."""
    monkeypatch.delenv(ENV_FFMPEG_PATH, raising=False)
    monkeypatch.delenv(ENV_FFMPEG_BACKEND, raising=False)
    monkeypatch.setattr("tns.components.ffmpeg.stream.is_container", lambda: False)
    monkeypatch.setattr(
        "tns.components.ffmpeg.stream.find_ffmpeg_binary",
        lambda: r"C:\TNS\bin\ffmpeg.exe",
    )

    config = _build_stream_config(substream=True)
    camera = MockCamera(
        identifier="front_cam",
        temp_segments_folder=str(tmp_path),
        config={CONFIG_RECORDER: {CONFIG_RECORDER_OUPTUT_ARGS: []}},
    )

    with patch("tns.components.ffmpeg.stream.os.symlink") as mock_symlink:
        stream = Stream(config, camera, "front_cam")

    mock_symlink.assert_not_called()
    assert stream.build_command()[0] == r"C:\TNS\bin\ffmpeg.exe"
    assert stream.build_segment_command()[0] == r"C:\TNS\bin\ffmpeg.exe"


def test_stream_uses_container_symlink_when_in_container(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Container mode symlinks /home/abc/bin/<alias> and uses it in commands."""
    monkeypatch.delenv(ENV_FFMPEG_PATH, raising=False)
    monkeypatch.delenv(ENV_FFMPEG_BACKEND, raising=False)
    monkeypatch.setattr("tns.components.ffmpeg.stream.is_container", lambda: True)
    monkeypatch.setattr(
        "tns.components.ffmpeg.stream.find_ffmpeg_binary",
        lambda: "/usr/bin/ffmpeg",
    )
    monkeypatch.setattr(
        "tns.components.ffmpeg.stream.os.path.isdir",
        lambda path: path == "/home/abc/bin",
    )
    monkeypatch.setattr(
        "tns.components.ffmpeg.stream.os.path.exists",
        lambda path: path.startswith("/home/abc/bin/"),
    )

    config = _build_stream_config(substream=True)
    camera = MockCamera(
        identifier="front_cam",
        temp_segments_folder=str(tmp_path),
        config={CONFIG_RECORDER: {CONFIG_RECORDER_OUPTUT_ARGS: []}},
    )

    with patch("tns.components.ffmpeg.stream.os.symlink") as mock_symlink:
        stream = Stream(config, camera, "front_cam")

    assert mock_symlink.call_count == 2
    assert stream.build_command()[0] == "/home/abc/bin/ffmpeg_front_cam"
    assert stream.build_segment_command()[0] == "/home/abc/bin/ffmpeg_front_cam_seg"


@pytest.mark.parametrize(
    ("resolved_ffprobe", "expected_executable"),
    [
        (r"C:\TNS\bin\ffprobe.exe", r"C:\TNS\bin\ffprobe.exe"),
        (None, "ffprobe"),
    ],
)
def test_ffprobe_run_ffprobe_uses_find_ffprobe_binary(
    monkeypatch: pytest.MonkeyPatch,
    resolved_ffprobe: str | None,
    expected_executable: str,
) -> None:
    """FFprobe resolves its binary via find_ffprobe_binary() with safe fallback."""
    monkeypatch.setattr(
        "tns.components.ffmpeg.stream.find_ffprobe_binary",
        lambda: resolved_ffprobe,
    )
    config = _build_stream_config()
    ffprobe = FFprobe(config, "front_cam", 1)

    mock_pipe = MagicMock()
    mock_pipe.communicate.return_value = (b'{"streams": []}', b"")

    with (
        patch("tns.components.ffmpeg.stream.LogPipe"),
        patch(
            "tns.components.ffmpeg.stream.RestartablePopen", return_value=mock_pipe
        ) as popen,
    ):
        output = ffprobe.run_ffprobe("rtsp://192.168.1.10:554/stream1", config)

    assert output == {"streams": []}
    assert popen.call_args.args[0][0] == expected_executable


@pytest.mark.parametrize(
    ("windows", "expected_pattern"),
    [
        (True, "%Y%m%d%H%M%S.m4s"),
        (False, "%s.m4s"),
    ],
)
def test_segment_args_strftime_pattern_by_platform(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    windows: bool,
    expected_pattern: str,
) -> None:
    """Windows uses %Y%m%d%H%M%S.m4s instead of MSVCRT-unsupported %s.m4s."""
    monkeypatch.setattr("tns.components.ffmpeg.stream.is_windows", lambda: windows)
    monkeypatch.setattr("tns.components.ffmpeg.stream.is_container", lambda: False)
    monkeypatch.delenv(ENV_FFMPEG_BACKEND, raising=False)

    config = _build_stream_config()
    camera = MockCamera(
        identifier="front_cam",
        temp_segments_folder=str(tmp_path),
        config={CONFIG_RECORDER: {CONFIG_RECORDER_OUPTUT_ARGS: []}},
    )
    stream = Stream(config, camera, "front_cam")
    args = stream.segment_args()

    strftime_idx = args.index("-strftime")
    assert args[strftime_idx + 1] == "1"
    segment_filename_idx = args.index("-hls_segment_filename")
    assert args[segment_filename_idx + 1] == os.path.join(
        str(tmp_path), expected_pattern
    )


@pytest.mark.parametrize(
    (
        "hwaccel_backend",
        "cuda_supported",
        "vaapi_supported",
        "windows",
        "render_device_exists",
        "expected",
    ),
    [
        ("d3d11va", None, None, True, False, HWACCEL_D3D11VA),
        ("dxva2", None, None, True, False, HWACCEL_DXVA2),
        ("cuda", None, None, True, False, HWACCEL_CUDA),
        ("qsv", None, None, False, False, HWACCEL_QSV),
        ("vaapi", None, None, True, True, DEFAULT_HWACCEL_ARGS),
        ("vaapi", None, None, False, False, DEFAULT_HWACCEL_ARGS),
        ("vaapi", None, None, False, True, HWACCEL_VAAPI),
        ("cpu", None, "true", False, True, DEFAULT_HWACCEL_ARGS),
        ("none", None, "true", False, True, DEFAULT_HWACCEL_ARGS),
        (None, None, "true", True, True, DEFAULT_HWACCEL_ARGS),
        (None, None, "true", False, False, DEFAULT_HWACCEL_ARGS),
        (None, None, "true", False, True, HWACCEL_VAAPI),
        (None, "true", "true", False, True, DEFAULT_HWACCEL_ARGS),
        (None, None, None, True, False, DEFAULT_HWACCEL_ARGS),
        (None, None, None, False, False, DEFAULT_HWACCEL_ARGS),
    ],
)
def test_get_default_hwaccel_args(
    monkeypatch: pytest.MonkeyPatch,
    hwaccel_backend: str | None,
    cuda_supported: str | None,
    vaapi_supported: str | None,
    windows: bool,
    render_device_exists: bool,
    expected: list[str],
) -> None:
    """Hardware accel selection honors OS guards and falls back to CPU cleanly."""
    for var, val in (
        (ENV_HWACCEL_BACKEND, hwaccel_backend),
        (ENV_CUDA_SUPPORTED, cuda_supported),
        (ENV_VAAPI_SUPPORTED, vaapi_supported),
    ):
        if val is None:
            monkeypatch.delenv(var, raising=False)
        else:
            monkeypatch.setenv(var, val)

    monkeypatch.setattr("tns.components.ffmpeg.camera.is_windows", lambda: windows)
    monkeypatch.setattr(
        "tns.components.ffmpeg.camera.os.path.exists",
        lambda path: render_device_exists if path == "/dev/dri/renderD128" else False,
    )

    assert get_default_hwaccel_args() == expected


def test_get_decoder_codec_hwaccel_backend_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TNS_HWACCEL_BACKEND=cuda enables CUDA CUVID decoder codec mapping."""
    monkeypatch.delenv(ENV_CUDA_SUPPORTED, raising=False)
    monkeypatch.setenv(ENV_HWACCEL_BACKEND, "cuda")

    stream = Stream.__new__(Stream)
    stream._ffmpeg_backend = None
    config = {CONFIG_CODEC: DEFAULT_CODEC, CONFIG_STREAM_FORMAT: "rtsp"}
    assert stream.get_decoder_codec(config, "h264") == ["-c:v", "h264_cuvid"]
    assert stream.get_decoder_codec(config, "hevc") == ["-c:v", "hevc_cuvid"]


def test_ffmpeg_pipe_rawvideo_fd_rejected_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """jetson_orin_r39 rawvideo FD transport fails cleanly on Windows."""
    monkeypatch.setattr("tns.components.ffmpeg.pipe.is_windows", lambda: True)
    pipe = FFmpegPipe(
        "cam",
        logging.getLogger(__name__),
        logging.INFO,
        decoder_command=["ffmpeg", ORIN_RAWVIDEO_OUTPUT],
        dedicated_rawvideo_fd=True,
    )

    with pytest.raises(RuntimeError, match="not supported on Windows"):
        pipe._start_decoder_with_rawvideo_fd()

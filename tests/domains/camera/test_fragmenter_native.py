"""Native Windows and POSIX parity tests for platform helpers and camera fragmenter."""

from __future__ import annotations

import datetime
import ntpath
import os
import shutil
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import MagicMock, patch

import pytest

from tns.components.storage.const import COMPONENT as STORAGE_COMPONENT
from tns.domains.camera import AbstractCamera
from tns.domains.camera.const import (
    CONFIG_FILENAME_PATTERN,
    CONFIG_NAME,
    CONFIG_PASSWORD,
    CONFIG_RECORDER,
    CONFIG_STILL_IMAGE,
    CONFIG_STORAGE,
    CONFIG_URL,
)
from tns.domains.camera.fragmenter import Fragment, Fragmenter
from tns.domains.camera.fragmenter_process import (
    FragmenterWork,
    _extract_program_date_time,
    _get_mp4_files_to_fragment,
    _get_open_files,
    _get_orig_ctime,
    _read_segment_payload,
)
from tns.domains.camera.recorder import AbstractRecorder
from tns.helpers import platform as platform_helpers
from tns.helpers.platform import (
    find_executable,
    find_ffmpeg_binary,
    find_ffprobe_binary,
    find_mp4box_binary,
    get_default_data_dir,
    get_default_tier_path,
    is_windows,
    sanitize_filename,
)

from tests.common import MockCamera

if TYPE_CHECKING:
    from tns import TNS


class _NativeRecorder(AbstractRecorder):
    """Minimal concrete recorder for testing AbstractRecorder.video_name."""

    def __init__(self, vis: TNS, config: dict[str, Any], camera: Any) -> None:
        super().__init__(vis, "test", config, camera)

    def _start(self, recording, shared_frame, objects_in_fov) -> None:
        pass

    def _stop(self, recording) -> None:
        pass

    @property
    def lookback(self) -> Literal[5]:
        """Return lookback."""
        return 5


class _NativeTestCamera(AbstractCamera):
    """Minimal concrete camera for verifying AbstractCamera temp folder paths."""

    def _start_camera(self) -> None:
        pass

    def _stop_camera(self) -> None:
        pass

    def start_recorder(self, shared_frame, objects_in_fov, trigger_type) -> None:
        pass

    def stop_recorder(self) -> None:
        pass

    @property
    def output_fps(self) -> int:
        """Return output fps."""
        return 1

    @property
    def resolution(self) -> tuple[int, int]:
        """Return camera resolution."""
        return (1920, 1080)

    @property
    def mainstream_resolution(self) -> tuple[int, int]:
        """Return mainstream resolution."""
        return (1920, 1080)

    @property
    def recorder(self) -> AbstractRecorder:
        """Return recorder."""
        return MagicMock(spec=AbstractRecorder)

    @property
    def is_recording(self) -> bool:
        """Return recording state."""
        return False


def test_get_default_data_dir_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """TNS_DATA_DIR overrides platform-specific default data directories."""
    monkeypatch.setenv("TNS_DATA_DIR", "/custom/tns/data")
    assert get_default_data_dir() == "/custom/tns/data"


def test_get_default_data_dir_windows_and_posix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""Data dir resolves to LOCALAPPDATA\TNS\data on Windows and XDG on POSIX."""
    monkeypatch.delenv("TNS_DATA_DIR", raising=False)

    monkeypatch.setattr(platform_helpers, "is_windows", lambda: True)
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\Alice\AppData\Local")
    assert get_default_data_dir() == os.path.join(
        r"C:\Users\Alice\AppData\Local", "TNS", "data"
    )

    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(os.path, "expanduser", lambda _p: r"C:\Users\Alice")
    assert get_default_data_dir() == os.path.join(r"C:\Users\Alice", "TNS", "data")

    monkeypatch.setattr(platform_helpers, "is_windows", lambda: False)
    monkeypatch.setenv("XDG_DATA_HOME", "/var/lib/xdg")
    assert get_default_data_dir() == os.path.join("/var/lib/xdg", "tns")

    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setattr(os.path, "expanduser", lambda _p: "/home/alice")
    assert get_default_data_dir() == os.path.join(
        "/home/alice", ".local", "share", "tns"
    )


def test_get_default_tier_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tier path defaults to '/' in containers/mount setups and data dir natively."""
    monkeypatch.setenv("TNS_DATA_DIR", "/native/tns/data")

    monkeypatch.setattr(platform_helpers, "is_container", lambda: True)
    assert get_default_tier_path() == "/"

    monkeypatch.setattr(platform_helpers, "is_container", lambda: False)
    monkeypatch.setattr(platform_helpers, "is_windows", lambda: False)
    real_isdir = os.path.isdir
    monkeypatch.setattr(
        os.path,
        "isdir",
        lambda path: True if path == "/segments" else real_isdir(path),
    )
    assert get_default_tier_path() == "/"

    monkeypatch.setattr(
        os.path,
        "isdir",
        lambda path: False if path == "/segments" else real_isdir(path),
    )
    assert get_default_tier_path() == "/native/tns/data"

    monkeypatch.setattr(platform_helpers, "is_windows", lambda: True)
    assert get_default_tier_path() == "/native/tns/data"


@pytest.mark.parametrize(
    ("env_var", "finder", "binary_name"),
    [
        ("TNS_FFMPEG_PATH", find_ffmpeg_binary, "ffmpeg"),
        ("TNS_FFPROBE_PATH", find_ffprobe_binary, "ffprobe"),
        ("TNS_MP4BOX_PATH", find_mp4box_binary, "MP4Box"),
    ],
)
def test_find_media_binary_env_override_and_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    env_var: str,
    finder,
    binary_name: str,
) -> None:
    """Env overrides return existing files and return None when path is missing."""
    custom_bin = tmp_path / f"{binary_name}.exe"
    custom_bin.write_text("stub", encoding="utf-8")

    monkeypatch.setenv(env_var, str(custom_bin))
    assert finder() == str(custom_bin)

    missing_bin = tmp_path / f"missing_{binary_name}"
    monkeypatch.setenv(env_var, str(missing_bin))
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/fallback")
    assert finder() is None


def test_find_executable_directory_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Candidate directories are searched in strict priority before shutil.which."""
    monkeypatch.delenv("TNS_TOOL_PATH", raising=False)
    monkeypatch.setattr(platform_helpers, "is_windows", lambda: True)

    exe_dir = tmp_path / "venv_scripts"
    exe_bin_dir = exe_dir / "bin"
    tns_dir = tmp_path / "repo" / "viseron" / "tns"
    tns_bin_dir = tns_dir / "bin"
    native_bin_dir = tmp_path / "repo" / "native" / "bin"
    cfg_dir = tmp_path / "cfg"
    cfg_bin_dir = cfg_dir / "bin"

    for directory in (
        exe_dir,
        exe_bin_dir,
        tns_dir,
        tns_bin_dir,
        native_bin_dir,
        cfg_bin_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    fake_python = exe_dir / "python.exe"
    fake_python.write_text("", encoding="utf-8")
    fake_tns_init = tns_dir / "__init__.py"
    fake_tns_init.write_text("", encoding="utf-8")

    monkeypatch.setattr(sys, "executable", str(fake_python))
    monkeypatch.setattr(
        platform_helpers, "get_default_config_dir", lambda: str(cfg_dir)
    )
    monkeypatch.setattr(shutil, "which", lambda _name: r"C:\PATH\tool.exe")

    fake_tns_mod = SimpleNamespace(__file__=str(fake_tns_init))
    monkeypatch.setitem(sys.modules, "tns", fake_tns_mod)

    # Lowest fallback: shutil.which
    assert find_executable("tool", "TNS_TOOL_PATH") == r"C:\PATH\tool.exe"

    # Priority 5: CONFIG_DIR/bin
    cfg_tool = cfg_bin_dir / "tool.exe"
    cfg_tool.write_text("", encoding="utf-8")
    assert find_executable("tool", "TNS_TOOL_PATH") == str(cfg_tool)

    # Priority 4: repo_root/native/bin
    native_tool = native_bin_dir / "tool.exe"
    native_tool.write_text("", encoding="utf-8")
    assert find_executable("tool", "TNS_TOOL_PATH") == str(native_tool)

    # Priority 3: tns_dir/bin
    tns_tool = tns_bin_dir / "tool.exe"
    tns_tool.write_text("", encoding="utf-8")
    assert find_executable("tool", "TNS_TOOL_PATH") == str(tns_tool)

    # Priority 2: exe_dir/bin
    exe_bin_tool = exe_bin_dir / "tool.exe"
    exe_bin_tool.write_text("", encoding="utf-8")
    assert find_executable("tool", "TNS_TOOL_PATH") == str(exe_bin_tool)

    # Priority 1: exe_dir
    exe_tool = exe_dir / "tool.exe"
    exe_tool.write_text("", encoding="utf-8")
    assert find_executable("tool", "TNS_TOOL_PATH") == str(exe_tool)


def test_find_mp4box_binary_os_fallbacks(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """MP4Box checks GPAC on Windows and /usr/bin/MP4Box on POSIX when absent."""
    monkeypatch.delenv("TNS_MP4BOX_PATH", raising=False)
    monkeypatch.setattr(platform_helpers, "find_executable", lambda *_args: None)

    program_files = tmp_path / "Program Files"
    gpac_bin = program_files / "GPAC" / "MP4Box.exe"
    gpac_bin.parent.mkdir(parents=True)
    gpac_bin.write_text("stub", encoding="utf-8")

    monkeypatch.setattr(platform_helpers, "is_windows", lambda: True)
    monkeypatch.setenv("PROGRAMFILES", str(program_files))
    assert find_mp4box_binary() == str(gpac_bin)

    monkeypatch.setattr(platform_helpers, "is_windows", lambda: False)
    real_isfile = os.path.isfile
    monkeypatch.setattr(
        os.path,
        "isfile",
        lambda path: True if path == "/usr/bin/MP4Box" else real_isfile(path),
    )
    assert find_mp4box_binary() == "/usr/bin/MP4Box"


def test_sanitize_filename_windows_and_posix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NTFS-illegal chars and trailing dots/spaces are sanitized only on Windows."""
    monkeypatch.setattr(platform_helpers, "is_windows", lambda: True)
    assert sanitize_filename("12:34:56.mp4") == "12-34-56.mp4"
    assert sanitize_filename('a<b>c:d"e/f\\g|h?i*j.. ') == "a-b-c-d-e-f-g-h-i-j"

    monkeypatch.setattr(platform_helpers, "is_windows", lambda: False)
    assert sanitize_filename("12:34:56.mp4") == "12:34:56.mp4"


def test_camera_temp_folders_use_os_path_join(vis: TNS, tmp_path) -> None:
    """Camera temp segments and timelapse paths join cleanly with Windows paths."""
    mock_storage = MagicMock()
    mock_storage.get_event_clips_path.return_value = str(tmp_path / "event_clips")
    mock_storage.get_segments_path.return_value = str(tmp_path / "segments")
    mock_storage.get_thumbnails_path.return_value = str(tmp_path / "thumbnails")
    mock_storage.get_snapshots_path.return_value = str(tmp_path / "snapshots")
    mock_storage.get_timelapse_path.return_value = str(tmp_path / "timelapse")
    vis.data[STORAGE_COMPONENT] = mock_storage

    config = {
        CONFIG_NAME: "Front Cam",
        CONFIG_STORAGE: None,
        CONFIG_PASSWORD: None,
        CONFIG_STILL_IMAGE: {CONFIG_URL: None},
    }
    with (
        patch.object(vis, "add_entity"),
        patch.object(vis, "register_domain"),
        patch("tns.domains.camera.Fragmenter"),
    ):
        cam = _NativeTestCamera(vis, "ffmpeg", config, "front_cam")

    assert cam.temp_segments_folder.endswith(os.path.join("segments", "front_cam"))
    assert ":" not in cam.temp_segments_folder[2:]
    assert cam.temp_timelapse_folder is not None
    assert cam.temp_timelapse_folder.endswith(os.path.join("timelapse", "front_cam"))
    assert ":" not in cam.temp_timelapse_folder[2:]


def test_get_open_files_windows_case_insensitive_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_get_open_files matches Windows backslash paths case-insensitively."""
    monkeypatch.setattr("tns.domains.camera.fragmenter_process.os.path", ntpath)
    monkeypatch.setattr("tns.domains.camera.fragmenter_process.os.sep", "\\")

    proc = MagicMock()
    proc.open_files.return_value = [
        SimpleNamespace(path=r"C:\Temp\seg\1.m4s"),
        SimpleNamespace(path=r"C:\Temp\seg_other\2.m4s"),
        SimpleNamespace(path=r"D:\Other\3.m4s"),
    ]
    assert _get_open_files(r"c:\temp\seg", proc) == ["1.m4s"]


def test_get_mp4_files_to_fragment_detects_ffmpeg_exe(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """_get_mp4_files_to_fragment recognizes ffmpeg.exe and skips open files."""
    for name in ("init.mp4", "1.m4s", "2.m4s"):
        (tmp_path / name).write_bytes(b"data")

    open_path = os.path.join(
        str(tmp_path).upper() if is_windows() else str(tmp_path), "1.m4s"
    )
    ffmpeg_proc = MagicMock()
    ffmpeg_proc.name.return_value = "ffmpeg.exe"
    ffmpeg_proc.open_files.return_value = [SimpleNamespace(path=open_path)]

    other_proc = MagicMock()
    other_proc.name.return_value = "python.exe"

    monkeypatch.setattr(
        "tns.domains.camera.fragmenter_process.psutil.process_iter",
        lambda: [other_proc, ffmpeg_proc],
    )
    assert _get_mp4_files_to_fragment(str(tmp_path)) == ["2.m4s"]


def test_get_orig_ctime_and_program_date_time() -> None:
    """Segment timestamps parse epoch, 14-digit strftime, and explicit offsets."""
    epoch_dt = _get_orig_ctime("1723111156.m4s", None)
    assert epoch_dt == datetime.datetime(
        2024, 8, 8, 9, 59, 16, tzinfo=datetime.timezone.utc
    )

    strftime_dt = _get_orig_ctime("20261203101530.m4s", None)
    assert strftime_dt == datetime.datetime(
        2026, 12, 3, 10, 15, 30, tzinfo=datetime.timezone.utc
    )

    override_dt = datetime.datetime(2025, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
    assert _get_orig_ctime("20261203101530.m4s", override_dt) == override_dt

    playlist = (
        "#EXTM3U\n"
        "#EXT-X-PROGRAM-DATE-TIME:2026-12-03T15:45:30.500+0530\n"
        "20261203154530.m4s\n"
    )
    assert _extract_program_date_time(playlist, "20261203154530.m4s") == (
        datetime.datetime(2026, 12, 3, 10, 15, 30, 500000, tzinfo=datetime.timezone.utc)
    )


def test_extract_timelapse_frame_pipes_stdin_without_bash(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """_extract_timelapse_frame reads bytes and pipes to ffmpeg without bash/cat."""
    init_file = tmp_path / "init.mp4"
    seg_file = tmp_path / "seg.m4s"
    tmp_jpg = tmp_path / "tmp_out.jpg"
    out_jpg = tmp_path / "final_out.jpg"
    init_file.write_bytes(b"INIT_HEADER")
    seg_file.write_bytes(b"SEGMENT_BODY")

    assert _read_segment_payload(str(init_file), str(seg_file)) == (
        b"INIT_HEADERSEGMENT_BODY"
    )

    work = FragmenterWork(
        "test_camera",
        str(tmp_path),
        str(tmp_path),
        str(tmp_path),
        str(tmp_path),
        MagicMock(),
    )
    work.output_queue = MagicMock()
    orig_ctime = datetime.datetime(
        2026, 12, 3, 10, 15, 30, tzinfo=datetime.timezone.utc
    )

    monkeypatch.setattr(
        "tns.domains.camera.fragmenter_process.find_ffmpeg_binary",
        lambda: r"C:\tools\ffmpeg.exe",
    )

    captured: dict[str, Any] = {}

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        tmp_jpg.write_bytes(b"JPEG")
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr("tns.domains.camera.fragmenter_process.sp.run", _fake_run)
    work._extract_timelapse_frame(
        str(init_file), str(seg_file), str(tmp_jpg), str(out_jpg), orig_ctime
    )

    assert captured["cmd"][0] == r"C:\tools\ffmpeg.exe"
    assert "bash" not in captured["cmd"]
    assert "cat" not in " ".join(captured["cmd"])
    assert captured["kwargs"]["input"] == b"INIT_HEADERSEGMENT_BODY"
    assert out_jpg.read_bytes() == b"JPEG"

    # Error path should decode bytes stderr cleanly without raising TypeError
    monkeypatch.setattr(
        "tns.domains.camera.fragmenter_process.sp.run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1, stderr=b"ffmpeg decode failed"
        ),
    )
    work._extract_timelapse_frame(
        str(init_file), str(seg_file), str(tmp_jpg), str(out_jpg), orig_ctime
    )


def test_recorder_video_name_windows_safe(
    monkeypatch: pytest.MonkeyPatch, vis: TNS, tmp_path
) -> None:
    """Recorder.video_name produces NTFS-safe names even with colon patterns."""
    monkeypatch.setattr(platform_helpers, "is_windows", lambda: True)
    cam = MockCamera(
        event_clips_folder=str(tmp_path / "clips"),
        segments_folder=str(tmp_path / "segs"),
        temp_segments_folder=str(tmp_path / "tmp_segs"),
        thumbnails_folder=str(tmp_path / "thumbs"),
    )
    with patch.object(vis, "add_entity"):
        recorder = _NativeRecorder(
            vis, {CONFIG_RECORDER: {CONFIG_FILENAME_PATTERN: "%H:%M:%S"}}, cam
        )
    name = recorder.video_name(
        datetime.datetime(2026, 12, 3, 10, 15, 30, tzinfo=datetime.timezone.utc)
    )
    assert ":" not in name
    assert name.endswith(".mp4")


def test_fragmenter_concatenate_fragments_uses_find_ffmpeg_binary(
    monkeypatch: pytest.MonkeyPatch, vis: TNS, tmp_path
) -> None:
    """Fragmenter.concatenate_fragments passes find_ffmpeg_binary() to sp.run."""
    cam = MockCamera(
        temp_segments_folder=str(tmp_path / "tmp_segs"),
        temp_timelapse_folder=None,
        segments_folder=str(tmp_path / "segs"),
        config={CONFIG_RECORDER: {"ffmpeg_loglevel": "error"}},
    )
    fragmenter = Fragmenter(vis, cam)
    monkeypatch.setattr(
        "tns.domains.camera.fragmenter.find_ffmpeg_binary",
        lambda: "/custom/bin/ffmpeg",
    )

    called_cmd: list[str] = []

    def _fake_run(cmd, **_kwargs):
        called_cmd.extend(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("tns.domains.camera.fragmenter.sp.run", _fake_run)
    result = fragmenter.concatenate_fragments(
        [
            Fragment(
                "1.m4s",
                str(tmp_path / "segs" / "1.m4s"),
                5.0,
                datetime.datetime(
                    2026, 12, 3, 10, 15, 30, tzinfo=datetime.timezone.utc
                ),
            )
        ]
    )
    assert result
    assert called_cmd[0] == "/custom/bin/ffmpeg"

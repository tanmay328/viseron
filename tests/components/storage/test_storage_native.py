"""Cross-platform native storage and timelapse tests."""

from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, Mock, patch

import pytest
from pydantic import TypeAdapter, ValidationError

from tns.components.storage import Storage
from tns.components.storage.config import StorageRoot, Tier, TierPath
from tns.components.storage.const import (
    TIER_CATEGORY_RECORDER,
    TIER_CATEGORY_SNAPSHOTS,
    TIER_SUBCATEGORY_EVENT_CLIPS,
    TIER_SUBCATEGORY_SEGMENTS,
    TIER_SUBCATEGORY_THUMBNAILS,
)
from tns.components.storage.queries import TimelapseFrame
from tns.components.storage.tier_handler import _swap_tier_prefix
from tns.components.storage.timelapse_render import (
    TimelapseRenderer,
    TimelapseRenderRequest,
)
from tns.components.storage.timelapse_segments import SegmentRequest, encode_segment
from tns.helpers.logs import LogPipe
from tns.helpers.platform import get_default_tier_path, is_windows

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import MockTNS

_TIER_PATH_ADAPTER: TypeAdapter[str] = TypeAdapter(TierPath)


def test_get_default_tier_path_native_and_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native hosts resolve default tier path to TNS_DATA_DIR; containers use '/'."""
    data_dir = str(tmp_path / "tns_data")
    monkeypatch.setenv("TNS_DATA_DIR", data_dir)
    monkeypatch.setattr("tns.helpers.platform.is_container", lambda: False)
    assert get_default_tier_path() == data_dir

    monkeypatch.setattr("tns.helpers.platform.is_container", lambda: True)
    assert get_default_tier_path() == "/"


def test_storage_root_auto_creates_native_default_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """StorageRoot auto-creates the native default tier dir and subfolders."""
    data_dir = tmp_path / "fresh_data"
    assert not data_dir.exists()
    monkeypatch.setenv("TNS_DATA_DIR", str(data_dir))
    monkeypatch.setattr("tns.components.storage.config.is_container", lambda: False)
    monkeypatch.setattr("tns.helpers.platform.is_container", lambda: False)

    # Validate default StorageRoot() succeeds out of the box without /segments
    default_root = StorageRoot()
    assert default_root.storage.recorder.tiers[0].path
    assert default_root.storage.snapshots.tiers[0].path

    # Validate dynamic TNS_DATA_DIR tier auto-creates missing folder & subfolders
    validated = StorageRoot.model_validate(
        {
            "storage": {
                "recorder": {"tiers": [{"path": str(data_dir)}]},
                "snapshots": {"tiers": [{"path": str(data_dir)}]},
            }
        }
    )
    assert validated.storage.recorder.tiers[0].path.rstrip("\\/") == str(data_dir)
    assert (data_dir / TIER_SUBCATEGORY_SEGMENTS).is_dir()
    assert (data_dir / TIER_SUBCATEGORY_EVENT_CLIPS).is_dir()
    assert (data_dir / TIER_SUBCATEGORY_THUMBNAILS).is_dir()
    assert (data_dir / TIER_CATEGORY_SNAPSHOTS).is_dir()

    # Non-default custom missing directories are still rejected
    missing_custom = tmp_path / "custom_missing_tier"
    with pytest.raises(ValidationError, match="does not exist"):
        StorageRoot.model_validate(
            {
                "storage": {
                    "snapshots": {"tiers": [{"path": str(missing_custom)}]},
                }
            }
        )


@pytest.mark.skipif(not is_windows(), reason="Windows drive separator semantics")
def test_windows_tier_path_normalization_and_duplicate_detection(
    tmp_path: Path,
) -> None:
    """TierPath normalizes Windows paths and detects case-insensitive duplicates."""
    assert _TIER_PATH_ADAPTER.validate_python(r"C:\Data\tns") == "C:\\Data\\tns\\"
    assert _TIER_PATH_ADAPTER.validate_python("C:/Data/tns") == "C:\\Data\\tns\\"

    existing = tmp_path / "TierOne"
    existing.mkdir()
    forward_lower = str(existing).replace("\\", "/").lower()
    with pytest.raises(ValidationError, match="defined multiple times"):
        StorageRoot.model_validate(
            {
                "storage": {
                    "snapshots": {
                        "tiers": [
                            {"path": str(existing)},
                            {"path": forward_lower},
                        ]
                    }
                }
            }
        )


def test_swap_tier_prefix_cross_platform() -> None:
    """_swap_tier_prefix handles POSIX, root '/', and Windows case/separator diffs."""
    assert (
        _swap_tier_prefix("/tmp/tier1/sub/file.mp4", "/tmp/tier1/", "/tmp/tier2/")
        == "/tmp/tier2/sub/file.mp4"
    )
    assert (
        _swap_tier_prefix("/segments/cam1/1.mp4", "/", "/tier2/")
        == "/tier2/segments/cam1/1.mp4"
    )
    if is_windows():
        assert (
            _swap_tier_prefix(
                r"c:\tier1\segments\cam1\1.m4s",
                r"C:\Tier1/",
                r"D:\Tier2\\",
            )
            == r"D:\Tier2\segments\cam1\1.m4s"
        )


def test_search_file_by_tier_prefix_mixed_separators_and_case(
    tmp_path: Path, vis: MockTNS
) -> None:
    """Storage._search_file_by_tier_prefix finds moved files across separator styles."""
    tier1 = tmp_path / "Tier1"
    tier2 = tmp_path / "Tier2"
    rel_dir = os.path.join("segments", "cam1")
    os.makedirs(tier1 / rel_dir, exist_ok=True)
    os.makedirs(tier2 / rel_dir, exist_ok=True)
    moved_file = tier2 / rel_dir / "1.m4s"
    moved_file.write_bytes(b"data")

    with patch("tns.components.storage.CleanupManager"):
        storage = Storage(vis, StorageRoot().storage)

    tier1_input = str(tier1).replace("\\", "/") if is_windows() else str(tier1)
    storage._camera_tier_handlers["cam1"] = {
        TIER_CATEGORY_RECORDER: [
            {TIER_SUBCATEGORY_SEGMENTS: Mock(tier=Tier(path=tier1_input))},
            {TIER_SUBCATEGORY_SEGMENTS: Mock(tier=Tier(path=str(tier2)))},
        ]
    }

    search_path = os.path.join(str(tier1), rel_dir, "1.m4s")
    if is_windows():
        search_path = search_path.lower()

    found = storage._search_file_by_tier_prefix(
        "cam1", TIER_CATEGORY_RECORDER, TIER_SUBCATEGORY_SEGMENTS, search_path
    )
    assert found is not None
    assert os.path.normcase(os.path.normpath(found)) == os.path.normcase(
        os.path.normpath(str(moved_file))
    )


def test_timelapse_render_and_segments_use_find_ffmpeg_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Timelapse render and segment encoding resolve ffmpeg via find_ffmpeg_binary."""
    fake_ffmpeg = r"C:\custom\ffmpeg.exe" if is_windows() else "/custom/bin/ffmpeg"

    renderer = TimelapseRenderer(
        TimelapseRenderRequest(
            camera_identifier="cam1",
            start=0.0,
            end=10.0,
            fps=30,
            max_frames=10,
            max_width=None,
        ),
        MagicMock(),
        MagicMock(),
        threading.Event(),
        MagicMock(),
    )
    monkeypatch.setattr(
        "tns.components.storage.timelapse_render.find_ffmpeg_binary",
        lambda: fake_ffmpeg,
    )
    with patch("tns.components.storage.timelapse_render.sp.Popen") as mock_popen:
        log_pipe = MagicMock(spec=LogPipe)
        renderer._start_ffmpeg(str(tmp_path / "out.mp4"), log_pipe)
    assert mock_popen.call_args.args[0][0] == fake_ffmpeg

    monkeypatch.setattr(
        "tns.components.storage.timelapse_segments.find_ffmpeg_binary",
        lambda: fake_ffmpeg,
    )
    req = SegmentRequest(
        camera_identifier="cam1",
        file_keys=(1,),
        start_frame=0,
        width=64,
        height=48,
    )
    with patch(
        "tns.components.storage.timelapse_segments.sp.run",
        return_value=MagicMock(returncode=0),
    ) as mock_run:
        encode_segment([b"jpeg"], str(tmp_path / "seg.ts"), req)
    assert mock_run.call_args.args[0][0] == fake_ffmpeg
    assert TimelapseFrame.__name__ == "TimelapseFrame"

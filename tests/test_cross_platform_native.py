"""Cross-platform native portability and TNS rebrand test suite."""

from __future__ import annotations

import importlib
import logging
import os
import signal
import sys
import tempfile
import threading
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from tns import __main__ as tns_main
from tns.components.darknet import DarknetNative
from tns.components.ffmpeg import const as ffmpeg_const
from tns.components.go2rtc import const as go2rtc_const
from tns.components.storage import const as storage_const
from tns.components.webserver import const as webserver_const
from tns.const import (
    CONFIG_DIR,
    CONFIG_PATH,
    ENV_CUDA_SUPPORTED,
    ENV_LOG_FD,
    SECRETS_PATH,
    STORAGE_PATH,
    TEMP_DIR,
    TNS_LOG_PATH,
    TNS_SIGNAL_SHUTDOWN,
)
from tns.helpers import check_fd_usage
from tns.helpers.child_process_context import (
    CHILD_PROCESS_START_METHOD,
    get_child_process_context,
)
from tns.helpers.platform import (
    force_exit_process,
    get_default_config_dir,
    get_default_temp_dir,
    is_container,
    is_windows,
)
from tns.watchdog.process_watchdog import RestartableProcess

if TYPE_CHECKING:
    from multiprocessing import Queue
    from multiprocessing.synchronize import Event


def _spawn_worker_report(result_queue: Queue[dict[str, object]]) -> None:
    """Send child PID and start method back to parent process."""
    result_queue.put(
        {
            "pid": os.getpid(),
            "start_method": get_child_process_context().get_start_method(),
        }
    )


def _restartable_worker_report(
    ready_event: Event,
    result_queue: Queue[int],
) -> None:
    """Send child PID to parent and wait until signaled to exit."""
    result_queue.put(os.getpid())
    ready_event.wait(timeout=10)


def _force_exit_worker() -> None:
    """Terminate the current child process via force_exit_process."""
    force_exit_process(exit_code=42)


def test_core_and_component_modules_import_cleanly() -> None:
    """Core TNS and component modules import cleanly without POSIX errors."""
    expected_symbols = {
        "tns": "TNS",
        "tns.const": "CONFIG_DIR",
        "tns.__main__": "main",
        "tns.components.darknet": "DarknetNative",
        "tns.components.ffmpeg.frame_reader": "run_frame_reader",
        "tns.components.go2rtc.const": "GO2RTC_CONFIG",
        "tns.components.storage.const": "TIMELAPSE_SEGMENT_CACHE_PATH",
        "tns.components.webserver.const": "DOWNLOAD_PATH",
        "tns.components.ffmpeg.const": "DEFAULT_SEGMENTS_FOLDER",
    }

    for module_name, symbol_name in expected_symbols.items():
        module = importlib.import_module(module_name)
        assert hasattr(module, symbol_name)


def test_tns_rebrand_constants_and_component_paths() -> None:
    """TNS constants and component paths reflect TNS branding and native dirs."""
    assert os.path.join(CONFIG_DIR, "config.yaml") == CONFIG_PATH
    assert os.path.join(CONFIG_DIR, "secrets.yaml") == SECRETS_PATH
    assert os.path.join(CONFIG_DIR, ".tns") == STORAGE_PATH
    assert os.path.join(CONFIG_DIR, "tns.log") == TNS_LOG_PATH
    assert TNS_SIGNAL_SHUTDOWN == "shutdown"
    assert ENV_CUDA_SUPPORTED == "TNS_CUDA_SUPPORTED"
    assert ENV_LOG_FD == "TNS_LOG_FD"

    assert os.path.join(TEMP_DIR, "go2rtc.yaml") == go2rtc_const.GO2RTC_CONFIG
    assert (
        os.path.join(TEMP_DIR, "timelapse_segments")
        == storage_const.TIMELAPSE_SEGMENT_CACHE_PATH
    )
    assert os.path.join(TEMP_DIR, "downloads") == webserver_const.DOWNLOAD_PATH

    assert DarknetNative.darknet_data_path.fget is not None
    darknet_path = DarknetNative.darknet_data_path.fget(None)
    assert os.path.isabs(darknet_path)
    assert os.path.basename(darknet_path) == "darknet_data.data"
    assert os.path.isdir(os.path.dirname(darknet_path))


def test_default_config_and_temp_dirs_resolve_and_honor_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default config/temp dirs resolve natively and respect TNS env overrides."""
    monkeypatch.delenv("TNS_CONFIG_DIR", raising=False)
    monkeypatch.delenv("TNS_TEMP_DIR", raising=False)
    monkeypatch.delenv("TNS_DOCKER", raising=False)

    default_config_dir = get_default_config_dir()
    default_temp_dir = get_default_temp_dir()

    if is_windows():
        expected_base = os.getenv("LOCALAPPDATA") or os.path.expanduser("~")
        assert default_config_dir == os.path.join(expected_base, "TNS", "config")
    elif os.path.exists("/.dockerenv") or os.path.isdir("/config"):
        assert default_config_dir == "/config"
    else:
        xdg_config = os.getenv("XDG_CONFIG_HOME") or os.path.join(
            os.path.expanduser("~"), ".config"
        )
        assert default_config_dir == os.path.join(xdg_config, "tns")

    assert default_temp_dir == os.path.join(tempfile.gettempdir(), "tns")

    custom_cfg = os.path.join(tempfile.gettempdir(), "custom_tns_cfg")
    custom_tmp = os.path.join(tempfile.gettempdir(), "custom_tns_tmp")
    monkeypatch.setenv("TNS_CONFIG_DIR", custom_cfg)
    monkeypatch.setenv("TNS_TEMP_DIR", custom_tmp)
    assert get_default_config_dir() == custom_cfg
    assert get_default_temp_dir() == custom_tmp

    monkeypatch.delenv("TNS_CONFIG_DIR", raising=False)
    monkeypatch.setenv("TNS_DOCKER", "true")
    assert is_container() is True
    assert get_default_config_dir() == "/config"


def test_ffmpeg_segments_folder_resolution_and_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DEFAULT_SEGMENTS_FOLDER honors TNS_SEGMENTS_DIR and /segments fallback."""
    real_isdir = os.path.isdir
    try:
        custom_segments = os.path.join(tempfile.gettempdir(), "tns_segments_override")
        monkeypatch.setenv("TNS_SEGMENTS_DIR", custom_segments)
        importlib.reload(ffmpeg_const)
        assert custom_segments == ffmpeg_const.DEFAULT_SEGMENTS_FOLDER

        monkeypatch.delenv("TNS_SEGMENTS_DIR", raising=False)
        with patch.object(
            ffmpeg_const.os.path,
            "isdir",
            side_effect=lambda path: True if path == "/segments" else real_isdir(path),
        ):
            importlib.reload(ffmpeg_const)
            assert ffmpeg_const.DEFAULT_SEGMENTS_FOLDER == "/segments"

        with patch.object(
            ffmpeg_const.os.path,
            "isdir",
            side_effect=lambda path: False if path == "/segments" else real_isdir(path),
        ):
            importlib.reload(ffmpeg_const)
            assert (
                os.path.join(CONFIG_DIR, "segments")
                == ffmpeg_const.DEFAULT_SEGMENTS_FOLDER
            )
    finally:
        monkeypatch.delenv("TNS_SEGMENTS_DIR", raising=False)
        importlib.reload(ffmpeg_const)


def test_child_process_context_starts_and_joins_worker() -> None:
    """get_child_process_context uses spawn on Windows and runs real workers."""
    expected_method = "spawn" if sys.platform == "win32" else "forkserver"
    assert expected_method == CHILD_PROCESS_START_METHOD

    ctx = get_child_process_context()
    assert ctx.get_start_method() == expected_method

    result_queue = ctx.Queue()
    process = ctx.Process(target=_spawn_worker_report, args=(result_queue,))
    try:
        process.start()
        payload = result_queue.get(timeout=30)
        process.join(timeout=15)
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        result_queue.close()

    assert payload["pid"] != os.getpid()
    assert payload["start_method"] == expected_method
    assert process.exitcode == 0


def test_restartable_process_runs_and_terminates_cleanly() -> None:
    """RestartableProcess starts, joins, and terminates on Windows and POSIX."""
    ctx = get_child_process_context()
    ready_event = ctx.Event()
    result_queue = ctx.Queue()
    proc = RestartableProcess(
        target=_restartable_worker_report,
        args=(ready_event, result_queue),
        name="tns_cross_platform_test_join",
        register=False,
        context=CHILD_PROCESS_START_METHOD,
    )
    try:
        proc.start()
        child_pid = result_queue.get(timeout=30)
        assert child_pid != os.getpid()
        assert proc.is_alive() is True
        ready_event.set()
        proc.join(timeout=15)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
        result_queue.close()

    term_event = ctx.Event()
    term_queue = ctx.Queue()
    proc_term = RestartableProcess(
        target=_restartable_worker_report,
        args=(term_event, term_queue),
        name="tns_cross_platform_test_terminate",
        register=False,
        context=CHILD_PROCESS_START_METHOD,
    )
    try:
        proc_term.start()
        term_pid = term_queue.get(timeout=30)
        assert term_pid != os.getpid()
        assert proc_term.is_alive() is True
        proc_term.terminate()
        proc_term.join(timeout=15)
        assert proc_term.is_alive() is False
    finally:
        if proc_term.is_alive():
            proc_term.kill()
            proc_term.join(timeout=5)
        term_queue.close()


def test_force_exit_process_terminates_child_process() -> None:
    """force_exit_process terminates a child process without SIGKILL crashes."""
    ctx = get_child_process_context()
    process = ctx.Process(target=_force_exit_worker)
    process.start()
    process.join(timeout=15)
    assert process.is_alive() is False
    if is_windows():
        assert process.exitcode == 42
    else:
        assert process.exitcode == -signal.SIGKILL


def test_check_fd_usage_executes_without_raising() -> None:
    """check_fd_usage runs safely on Windows (where resource is unavailable)."""
    check_fd_usage(logging.getLogger("tns.test.cross_platform"))


def test_main_signal_safe_shutdown_loop() -> None:
    """tns.__main__.main() runs shutdown_event wait loop cleanly on all OSes."""
    fake_tns = MagicMock()
    fake_tns.shutdown_event = threading.Event()
    fake_tns.exit_code = 0

    registered_signals: dict[int, object] = {}

    def capture_signal(signum: int, handler: object) -> None:
        registered_signals[signum] = handler

    def trigger_shutdown() -> None:
        fake_tns.shutdown_event.set()

    timer = threading.Timer(0.05, trigger_shutdown)
    timer.start()
    try:
        with (
            patch.object(tns_main, "TNS", return_value=fake_tns),
            patch.object(tns_main, "enable_logging"),
            patch.object(tns_main, "kill_zombie_processes"),
            patch.object(tns_main, "setup_tns"),
            patch.object(tns_main, "NamedTimer"),
            patch("signal.signal", side_effect=capture_signal),
        ):
            exit_code = tns_main.main()
    finally:
        timer.cancel()
        timer.join(timeout=2)

    assert exit_code == 0
    assert signal.SIGTERM in registered_signals
    assert signal.SIGINT in registered_signals
    if hasattr(signal, "SIGHUP"):
        assert signal.SIGHUP in registered_signals

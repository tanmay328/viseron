"""Cross-platform OS path, container, and process helpers."""

from __future__ import annotations

import os
import signal
import sys
import tempfile

import psutil


def is_windows() -> bool:
    """Return True if running on Windows."""
    return sys.platform == "win32"


def is_container() -> bool:
    """Return True if running inside a Docker/container environment."""
    if os.path.exists("/.dockerenv"):
        return True
    return os.getenv("TNS_DOCKER", "").strip().lower() in ("1", "true", "yes")


def get_default_config_dir() -> str:
    """Return the configuration directory for TNS."""
    env_dir = os.getenv("TNS_CONFIG_DIR")
    if env_dir:
        return env_dir

    if is_container() or (not is_windows() and os.path.isdir("/config")):
        return "/config"

    if is_windows():
        local_app_data = os.getenv("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(local_app_data, "TNS", "config")

    xdg_config_home = os.getenv("XDG_CONFIG_HOME") or os.path.join(
        os.path.expanduser("~"), ".config"
    )
    return os.path.join(xdg_config_home, "tns")


def get_default_temp_dir() -> str:
    """Return the temporary directory for TNS."""
    env_dir = os.getenv("TNS_TEMP_DIR")
    if env_dir:
        return env_dir
    return os.path.join(tempfile.gettempdir(), "tns")


def force_exit_process(pid: int | None = None, exit_code: int = 1) -> None:
    """Forcefully terminate a process or the current process."""
    sigkill = getattr(signal, "SIGKILL", None)
    if is_windows() or sigkill is None:
        if pid is None or pid == os.getpid():
            os._exit(exit_code)
            return
        try:
            psutil.Process(pid).kill()
        except psutil.NoSuchProcess:
            pass
        return

    target_pid = os.getpid() if pid is None else pid
    try:
        os.kill(target_pid, sigkill)
    except ProcessLookupError:
        pass

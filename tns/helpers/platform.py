"""Cross-platform OS path, container, and process helpers."""

from __future__ import annotations

import logging
import os
import re
import shutil
import signal
import sys
import tempfile

import psutil

LOGGER = logging.getLogger(__name__)

_WINDOWS_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*]')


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


def get_default_data_dir() -> str:
    """Return the default native data directory for TNS."""
    env_dir = os.getenv("TNS_DATA_DIR")
    if env_dir and env_dir.strip():
        return env_dir

    if is_windows():
        local_app_data = os.getenv("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(local_app_data, "TNS", "data")

    xdg_data_home = os.getenv("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share"
    )
    return os.path.join(xdg_data_home, "tns")


def get_default_tier_path() -> str:
    """Return the default storage tier root path."""
    if is_container() or (not is_windows() and os.path.isdir("/segments")):
        return "/"
    return get_default_data_dir()


def find_executable(binary_name: str, env_var: str | None = None) -> str | None:
    """Locate a native executable across Windows and POSIX hosts."""
    if env_var:
        env_path = os.getenv(env_var)
        if env_path:
            if os.path.isfile(env_path):
                return env_path
            LOGGER.warning(
                "%s is set to '%s', but the file does not exist",
                env_var,
                env_path,
            )
            return None

    search_name = (
        f"{binary_name}.exe"
        if is_windows() and not binary_name.lower().endswith(".exe")
        else binary_name
    )
    exe_dir = os.path.dirname(sys.executable)
    candidate_dirs = [
        exe_dir,
        os.path.join(exe_dir, "bin"),
    ]

    import tns  # noqa: PLC0415

    tns_dir = os.path.dirname(tns.__file__) if getattr(tns, "__file__", None) else ""
    if tns_dir:
        candidate_dirs.extend(
            [
                os.path.join(tns_dir, "bin"),
                os.path.abspath(os.path.join(tns_dir, "..", "..", "native", "bin")),
            ]
        )
    candidate_dirs.append(os.path.join(get_default_config_dir(), "bin"))

    for candidate_dir in candidate_dirs:
        candidate = os.path.join(candidate_dir, search_name)
        if os.path.isfile(candidate):
            return candidate

    which_name = (
        binary_name[:-4] if binary_name.lower().endswith(".exe") else binary_name
    )
    return shutil.which(which_name)


def find_ffmpeg_binary() -> str | None:
    """Locate the native ffmpeg executable."""
    return find_executable("ffmpeg", "TNS_FFMPEG_PATH")


def find_ffprobe_binary() -> str | None:
    """Locate the native ffprobe executable."""
    return find_executable("ffprobe", "TNS_FFPROBE_PATH")


def find_mp4box_binary() -> str | None:
    """Locate the native MP4Box executable."""
    if os.getenv("TNS_MP4BOX_PATH"):
        return find_executable("MP4Box", "TNS_MP4BOX_PATH")

    found = find_executable("MP4Box", "TNS_MP4BOX_PATH")
    if found:
        return found

    if is_windows():
        program_files = os.environ.get("PROGRAMFILES") or r"C:\Program Files"
        gpac_candidate = os.path.join(program_files, "GPAC", "MP4Box.exe")
        if os.path.isfile(gpac_candidate):
            return gpac_candidate
    elif os.path.isfile("/usr/bin/MP4Box"):
        return "/usr/bin/MP4Box"

    return None


def sanitize_filename(name: str, replacement: str = "-") -> str:
    """Sanitize a filename component for Windows NTFS compatibility."""
    if not is_windows():
        return name
    return _WINDOWS_INVALID_FILENAME_RE.sub(replacement, name).rstrip(". ")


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

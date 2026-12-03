"""go2rtc component."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess as sp
import sys
import threading
import time
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, TextIO

import requests
from pydantic import Field
from ruamel.yaml import YAML

import tns
from tns.const import CONFIG_DIR, TNS_SIGNAL_SHUTDOWN
from tns.exceptions import ComponentNotReady, DataStreamNotLoaded
from tns.helpers.config_model import ComponentRoot
from tns.helpers.platform import is_windows
from tns.watchdog.subprocess_watchdog import RestartablePopen

from .const import (
    COMPONENT,
    DESC_COMPONENT,
    ENV_GO2RTC_BIN,
    GO2RTC_API_URL,
    GO2RTC_CONFIG,
    GO2RTC_LOG_PATH,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from tns import TNS

LOGGER = logging.getLogger(__name__)

_READY_TIMEOUT_SECONDS = 10.0
_READY_POLL_INTERVAL_SECONDS = 0.2
_STOP_TIMEOUT_SECONDS = 5


class Go2RTCRoot(ComponentRoot):
    """Config with the go2rtc component at the root."""

    go2rtc: dict[Any, Any] = Field(description=DESC_COMPONENT)


CONFIG_SCHEMA = Go2RTCRoot


def find_go2rtc_binary() -> str | None:
    """Locate the native go2rtc executable across Windows and POSIX hosts."""
    env_path = os.getenv(ENV_GO2RTC_BIN)
    if env_path:
        if os.path.isfile(env_path):
            return env_path
        LOGGER.error(
            "%s is set to '%s', but the file does not exist",
            ENV_GO2RTC_BIN,
            env_path,
        )
        return None

    binary_name = "go2rtc.exe" if is_windows() else "go2rtc"
    exe_dir = os.path.dirname(sys.executable)
    tns_dir = os.path.dirname(tns.__file__) if tns.__file__ else ""

    candidate_dirs = [
        exe_dir,
        os.path.join(exe_dir, "bin"),
    ]
    if tns_dir:
        candidate_dirs.extend(
            [
                os.path.join(tns_dir, "bin"),
                os.path.abspath(os.path.join(tns_dir, "..", "..", "native", "bin")),
            ]
        )
    candidate_dirs.append(os.path.join(CONFIG_DIR, "bin"))

    for candidate_dir in candidate_dirs:
        candidate = os.path.join(candidate_dir, binary_name)
        if os.path.isfile(candidate):
            return candidate

    return shutil.which("go2rtc")


def setup(vis: TNS, config: Go2RTCRoot) -> bool:
    """Set up the go2rtc component."""
    go2rtc = Go2RTC(vis, {COMPONENT: config.go2rtc})
    vis.data[COMPONENT] = go2rtc
    try:
        unsubscribe = vis.register_signal_handler(TNS_SIGNAL_SHUTDOWN, go2rtc.stop)
        go2rtc.set_shutdown_unsubscribe(unsubscribe)
    except DataStreamNotLoaded:
        LOGGER.debug(
            "DataStream not loaded; skipping go2rtc shutdown signal registration"
        )

    return True


def unload(vis: TNS) -> None:
    """Unload the go2rtc component."""
    go2rtc: Go2RTC | None = vis.data.pop(COMPONENT, None)
    if go2rtc is not None:
        go2rtc.stop()


class Go2RTC:
    """Manage native go2rtc configuration and subprocess lifecycle."""

    def __init__(self, vis: TNS, config: dict[str, Any]) -> None:
        """Initialize go2rtc."""
        self._vis = vis
        self._config = config
        self._lock = threading.Lock()
        self._process: RestartablePopen | None = None
        self._log_file: TextIO | None = None
        self._stopping = False
        self._unsubscribe_shutdown: Callable[[], None] | None = None

        self._create_config()
        self.restart()

    def set_shutdown_unsubscribe(self, unsubscribe: Callable[[], None]) -> None:
        """Store the shutdown signal unsubscribe callback."""
        with self._lock:
            if self._stopping:
                unsubscribe()
                return
            self._unsubscribe_shutdown = unsubscribe

    def _create_config(self) -> None:
        config_dir = os.path.dirname(GO2RTC_CONFIG)
        if config_dir:
            os.makedirs(config_dir, exist_ok=True)
        yaml = YAML()
        with open(GO2RTC_CONFIG, "w", encoding="utf-8") as config_file:
            yaml.dump(self._config[COMPONENT], config_file)

    def _wait_for_ready(
        self, proc: RestartablePopen, timeout: float = _READY_TIMEOUT_SECONDS
    ) -> bool:
        """Wait briefly for the go2rtc HTTP API to accept requests."""
        deadline = time.monotonic() + timeout
        streams_url = f"{GO2RTC_API_URL}/api/streams"
        while not self._stopping and time.monotonic() < deadline:
            if proc.poll() is not None:
                LOGGER.error(
                    "go2rtc process exited prematurely with code %s",
                    proc.poll(),
                )
                return False
            try:
                response = requests.get(streams_url, timeout=1)
                if response.status_code == HTTPStatus.OK:
                    LOGGER.debug("go2rtc API is ready at %s", GO2RTC_API_URL)
                    return True
            except requests.RequestException:
                pass
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(_READY_POLL_INTERVAL_SECONDS, remaining))

        if not self._stopping:
            LOGGER.warning(
                "Timed out waiting %.1fs for go2rtc API readiness at %s",
                timeout,
                GO2RTC_API_URL,
            )
        return False

    def start(self) -> None:
        """Start go2rtc natively via RestartablePopen and wait for API readiness."""
        with self._lock:
            if self._stopping:
                return
            if self._process is not None and self._process.poll() is None:
                return

            binary = find_go2rtc_binary()
            if not binary:
                LOGGER.error(
                    "go2rtc binary not found. Install go2rtc on PATH, bundle it "
                    "into '%s', or set %s to the binary path.",
                    os.path.join(CONFIG_DIR, "bin"),
                    ENV_GO2RTC_BIN,
                )
                raise ComponentNotReady("go2rtc binary not found")

            if self._log_file is not None:
                try:
                    self._log_file.close()
                except OSError:
                    LOGGER.debug("Failed closing previous go2rtc log", exc_info=True)
                self._log_file = None

            log_dir = os.path.dirname(GO2RTC_LOG_PATH)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)

            log_file = open(GO2RTC_LOG_PATH, "a", encoding="utf-8")
            try:
                popen_kwargs: dict[str, Any] = {
                    "name": "tns_go2rtc",
                    "stage": TNS_SIGNAL_SHUTDOWN,
                    "stdout": log_file,
                    "stderr": sp.STDOUT,
                }
                create_no_window = getattr(sp, "CREATE_NO_WINDOW", None)
                if is_windows() and create_no_window is not None:
                    popen_kwargs["creationflags"] = create_no_window

                proc = RestartablePopen(
                    [binary, "--config", GO2RTC_CONFIG],
                    **popen_kwargs,
                )
            except Exception:
                log_file.close()
                raise

            self._log_file = log_file
            self._process = proc

        self._wait_for_ready(proc)

    def configured_cameras(self) -> list[str]:
        """Return a list of configured cameras."""
        try:
            response = requests.get(f"{GO2RTC_API_URL}/api/streams", timeout=5)
            response.raise_for_status()
        except requests.RequestException:
            LOGGER.exception("Failed to fetch cameras from go2rtc")
            return []

        cameras = response.json()
        return list(cameras)

    def restart(self) -> None:
        """Start go2rtc if stopped, otherwise reload via HTTP API or subprocess."""
        with self._lock:
            if self._stopping:
                return
            proc = self._process

        if proc is None or proc.poll() is not None:
            self.start()
            return

        LOGGER.debug("Restarting go2rtc")
        try:
            response = requests.post(f"{GO2RTC_API_URL}/api/restart", timeout=5)
        except requests.RequestException as err:
            LOGGER.warning(
                "Failed to restart go2rtc via HTTP API (%s); restarting subprocess",
                err,
            )
            proc.restart()
            self._wait_for_ready(proc)
            return

        if response.status_code == HTTPStatus.OK:
            LOGGER.debug("Go2RTC restarted successfully")
            return

        LOGGER.warning(
            "Failed to restart go2rtc via HTTP API (%s: %s); restarting subprocess",
            response.status_code,
            response.text,
        )
        proc.restart()
        self._wait_for_ready(proc)

    def stop(self) -> None:
        """Stop go2rtc cleanly and release log file handles."""
        with self._lock:
            self._stopping = True
            unsubscribe = self._unsubscribe_shutdown
            self._unsubscribe_shutdown = None
            proc = self._process
            self._process = None
            log_file = self._log_file
            self._log_file = None

        if unsubscribe is not None:
            try:
                unsubscribe()
            except Exception:
                LOGGER.debug(
                    "Failed to unsubscribe go2rtc shutdown handler", exc_info=True
                )

        if proc is not None:
            LOGGER.debug("Stopping go2rtc subprocess")
            try:
                proc.terminate()
                try:
                    proc.communicate(timeout=_STOP_TIMEOUT_SECONDS)
                except sp.TimeoutExpired:
                    LOGGER.warning("go2rtc did not exit cleanly, killing process")
                    proc.kill()
                    proc.communicate()
            except OSError:
                LOGGER.debug("Error stopping go2rtc subprocess", exc_info=True)

        if log_file is not None:
            try:
                log_file.close()
            except OSError:
                LOGGER.debug("Failed closing go2rtc log file", exc_info=True)

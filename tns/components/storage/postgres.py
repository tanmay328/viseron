"""Native cross-platform PostgreSQL 16 lifecycle management."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess as sp
import sys
from typing import Any

import psutil

import tns
from tns.components.storage.const import (
    DEFAULT_PG_DB,
    ENV_POSTGRES_DATABASE_URL,
    ENV_TNS_PG_BIN,
    ENV_TNS_PGDATA_DIR,
    get_pg_port,
)
from tns.const import CONFIG_DIR
from tns.exceptions import ComponentNotReady
from tns.helpers.platform import is_windows

LOGGER = logging.getLogger(__name__)

_REQUIRED_PG_BINARIES = ("pg_ctl", "initdb", "psql", "pg_isready")
_PREFERRED_PG_MAJOR = 16
_PG_CTL_START_TIMEOUT = 30
_PG_CTL_STOP_TIMEOUT = 15


def is_external_database() -> bool:
    """Return True when POSTGRES_DATABASE_URL is configured."""
    return bool(os.getenv(ENV_POSTGRES_DATABASE_URL, "").strip())


def _pg_executable(bin_dir: str, name: str) -> str:
    """Return the full executable path for a PostgreSQL CLI binary."""
    suffix = ".exe" if is_windows() else ""
    return os.path.join(bin_dir, f"{name}{suffix}")


def _is_valid_pg_bin_dir(bin_dir: str) -> bool:
    """Return True if bin_dir contains all required PostgreSQL binaries."""
    if not bin_dir:
        return False
    return all(
        os.path.isfile(_pg_executable(bin_dir, binary))
        for binary in _REQUIRED_PG_BINARIES
    )


def _version_sort_key(name: str) -> tuple[int, tuple[int, ...], str]:
    """Sort PostgreSQL version directories preferring major 16, then descending."""
    parts: list[int] = []
    for token in name.split("."):
        if not token.isdigit():
            return (0, (), name)
        parts.append(int(token))
    if not parts:
        return (0, (), name)
    is_pg16 = 1 if parts[0] == _PREFERRED_PG_MAJOR else 0
    return (is_pg16, tuple(parts), name)


def find_pg_bin() -> str | None:
    """Locate a directory containing PostgreSQL server and client binaries."""
    env_bin = os.getenv(ENV_TNS_PG_BIN, "").strip()
    if env_bin:
        if _is_valid_pg_bin_dir(env_bin):
            return env_bin
        LOGGER.error(
            "%s is set to '%s', but required PostgreSQL binaries (%s) were not found",
            ENV_TNS_PG_BIN,
            env_bin,
            ", ".join(_REQUIRED_PG_BINARIES),
        )
        return None

    exe_dir = os.path.dirname(sys.executable)
    tns_dir = os.path.dirname(tns.__file__) if tns.__file__ else ""
    candidate_dirs = [
        os.path.join(exe_dir, "postgresql", "bin"),
    ]
    if tns_dir:
        candidate_dirs.extend(
            [
                os.path.join(tns_dir, "postgresql", "bin"),
                os.path.abspath(
                    os.path.join(
                        tns_dir, "..", "..", "native", "bin", "postgresql", "bin"
                    )
                ),
            ]
        )
    candidate_dirs.append(os.path.join(CONFIG_DIR, "postgresql-bin"))

    for candidate_dir in candidate_dirs:
        if _is_valid_pg_bin_dir(candidate_dir):
            return candidate_dir

    if is_windows():
        env_upper = {key.upper(): value for key, value in os.environ.items()}
        program_files = env_upper.get("PROGRAMFILES") or env_upper.get("PROGRAMW6432")
        if program_files:
            pg_base = os.path.join(program_files, "PostgreSQL")
            if os.path.isdir(pg_base):
                for entry in sorted(
                    os.listdir(pg_base), key=_version_sort_key, reverse=True
                ):
                    bin_dir = os.path.join(pg_base, entry, "bin")
                    if _is_valid_pg_bin_dir(bin_dir):
                        return bin_dir
    else:
        pg_base = "/usr/lib/postgresql"
        if os.path.isdir(pg_base):
            for entry in sorted(
                os.listdir(pg_base), key=_version_sort_key, reverse=True
            ):
                bin_dir = os.path.join(pg_base, entry, "bin")
                if _is_valid_pg_bin_dir(bin_dir):
                    return bin_dir

    which_pg_ctl = shutil.which("pg_ctl")
    if which_pg_ctl:
        which_dir = os.path.dirname(which_pg_ctl)
        if _is_valid_pg_bin_dir(which_dir):
            return which_dir
        real_dir = os.path.dirname(os.path.realpath(which_pg_ctl))
        if real_dir != which_dir and _is_valid_pg_bin_dir(real_dir):
            return real_dir

    return None


def _run_pg_command(
    command: list[str],
    *,
    timeout: int = 30,
    capture_output: bool = True,
) -> sp.CompletedProcess[str]:
    """Execute a PostgreSQL CLI tool non-interactively."""
    kwargs: dict[str, Any] = {
        "text": True,
        "stdin": sp.DEVNULL,
        "timeout": timeout,
    }
    if capture_output:
        kwargs["capture_output"] = True
    else:
        kwargs["stdout"] = sp.DEVNULL
        kwargs["stderr"] = sp.DEVNULL
    create_no_window = getattr(sp, "CREATE_NO_WINDOW", None)
    if is_windows() and create_no_window is not None:
        kwargs["creationflags"] = create_no_window
    return sp.run(command, check=False, **kwargs)


def _parse_pg_major_version(version_output: str) -> str | None:
    """Extract the PostgreSQL major version string matching PG_VERSION."""
    match = re.search(r"\(PostgreSQL\)\s+(9\.\d+|\d+)", version_output)
    if match:
        return match.group(1)
    fallback = re.search(
        r"\b(9\.\d+|\d+)(?:\.\d+|beta\d*|rc\d*)?\b",
        version_output,
    )
    if fallback:
        return fallback.group(1)
    return None


def _update_postgresql_conf(pgdata: str, port: int) -> None:
    """Update postgresql.conf with TNS localhost and non-root socket settings."""
    conf_path = os.path.join(pgdata, "postgresql.conf")
    desired: dict[str, str] = {
        "log_checkpoints": "off",
        "listen_addresses": "'localhost'",
        "port": str(port),
    }
    if not is_windows():
        escaped_pgdata = pgdata.replace("'", "''")
        desired["unix_socket_directories"] = f"'{escaped_pgdata}'"

    lines: list[str] = []
    if os.path.isfile(conf_path):
        with open(conf_path, encoding="utf-8") as conf_file:
            lines = conf_file.read().splitlines()

    updated_keys: set[str] = set()
    new_lines: list[str] = []
    for line in lines:
        matched_key: str | None = None
        for key in desired:
            if re.match(rf"^\s*#?\s*{re.escape(key)}\s*=", line):
                matched_key = key
                break
        if matched_key is None:
            new_lines.append(line)
            continue
        if matched_key not in updated_keys:
            new_lines.append(f"{matched_key} = {desired[matched_key]}")
            updated_keys.add(matched_key)
        elif line.lstrip().startswith("#"):
            new_lines.append(line)

    for key, value in desired.items():
        if key not in updated_keys:
            new_lines.append(f"{key} = {value}")

    with open(conf_path, "w", encoding="utf-8", newline="\n") as conf_file:
        conf_file.write("\n".join(new_lines) + "\n")


def _cleanup_stale_postmaster_pid(pgdata: str) -> None:
    """Remove stale postmaster.pid if its recorded PID is no longer alive."""
    pid_path = os.path.join(pgdata, "postmaster.pid")
    if not os.path.isfile(pid_path):
        return
    try:
        with open(pid_path, encoding="utf-8") as pid_file:
            first_line = pid_file.readline().strip()
    except OSError as err:
        LOGGER.warning("Failed reading %s: %s", pid_path, err)
        return

    pid: int | None = None
    if first_line:
        try:
            pid = int(first_line)
        except ValueError:
            pid = None

    if pid is not None and pid > 0 and psutil.pid_exists(pid):
        return

    LOGGER.warning(
        "Removing stale postmaster.pid (pid=%s) at %s",
        first_line or "<empty>",
        pid_path,
    )
    try:
        os.remove(pid_path)
    except OSError as err:
        LOGGER.warning("Failed removing stale %s: %s", pid_path, err)


class PostgresManager:
    """Manage local PostgreSQL initialization, startup, database creation, and stop."""

    def __init__(
        self,
        *,
        pgdata: str | None = None,
        pg_log: str | None = None,
        port: int | None = None,
    ) -> None:
        self._configured_pgdata = pgdata
        self._configured_pg_log = pg_log
        self._configured_port = port
        self._pg_bin: str | None = None
        self._pgdata: str | None = None
        self._pg_log: str | None = None
        self._port: int | None = None
        self._started_by_us = False

    @property
    def started_by_us(self) -> bool:
        """Return True if this manager instance started the local server."""
        return self._started_by_us

    def _is_ready(self, pg_bin: str, port: int) -> bool:
        """Return True when PostgreSQL accepts connections on localhost:port."""
        pg_isready_exe = _pg_executable(pg_bin, "pg_isready")
        try:
            result = _run_pg_command(
                [
                    pg_isready_exe,
                    "-h",
                    "localhost",
                    "-p",
                    str(port),
                    "-U",
                    "postgres",
                ],
                timeout=10,
            )
        except (sp.TimeoutExpired, OSError) as err:
            LOGGER.debug("pg_isready check failed: %s", err)
            return False
        return result.returncode == 0

    def _ensure_database(self, pg_bin: str, port: int) -> None:
        """Ensure the default tns database exists in the PostgreSQL cluster."""
        if not DEFAULT_PG_DB.isidentifier():
            raise ValueError(f"Invalid PostgreSQL database name: {DEFAULT_PG_DB!r}")
        psql_exe = _pg_executable(pg_bin, "psql")
        check_sql = (
            f"SELECT 1 FROM pg_database WHERE datname = '{DEFAULT_PG_DB}'"  # noqa: S608
        )
        check_cmd = [
            psql_exe,
            "-w",
            "-h",
            "localhost",
            "-p",
            str(port),
            "-U",
            "postgres",
            "-d",
            "postgres",
            "-tAc",
            check_sql,
        ]
        try:
            check_res = _run_pg_command(check_cmd, timeout=15)
        except (sp.TimeoutExpired, OSError) as err:
            raise ComponentNotReady(
                f"Failed querying PostgreSQL databases: {err}"
            ) from err

        if check_res.returncode != 0:
            raise ComponentNotReady(
                f"Failed checking '{DEFAULT_PG_DB}' database existence: "
                f"{check_res.stderr.strip() or check_res.stdout.strip()}"
            )

        if check_res.stdout.strip() == "1":
            return

        LOGGER.info("Creating PostgreSQL database '%s'", DEFAULT_PG_DB)
        create_cmd = [
            psql_exe,
            "-w",
            "-h",
            "localhost",
            "-p",
            str(port),
            "-U",
            "postgres",
            "-d",
            "postgres",
            "-c",
            f"CREATE DATABASE {DEFAULT_PG_DB} OWNER postgres;",
        ]
        try:
            create_res = _run_pg_command(create_cmd, timeout=15)
        except (sp.TimeoutExpired, OSError) as err:
            raise ComponentNotReady(
                f"Failed creating '{DEFAULT_PG_DB}' database: {err}"
            ) from err

        if create_res.returncode != 0:
            raise ComponentNotReady(
                f"Failed creating '{DEFAULT_PG_DB}' database: "
                f"{create_res.stderr.strip() or create_res.stdout.strip()}"
            )

    def ensure_started(self) -> None:
        """Bootstrap PGDATA if needed, start local PostgreSQL, and ensure tns DB."""
        if is_external_database():
            LOGGER.info(
                "%s is set. Skipping local PostgreSQL bootstrap and startup.",
                ENV_POSTGRES_DATABASE_URL,
            )
            return

        pg_bin = find_pg_bin()
        if not pg_bin:
            raise ComponentNotReady(
                "PostgreSQL binaries not found. Install PostgreSQL 16, "
                f"set {ENV_TNS_PG_BIN}, or set {ENV_POSTGRES_DATABASE_URL}."
            )

        pg_ctl_exe = _pg_executable(pg_bin, "pg_ctl")
        try:
            version_res = _run_pg_command([pg_ctl_exe, "--version"], timeout=15)
        except (sp.TimeoutExpired, OSError) as err:
            raise ComponentNotReady(
                f"Failed running '{pg_ctl_exe} --version': {err}"
            ) from err

        if version_res.returncode != 0:
            raise ComponentNotReady(
                f"Failed querying PostgreSQL version via {pg_ctl_exe}: "
                f"{version_res.stderr.strip() or version_res.stdout.strip()}"
            )

        installed_major = _parse_pg_major_version(version_res.stdout)
        if not installed_major:
            raise ComponentNotReady(
                "Unable to parse PostgreSQL version from output: "
                f"{version_res.stdout!r}"
            )

        pgdata = (
            self._configured_pgdata
            or os.getenv(ENV_TNS_PGDATA_DIR, "").strip()
            or os.path.join(CONFIG_DIR, "postgresql")
        )
        pg_log = self._configured_pg_log or os.path.join(CONFIG_DIR, "postgres.log")
        port = (
            self._configured_port
            if self._configured_port is not None
            else get_pg_port()
        )

        os.makedirs(pgdata, exist_ok=True)
        log_dir = os.path.dirname(pg_log)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        self._pg_bin = pg_bin
        self._pgdata = pgdata
        self._pg_log = pg_log
        self._port = port

        pg_version_file = os.path.join(pgdata, "PG_VERSION")
        if not os.path.exists(pg_version_file):
            LOGGER.info("Initializing PostgreSQL cluster at %s", pgdata)
            initdb_exe = _pg_executable(pg_bin, "initdb")
            try:
                init_res = _run_pg_command(
                    [
                        initdb_exe,
                        "-D",
                        pgdata,
                        "-U",
                        "postgres",
                        "-A",
                        "trust",
                        "--encoding=UTF8",
                    ],
                    timeout=60,
                )
            except (sp.TimeoutExpired, OSError) as err:
                raise ComponentNotReady(
                    f"initdb failed for {pgdata}: {err}"
                ) from err

            if init_res.returncode != 0:
                raise ComponentNotReady(
                    f"initdb failed for {pgdata}: "
                    f"{init_res.stderr.strip() or init_res.stdout.strip()}"
                )
        else:
            with open(pg_version_file, encoding="utf-8") as version_fh:
                existing_major = version_fh.read().strip()
            if existing_major != installed_major:
                LOGGER.error(
                    "PostgreSQL cluster at '%s' is version %s, but installed binary "
                    "is version %s. Back up '%s' and run pg_upgrade before starting "
                    "TNS (or set %s to a matching PostgreSQL %s installation).",
                    pgdata,
                    existing_major,
                    installed_major,
                    pgdata,
                    ENV_TNS_PG_BIN,
                    existing_major,
                )
                raise ComponentNotReady(
                    f"Incompatible PostgreSQL cluster version {existing_major} at "
                    f"'{pgdata}' (installed binary is {installed_major}). Back up "
                    "the data directory and run pg_upgrade."
                )

        _update_postgresql_conf(pgdata, port)

        if not self._is_ready(pg_bin, port):
            _cleanup_stale_postmaster_pid(pgdata)
            LOGGER.info(
                "Starting local PostgreSQL server from %s on port %s", pgdata, port
            )
            try:
                # On Windows, pg_ctl's child postgres.exe inherits PIPE handles and
                # blocks sp.run(capture_output=True); server logs already go to pg_log.
                start_res = _run_pg_command(
                    [
                        pg_ctl_exe,
                        "-D",
                        pgdata,
                        "-l",
                        pg_log,
                        "-w",
                        "-t",
                        str(_PG_CTL_START_TIMEOUT),
                        "start",
                    ],
                    timeout=_PG_CTL_START_TIMEOUT + 15,
                    capture_output=False,
                )
            except (sp.TimeoutExpired, OSError) as err:
                raise ComponentNotReady(
                    f"pg_ctl start failed for {pgdata}: {err}"
                ) from err

            if start_res.returncode != 0:
                details = (start_res.stderr or "").strip() or (
                    start_res.stdout or ""
                ).strip()
                raise ComponentNotReady(
                    f"pg_ctl start failed for {pgdata}: "
                    f"{details or f'exit code {start_res.returncode} (see {pg_log})'}"
                )
            self._started_by_us = True
        else:
            LOGGER.debug(
                "Local PostgreSQL is already accepting connections on localhost:%s",
                port,
            )

        try:
            self._ensure_database(pg_bin, port)
        except Exception:
            if self._started_by_us:
                self.stop()
            raise

    def stop(self) -> None:
        """Stop the local PostgreSQL server if started by this manager."""
        if is_external_database() or not self._started_by_us:
            return
        if not self._pg_bin or not self._pgdata:
            self._started_by_us = False
            return

        pg_ctl_exe = _pg_executable(self._pg_bin, "pg_ctl")
        LOGGER.info("Stopping local PostgreSQL server at %s", self._pgdata)
        try:
            stop_res = _run_pg_command(
                [
                    pg_ctl_exe,
                    "-D",
                    self._pgdata,
                    "-m",
                    "fast",
                    "-w",
                    "-t",
                    str(_PG_CTL_STOP_TIMEOUT),
                    "stop",
                ],
                timeout=_PG_CTL_STOP_TIMEOUT + 10,
            )
            if stop_res.returncode != 0:
                LOGGER.warning(
                    "pg_ctl stop exited with %s: %s",
                    stop_res.returncode,
                    stop_res.stderr.strip() or stop_res.stdout.strip(),
                )
        except (sp.TimeoutExpired, OSError) as err:
            LOGGER.warning("Error stopping local PostgreSQL server: %s", err)
        finally:
            self._started_by_us = False

"""Tests for native PostgresManager, storage lifecycle, and subprocess worker."""

from __future__ import annotations

import logging
import os
import subprocess as sp
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, Mock, patch

import pytest

from tns.components import storage as storage_module
from tns.components.storage import Storage, setup as storage_setup
from tns.components.storage.config import StorageConfig, StorageRoot
from tns.components.storage.const import (
    COMPONENT as STORAGE_COMPONENT,
    ENV_POSTGRES_DATABASE_URL,
    ENV_TNS_PG_BIN,
    ENV_TNS_PG_PORT,
    ENV_TNS_PGDATA_DIR,
    get_default_database_url,
)
from tns.components.storage.postgres import (
    PostgresManager,
    find_pg_bin,
    is_external_database,
)
from tns.components.storage.storage_subprocess import (
    TierCheckWorker,
    initializer,
)
from tns.exceptions import ComponentNotReady

if TYPE_CHECKING:
    from tests.conftest import MockTNS


def _make_pg_bin(bin_dir: Path, *, windows: bool) -> Path:
    """Create dummy PostgreSQL executables in bin_dir."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".exe" if windows else ""
    for name in ("pg_ctl", "initdb", "psql", "pg_isready"):
        (bin_dir / f"{name}{suffix}").write_text("", encoding="utf-8")
    return bin_dir


def _completed(
    cmd: list[str], *, returncode: int = 0, stdout: str = "", stderr: str = ""
) -> sp.CompletedProcess[str]:
    """Build a CompletedProcess result."""
    return sp.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)


class TestDatabaseUrlEnv:
    """Tests for default URL resolution and POSTGRES_DATABASE_URL bypass."""

    def test_get_default_database_url_defaults_and_port_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Default URL preserves standard format and honors TNS_PG_PORT."""
        monkeypatch.delenv(ENV_POSTGRES_DATABASE_URL, raising=False)
        monkeypatch.delenv(ENV_TNS_PG_PORT, raising=False)
        assert get_default_database_url() == "postgresql://postgres@localhost/tns"

        monkeypatch.setenv(ENV_TNS_PG_PORT, "5433")
        assert get_default_database_url() == "postgresql://postgres@localhost:5433/tns"

    def test_get_default_database_url_prefers_external_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """POSTGRES_DATABASE_URL overrides local defaults and TNS_PG_PORT."""
        ext_url = "postgresql://tns:secret@db.internal:5432/tns_prod"
        monkeypatch.setenv(ENV_POSTGRES_DATABASE_URL, ext_url)
        monkeypatch.setenv(ENV_TNS_PG_PORT, "5433")
        assert get_default_database_url() == ext_url
        assert is_external_database() is True

    def test_external_database_bypasses_local_postgres(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ensure_started() and stop() perform zero local commands when external."""
        monkeypatch.setenv(
            ENV_POSTGRES_DATABASE_URL,
            "postgresql://user:pass@pg-host:5432/tns",
        )
        manager = PostgresManager()
        with patch("tns.components.storage.postgres.sp.run") as mock_run:
            manager.ensure_started()
            manager.stop()

        mock_run.assert_not_called()
        assert manager.started_by_us is False


class TestFindPgBin:
    """Tests for cross-platform PostgreSQL binary discovery."""

    def test_env_override_takes_precedence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Valid TNS_PG_BIN takes priority over bundled and system installs."""
        env_dir = _make_pg_bin(tmp_path / "env-pg", windows=False)
        monkeypatch.setenv(ENV_TNS_PG_BIN, str(env_dir))

        with (
            patch("tns.components.storage.postgres.is_windows", return_value=False),
            patch(
                "tns.components.storage.postgres.shutil.which",
                return_value="/usr/lib/postgresql/16/bin/pg_ctl",
            ),
        ):
            assert find_pg_bin() == str(env_dir)

    def test_invalid_env_override_logs_and_returns_none(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Incomplete TNS_PG_BIN does not fall back to system binaries."""
        incomplete = tmp_path / "incomplete"
        incomplete.mkdir()
        (incomplete / "pg_ctl").write_text("", encoding="utf-8")
        monkeypatch.setenv(ENV_TNS_PG_BIN, str(incomplete))

        with (
            caplog.at_level(logging.ERROR),
            patch("tns.components.storage.postgres.is_windows", return_value=False),
            patch(
                "tns.components.storage.postgres.shutil.which",
                return_value="/usr/bin/pg_ctl",
            ),
        ):
            assert find_pg_bin() is None

        assert ENV_TNS_PG_BIN in caplog.text

    def test_bundled_dir_discovery(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Bundled <exe_dir>/postgresql/bin is discovered before system paths."""
        monkeypatch.delenv(ENV_TNS_PG_BIN, raising=False)
        fake_exe = tmp_path / "app" / "python.exe"
        fake_exe.parent.mkdir(parents=True)
        bundled_bin = _make_pg_bin(
            fake_exe.parent / "postgresql" / "bin", windows=True
        )
        fake_pkg = SimpleNamespace(
            __file__=str(tmp_path / "repo" / "viseron" / "tns" / "__init__.py")
        )

        with (
            patch("tns.components.storage.postgres.is_windows", return_value=True),
            patch("tns.components.storage.postgres.sys.executable", str(fake_exe)),
            patch("tns.components.storage.postgres.tns", fake_pkg),
            patch("tns.components.storage.postgres.CONFIG_DIR", str(tmp_path / "cfg")),
            patch("tns.components.storage.postgres.shutil.which", return_value=None),
        ):
            assert find_pg_bin() == str(bundled_bin)

    def test_windows_program_files_prefers_16_then_descending(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Windows checks %ProgramFiles%/PostgreSQL/<ver>/bin preferring 16."""
        monkeypatch.delenv(ENV_TNS_PG_BIN, raising=False)
        prog_files = tmp_path / "Program Files"
        _make_pg_bin(prog_files / "PostgreSQL" / "15" / "bin", windows=True)
        pg16 = _make_pg_bin(prog_files / "PostgreSQL" / "16" / "bin", windows=True)
        _make_pg_bin(prog_files / "PostgreSQL" / "17" / "bin", windows=True)
        monkeypatch.setenv("PROGRAMFILES", str(prog_files))

        fake_exe = tmp_path / "venv" / "python.exe"
        fake_pkg = SimpleNamespace(
            __file__=str(tmp_path / "pkg" / "tns" / "__init__.py")
        )

        with (
            patch("tns.components.storage.postgres.is_windows", return_value=True),
            patch("tns.components.storage.postgres.sys.executable", str(fake_exe)),
            patch("tns.components.storage.postgres.tns", fake_pkg),
            patch("tns.components.storage.postgres.CONFIG_DIR", str(tmp_path / "cfg")),
            patch("tns.components.storage.postgres.shutil.which", return_value=None),
        ):
            assert find_pg_bin() == str(pg16)

        # Without 16, highest version (17) is chosen over 15.
        for child in pg16.iterdir():
            child.unlink()
        pg16.rmdir()
        pg17 = prog_files / "PostgreSQL" / "17" / "bin"
        with (
            patch("tns.components.storage.postgres.is_windows", return_value=True),
            patch("tns.components.storage.postgres.sys.executable", str(fake_exe)),
            patch("tns.components.storage.postgres.tns", fake_pkg),
            patch("tns.components.storage.postgres.CONFIG_DIR", str(tmp_path / "cfg")),
            patch("tns.components.storage.postgres.shutil.which", return_value=None),
        ):
            assert find_pg_bin() == str(pg17)

    def test_linux_usr_lib_postgresql_prefers_16(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Linux discovery checks /usr/lib/postgresql/<ver>/bin preferring 16."""
        monkeypatch.delenv(ENV_TNS_PG_BIN, raising=False)
        fake_exe = tmp_path / "venv" / "bin" / "python"
        fake_pkg = SimpleNamespace(
            __file__=str(tmp_path / "pkg" / "tns" / "__init__.py")
        )

        valid_16 = {
            "/usr/lib/postgresql/16/bin/pg_ctl",
            "/usr/lib/postgresql/16/bin/initdb",
            "/usr/lib/postgresql/16/bin/psql",
            "/usr/lib/postgresql/16/bin/pg_isready",
            "/usr/lib/postgresql/17/bin/pg_ctl",
            "/usr/lib/postgresql/17/bin/initdb",
            "/usr/lib/postgresql/17/bin/psql",
            "/usr/lib/postgresql/17/bin/pg_isready",
        }

        with (
            patch("tns.components.storage.postgres.is_windows", return_value=False),
            patch("tns.components.storage.postgres.sys.executable", str(fake_exe)),
            patch("tns.components.storage.postgres.tns", fake_pkg),
            patch("tns.components.storage.postgres.CONFIG_DIR", str(tmp_path / "cfg")),
            patch(
                "tns.components.storage.postgres.os.path.isdir",
                side_effect=lambda path: path == "/usr/lib/postgresql",
            ),
            patch(
                "tns.components.storage.postgres.os.listdir",
                return_value=["15", "17", "16"],
            ),
            patch(
                "tns.components.storage.postgres.os.path.isfile",
                side_effect=lambda path: path.replace("\\", "/") in valid_16,
            ),
            patch("tns.components.storage.postgres.shutil.which", return_value=None),
        ):
            found = find_pg_bin()
            assert found is not None
            assert found.replace("\\", "/") == "/usr/lib/postgresql/16/bin"

    def test_path_fallback_verifies_required_binaries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """shutil.which fallback succeeds when bin dir has all required tools."""
        monkeypatch.delenv(ENV_TNS_PG_BIN, raising=False)
        monkeypatch.delenv("PROGRAMFILES", raising=False)
        monkeypatch.delenv("PROGRAMW6432", raising=False)
        path_bin = _make_pg_bin(tmp_path / "path-pg", windows=False)
        fake_exe = tmp_path / "venv" / "python"
        fake_pkg = SimpleNamespace(
            __file__=str(tmp_path / "pkg" / "tns" / "__init__.py")
        )

        with (
            patch("tns.components.storage.postgres.is_windows", return_value=False),
            patch("tns.components.storage.postgres.sys.executable", str(fake_exe)),
            patch("tns.components.storage.postgres.tns", fake_pkg),
            patch("tns.components.storage.postgres.CONFIG_DIR", str(tmp_path / "cfg")),
            patch("tns.components.storage.postgres.os.path.isdir", return_value=False),
            patch(
                "tns.components.storage.postgres.shutil.which",
                return_value=str(path_bin / "pg_ctl"),
            ),
        ):
            assert find_pg_bin() == str(path_bin)

    def test_missing_binaries_raises_component_not_ready(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ensure_started raises ComponentNotReady when no PG binaries exist."""
        monkeypatch.delenv(ENV_POSTGRES_DATABASE_URL, raising=False)
        manager = PostgresManager()
        with (
            patch("tns.components.storage.postgres.find_pg_bin", return_value=None),
            pytest.raises(ComponentNotReady, match="PostgreSQL binaries not found"),
        ):
            manager.ensure_started()


class TestPostgresManagerLifecycle:
    """Tests for cluster bootstrap, conf tuning, stale lock cleanup, and stop."""

    @pytest.mark.parametrize("windows_platform", [True, False])
    def test_fresh_bootstrap_and_stop(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        windows_platform: bool,
    ) -> None:
        """Fresh PGDATA runs initdb, tunes postgresql.conf, starts, creates tns DB."""
        monkeypatch.delenv(ENV_POSTGRES_DATABASE_URL, raising=False)
        pg_bin = _make_pg_bin(tmp_path / "pg16" / "bin", windows=windows_platform)
        pgdata = tmp_path / "pgdata"
        pg_log = tmp_path / "logs" / "postgres.log"
        monkeypatch.setenv(ENV_TNS_PG_BIN, str(pg_bin))
        monkeypatch.setenv(ENV_TNS_PGDATA_DIR, str(pgdata))
        monkeypatch.setenv(ENV_TNS_PG_PORT, "5439")

        recorded_calls: list[tuple[list[str], dict[str, Any]]] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> sp.CompletedProcess[str]:
            recorded_calls.append((cmd, kwargs))
            exe_name = Path(cmd[0]).stem
            if exe_name == "pg_ctl" and "--version" in cmd:
                return _completed(cmd, stdout="pg_ctl (PostgreSQL) 16.4\n")
            if exe_name == "initdb":
                (pgdata / "PG_VERSION").write_text("16\n", encoding="utf-8")
                (pgdata / "postgresql.conf").write_text(
                    "#listen_addresses = 'localhost'\n"
                    "#port = 5432\n"
                    "#log_checkpoints = on\n"
                    "#unix_socket_directories = '/var/run/postgresql'\n",
                    encoding="utf-8",
                )
                return _completed(cmd)
            if exe_name == "pg_isready":
                return _completed(cmd, returncode=1)
            if exe_name == "pg_ctl" and cmd[-1] in ("start", "stop"):
                return _completed(cmd)
            if exe_name == "psql" and "-tAc" in cmd:
                return _completed(cmd, stdout="")
            if exe_name == "psql" and "-c" in cmd:
                return _completed(cmd)
            raise AssertionError(f"Unexpected command: {cmd}")

        manager = PostgresManager(pg_log=str(pg_log))
        with (
            patch(
                "tns.components.storage.postgres.is_windows",
                return_value=windows_platform,
            ),
            patch(
                "tns.components.storage.postgres.sp.CREATE_NO_WINDOW",
                0x08000000,
                create=True,
            ),
            patch("tns.components.storage.postgres.sp.run", side_effect=fake_run),
        ):
            manager.ensure_started()
            assert manager.started_by_us is True
            manager.stop()
            assert manager.started_by_us is False
            # Second stop is a no-op.
            manager.stop()

        commands = [cmd for cmd, _ in recorded_calls]
        initdb_cmd = next(c for c in commands if Path(c[0]).stem == "initdb")
        assert initdb_cmd[1:] == [
            "-D",
            str(pgdata),
            "-U",
            "postgres",
            "-A",
            "trust",
            "--encoding=UTF8",
        ]

        start_cmd = next(
            c for c in commands if Path(c[0]).stem == "pg_ctl" and c[-1] == "start"
        )
        assert start_cmd[1:] == [
            "-D",
            str(pgdata),
            "-l",
            str(pg_log),
            "-w",
            "-t",
            "30",
            "start",
        ]

        stop_cmds = [
            c for c in commands if Path(c[0]).stem == "pg_ctl" and c[-1] == "stop"
        ]
        assert len(stop_cmds) == 1
        assert stop_cmds[0][1:] == [
            "-D",
            str(pgdata),
            "-m",
            "fast",
            "-w",
            "-t",
            "15",
            "stop",
        ]

        assert any(
            Path(c[0]).stem == "psql" and "CREATE DATABASE tns OWNER postgres;" in c
            for c in commands
        )

        conf_text = (pgdata / "postgresql.conf").read_text(encoding="utf-8")
        assert "log_checkpoints = off" in conf_text
        assert "#log_checkpoints = on" not in conf_text
        assert "listen_addresses = 'localhost'" in conf_text
        assert "port = 5439" in conf_text
        if windows_platform:
            assert not any(
                line.lstrip().startswith("unix_socket_directories")
                for line in conf_text.splitlines()
            )
            assert all(
                kwargs.get("creationflags") == 0x08000000
                for _, kwargs in recorded_calls
            )
        else:
            assert f"unix_socket_directories = '{pgdata}'" in conf_text

    def test_existing_cluster_skips_initdb_and_reuses_db(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Existing matching PG_VERSION skips initdb and existing tns DB."""
        monkeypatch.delenv(ENV_POSTGRES_DATABASE_URL, raising=False)
        monkeypatch.delenv(ENV_TNS_PG_PORT, raising=False)
        pg_bin = _make_pg_bin(tmp_path / "pg16" / "bin", windows=False)
        pgdata = tmp_path / "pgdata"
        pgdata.mkdir()
        (pgdata / "PG_VERSION").write_text("16\n", encoding="utf-8")
        (pgdata / "postgresql.conf").write_text(
            "#log_checkpoints = on\n", encoding="utf-8"
        )
        monkeypatch.setenv(ENV_TNS_PG_BIN, str(pg_bin))
        monkeypatch.setenv(ENV_TNS_PGDATA_DIR, str(pgdata))

        seen_cmds: list[list[str]] = []

        def fake_run(cmd: list[str], **_kwargs: Any) -> sp.CompletedProcess[str]:
            seen_cmds.append(cmd)
            exe_name = Path(cmd[0]).stem
            if exe_name == "pg_ctl" and "--version" in cmd:
                return _completed(cmd, stdout="pg_ctl (PostgreSQL) 16.6\n")
            if exe_name == "pg_isready":
                return _completed(cmd, returncode=1)
            if exe_name == "pg_ctl" and cmd[-1] == "start":
                return _completed(cmd)
            if exe_name == "psql" and "-tAc" in cmd:
                return _completed(cmd, stdout="1\n")
            raise AssertionError(f"Unexpected command: {cmd}")

        manager = PostgresManager(pg_log=str(tmp_path / "postgres.log"))
        with (
            patch("tns.components.storage.postgres.is_windows", return_value=False),
            patch("tns.components.storage.postgres.sp.run", side_effect=fake_run),
        ):
            manager.ensure_started()

        assert not any(Path(c[0]).stem == "initdb" for c in seen_cmds)
        assert not any(
            Path(c[0]).stem == "psql" and "CREATE DATABASE" in " ".join(c)
            for c in seen_cmds
        )

    def test_major_version_mismatch_preserves_pgdata(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """PG_VERSION mismatch raises ComponentNotReady without deleting PGDATA."""
        monkeypatch.delenv(ENV_POSTGRES_DATABASE_URL, raising=False)
        pg_bin = _make_pg_bin(tmp_path / "pg16" / "bin", windows=False)
        pgdata = tmp_path / "pgdata"
        pgdata.mkdir()
        version_file = pgdata / "PG_VERSION"
        version_file.write_text("15\n", encoding="utf-8")
        sentinel = pgdata / "base_data_marker"
        sentinel.write_text("keep-me", encoding="utf-8")
        monkeypatch.setenv(ENV_TNS_PG_BIN, str(pg_bin))
        monkeypatch.setenv(ENV_TNS_PGDATA_DIR, str(pgdata))

        seen_cmds: list[list[str]] = []

        def fake_run(cmd: list[str], **_kwargs: Any) -> sp.CompletedProcess[str]:
            seen_cmds.append(cmd)
            return _completed(cmd, stdout="pg_ctl (PostgreSQL) 16.4\n")

        manager = PostgresManager(pg_log=str(tmp_path / "postgres.log"))
        with (
            patch("tns.components.storage.postgres.is_windows", return_value=False),
            patch("tns.components.storage.postgres.sp.run", side_effect=fake_run),
            pytest.raises(ComponentNotReady, match="pg_upgrade"),
        ):
            manager.ensure_started()

        assert version_file.read_text(encoding="utf-8").strip() == "15"
        assert sentinel.exists()
        assert len(seen_cmds) == 1

    def test_stale_postmaster_pid_removed_before_start(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Stale postmaster.pid with dead PID is removed with a warning before start."""
        monkeypatch.delenv(ENV_POSTGRES_DATABASE_URL, raising=False)
        pg_bin = _make_pg_bin(tmp_path / "pg16" / "bin", windows=False)
        pgdata = tmp_path / "pgdata"
        pgdata.mkdir()
        (pgdata / "PG_VERSION").write_text("16\n", encoding="utf-8")
        (pgdata / "postgresql.conf").write_text("", encoding="utf-8")
        pid_file = pgdata / "postmaster.pid"
        pid_file.write_text("987654\n/some/dir\n", encoding="utf-8")
        monkeypatch.setenv(ENV_TNS_PG_BIN, str(pg_bin))
        monkeypatch.setenv(ENV_TNS_PGDATA_DIR, str(pgdata))

        def fake_run(cmd: list[str], **_kwargs: Any) -> sp.CompletedProcess[str]:
            exe_name = Path(cmd[0]).stem
            if exe_name == "pg_ctl" and "--version" in cmd:
                return _completed(cmd, stdout="pg_ctl (PostgreSQL) 16.4\n")
            if exe_name == "pg_isready":
                return _completed(cmd, returncode=1)
            if exe_name == "pg_ctl" and cmd[-1] == "start":
                assert not pid_file.exists()
                return _completed(cmd)
            if exe_name == "psql" and "-tAc" in cmd:
                return _completed(cmd, stdout="1\n")
            raise AssertionError(f"Unexpected command: {cmd}")

        manager = PostgresManager(pg_log=str(tmp_path / "postgres.log"))
        with (
            caplog.at_level(logging.WARNING),
            patch("tns.components.storage.postgres.is_windows", return_value=False),
            patch(
                "tns.components.storage.postgres.psutil.pid_exists",
                return_value=False,
            ),
            patch("tns.components.storage.postgres.sp.run", side_effect=fake_run),
        ):
            manager.ensure_started()

        assert not pid_file.exists()
        assert "stale postmaster.pid" in caplog.text

    def test_already_running_postgres_is_not_stopped_by_manager(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If pg_isready succeeds, pg_ctl start and stop are not invoked."""
        monkeypatch.delenv(ENV_POSTGRES_DATABASE_URL, raising=False)
        pg_bin = _make_pg_bin(tmp_path / "pg16" / "bin", windows=False)
        pgdata = tmp_path / "pgdata"
        pgdata.mkdir()
        (pgdata / "PG_VERSION").write_text("16\n", encoding="utf-8")
        (pgdata / "postgresql.conf").write_text("", encoding="utf-8")
        monkeypatch.setenv(ENV_TNS_PG_BIN, str(pg_bin))
        monkeypatch.setenv(ENV_TNS_PGDATA_DIR, str(pgdata))

        seen_cmds: list[list[str]] = []

        def fake_run(cmd: list[str], **_kwargs: Any) -> sp.CompletedProcess[str]:
            seen_cmds.append(cmd)
            exe_name = Path(cmd[0]).stem
            if exe_name == "pg_ctl" and "--version" in cmd:
                return _completed(cmd, stdout="pg_ctl (PostgreSQL) 16.4\n")
            if exe_name == "pg_isready":
                return _completed(cmd, returncode=0)
            if exe_name == "psql" and "-tAc" in cmd:
                return _completed(cmd, stdout="1\n")
            raise AssertionError(f"Unexpected command: {cmd}")

        manager = PostgresManager(pg_log=str(tmp_path / "postgres.log"))
        with (
            patch("tns.components.storage.postgres.is_windows", return_value=False),
            patch("tns.components.storage.postgres.sp.run", side_effect=fake_run),
        ):
            manager.ensure_started()
            assert manager.started_by_us is False
            manager.stop()

        assert not any(
            Path(c[0]).stem == "pg_ctl" and c[-1] in ("start", "stop")
            for c in seen_cmds
        )


class TestStorageLifecycleAndAlembic:
    """Tests for Storage setup/shutdown ordering and Alembic initialization."""

    def test_setup_starts_postgres_before_readiness_check(
        self, vis: MockTNS
    ) -> None:
        """setup() calls ensure_started() before _check_database_readiness()."""
        events: list[str] = []
        mock_pg = MagicMock(spec=PostgresManager)
        mock_pg.ensure_started.side_effect = lambda: events.append("ensure_started")
        mock_storage = MagicMock(spec=Storage)
        mock_storage.initialize.side_effect = lambda: events.append("initialize")

        def fake_ready(_engine: Any) -> bool:
            events.append("check_readiness")
            return True

        with patch("tns.components.storage.config._check_path_exists"):
            root_cfg = StorageRoot(storage=StorageConfig())

        with (
            patch("tns.components.storage.PostgresManager", return_value=mock_pg),
            patch(
                "tns.components.storage._check_database_readiness",
                side_effect=fake_ready,
            ),
            patch(
                "tns.components.storage.Storage", return_value=mock_storage
            ) as mock_storage_cls,
        ):
            assert storage_setup(vis, root_cfg) is True

        assert events == ["ensure_started", "check_readiness", "initialize"]
        mock_storage_cls.assert_called_once_with(
            vis, root_cfg.storage, postgres_manager=mock_pg
        )
        assert vis.data[STORAGE_COMPONENT] is mock_storage

    def test_setup_stops_postgres_on_readiness_or_init_failure(
        self, vis: MockTNS
    ) -> None:
        """setup() stops PostgresManager if readiness or initialize fails."""
        with patch("tns.components.storage.config._check_path_exists"):
            root_cfg = StorageRoot(storage=StorageConfig())

        mock_pg = MagicMock(spec=PostgresManager)
        with (
            patch("tns.components.storage.PostgresManager", return_value=mock_pg),
            patch(
                "tns.components.storage._check_database_readiness",
                return_value=False,
            ),
            pytest.raises(ComponentNotReady),
        ):
            storage_setup(vis, root_cfg)
        mock_pg.stop.assert_called_once()

        mock_pg2 = MagicMock(spec=PostgresManager)
        mock_storage = MagicMock(spec=Storage)
        mock_storage.engine = MagicMock()
        mock_storage.initialize.side_effect = RuntimeError("migration failed")
        with (
            patch("tns.components.storage.PostgresManager", return_value=mock_pg2),
            patch(
                "tns.components.storage._check_database_readiness",
                return_value=True,
            ),
            patch("tns.components.storage.Storage", return_value=mock_storage),
            pytest.raises(RuntimeError, match="migration failed"),
        ):
            storage_setup(vis, root_cfg)

        mock_storage.engine.dispose.assert_called_once()
        mock_pg2.stop.assert_called_once()
        assert STORAGE_COMPONENT not in vis.data

    def test_shutdown_disposes_engine_before_stopping_postgres(
        self, vis: MockTNS
    ) -> None:
        """Storage._shutdown() disposes SQLAlchemy engine before pg_ctl stop."""
        call_order: list[str] = []
        mock_pg = MagicMock(spec=PostgresManager)
        mock_pg.stop.side_effect = lambda: call_order.append("pg_stop")
        mock_engine = MagicMock()
        mock_engine.dispose.side_effect = lambda: call_order.append("engine_dispose")

        with patch("tns.components.storage.config._check_path_exists"):
            cfg = StorageConfig()

        with (
            patch("tns.components.storage.CleanupManager"),
            patch("tns.components.storage.TimelapseSegmentEncoder"),
            patch("tns.components.storage.TimelapseRenderManager"),
        ):
            storage = Storage(vis, cfg, postgres_manager=mock_pg)

        storage.engine = mock_engine
        storage._shutdown()

        assert call_order == ["engine_dispose", "pg_stop"]

    @pytest.mark.parametrize(
        ("current_rev", "expected_action"),
        [
            (None, "create_new_db"),
            ("old_rev", "run_migrations"),
            ("head_rev", "noop"),
        ],
    )
    def test_initialize_runs_alembic_create_or_upgrade(
        self,
        vis: MockTNS,
        current_rev: str | None,
        expected_action: str,
    ) -> None:
        """Storage.initialize() stamps fresh DBs and upgrades outdated schemas."""
        with patch("tns.components.storage.config._check_path_exists"):
            cfg = StorageConfig()

        with (
            patch("tns.components.storage.CleanupManager"),
            patch("tns.components.storage.TimelapseSegmentEncoder"),
            patch("tns.components.storage.TimelapseRenderManager"),
        ):
            storage = Storage(vis, cfg)

        storage.engine = MagicMock()
        mock_context = Mock()
        mock_context.get_current_revision.return_value = current_rev
        mock_script = Mock()
        mock_script.get_current_head.return_value = "head_rev"

        with (
            patch.object(
                storage_module.MigrationContext,
                "configure",
                return_value=mock_context,
            ),
            patch.object(
                storage_module.script.ScriptDirectory,
                "from_config",
                return_value=mock_script,
            ),
            patch.object(storage_module.Base.metadata, "create_all") as mock_create_all,
            patch.object(storage_module.command, "stamp") as mock_stamp,
            patch.object(storage_module.command, "upgrade") as mock_upgrade,
            patch.object(storage_module, "scoped_session", return_value=MagicMock()),
            patch.object(storage_module, "startup_chores") as mock_chores,
        ):
            storage.initialize()

        script_loc = storage._alembic_cfg.get_main_option("script_location")
        assert script_loc is not None
        assert os.path.isdir(script_loc)

        if expected_action == "create_new_db":
            mock_create_all.assert_called_once_with(storage.engine)
            mock_stamp.assert_called_once_with(storage._alembic_cfg, "head")
            mock_upgrade.assert_not_called()
        elif expected_action == "run_migrations":
            mock_create_all.assert_not_called()
            mock_stamp.assert_not_called()
            mock_upgrade.assert_called_once_with(storage._alembic_cfg, "head")
        else:
            mock_create_all.assert_not_called()
            mock_stamp.assert_not_called()
            mock_upgrade.assert_not_called()
        mock_chores.assert_called_once()


class TestTierCheckWorkerSubprocess:
    """Tests for sys.executable subprocess launch and cross-platform initializer."""

    @pytest.mark.parametrize("cpulimit", [10, None])
    def test_spawn_subprocess_uses_sys_executable_and_pythonpath(
        self, vis: MockTNS, cpulimit: int | None
    ) -> None:
        """TierCheckWorker launches via sys.executable list args with PYTHONPATH."""
        fake_python = r"C:\Program Files\Python 3.12\python.exe"
        captured: dict[str, Any] = {}

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            return MagicMock()

        def fake_start(self_worker: TierCheckWorker) -> None:
            self_worker._server_port = 51234
            self_worker._log_pipe = MagicMock()
            self_worker.spawn_subprocess()

        with (
            patch(
                "tns.components.storage.storage_subprocess.sys.executable",
                fake_python,
            ),
            patch(
                "tns.components.storage.storage_subprocess.RestartablePopen",
                side_effect=fake_popen,
            ),
            patch(
                "tns.helpers.subprocess_worker.SubProcessWorker.start",
                new=fake_start,
            ),
            patch(
                "tns.helpers.subprocess_worker.BaseManagerAuthkeyStore"
            ) as mock_authkey_cls,
        ):
            mock_authkey_cls.return_value.authkey = "secret-key"
            TierCheckWorker(vis, cpulimit=cpulimit, workers=4)

        expected_cmd = [
            fake_python,
            "-u",
            "-m",
            "tns.components.storage.storage_subprocess",
            "--manager-port",
            "51234",
            "--manager-authkey",
            "secret-key",
        ]
        if cpulimit is not None:
            expected_cmd.extend(["--cpulimit", str(cpulimit)])
        expected_cmd.extend(["--workers", "4", "--loglevel", "DEBUG"])

        assert captured["cmd"] == expected_cmd
        package_root = os.path.abspath(
            os.path.join(
                os.path.dirname(storage_module.__file__),
                "..",
                "..",
                "..",
            )
        )
        pythonpath_entries = captured["kwargs"]["env"]["PYTHONPATH"].split(os.pathsep)
        assert package_root in pythonpath_entries

    def test_initializer_windows_uses_below_normal_priority(self) -> None:
        """Windows initializer lowers priority cleanly without calling cpulimit."""
        mock_proc = MagicMock()
        with (
            patch(
                "tns.components.storage.storage_subprocess.is_windows",
                return_value=True,
            ),
            patch(
                "tns.components.storage.storage_subprocess.mp.current_process"
            ) as mock_curr,
            patch(
                "tns.components.storage.storage_subprocess.psutil.Process",
                return_value=mock_proc,
            ),
            patch(
                "tns.components.storage.storage_subprocess.psutil."
                "BELOW_NORMAL_PRIORITY_CLASS",
                0x4000,
                create=True,
            ),
            patch(
                "tns.components.storage.storage_subprocess.RestartablePopen"
            ) as mock_popen,
            patch("tns.components.storage.storage_subprocess.setproctitle.setproctitle"),
        ):
            mock_curr.return_value.pid = 4321
            initializer(cpulimit=15)

        mock_proc.nice.assert_called_once_with(0x4000)
        mock_popen.assert_not_called()

    def test_initializer_posix_handles_missing_and_present_cpulimit(self) -> None:
        """POSIX initializer skips missing cpulimit and spawns resolved binary."""
        mock_proc = MagicMock()
        with (
            patch(
                "tns.components.storage.storage_subprocess.is_windows",
                return_value=False,
            ),
            patch(
                "tns.components.storage.storage_subprocess.mp.current_process"
            ) as mock_curr,
            patch(
                "tns.components.storage.storage_subprocess.psutil.Process",
                return_value=mock_proc,
            ),
            patch(
                "tns.components.storage.storage_subprocess.shutil.which",
                return_value=None,
            ),
            patch(
                "tns.components.storage.storage_subprocess.RestartablePopen"
            ) as mock_popen,
            patch("tns.components.storage.storage_subprocess.setproctitle.setproctitle"),
        ):
            mock_curr.return_value.pid = 4321
            initializer(cpulimit=25)

        mock_proc.nice.assert_called_once_with(20)
        mock_popen.assert_not_called()

        mock_proc.reset_mock()
        with (
            patch(
                "tns.components.storage.storage_subprocess.is_windows",
                return_value=False,
            ),
            patch(
                "tns.components.storage.storage_subprocess.mp.current_process"
            ) as mock_curr,
            patch(
                "tns.components.storage.storage_subprocess.psutil.Process",
                return_value=mock_proc,
            ),
            patch(
                "tns.components.storage.storage_subprocess.shutil.which",
                return_value="/usr/bin/cpulimit",
            ),
            patch(
                "tns.components.storage.storage_subprocess.RestartablePopen"
            ) as mock_popen,
            patch("tns.components.storage.storage_subprocess.setproctitle.setproctitle"),
        ):
            mock_curr.return_value.pid = 4321
            initializer(cpulimit=25)

        mock_proc.nice.assert_called_once_with(20)
        mock_popen.assert_called_once_with(
            ["/usr/bin/cpulimit", "-l", "25", "-p", "4321", "-z", "-q"],
            register=False,
        )

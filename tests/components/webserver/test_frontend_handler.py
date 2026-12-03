"""Tests for Tornado port resolution, static frontend serving, and SPA fallback."""

from __future__ import annotations

import os
from http import HTTPStatus
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from tns import TNS
from tns.components.storage import RequestedFilesCount, Storage
from tns.components.storage.const import COMPONENT as STORAGE_COMPONENT
from tns.components.webserver import resolve_webserver_port
from tns.components.webserver.frontend_handler import (
    inject_base_url,
    resolve_frontend_dir,
    sanitize_ingress_path,
)
from tns.components.webserver.tiered_file_handler import TieredFileHandler
from tns.const import DEFAULT_PORT

from tests.components.webserver.common import TestAppBaseNoAuth

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def mock_storage_for_webserver() -> Iterator[None]:
    """Avoid PostgreSQL and /segments dependencies during TestAppBaseNoAuth setup."""

    def _fake_storage_setup(vis: TNS, _config: object) -> bool:
        storage = MagicMock(spec=Storage)
        storage.camera_requested_files_count = {}
        vis.data[STORAGE_COMPONENT] = storage
        return True

    with (
        patch("tns.components.storage.config._check_path_exists"),
        patch("tns.components.storage.setup", side_effect=_fake_storage_setup),
        patch.object(TNS, "start_event_writer"),
    ):
        yield


def _create_mock_frontend_dist(root_dir: str) -> str:
    """Create a minimal built Vite frontend directory tree for testing."""
    dist_dir = os.path.join(root_dir, "dist")
    assets_dir = os.path.join(dist_dir, "assets")
    static_dir = os.path.join(dist_dir, "static")
    os.makedirs(assets_dir, exist_ok=True)
    os.makedirs(static_dir, exist_ok=True)

    with open(os.path.join(dist_dir, "index.html"), "w", encoding="utf-8") as handle:
        handle.write(
            "<!DOCTYPE html><html><head><title>TNS Surveillance</title></head>"
            "<body><div id='root'>SPA_INDEX</div></body></html>"
        )
    with open(os.path.join(dist_dir, "404.html"), "w", encoding="utf-8") as handle:
        handle.write(
            "<!DOCTYPE html><html><head><title>404</title></head>"
            "<body>NOT_FOUND_PAGE</body></html>"
        )
    with open(os.path.join(assets_dir, "app.js"), "w", encoding="utf-8") as handle:
        handle.write("console.log('tns-frontend');")
    with open(
        os.path.join(static_dir, "manifest.json"), "w", encoding="utf-8"
    ) as handle:
        handle.write('{"name":"TNS Surveillance"}')
    with open(os.path.join(dist_dir, "robots.txt"), "w", encoding="utf-8") as handle:
        handle.write("User-agent: *\nDisallow:\n")
    with open(os.path.join(root_dir, "secrets.yaml"), "w", encoding="utf-8") as handle:
        handle.write("secret_password: do-not-expose\n")
    return dist_dir


class TestPortAndSanitization:
    """Unit tests for port resolution, frontend dir discovery, and Ingress safety."""

    def test_default_port_and_resolution(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verify DEFAULT_PORT=8888, TNS_PORT override, and config.port precedence."""
        assert DEFAULT_PORT == 8888
        monkeypatch.delenv("TNS_PORT", raising=False)
        assert resolve_webserver_port(None) == 8888

        monkeypatch.setenv("TNS_PORT", "9090")
        assert resolve_webserver_port(None) == 9090
        assert resolve_webserver_port(8080) == 8080

    @pytest.mark.parametrize("raw_port", ["abc", "0", "65536", "-1"])
    def test_invalid_env_port_raises(
        self, monkeypatch: pytest.MonkeyPatch, raw_port: str
    ) -> None:
        """Verify invalid TNS_PORT values raise ValueError."""
        monkeypatch.setenv("TNS_PORT", raw_port)
        with pytest.raises(ValueError, match="TNS_PORT"):
            resolve_webserver_port(None)

    def test_resolve_frontend_dir_env_override(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify TNS_FRONTEND_DIR resolves valid dir and returns None if missing."""
        dist_dir = _create_mock_frontend_dist(os.fspath(tmp_path))
        monkeypatch.setenv("TNS_FRONTEND_DIR", dist_dir)
        assert resolve_frontend_dir() == os.path.abspath(dist_dir)

        missing_dir = os.path.join(os.fspath(tmp_path), "missing")
        monkeypatch.setenv("TNS_FRONTEND_DIR", missing_dir)
        assert resolve_frontend_dir() is None

    def test_sanitize_and_inject_base_url(self) -> None:
        """Verify Ingress path sanitization rejects // and XSS payloads."""
        assert (
            sanitize_ingress_path("/api/hassio_ingress/token123")
            == "/api/hassio_ingress/token123"
        )
        assert sanitize_ingress_path("//evil.com") is None
        assert sanitize_ingress_path("/foo//bar") is None
        assert sanitize_ingress_path("/bad<script>") is None
        assert sanitize_ingress_path('"/onload=alert(1)') is None
        assert sanitize_ingress_path("relative/path") is None
        assert sanitize_ingress_path(None) is None

        html = "<html><HEAD><title>TNS</title></HEAD><body></body></html>"
        injected = inject_base_url(html, "/api/hassio_ingress/token123")
        assert (
            '<script>window.baseUrl="/api/hassio_ingress/token123";</script></HEAD>'
            in injected
        )
        assert inject_base_url(html, "//evil.com") == html
        assert inject_base_url(html, "/bad<script>") == html


class TestFrontendHandler(TestAppBaseNoAuth):
    """Integration tests for Tornado static serving, SPA fallback, and Ingress."""

    @pytest.fixture(autouse=True)
    def setup_frontend_dir(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Create temporary built frontend assets before AsyncHTTPTestCase.setUp."""
        self.root_tmp_dir = os.fspath(tmp_path)
        self.dist_dir = _create_mock_frontend_dist(self.root_tmp_dir)
        monkeypatch.setenv("TNS_FRONTEND_DIR", self.dist_dir)

    def test_root_and_spa_fallback(self) -> None:
        """Verify / and SPA routes serve index.html with no-store caching."""
        assert self._app.settings["compress_response"] is True
        assert self.webserver.port == DEFAULT_PORT

        root_resp = self.fetch("/")
        assert root_resp.code == HTTPStatus.OK
        assert root_resp.headers["Cache-Control"] == "no-store"
        assert "text/html" in root_resp.headers["Content-Type"]
        assert b"SPA_INDEX" in root_resp.body

        spa_resp = self.fetch("/events")
        assert spa_resp.code == HTTPStatus.OK
        assert spa_resp.headers["Cache-Control"] == "no-store"
        assert b"SPA_INDEX" in spa_resp.body

        head_resp = self.fetch("/", method="HEAD")
        assert head_resp.code == HTTPStatus.OK
        assert head_resp.headers["Cache-Control"] == "no-store"

        post_resp = self.fetch("/events", method="POST", body=b"")
        assert post_resp.code == HTTPStatus.NOT_FOUND

    def test_static_assets_and_404_behavior(self) -> None:
        """Verify immutable caching on assets/static and 404 on missing chunks."""
        not_found_resp = self.fetch("/404.html")
        assert not_found_resp.code == HTTPStatus.OK
        assert b"NOT_FOUND_PAGE" in not_found_resp.body

        robots_resp = self.fetch(
            "/robots.txt",
            headers={"X-Ingress-Path": "/api/hassio_ingress/token123"},
        )
        assert robots_resp.code == HTTPStatus.OK
        assert robots_resp.headers["Cache-Control"] == "no-store"
        assert b"User-agent: *" in robots_resp.body
        assert b"window.baseUrl" not in robots_resp.body

        js_resp = self.fetch("/assets/app.js")
        assert js_resp.code == HTTPStatus.OK
        assert js_resp.headers["Cache-Control"] == "public, max-age=31536000, immutable"
        assert b"tns-frontend" in js_resp.body

        manifest_resp = self.fetch("/static/manifest.json")
        assert manifest_resp.code == HTTPStatus.OK
        assert (
            manifest_resp.headers["Cache-Control"]
            == "public, max-age=31536000, immutable"
        )
        assert b"TNS Surveillance" in manifest_resp.body

        missing_asset = self.fetch("/assets/missing.js")
        assert missing_asset.code == HTTPStatus.NOT_FOUND
        assert b"SPA_INDEX" not in missing_asset.body

        missing_chunk = self.fetch("/missing-chunk.js")
        assert missing_chunk.code == HTTPStatus.NOT_FOUND
        assert b"SPA_INDEX" not in missing_chunk.body

    def test_path_traversal_blocked(self) -> None:
        """Verify traversal attempts cannot read files outside frontend_dir."""
        for malicious_path in (
            "/../secrets.yaml",
            "/%2e%2e/secrets.yaml",
            "/assets/%2e%2e/secrets.yaml",
        ):
            response = self.fetch(malicious_path)
            assert response.code in (HTTPStatus.FORBIDDEN, HTTPStatus.NOT_FOUND)
            assert b"do-not-expose" not in response.body

    def test_ingress_header_injection(self) -> None:
        """Verify valid X-Ingress-Path injects window.baseUrl and invalid is dropped."""
        valid_resp = self.fetch(
            "/",
            headers={"X-Ingress-Path": "/api/hassio_ingress/token123"},
        )
        assert valid_resp.code == HTTPStatus.OK
        assert (
            b'<script>window.baseUrl="/api/hassio_ingress/token123";</script></head>'
            in valid_resp.body
        )

        for bad_header in ("//evil.com", "/bad<script>"):
            bad_resp = self.fetch("/", headers={"X-Ingress-Path": bad_header})
            assert bad_resp.code == HTTPStatus.OK
            assert b"window.baseUrl" not in bad_resp.body

    def test_dynamic_tiered_file_handler_not_shadowed(self) -> None:
        """Verify dynamically added /files routes take precedence over SPA fallback."""
        storage = self.vis.data[STORAGE_COMPONENT]
        storage.camera_requested_files_count["test_camera"] = RequestedFilesCount()

        tier_disk_dir = os.path.join(self.root_tmp_dir, "tier_snapshots")
        os.makedirs(tier_disk_dir, exist_ok=True)
        with open(os.path.join(tier_disk_dir, "clip.jpg"), "wb") as handle:
            handle.write(b"jpeg-bytes")

        tier_dir = "/tier_snapshots"
        self._app.add_handlers(
            r".*",
            [
                (
                    rf"/files{tier_dir}/(.*)",
                    TieredFileHandler,
                    {
                        "path": tier_disk_dir,
                        "vis": self.vis,
                        "camera_identifier": "test_camera",
                        "failed": False,
                        "category": "snapshots",
                        "subcategory": "object_detector",
                    },
                )
            ],
        )

        file_resp = self.fetch(f"/files{tier_dir}/clip.jpg")
        assert file_resp.code == HTTPStatus.OK
        assert file_resp.body == b"jpeg-bytes"

        unmatched_files_resp = self.fetch("/files/unregistered/clip.jpg")
        assert unmatched_files_resp.code == HTTPStatus.NOT_FOUND
        assert b"SPA_INDEX" not in unmatched_files_resp.body


class TestFrontendHandlerMissingDir(TestAppBaseNoAuth):
    """Verify missing frontend directory returns 503 without breaking API routes."""

    @pytest.fixture(autouse=True)
    def setup_missing_frontend_dir(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Point TNS_FRONTEND_DIR to a nonexistent directory before setUp."""
        missing_dir = os.path.join(os.fspath(tmp_path), "nonexistent_dist")
        monkeypatch.setenv("TNS_FRONTEND_DIR", missing_dir)

    def test_missing_frontend_returns_503_and_api_still_works(self) -> None:
        """Verify GET / returns 503 while /api/v1/auth/enabled still returns 200."""
        ui_resp = self.fetch("/")
        assert ui_resp.code == HTTPStatus.SERVICE_UNAVAILABLE
        assert ui_resp.headers["Cache-Control"] == "no-store"

        api_resp = self.fetch("/api/v1/auth/enabled")
        assert api_resp.code == HTTPStatus.OK
        assert b'"enabled": false' in api_resp.body


class TestFrontendHandlerConfiguredSubpath(TestAppBaseNoAuth):
    """Verify configured webserver.subpath and TNS_PORT wiring."""

    config = {"webserver": {"subpath": "/tns"}}

    @pytest.fixture(autouse=True)
    def setup_subpath_env(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Configure built frontend dir and TNS_PORT before setUp."""
        dist_dir = _create_mock_frontend_dist(os.fspath(tmp_path))
        monkeypatch.setenv("TNS_FRONTEND_DIR", dist_dir)
        monkeypatch.setenv("TNS_PORT", "9123")

    def test_configured_subpath_and_env_port(self) -> None:
        """Verify configured_subpath injects window.baseUrl and TNS_PORT binds port."""
        assert self.webserver.port == 9123
        assert self.webserver.configured_subpath == "/tns"

        response = self.fetch("/")
        assert response.code == HTTPStatus.OK
        assert b'<script>window.baseUrl="/tns";</script></head>' in response.body


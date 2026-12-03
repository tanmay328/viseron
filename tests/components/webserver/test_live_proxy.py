"""Tests for the native /live authenticated WebSocket proxy to go2rtc."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import threading
from http import HTTPStatus
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs

import pytest
import tornado.httpserver
import tornado.testing
import tornado.web
import tornado.websocket
from tornado.httpclient import HTTPClientError, HTTPRequest
from tornado.testing import gen_test
from tornado.web import create_signed_value
from tornado.websocket import websocket_connect

from tns import TNS
from tns.components.go2rtc.const import GO2RTC_API_PORT
from tns.components.storage import Storage
from tns.components.storage.const import COMPONENT as STORAGE_COMPONENT
from tns.components.webserver.auth import Role, User
from tns.components.webserver.live_proxy_handler import (
    ENV_GO2RTC_WS_URL,
    LIVE_PROXY_CONNECTIONS,
    LiveStreamProxyHandler,
)

from tests.common import MockCamera
from tests.components.webserver.common import (
    AUTH_STORAGE_DATA,
    REFRESH_TOKEN_ID,
    STATIC_ASSET_KEY,
    USER_ID,
    TestAppBaseAuth,
    TestAppBaseNoAuth,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def mock_storage_for_webserver() -> Iterator[None]:
    """Avoid PostgreSQL and /segments dependencies during webserver test setup."""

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


class _MockUpstreamWSHandler(tornado.websocket.WebSocketHandler):
    """In-process mock go2rtc WebSocket handler."""

    def initialize(self, state: _MockGo2RTCUpstream) -> None:
        """Store shared upstream server state."""
        self._state = state

    def open(self, *_args: str, **_kwargs: str) -> None:
        """Record incoming connection and query string."""
        self._state.queries.append(self.request.query)
        self._state.connections.append(self)
        self._state.connected_event.set()

    async def on_message(  # pylint: disable=invalid-overridden-method
        self, message: str | bytes
    ) -> None:
        """Record received frame and echo it back preserving text/binary mode."""
        self._state.received_messages.append((type(message), message))
        self._state.message_event.set()
        await self.write_message(message, binary=isinstance(message, bytes))

    def on_close(self) -> None:
        """Signal that the upstream connection closed."""
        if self in self._state.connections:
            self._state.connections.remove(self)
        self._state.closed_event.set()


class _MockGo2RTCUpstream:
    """In-process mock go2rtc server bound to an unused localhost port."""

    def __init__(self) -> None:
        self.queries: list[str] = []
        self.received_messages: list[tuple[type, str | bytes]] = []
        self.connections: list[_MockUpstreamWSHandler] = []
        self.connected_event = asyncio.Event()
        self.message_event = asyncio.Event()
        self.closed_event = asyncio.Event()
        self._stopped = False

        sock, self.port = tornado.testing.bind_unused_port()
        app = tornado.web.Application(
            [(r"/api/ws$", _MockUpstreamWSHandler, {"state": self})]
        )
        self._server = tornado.httpserver.HTTPServer(app)
        self._server.add_socket(sock)

    def stop(self) -> None:
        """Close active mock upstream sockets and stop HTTPServer."""
        if self._stopped:
            return
        self._stopped = True
        for conn in list(self.connections):
            with contextlib.suppress(Exception):
                conn.close()
        if all(sock.fileno() == fd for fd, sock in self._server._sockets.items()):
            self._server.stop()


class TestLiveProxyUrlResolution:
    """Unit tests for upstream go2rtc WebSocket URL resolution."""

    def test_default_upstream_url_uses_go2rtc_port(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Default upstream URL uses ws://127.0.0.1:<GO2RTC_API_PORT>/api/ws."""
        monkeypatch.delenv(ENV_GO2RTC_WS_URL, raising=False)
        handler = LiveStreamProxyHandler.__new__(LiveStreamProxyHandler)
        handler._upstream_base_url = None
        handler.request = MagicMock(query="src=cam1&media=video")

        assert (
            handler.get_upstream_ws_url()
            == f"ws://127.0.0.1:{GO2RTC_API_PORT}/api/ws?src=cam1&media=video"
        )

    def test_env_upstream_url_preserves_existing_query(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Existing query parameters on upstream URL combine cleanly with &."""
        monkeypatch.setenv(ENV_GO2RTC_WS_URL, "ws://127.0.0.1:1999/api/ws?token=1")
        handler = LiveStreamProxyHandler.__new__(LiveStreamProxyHandler)
        handler._upstream_base_url = None
        handler.request = MagicMock(query="src=cam1")

        assert (
            handler.get_upstream_ws_url()
            == "ws://127.0.0.1:1999/api/ws?token=1&src=cam1"
        )


class TestLiveProxyAuth(TestAppBaseAuth):
    """Auth rejection and acceptance tests for /live WebSocket proxy."""

    @pytest.fixture(autouse=True)
    def inject_monkeypatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Attach pytest monkeypatch fixture to the TestCase instance."""
        self._monkeypatch = monkeypatch

    def setUp(self) -> None:
        """Initialize upstream tracker list."""
        self._upstreams: list[_MockGo2RTCUpstream] = []
        super().setUp()

    def tearDown(self) -> None:
        """Stop mock upstream servers before Tornado closes the test IOLoop."""
        for upstream in self._upstreams:
            upstream.stop()
        super().tearDown()

    def _start_upstream(self) -> _MockGo2RTCUpstream:
        upstream = _MockGo2RTCUpstream()
        self._upstreams.append(upstream)
        self._monkeypatch.setenv(
            ENV_GO2RTC_WS_URL, f"ws://127.0.0.1:{upstream.port}/api/ws"
        )
        return upstream

    def _seed_auth_store(self) -> None:
        assert self.webserver.auth is not None
        os.makedirs(
            os.path.dirname(self.webserver.auth._auth_store.path),
            exist_ok=True,
        )
        with open(
            self.webserver.auth._auth_store.path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(AUTH_STORAGE_DATA, file)

    def _create_pat(
        self,
        username: str,
        *,
        role: Role = Role.ADMIN,
        assigned_cameras: list[str] | None = None,
    ) -> tuple[User, str]:
        assert self.webserver.auth is not None
        user = self.webserver.auth.add_user(
            f"User {username}",
            username,
            "password123",
            role,
        )
        if assigned_cameras is not None:
            user.assigned_cameras = assigned_cameras
            self.webserver.auth.save()
        _pat, raw_token = self.webserver.auth.create_access_token(user.id, "Test PAT")
        return user, raw_token

    def _signed_cookie_header(self, name: str, value: str) -> str:
        signed = create_signed_value(
            self._app.settings["cookie_secret"], name, value
        ).decode()
        return f"{name}={signed}"

    async def _wait_deregistered(self) -> None:
        for _ in range(100):
            if not self.vis.data.get(LIVE_PROXY_CONNECTIONS):
                return
            await asyncio.sleep(0.01)
        raise AssertionError("Live proxy connection was not deregistered")

    def test_missing_src_rejected_400(self) -> None:
        """Requesting /live without src fails with HTTP 400 before upgrade."""
        MockCamera(self.vis, identifier="cam1", access_tokens=["good_tok"])

        resp = self.fetch("/live")
        assert resp.code == HTTPStatus.BAD_REQUEST
        assert self.vis.data[LIVE_PROXY_CONNECTIONS] == []

    @gen_test(timeout=30)
    async def test_missing_src_websocket_handshake_rejected_400(self) -> None:
        """WebSocket handshake to /live without src fails with HTTP 400."""
        MockCamera(self.vis, identifier="cam1", access_tokens=["good_tok"])

        with pytest.raises(HTTPClientError) as exc_info:
            await websocket_connect(f"ws://127.0.0.1:{self.get_http_port()}/live")
        assert exc_info.value.code == HTTPStatus.BAD_REQUEST
        await self._wait_deregistered()

    def test_unknown_or_unassigned_camera_rejected_404(self) -> None:
        """Unknown camera or unassigned cookie user returns HTTP 404 before upgrade."""
        self._seed_auth_store()
        MockCamera(self.vis, identifier="cam1", access_tokens=["good_tok"])

        resp = self.fetch("/live?src=unknown&access_token=good_tok")
        assert resp.code == HTTPStatus.NOT_FOUND

        assert self.webserver.auth is not None
        restricted = self.webserver.auth.add_user(
            "Restricted",
            "restricted_user",
            "password123",
            Role.READ,
        )
        restricted.assigned_cameras = ["other_cam"]
        self.webserver.auth.save()
        refresh_token = self.webserver.auth.generate_refresh_token(
            restricted.id, "http://dummy.lan:8888/", "normal"
        )
        cookies = "; ".join(
            [
                self._signed_cookie_header("refresh_token", refresh_token.token),
                self._signed_cookie_header(
                    "static_asset_key", refresh_token.static_asset_key
                ),
                f"user={restricted.id}",
            ]
        )
        unassigned_resp = self.fetch("/live?src=cam1", headers={"Cookie": cookies})
        assert unassigned_resp.code == HTTPStatus.NOT_FOUND
        assert self.vis.data[LIVE_PROXY_CONNECTIONS] == []

    def test_invalid_or_missing_credentials_rejected_401(self) -> None:
        """Missing creds, invalid access_token, or unassigned PAT returns HTTP 401."""
        MockCamera(self.vis, identifier="cam1", access_tokens=["good_tok"])

        missing_resp = self.fetch("/live?src=cam1")
        assert missing_resp.code == HTTPStatus.UNAUTHORIZED

        bad_token_resp = self.fetch("/live?src=cam1&access_token=bad")
        assert bad_token_resp.code == HTTPStatus.UNAUTHORIZED

        _user, denied_pat = self._create_pat(
            "pat_denied",
            role=Role.READ,
            assigned_cameras=["other_cam"],
        )
        pat_resp = self.fetch(
            "/live?src=cam1",
            headers={"Authorization": f"Bearer {denied_pat}"},
        )
        assert pat_resp.code == HTTPStatus.UNAUTHORIZED
        assert self.vis.data[LIVE_PROXY_CONNECTIONS] == []

    @gen_test(timeout=30)
    async def test_unauthorized_websocket_handshake_rejected_401(self) -> None:
        """WebSocket handshake without valid credentials raises HTTP 401."""
        MockCamera(self.vis, identifier="cam1", access_tokens=["good_tok"])

        with pytest.raises(HTTPClientError) as exc_info:
            await websocket_connect(
                f"ws://127.0.0.1:{self.get_http_port()}/live?src=cam1&access_token=bad"
            )
        assert exc_info.value.code == HTTPStatus.UNAUTHORIZED
        await self._wait_deregistered()

    @gen_test(timeout=30)
    async def test_access_token_auth_and_query_forwarding(self) -> None:
        """Valid ?access_token= connects and forwards src=<camera> to go2rtc."""
        upstream = self._start_upstream()
        MockCamera(self.vis, identifier="cam1", access_tokens=["good_tok"])

        conn = await websocket_connect(
            f"ws://127.0.0.1:{self.get_http_port()}/live?src=cam1&access_token=good_tok"
        )
        try:
            await asyncio.wait_for(upstream.connected_event.wait(), timeout=5)
            assert parse_qs(upstream.queries[0])["src"] == ["cam1"]
        finally:
            conn.close()

        await asyncio.wait_for(upstream.closed_event.wait(), timeout=5)
        await self._wait_deregistered()

    @gen_test(timeout=30)
    async def test_pat_auth_connects(self) -> None:
        """Admin Personal Access Token authorizes /live WebSocket upgrade."""
        upstream = self._start_upstream()
        MockCamera(self.vis, identifier="cam1", access_tokens=["good_tok"])
        _user, admin_pat = self._create_pat("pat_admin", role=Role.ADMIN)

        request = HTTPRequest(
            f"ws://127.0.0.1:{self.get_http_port()}/live?src=cam1",
            headers={"Authorization": f"Bearer {admin_pat}"},
        )
        conn = await websocket_connect(request)
        try:
            await asyncio.wait_for(upstream.connected_event.wait(), timeout=5)
            assert parse_qs(upstream.queries[0])["src"] == ["cam1"]
        finally:
            conn.close()

        await asyncio.wait_for(upstream.closed_event.wait(), timeout=5)
        await self._wait_deregistered()

    @gen_test(timeout=30)
    async def test_cookie_auth_connects(self) -> None:
        """Signed refresh_token + static_asset_key cookies authorize /live upgrade."""
        self._seed_auth_store()
        upstream = self._start_upstream()
        MockCamera(self.vis, identifier="cam1", access_tokens=["good_tok"])

        assert self.webserver.auth is not None
        refresh_token = self.webserver.auth.get_refresh_token(REFRESH_TOKEN_ID)
        assert refresh_token is not None
        cookie_header = "; ".join(
            [
                self._signed_cookie_header("refresh_token", refresh_token.token),
                self._signed_cookie_header("static_asset_key", STATIC_ASSET_KEY),
                f"user={USER_ID}",
            ]
        )

        request = HTTPRequest(
            f"ws://127.0.0.1:{self.get_http_port()}/live?src=cam1",
            headers={"Cookie": cookie_header},
        )
        conn = await websocket_connect(request)
        try:
            await asyncio.wait_for(upstream.connected_event.wait(), timeout=5)
            assert parse_qs(upstream.queries[0])["src"] == ["cam1"]
        finally:
            conn.close()

        await asyncio.wait_for(upstream.closed_event.wait(), timeout=5)
        await self._wait_deregistered()


class TestLiveProxyRelayAndTeardown(TestAppBaseNoAuth):
    """Bidirectional text/binary WebSocket relay and teardown tests."""

    @pytest.fixture(autouse=True)
    def inject_monkeypatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Attach pytest monkeypatch fixture to the TestCase instance."""
        self._monkeypatch = monkeypatch

    def setUp(self) -> None:
        """Initialize upstream tracker list."""
        self._upstreams: list[_MockGo2RTCUpstream] = []
        super().setUp()

    def tearDown(self) -> None:
        """Stop mock upstream servers before Tornado closes the test IOLoop."""
        for upstream in self._upstreams:
            upstream.stop()
        super().tearDown()

    def _start_upstream(self) -> _MockGo2RTCUpstream:
        upstream = _MockGo2RTCUpstream()
        self._upstreams.append(upstream)
        self._monkeypatch.setenv(
            ENV_GO2RTC_WS_URL, f"ws://127.0.0.1:{upstream.port}/api/ws"
        )
        return upstream

    async def _wait_deregistered(self) -> None:
        for _ in range(100):
            if not self.vis.data.get(LIVE_PROXY_CONNECTIONS):
                return
            await asyncio.sleep(0.01)
        raise AssertionError("Live proxy connection was not deregistered")

    @gen_test(timeout=30)
    async def test_bidirectional_text_and_binary_relay(self) -> None:
        """Relay WebRTC/MSE JSON text and binary fMP4 frames in both directions."""
        upstream = self._start_upstream()

        conn = await websocket_connect(
            f"ws://127.0.0.1:{self.get_http_port()}/live?src=cam1&media=video"
        )
        try:
            await asyncio.wait_for(upstream.connected_event.wait(), timeout=5)
            parsed_query = parse_qs(upstream.queries[0])
            assert parsed_query["src"] == ["cam1"]
            assert parsed_query["media"] == ["video"]

            text_payload = '{"type":"mse","value":"avc1"}'
            binary_payload = b"\x00\x01fmp4"

            await conn.write_message(text_payload)
            await conn.write_message(binary_payload, binary=True)

            echoed_text: Any = await asyncio.wait_for(conn.read_message(), timeout=5)
            echoed_binary: Any = await asyncio.wait_for(conn.read_message(), timeout=5)

            assert isinstance(echoed_text, str)
            assert echoed_text == text_payload
            assert isinstance(echoed_binary, bytes)
            assert echoed_binary == binary_payload
            assert upstream.received_messages == [
                (str, text_payload),
                (bytes, binary_payload),
            ]

            upstream_text = '{"type":"webrtc/candidate","value":"candidate:1"}'
            upstream_binary = b"\x00\x00\x00\x1cftypmp42"
            upstream_conn = upstream.connections[0]
            await upstream_conn.write_message(upstream_text, binary=False)
            await upstream_conn.write_message(upstream_binary, binary=True)

            pushed_text: Any = await asyncio.wait_for(conn.read_message(), timeout=5)
            pushed_binary: Any = await asyncio.wait_for(conn.read_message(), timeout=5)
            assert isinstance(pushed_text, str)
            assert pushed_text == upstream_text
            assert isinstance(pushed_binary, bytes)
            assert pushed_binary == upstream_binary
        finally:
            conn.close()

        await asyncio.wait_for(upstream.closed_event.wait(), timeout=5)
        await self._wait_deregistered()

    @gen_test(timeout=30)
    async def test_upstream_close_closes_client_cleanly(self) -> None:
        """Closing upstream go2rtc closes the client WebSocket cleanly."""
        upstream = self._start_upstream()

        conn = await websocket_connect(
            f"ws://127.0.0.1:{self.get_http_port()}/live?src=cam1"
        )
        await asyncio.wait_for(upstream.connected_event.wait(), timeout=5)
        upstream.connections[0].close(code=1000, reason="stream stopped")

        assert await asyncio.wait_for(conn.read_message(), timeout=5) is None
        assert conn.close_code == 1000
        assert conn.close_reason == "stream stopped"
        await self._wait_deregistered()

    @gen_test(timeout=30)
    async def test_unavailable_upstream_closes_with_1011(self) -> None:
        """Unavailable go2rtc upstream closes the client with 1011 without crashing."""
        sock, unused_port = tornado.testing.bind_unused_port()
        sock.close()
        self._monkeypatch.setenv(
            ENV_GO2RTC_WS_URL, f"ws://127.0.0.1:{unused_port}/api/ws"
        )

        conn = await websocket_connect(
            f"ws://127.0.0.1:{self.get_http_port()}/live?src=cam1"
        )
        assert await asyncio.wait_for(conn.read_message(), timeout=5) is None
        assert conn.close_code == 1011
        assert conn.close_reason == "Upstream go2rtc unavailable"
        await self._wait_deregistered()

        # Tornado HTTP server must remain healthy for subsequent requests.
        health_resp = await self.http_client.fetch(
            self.get_url("/live"),
            raise_error=False,
        )
        assert health_resp.code == HTTPStatus.BAD_REQUEST

    @gen_test(timeout=30)
    async def test_force_close_cancels_relay_and_closes_both_sides(self) -> None:
        """Server shutdown force_close() cancels tasks and closes upstream + client."""
        upstream = self._start_upstream()

        conn = await websocket_connect(
            f"ws://127.0.0.1:{self.get_http_port()}/live?src=cam1"
        )
        await asyncio.wait_for(upstream.connected_event.wait(), timeout=5)
        assert len(self.vis.data[LIVE_PROXY_CONNECTIONS]) == 1

        proxy_handler = self.vis.data[LIVE_PROXY_CONNECTIONS][0]
        await proxy_handler.force_close()

        assert await asyncio.wait_for(conn.read_message(), timeout=5) is None
        await asyncio.wait_for(upstream.closed_event.wait(), timeout=5)
        await self._wait_deregistered()

    @gen_test(timeout=30)
    async def test_force_close_cross_loop_schedules_on_owner_ioloop(self) -> None:
        """force_close() called from another thread schedules close on owner IOLoop."""
        upstream = self._start_upstream()

        conn = await websocket_connect(
            f"ws://127.0.0.1:{self.get_http_port()}/live?src=cam1"
        )
        await asyncio.wait_for(upstream.connected_event.wait(), timeout=5)
        proxy_handler = self.vis.data[LIVE_PROXY_CONNECTIONS][0]

        thread = threading.Thread(
            target=lambda: asyncio.run(proxy_handler.force_close())
        )
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive()

        assert await asyncio.wait_for(conn.read_message(), timeout=5) is None
        await asyncio.wait_for(upstream.closed_event.wait(), timeout=5)
        await self._wait_deregistered()

"""Authenticated WebSocket proxy handler for go2rtc live streams."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from http import HTTPStatus
from typing import TYPE_CHECKING, Final

import tornado.httpclient
import tornado.iostream
import tornado.websocket
from tornado.ioloop import IOLoop

from tns.components.go2rtc.const import GO2RTC_API_PORT
from tns.components.webserver.request_handler import TNSRequestHandler

if TYPE_CHECKING:
    from tns import TNS

LOGGER = logging.getLogger(__name__)

LIVE_PROXY_CONNECTIONS: Final = "live_proxy_connections"
ENV_GO2RTC_WS_URL: Final = "TNS_GO2RTC_WS_URL"

_FORBIDDEN_CLOSE_CODES: Final = frozenset({1004, 1005, 1006, 1015})
_WS_CLOSE_CODE_MIN: Final = 1000
_WS_CLOSE_CODE_MAX: Final = 5000
_WS_INTERNAL_ERROR_CODE: Final = 1011


class LiveStreamProxyHandler(TNSRequestHandler, tornado.websocket.WebSocketHandler):
    """Tornado WebSocket proxy bridging /live to go2rtc /api/ws."""

    def initialize(  # type: ignore[override] # pylint: disable=arguments-differ
        self,
        vis: TNS,
        upstream_url: str | None = None,
    ) -> None:
        """Initialize the live stream WebSocket proxy handler."""
        super().initialize(vis)
        self._upstream_base_url = upstream_url
        self._connection_ioloop = IOLoop.current()
        self._upstream_ws: tornado.websocket.WebSocketClientConnection | None = None
        self._upstream_task: asyncio.Task[None] | None = None
        self._connected_event = asyncio.Event()
        self._closed = False

        vis.data.setdefault(LIVE_PROXY_CONNECTIONS, []).append(self)

    def check_origin(self, origin: str) -> bool:
        """Allow cross-origin WebSocket upgrades only in debug mode."""
        if self.settings.get("debug"):
            return True
        return super().check_origin(origin)

    def get_upstream_ws_url(self) -> str:
        """Resolve the upstream go2rtc WebSocket URL with preserved query params."""
        env_url = (os.getenv(ENV_GO2RTC_WS_URL) or "").strip()
        base = (
            self._upstream_base_url
            or env_url
            or f"ws://127.0.0.1:{GO2RTC_API_PORT}/api/ws"
        )
        query = self.request.query
        if not query:
            return base
        if "?" in base:
            separator = "" if base.endswith(("?", "&")) else "&"
            return f"{base}{separator}{query}"
        return f"{base}?{query}"

    async def prepare(self) -> None:
        """Validate src query parameter and camera access before WebSocket upgrade."""
        await super().prepare()
        if self._finished:
            return

        src = self.get_argument("src", None, strip=True)
        if not src:
            self.set_status(
                HTTPStatus.BAD_REQUEST,
                reason="Missing src query parameter",
            )
            self.finish()
            return

        if self._webserver.auth:
            camera = await self.run_in_executor(self._get_camera, src)
            if not camera:
                self.set_status(
                    HTTPStatus.NOT_FOUND,
                    reason=f"Camera {src} not found",
                )
                self.finish()
                return

            if not await self.run_in_executor(self.validate_camera_token, camera):
                self.set_status(
                    HTTPStatus.UNAUTHORIZED,
                    reason="Unauthorized",
                )
                self.finish()
                return

    def on_finish(self) -> None:
        """Deregister rejected requests that never upgraded to a WebSocket."""
        super().on_finish()
        if self.get_status() != HTTPStatus.SWITCHING_PROTOCOLS:
            self._deregister()

    async def open(  # pylint: disable=invalid-overridden-method
        self, *_args: str, **_kwargs: str
    ) -> None:
        """Connect to upstream go2rtc and launch the upstream-to-client relay."""
        upstream_url = self.get_upstream_ws_url()
        try:
            self._upstream_ws = await tornado.websocket.websocket_connect(upstream_url)
        except (
            OSError,
            TimeoutError,
            tornado.httpclient.HTTPClientError,
            tornado.websocket.WebSocketError,
        ) as err:
            LOGGER.warning(
                "Failed to connect to upstream go2rtc WebSocket %s: %s",
                upstream_url,
                err,
            )
            self._closed = True
            self._connected_event.set()
            self._deregister()
            self.close(
                code=_WS_INTERNAL_ERROR_CODE,
                reason="Upstream go2rtc unavailable",
            )
            return

        if self._closed:
            self._connected_event.set()
            self._upstream_ws.close()
            self._upstream_ws = None
            self._deregister()
            return

        self._connected_event.set()
        self._upstream_task = asyncio.create_task(
            self._forward_upstream_to_client(),
            name="LiveProxyUpstreamReader",
        )

    async def _forward_upstream_to_client(self) -> None:
        """Relay text and binary frames from upstream go2rtc to the client."""
        upstream_ws = self._upstream_ws
        close_code: int | None = None
        close_reason: str | None = None
        try:
            while not self._closed and upstream_ws is not None:
                msg = await upstream_ws.read_message()
                if msg is None:
                    close_code = upstream_ws.close_code
                    close_reason = upstream_ws.close_reason
                    break
                try:
                    await self.write_message(msg, binary=isinstance(msg, bytes))
                except (
                    tornado.websocket.WebSocketClosedError,
                    tornado.iostream.StreamClosedError,
                ):
                    LOGGER.debug(
                        "Client WebSocket closed while forwarding upstream frame"
                    )
                    break
        except asyncio.CancelledError:
            raise
        except (
            tornado.websocket.WebSocketError,
            tornado.iostream.StreamClosedError,
            OSError,
        ) as err:
            LOGGER.debug("Upstream go2rtc WebSocket relay ended: %s", err)
        finally:
            if self._upstream_task is asyncio.current_task():
                self._upstream_task = None
            if upstream_ws is not None:
                upstream_ws.close()
            if self._upstream_ws is upstream_ws:
                self._upstream_ws = None
            was_closed = self._closed
            self._closed = True
            self._connected_event.set()
            self._deregister()
            if not was_closed:
                if (
                    close_code is not None
                    and _WS_CLOSE_CODE_MIN <= close_code < _WS_CLOSE_CODE_MAX
                    and close_code not in _FORBIDDEN_CLOSE_CODES
                ):
                    self.close(code=close_code, reason=close_reason)
                else:
                    self.close()

    async def on_message(  # pylint: disable=invalid-overridden-method
        self, message: str | bytes
    ) -> None:
        """Relay text and binary WebSocket messages from client to go2rtc."""
        await self._connected_event.wait()
        if self._closed or self._upstream_ws is None:
            return
        try:
            await self._upstream_ws.write_message(
                message, binary=isinstance(message, bytes)
            )
        except (
            tornado.websocket.WebSocketClosedError,
            tornado.iostream.StreamClosedError,
        ):
            LOGGER.debug("Upstream go2rtc WebSocket closed while forwarding message")

    def _deregister(self) -> None:
        """Remove this connection from the live proxy registry."""
        connections = self._vis.data.get(LIVE_PROXY_CONNECTIONS)
        if isinstance(connections, list) and self in connections:
            connections.remove(self)

    def on_close(self) -> None:
        """Clean up upstream relay task and socket when client closes."""
        self._closed = True
        self._connected_event.set()
        upstream_task = self._upstream_task
        self._upstream_task = None
        if upstream_task is not None and not upstream_task.done():
            upstream_task.cancel()
        if self._upstream_ws is not None:
            self._upstream_ws.close()
            self._upstream_ws = None
        self._deregister()

    async def _async_force_close(self) -> None:
        """Close client and upstream WebSockets on the connection owner IOLoop."""
        self._closed = True
        self._connected_event.set()
        upstream_task = self._upstream_task
        self._upstream_task = None
        if upstream_task is not None and not upstream_task.done():
            upstream_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await upstream_task
        if self._upstream_ws is not None:
            self._upstream_ws.close()
            self._upstream_ws = None
        self._deregister()
        self.close()

    async def force_close(self) -> None:
        """Close the proxy connection cleanly, safe across IOLoops."""
        current_loop = IOLoop.current(instance=False)
        if current_loop is not self._connection_ioloop:
            self._connection_ioloop.add_callback(self._async_force_close)
            return
        await self._async_force_close()

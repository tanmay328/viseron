"""Native Tornado static frontend and SPA fallback handlers."""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import re
import urllib.parse
from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING

import tornado.web

import tns
from tns.components.webserver.request_handler import TNSRequestHandler

if TYPE_CHECKING:
    from tns import TNS

LOGGER = logging.getLogger(__name__)

_INGRESS_PATH_RE = re.compile(r"/([-._~0-9A-Za-z][-._~0-9A-Za-z/]*)?")
_HEAD_CLOSE_RE = re.compile(r"</head>", re.IGNORECASE)

_RESERVED_EXACT_PATHS = frozenset({"/api", "/files", "/file"})
_RESERVED_PREFIXES = ("/api/", "/files/", "/file/", "/assets/", "/static/")

_STATIC_EXTENSIONS = frozenset(
    {
        ".js",
        ".mjs",
        ".css",
        ".map",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".svg",
        ".ico",
        ".webp",
        ".woff",
        ".woff2",
        ".ttf",
        ".json",
        ".xml",
        ".txt",
        ".wasm",
    }
)

_MIME_OVERRIDES = {
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".wasm": "application/wasm",
    ".txt": "text/plain; charset=utf-8",
}


@dataclass(frozen=True)
class _FrontendAssetResult:
    """Resolved frontend asset payload or error status."""

    available: bool
    status: int
    path: str | None = None
    content: bytes | None = None


def _has_index_html(directory: str) -> bool:
    """Return True if directory exists and contains index.html."""
    return os.path.isdir(directory) and os.path.isfile(
        os.path.join(directory, "index.html")
    )


def resolve_frontend_dir() -> str | None:
    """Resolve the built frontend directory containing index.html."""
    env_dir = os.getenv("TNS_FRONTEND_DIR")
    if env_dir:
        abs_env_dir = os.path.abspath(env_dir)
        if _has_index_html(abs_env_dir):
            return abs_env_dir
        LOGGER.warning(
            "TNS_FRONTEND_DIR=%r does not exist or is missing index.html",
            env_dir,
        )
        return None

    package_dir = os.path.dirname(tns.__file__)
    candidates = (
        os.path.join(package_dir, "frontend"),
        os.path.abspath(os.path.join(package_dir, "..", "frontend", "dist")),
    )
    for candidate in candidates:
        if _has_index_html(candidate):
            return os.path.abspath(candidate)
    return None


def sanitize_ingress_path(raw_path: str | None) -> str | None:
    """Validate and sanitize an X-Ingress-Path or subpath string."""
    if not raw_path or "//" in raw_path:
        return None
    if _INGRESS_PATH_RE.fullmatch(raw_path) is None:
        return None
    return raw_path


def inject_base_url(html: str, base_url: str | None) -> str:
    """Inject sanitized window.baseUrl script once before closing </head> tag."""
    safe_path = sanitize_ingress_path(base_url)
    if safe_path is None:
        return html
    script = f"<script>window.baseUrl={json.dumps(safe_path)};</script>"
    return _HEAD_CLOSE_RE.sub(
        lambda match: f"{script}{match.group(0)}",
        html,
        count=1,
    )


def _is_reserved_path(path: str) -> bool:
    """Return True if path belongs to backend API, file, or static asset prefixes."""
    return path in _RESERVED_EXACT_PATHS or path.startswith(_RESERVED_PREFIXES)


def _is_within_root(real_root: str, candidate: str) -> bool:
    """Return True if candidate resolves inside real_root."""
    try:
        return os.path.commonpath([real_root, candidate]) == real_root
    except ValueError:
        return False


def _read_bytes(file_path: str) -> bytes:
    """Read file bytes from disk."""
    with open(file_path, "rb") as file_handle:
        return file_handle.read()


def _guess_content_type(file_path: str) -> str:
    """Determine Content-Type for non-HTML static files."""
    _, ext = os.path.splitext(file_path.lower())
    if ext in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[ext]
    guessed, _ = mimetypes.guess_type(file_path)
    return guessed or "application/octet-stream"


def _load_frontend_asset(
    configured_dir: str | None,
    unquoted_path: str,
) -> _FrontendAssetResult:
    """Resolve and load a frontend file or SPA fallback from disk."""
    frontend_dir = configured_dir or resolve_frontend_dir()
    if frontend_dir is None:
        return _FrontendAssetResult(
            available=False,
            status=HTTPStatus.SERVICE_UNAVAILABLE,
        )

    if "\x00" in unquoted_path or "\\" in unquoted_path:
        return _FrontendAssetResult(available=True, status=HTTPStatus.FORBIDDEN)

    rel_path = unquoted_path.lstrip("/")
    if os.path.isabs(rel_path) or os.path.splitdrive(rel_path)[0]:
        return _FrontendAssetResult(available=True, status=HTTPStatus.FORBIDDEN)

    real_root = os.path.realpath(frontend_dir)
    candidate = os.path.realpath(os.path.join(real_root, rel_path))
    if not _is_within_root(real_root, candidate):
        return _FrontendAssetResult(available=True, status=HTTPStatus.FORBIDDEN)

    index_file = os.path.realpath(os.path.join(real_root, "index.html"))
    not_found_file = os.path.realpath(os.path.join(real_root, "404.html"))

    if rel_path == "":
        if _is_within_root(real_root, index_file) and os.path.isfile(index_file):
            return _FrontendAssetResult(
                available=True,
                status=HTTPStatus.OK,
                path=index_file,
                content=_read_bytes(index_file),
            )
        if _is_within_root(real_root, not_found_file) and os.path.isfile(
            not_found_file
        ):
            return _FrontendAssetResult(
                available=True,
                status=HTTPStatus.NOT_FOUND,
                path=not_found_file,
                content=_read_bytes(not_found_file),
            )
        return _FrontendAssetResult(available=True, status=HTTPStatus.NOT_FOUND)

    if not rel_path.endswith("/") and os.path.isfile(candidate):
        return _FrontendAssetResult(
            available=True,
            status=HTTPStatus.OK,
            path=candidate,
            content=_read_bytes(candidate),
        )

    if os.path.isdir(candidate):
        dir_index = os.path.realpath(os.path.join(candidate, "index.html"))
        if _is_within_root(real_root, dir_index) and os.path.isfile(dir_index):
            return _FrontendAssetResult(
                available=True,
                status=HTTPStatus.OK,
                path=dir_index,
                content=_read_bytes(dir_index),
            )

    trimmed = rel_path.rstrip("/")
    if trimmed and not trimmed.endswith(".html"):
        html_candidate = os.path.realpath(os.path.join(real_root, f"{trimmed}.html"))
        if _is_within_root(real_root, html_candidate) and os.path.isfile(
            html_candidate
        ):
            return _FrontendAssetResult(
                available=True,
                status=HTTPStatus.OK,
                path=html_candidate,
                content=_read_bytes(html_candidate),
            )

    _, ext = os.path.splitext(trimmed.lower())
    if ext in _STATIC_EXTENSIONS:
        return _FrontendAssetResult(available=True, status=HTTPStatus.NOT_FOUND)

    if _is_within_root(real_root, index_file) and os.path.isfile(index_file):
        return _FrontendAssetResult(
            available=True,
            status=HTTPStatus.OK,
            path=index_file,
            content=_read_bytes(index_file),
        )

    if _is_within_root(real_root, not_found_file) and os.path.isfile(not_found_file):
        return _FrontendAssetResult(
            available=True,
            status=HTTPStatus.NOT_FOUND,
            path=not_found_file,
            content=_read_bytes(not_found_file),
        )

    return _FrontendAssetResult(available=True, status=HTTPStatus.NOT_FOUND)


class ImmutableStaticFileHandler(tornado.web.StaticFileHandler):
    """Static file handler for immutable hashed frontend assets."""

    def set_extra_headers(self, path: str) -> None:
        """Set long-lived immutable cache headers matching nginx static-files.conf."""
        self.set_header("Cache-Control", "public, max-age=31536000, immutable")


class FrontendSPAHandler(TNSRequestHandler):
    """Default handler serving built frontend files, SPA fallback, and Ingress URL."""

    def initialize(  # type: ignore[override]
        self,
        vis: TNS,
        frontend_dir: str | None = None,
    ) -> None:
        """Initialize the handler with TNS instance and resolved frontend path."""
        super().initialize(vis)
        self._frontend_dir = frontend_dir

    async def prepare(self) -> None:
        """Prepare request state and reject unsupported HTTP methods."""
        await super().prepare()
        if self.request.method not in ("GET", "HEAD"):
            raise tornado.web.HTTPError(HTTPStatus.NOT_FOUND)

    async def get(self) -> None:
        """Serve frontend HTML or static files."""
        await self._serve_frontend(include_body=True)

    async def head(self) -> None:
        """Serve frontend headers without response body."""
        await self._serve_frontend(include_body=False)

    async def _serve_frontend(self, *, include_body: bool) -> None:
        """Resolve requested frontend file, enforce safety, and write response."""
        raw_path = self.request.path or "/"
        unquoted_path = urllib.parse.unquote(raw_path)

        if _is_reserved_path(raw_path) or _is_reserved_path(unquoted_path):
            raise tornado.web.HTTPError(HTTPStatus.NOT_FOUND)

        result = await self.run_in_executor(
            _load_frontend_asset,
            self._frontend_dir,
            unquoted_path,
        )

        if not result.available:
            self.set_status(HTTPStatus.SERVICE_UNAVAILABLE)
            self.set_header("Cache-Control", "no-store")
            self.set_header("Content-Type", "text/plain; charset=utf-8")
            if include_body:
                self.write(
                    "Frontend assets are not built. "
                    "Build frontend/dist or set TNS_FRONTEND_DIR."
                )
            self.finish()
            return

        if result.status == HTTPStatus.FORBIDDEN:
            raise tornado.web.HTTPError(HTTPStatus.FORBIDDEN)

        if result.path is None or result.content is None:
            raise tornado.web.HTTPError(HTTPStatus.NOT_FOUND)

        self.set_status(result.status)
        self.set_header("Cache-Control", "no-store")

        if result.path.lower().endswith((".html", ".htm")):
            html = result.content.decode("utf-8", errors="replace")
            base_url = sanitize_ingress_path(
                self.request.headers.get("X-Ingress-Path")
            )
            if base_url is None and self._webserver.configured_subpath:
                base_url = sanitize_ingress_path(self._webserver.configured_subpath)
            rendered = inject_base_url(html, base_url)
            self.set_header("Content-Type", "text/html; charset=utf-8")
            if include_body:
                self.write(rendered.encode("utf-8"))
        else:
            self.set_header("Content-Type", _guess_content_type(result.path))
            if include_body:
                self.write(result.content)

        self.finish()

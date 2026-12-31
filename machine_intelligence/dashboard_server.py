"""Read-only local HTTP server for the Phase 5 dashboard.

The server exposes small GET/HEAD JSON endpoints backed by ``DashboardData``.
It serves only explicitly approved figure and report assets, rejects path
traversal and symlink escapes, and never writes files.  All values describe
the simulated dataset only.

Default asset routes:
    /assets/figures/<approved-figure>
    /assets/reports/<approved-report>

Convenience aliases for the same approved names:
    /figures/<approved-figure>
    /reports/figures/<approved-figure>
    /reports/<approved-report>

Dashboard pages (plain HTML/CSS/JS shell):
    /, /overview, /sensor-trends, /sessions, /events, /baselines, /ml, /quality
    /static/dashboard.css, /static/dashboard-*.js
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import re
import socket
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, unquote, urlsplit

from .dashboard_data import (
    DashboardData,
    DashboardDataError,
    DashboardFilterError,
    DashboardOutputUnavailable,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
ALLOWED_METHODS = "GET, HEAD"
JSON_CONTENT_TYPE = "application/json; charset=utf-8"
FIGURE_CONTENT_TYPE = "image/svg+xml; charset=utf-8"
REPORT_CONTENT_TYPE = "text/markdown; charset=utf-8"
DASHBOARD_HTML_CONTENT_TYPE = "text/html; charset=utf-8"
DASHBOARD_CSS_CONTENT_TYPE = "text/css; charset=utf-8"
DASHBOARD_JS_CONTENT_TYPE = "text/javascript; charset=utf-8"
DASHBOARD_STATIC_DIR = Path(__file__).resolve().parent / "dashboard_web"

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    ),
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cache-Control": "no-store",
}

_API_PARAMS = {
    "/api/status": (),
    "/api/overview": ("machine_id",),
    "/api/sensor-trends": ("machine_id", "session_id", "method", "limit"),
    "/api/sessions": ("machine_id", "split", "limit"),
    "/api/events": ("machine_id", "session_id", "fault_type", "limit"),
    "/api/baselines": ("machine_id", "method", "train_alarm_rate", "limit"),
    "/api/ml": ("machine_id", "method", "train_alarm_rate", "limit"),
    "/api/quality": ("flag", "machine_id", "limit"),
}
_ASSET_PREFIXES = (
    ("/assets/figures/", "figure"),
    ("/assets/reports/", "report"),
    ("/reports/figures/", "figure"),
    ("/figures/", "figure"),
    ("/reports/", "report"),
)
_PAGE_ROUTES = {
    "/": ("index.html", DASHBOARD_HTML_CONTENT_TYPE),
    "/overview": ("index.html", DASHBOARD_HTML_CONTENT_TYPE),
    "/sensor-trends": ("index.html", DASHBOARD_HTML_CONTENT_TYPE),
    "/sessions": ("index.html", DASHBOARD_HTML_CONTENT_TYPE),
    "/events": ("index.html", DASHBOARD_HTML_CONTENT_TYPE),
    "/baselines": ("index.html", DASHBOARD_HTML_CONTENT_TYPE),
    "/ml": ("index.html", DASHBOARD_HTML_CONTENT_TYPE),
    "/quality": ("index.html", DASHBOARD_HTML_CONTENT_TYPE),
}
_STATIC_ROUTES = {
    "/static/dashboard.css": ("dashboard.css", DASHBOARD_CSS_CONTENT_TYPE),
    "/static/dashboard-core.js": ("dashboard-core.js", DASHBOARD_JS_CONTENT_TYPE),
    "/static/dashboard-overview.js": ("dashboard-overview.js", DASHBOARD_JS_CONTENT_TYPE),
    "/static/dashboard-sessions.js": ("dashboard-sessions.js", DASHBOARD_JS_CONTENT_TYPE),
    "/static/dashboard-trends.js": ("dashboard-trends.js", DASHBOARD_JS_CONTENT_TYPE),
    "/static/dashboard-events.js": ("dashboard-events.js", DASHBOARD_JS_CONTENT_TYPE),
    "/static/dashboard-baselines.js": ("dashboard-baselines.js", DASHBOARD_JS_CONTENT_TYPE),
    "/static/dashboard-ml.js": ("dashboard-ml.js", DASHBOARD_JS_CONTENT_TYPE),
    "/static/dashboard-quality.js": ("dashboard-quality.js", DASHBOARD_JS_CONTENT_TYPE),
}


class _RequestError(Exception):
    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = int(status)
        self.code = code
        self.message = message
        self.extra = extra or {}


def _error_payload(code: str, message: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if extra:
        error.update(extra)
    return {"error": error}


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _is_loopback_address(address: str) -> bool:
    try:
        return ipaddress.ip_address(address.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _validate_loopback_host(host: str) -> None:
    """Reject any host that does not resolve only to loopback addresses."""
    message = (
        f"Dashboard server host {host!r} is not a loopback address. "
        f"Use {DEFAULT_HOST}."
    )
    if not isinstance(host, str) or not host.strip():
        raise ValueError(message)
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as exc:
        raise ValueError(message) from exc
    addresses = {info[4][0] for info in infos}
    if not addresses or not all(_is_loopback_address(item) for item in addresses):
        raise ValueError(message)


def _query_values(query: str, allowed: tuple[str, ...]) -> dict[str, str]:
    try:
        pairs = parse_qsl(query, keep_blank_values=True, max_num_fields=100)
    except ValueError as exc:
        raise _RequestError(
            HTTPStatus.BAD_REQUEST, "invalid_query", "Query string is invalid."
        ) from exc
    values: dict[str, str] = {}
    for key, value in pairs:
        if key not in allowed:
            allowed_text = ", ".join(allowed) if allowed else "none"
            raise _RequestError(
                HTTPStatus.BAD_REQUEST,
                "invalid_query",
                f"Unknown query parameter {key!r}. Allowed parameters: {allowed_text}.",
            )
        if key in values:
            raise _RequestError(
                HTTPStatus.BAD_REQUEST,
                "invalid_query",
                f"Query parameter {key!r} must appear at most once.",
            )
        values[key] = value
    return values


def _int_param(values: dict[str, str], name: str, required: bool = False) -> int | None:
    if name not in values:
        if required:
            raise _RequestError(
                HTTPStatus.BAD_REQUEST,
                "missing_query",
                f"Query parameter {name!r} is required.",
            )
        return None
    raw = values[name]
    if not re.fullmatch(r"-?[0-9]+", raw):
        raise _RequestError(
            HTTPStatus.BAD_REQUEST,
            "invalid_query",
            f"Query parameter {name!r} must be an integer.",
        )
    return int(raw)


def _required_text(values: dict[str, str], name: str) -> str:
    if name not in values or not values[name]:
        raise _RequestError(
            HTTPStatus.BAD_REQUEST,
            "missing_query",
            f"Query parameter {name!r} is required.",
        )
    return values[name]


class DashboardRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the read-only dashboard API and assets."""

    server_version = "DashboardServer"
    sys_version = ""

    def version_string(self) -> str:
        return self.server_version

    def log_message(self, format: str, *args: Any) -> None:
        """Keep local test and server output quiet."""
        return

    def do_GET(self) -> None:
        self._handle_request(head_only=False)

    def do_HEAD(self) -> None:
        self._handle_request(head_only=True)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("do_"):
            return self._method_not_allowed
        raise AttributeError(name)

    def _method_not_allowed(self) -> None:
        payload = _error_payload(
            "method_not_allowed",
            f"Method {self.command} is not allowed. Use GET or HEAD.",
        )
        self._send_json(
            HTTPStatus.METHOD_NOT_ALLOWED,
            payload,
            head_only=False,
            extra_headers={"Allow": ALLOWED_METHODS},
        )

    def _send_response(
        self,
        status: int,
        content_type: str,
        body: bytes | None,
        head_only: bool,
        extra_headers: dict[str, str] | None = None,
        content_length: int | None = None,
    ) -> None:
        length = len(body) if content_length is None and body is not None else content_length
        if length is None:
            length = 0
        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        if extra_headers:
            for name, value in extra_headers.items():
                self.send_header(name, value)
        self.end_headers()
        if not head_only and body:
            self.wfile.write(body)

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        head_only: bool,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        try:
            body = _json_bytes(payload)
        except (TypeError, ValueError):
            status = int(HTTPStatus.INTERNAL_SERVER_ERROR)
            body = _json_bytes(
                _error_payload("internal_error", "Response could not be encoded as JSON.")
            )
        self._send_response(
            status,
            JSON_CONTENT_TYPE,
            body,
            head_only,
            extra_headers=extra_headers,
        )

    def _handle_request(self, head_only: bool) -> None:
        try:
            try:
                parsed = urlsplit(self.path)
                path = parsed.path
            except ValueError as exc:
                raise _RequestError(
                    HTTPStatus.BAD_REQUEST, "invalid_path", "Request path is invalid."
                ) from exc
            if path in _PAGE_ROUTES:
                filename, content_type = _PAGE_ROUTES[path]
                body, length, content_type = self._static_payload(
                    filename, content_type, head_only
                )
                self._send_response(
                    HTTPStatus.OK,
                    content_type,
                    body,
                    head_only,
                    content_length=length,
                )
                return
            static_route = _STATIC_ROUTES.get(path)
            if static_route is not None:
                filename, content_type = static_route
                body, length, content_type = self._static_payload(
                    filename, content_type, head_only
                )
                self._send_response(
                    HTTPStatus.OK,
                    content_type,
                    body,
                    head_only,
                    content_length=length,
                )
                return
            if path in _API_PARAMS:
                status, payload = self._api_payload(path, parsed.query)
                self._send_json(status, payload, head_only)
                return
            asset_route = self._match_asset_route(path)
            if asset_route is not None:
                kind, name = asset_route
                body, length, content_type = self._asset_payload(kind, name, head_only)
                self._send_response(
                    HTTPStatus.OK,
                    content_type,
                    body,
                    head_only,
                    content_length=length,
                )
                return
            raise _RequestError(HTTPStatus.NOT_FOUND, "not_found", "Endpoint not found.")
        except _RequestError as exc:
            self._send_json(
                exc.status,
                _error_payload(exc.code, exc.message, exc.extra),
                head_only,
            )
        except Exception:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                _error_payload("internal_error", "An internal server error occurred."),
                head_only,
            )

    def _api_payload(self, path: str, query: str) -> tuple[int, dict[str, Any]]:
        params = _query_values(query, _API_PARAMS[path])
        if path == "/api/status":
            return int(HTTPStatus.OK), self._call_data("status")

        if path == "/api/overview":
            kwargs: dict[str, Any] = {}
            if "machine_id" in params:
                kwargs["machine_id"] = params["machine_id"]
            return int(HTTPStatus.OK), self._call_data("overview", **kwargs)

        if path == "/api/sessions":
            kwargs = {}
            if "machine_id" in params:
                kwargs["machine_id"] = params["machine_id"]
            if "split" in params:
                kwargs["split"] = params["split"]
            limit = _int_param(params, "limit")
            if limit is not None:
                kwargs["limit"] = limit
            return int(HTTPStatus.OK), self._call_data("sessions", **kwargs)

        if path == "/api/sensor-trends":
            machine_id = _required_text(params, "machine_id")
            session_id = _int_param(params, "session_id", required=True)
            kwargs = {"machine_id": machine_id, "session_id": session_id}
            if "method" in params:
                kwargs["method"] = params["method"]
            limit = _int_param(params, "limit")
            if limit is not None:
                kwargs["limit"] = limit
            return int(HTTPStatus.OK), self._call_data("sensor_trends", **kwargs)

        if path == "/api/events":
            kwargs = {}
            if "machine_id" in params:
                kwargs["machine_id"] = params["machine_id"]
            if "fault_type" in params:
                kwargs["fault_type"] = params["fault_type"]
            session_id = _int_param(params, "session_id")
            if session_id is not None:
                kwargs["session_id"] = session_id
            limit = _int_param(params, "limit")
            if limit is not None:
                kwargs["limit"] = limit
            return int(HTTPStatus.OK), self._call_data("events", **kwargs)

        if path in ("/api/baselines", "/api/ml"):
            kwargs = {}
            for name in ("machine_id", "method", "train_alarm_rate"):
                if name in params:
                    kwargs[name] = params[name]
            limit = _int_param(params, "limit")
            if limit is not None:
                kwargs["limit"] = limit
            method_name = "baselines" if path == "/api/baselines" else "ml"
            return int(HTTPStatus.OK), self._call_data(method_name, **kwargs)

        if path == "/api/quality":
            kwargs = {}
            for name in ("flag", "machine_id"):
                if name in params:
                    kwargs[name] = params[name]
            limit = _int_param(params, "limit")
            if limit is not None:
                kwargs["limit"] = limit
            return int(HTTPStatus.OK), self._call_data("quality", **kwargs)

        raise _RequestError(HTTPStatus.NOT_FOUND, "not_found", "Endpoint not found.")

    def _call_data(self, method_name: str, **kwargs: Any) -> dict[str, Any]:
        data = self.server.data
        method = getattr(data, method_name)
        try:
            with self.server.data_lock:
                return method(**kwargs)
        except DashboardFilterError as exc:
            raise _RequestError(
                HTTPStatus.BAD_REQUEST, "invalid_filter", str(exc)
            ) from exc
        except DashboardOutputUnavailable as exc:
            raise _RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "output_unavailable",
                str(exc),
                {"group": exc.group, "missing": list(exc.missing)},
            ) from exc
        except DashboardDataError as exc:
            raise _RequestError(
                HTTPStatus.INTERNAL_SERVER_ERROR, "data_error", str(exc)
            ) from exc

    def _match_asset_route(self, path: str) -> tuple[str, str] | None:
        decoded_path = unquote(path)
        if "\x00" in decoded_path:
            raise _RequestError(
                HTTPStatus.NOT_FOUND,
                "asset_not_allowed",
                "Requested asset is not available.",
            )
        for prefix, kind in _ASSET_PREFIXES:
            if decoded_path.startswith(prefix):
                name = decoded_path[len(prefix):]
                if not name or "/" in name or "\\" in name or name in (".", ".."):
                    raise _RequestError(
                        HTTPStatus.NOT_FOUND,
                        "asset_not_allowed",
                        "Requested asset is not available.",
                    )
                return kind, name
        return None

    def _asset_payload(
        self, kind: str, name: str, head_only: bool
    ) -> tuple[bytes | None, int, str]:
        data = self.server.data
        try:
            with self.server.data_lock:
                path = data.asset_path(kind, name)
        except DashboardFilterError as exc:
            raise _RequestError(
                HTTPStatus.NOT_FOUND, "asset_not_allowed", str(exc)
            ) from exc
        except DashboardOutputUnavailable as exc:
            raise _RequestError(
                HTTPStatus.NOT_FOUND,
                "asset_unavailable",
                f"Approved asset {name!r} is not available.",
            ) from exc
        except DashboardDataError as exc:
            raise _RequestError(
                HTTPStatus.INTERNAL_SERVER_ERROR, "data_error", str(exc)
            ) from exc

        directory = data.figures_dir if kind == "figure" else data.reports_dir
        try:
            resolved_directory = directory.resolve(strict=True)
            resolved_path = path.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise _RequestError(
                HTTPStatus.NOT_FOUND,
                "asset_unavailable",
                f"Approved asset {name!r} is not available.",
            ) from exc
        if not resolved_path.is_relative_to(resolved_directory):
            raise _RequestError(
                HTTPStatus.NOT_FOUND,
                "asset_not_allowed",
                "Requested asset resolves outside its approved asset directory.",
            )
        if not resolved_path.is_file():
            raise _RequestError(
                HTTPStatus.NOT_FOUND,
                "asset_unavailable",
                f"Approved asset {name!r} is not available.",
            )

        content_type = FIGURE_CONTENT_TYPE if kind == "figure" else REPORT_CONTENT_TYPE
        try:
            if head_only:
                return None, resolved_path.stat().st_size, content_type
            body = resolved_path.read_bytes()
        except OSError as exc:
            raise _RequestError(
                HTTPStatus.NOT_FOUND,
                "asset_unavailable",
                f"Approved asset {name!r} is not available.",
            ) from exc
        return body, len(body), content_type

    def _static_payload(
        self, filename: str, content_type: str, head_only: bool
    ) -> tuple[bytes | None, int, str]:
        base = self.server.static_dir
        try:
            resolved_base = base.resolve(strict=True)
            resolved_path = (base / filename).resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise _RequestError(
                HTTPStatus.NOT_FOUND,
                "ui_unavailable",
                "Dashboard user interface file is not available.",
            ) from exc
        if not resolved_path.is_relative_to(resolved_base) or not resolved_path.is_file():
            raise _RequestError(
                HTTPStatus.NOT_FOUND,
                "ui_unavailable",
                "Dashboard user interface file is not available.",
            )
        try:
            if head_only:
                return None, resolved_path.stat().st_size, content_type
            body = resolved_path.read_bytes()
        except OSError as exc:
            raise _RequestError(
                HTTPStatus.NOT_FOUND,
                "ui_unavailable",
                "Dashboard user interface file is not available.",
            ) from exc
        return body, len(body), content_type


class DashboardHTTPServer(ThreadingHTTPServer):
    """Threaded local HTTP server carrying the read-only data layer."""

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(
        self,
        server_address: tuple[str, int],
        data: DashboardData,
        handler_class: type[BaseHTTPRequestHandler] = DashboardRequestHandler,
    ) -> None:
        _validate_loopback_host(server_address[0])
        self.data = data
        self.data_lock = threading.Lock()
        self.static_dir = DASHBOARD_STATIC_DIR
        super().__init__(server_address, handler_class)


def create_server(
    root: str | Path = ".",
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    data: DashboardData | None = None,
) -> DashboardHTTPServer:
    """Create a configured server without starting its request loop.

    Only loopback hosts are accepted.  Other hosts raise ``ValueError``.
    """
    _validate_loopback_host(host)
    dashboard_data = data if data is not None else DashboardData.from_root(root)
    return DashboardHTTPServer((host, port), dashboard_data)


def serve(
    root: str | Path = ".",
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> None:
    """Run the read-only dashboard server until interrupted."""
    server = create_server(root=root, host=host, port=port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the local read-only Phase 5 dashboard HTTP server."
    )
    parser.add_argument("--root", default=".", help="Project root directory (default: .).")
    parser.add_argument(
        "--host", default=DEFAULT_HOST,
        help=f"Loopback bind host (default: {DEFAULT_HOST}).",
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT,
        help=f"Bind port (default: {DEFAULT_PORT}).",
    )
    args = parser.parse_args(argv)
    try:
        server = create_server(root=args.root, host=args.host, port=args.port)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    host, port = server.server_address[:2]
    print(f"Dashboard server listening on http://{host}:{port} (read-only)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard server stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

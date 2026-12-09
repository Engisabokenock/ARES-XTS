"""Dashboard API (contract 4, docs/contracts/README.md).

    GET  /api/state    full snapshot (dashboard_state.schema.json)
    GET  /api/stream   server-sent events, `stream_hz` per second, same body as /api/state
    GET  /api/params   active parameter version and its validation summary
    POST /api/kill     kill switch, bearer token required, body {"reason": "..."} optional
    POST /api/resume   resume after a kill, bearer token required
    GET  /metrics      Prometheus text exposition (when the live loop provides it)
    GET  /             the dashboard (dashboard/dist, built by `npm run build` in dashboard/)

Binds to localhost only and refuses any other address: reach it over an SSH
tunnel or a TLS reverse proxy, never directly.
"""

from __future__ import annotations

import hmac
import json
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

LOOPBACK = ("127.0.0.1", "::1", "localhost")
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".map": "application/json",
    ".svg": "image/svg+xml",
}


class DashboardServer:
    def __init__(
        self,
        state: Callable[[], dict[str, Any]],
        params: Callable[[], dict[str, Any]],
        on_kill: Callable[[str], None],
        on_resume: Callable[[], None],
        token: str,
        host: str = "127.0.0.1",
        port: int = 0,
        stream_hz: float = 2.0,
        metrics: Callable[[], str] | None = None,
        static_dir: str | Path | None = None,
    ):
        if host not in LOOPBACK:
            raise ValueError("the dashboard API binds to localhost only")
        if len(token) < 16:
            raise ValueError("the bearer token must be at least 16 characters")
        self._state, self._params = state, params
        self._on_kill, self._on_resume = on_kill, on_resume
        self._metrics = metrics
        self._static = Path(static_dir).resolve() if static_dir is not None else None
        self._token = token.encode()
        self._period = 1.0 / stream_hz
        self._stop = threading.Event()
        self._httpd = ThreadingHTTPServer((host, port), self._handler())
        self._httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        name = host.decode() if isinstance(host, bytes) else host
        return f"http://{name}:{port}"

    def start(self) -> DashboardServer:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._httpd.shutdown()
        self._httpd.server_close()

    def _authorised(self, header: str | None) -> bool:
        if not header or not header.startswith("Bearer "):
            return False
        return hmac.compare_digest(header[7:].encode(), self._token)

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # keep test output quiet
                pass

            def _json(self, code: int, body: Any) -> None:
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == "/api/state":
                    self._json(200, server._state())
                elif self.path == "/api/params":
                    self._json(200, server._params())
                elif self.path == "/api/stream":
                    self._stream()
                elif self.path == "/metrics" and server._metrics is not None:
                    self._bytes(200, server._metrics().encode(), "text/plain; version=0.0.4; charset=utf-8")
                elif server._static is not None and not self.path.startswith("/api/"):
                    self._file(self.path)
                else:
                    self._json(404, {"error": "not found"})

            def _bytes(self, code: int, data: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)

            def _file(self, url_path: str) -> None:
                assert server._static is not None
                rel = url_path.split("?", 1)[0].lstrip("/") or "index.html"
                target = (server._static / rel).resolve()
                # Only files inside the static directory, of known types: no traversal, no listing.
                if server._static not in target.parents or target.suffix not in STATIC_TYPES or not target.is_file():
                    self._json(404, {"error": "not found"})
                    return
                self._bytes(200, target.read_bytes(), STATIC_TYPES[target.suffix])

            def _stream(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                next_t = time.monotonic()
                try:
                    while not server._stop.is_set():
                        self.wfile.write(f"event: state\ndata: {json.dumps(server._state())}\n\n".encode())
                        self.wfile.flush()
                        next_t += server._period
                        time.sleep(max(0.0, next_t - time.monotonic()))
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

            def do_POST(self) -> None:
                if self.path not in ("/api/kill", "/api/resume"):
                    self._json(404, {"error": "not found"})
                    return
                if not server._authorised(self.headers.get("Authorization")):
                    self._json(401, {"error": "bearer token required"})
                    return
                length = int(self.headers.get("Content-Length") or 0)
                body: dict[str, Any] = {}
                if length:
                    try:
                        body = json.loads(self.rfile.read(min(length, 65536)))
                    except json.JSONDecodeError:
                        self._json(400, {"error": "body must be JSON"})
                        return
                if self.path == "/api/kill":
                    server._on_kill(str(body.get("reason", "dashboard")))
                    self._json(200, {"ok": True, "action": "kill"})
                else:
                    server._on_resume()
                    self._json(200, {"ok": True, "action": "resume"})

        return Handler

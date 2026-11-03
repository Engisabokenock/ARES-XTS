"""Dashboard API (contract 4, docs/contracts/README.md).

    GET  /api/state    full snapshot (dashboard_state.schema.json)
    GET  /api/stream   server-sent events, `stream_hz` per second, same body as /api/state
    GET  /api/params   active parameter version and its validation summary
    POST /api/kill     kill switch, bearer token required, body {"reason": "..."} optional
    POST /api/resume   resume after a kill, bearer token required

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
from typing import Any

LOOPBACK = ("127.0.0.1", "::1", "localhost")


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
    ):
        if host not in LOOPBACK:
            raise ValueError("the dashboard API binds to localhost only")
        if len(token) < 16:
            raise ValueError("the bearer token must be at least 16 characters")
        self._state, self._params = state, params
        self._on_kill, self._on_resume = on_kill, on_resume
        self._token = token.encode()
        self._period = 1.0 / stream_hz
        self._stop = threading.Event()
        self._httpd = ThreadingHTTPServer((host, port), self._handler())
        self._httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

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
                else:
                    self._json(404, {"error": "not found"})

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

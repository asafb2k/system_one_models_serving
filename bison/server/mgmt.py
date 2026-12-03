"""The management listener (BISON_MGMT_PORT, default 9010): /healthz, /readyz, /metrics and POST /drain.

A standard-library HTTP server in its own daemon thread, so a long GPU sweep or a busy event loop never delays a
kubelet probe or a Prometheus scrape. It is unauthenticated and meant for the pod network only; /drain, the one
route that changes anything, is additionally limited to POST from the same machine (the preStop hook).
"""
from __future__ import annotations

import logging
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

from ..config import is_loopback
from .auth import FORWARDED_HEADERS
from .preprocess import json_dumps

if TYPE_CHECKING:
    from .worker import ServerState

log = logging.getLogger("bison.server")
MAX_DRAIN_WAIT_S = 60.0


def make_handler(state: "ServerState"):
    class MgmtHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "bison-mgmt"
        sys_version = ""

        def _send(self, status: int, body: bytes, content_type: str, headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: Any, headers: dict[str, str] | None = None) -> None:
            self._send(status, json_dumps(payload), "application/json", headers)

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path == "/healthz":
                self._json(*state.liveness_payload())
            elif path == "/readyz":
                self._json(*state.readiness_payload())
            elif path == "/metrics":
                state.refresh_gauges()
                raw, content_type = state.metrics.render()
                self._send(200, raw, content_type)
            elif path == "/drain":
                self._json(405, {"detail": "use POST /drain"}, {"Allow": "POST"})
            else:
                self._json(404, {"detail": "not found"})

        def do_POST(self) -> None:
            self.close_connection = True  # a request body, if any, is not read
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path != "/drain":
                self._json(404, {"detail": "not found"})
                return
            if not is_loopback(self.client_address[0]) or any(self.headers.get(h) for h in FORWARDED_HEADERS):
                self._json(403, {"detail": "/drain is only accepted from the machine the server runs on"})
                return
            try:
                wait_s = float((urllib.parse.parse_qs(parsed.query).get("wait") or ["5"])[0])
            except ValueError:
                wait_s = 5.0
            wait_s = max(0.0, min(MAX_DRAIN_WAIT_S, wait_s)) if wait_s == wait_s else 5.0
            drained = state.begin_drain(wait_s=wait_s)
            self._json(200, {"status": "drained" if drained else "draining", "in_flight": state.in_flight})

        def log_message(self, fmt: str, *args) -> None:
            return  # probes and scrapes stay out of the log

    return MgmtHandler


def start_mgmt_server(state: "ServerState") -> tuple[ThreadingHTTPServer, threading.Thread]:
    cfg = state.cfg
    server = ThreadingHTTPServer((cfg.mgmt_host, cfg.mgmt_port), make_handler(state))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, name="bison-mgmt", daemon=True)
    thread.start()
    log.info("management listener on http://%s:%d (/healthz, /readyz, /metrics, POST /drain from loopback)",
             cfg.mgmt_host, server.server_address[1])
    return server, thread

"""Is the server in this container alive? `python -m bison.server.healthcheck` (the image's HEALTHCHECK).

Asks /healthz on the management port. With that listener off (BISON_MGMT_PORT=0) it asks the API port, if
BISON_EXPOSE_MGMT_ON_API_PORT=1 put /healthz there, and otherwise only checks that the API port accepts a
connection: the API's own /health needs credentials. Kubernetes probes the management port itself.
"""
from __future__ import annotations

import os
import socket
import sys
import urllib.request


def _port(name: str, default: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    return int(raw) if raw else default


def main() -> int:
    mgmt, api = _port("BISON_MGMT_PORT", 9010), _port("BISON_PORT", 8010)
    on_api = (os.environ.get("BISON_EXPOSE_MGMT_ON_API_PORT") or "").strip().lower() in ("1", "true", "yes", "on")
    try:
        if mgmt > 0 or on_api:
            with urllib.request.urlopen(f"http://127.0.0.1:{mgmt if mgmt > 0 else api}/healthz", timeout=2) as r:
                return 0 if r.status == 200 else 1
        with socket.create_connection(("127.0.0.1", api), timeout=2):
            return 0
    except OSError as exc:  # URLError and HTTPError are OSErrors: refused, timed out, or /healthz said 500
        print(f"unhealthy: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

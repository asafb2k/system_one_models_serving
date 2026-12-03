"""Ask the server in this container to stop taking requests: `python -m bison.server.drain --wait 10`.

What the Kubernetes preStop hook runs. It POSTs /drain to the management port on 127.0.0.1 (the only address the
server accepts it from) and returns when nothing is in flight or the wait is over. Standard library only.
"""
from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request


def drain(port: int, wait_s: float, host: str = "127.0.0.1") -> str:
    request = urllib.request.Request(f"http://{host}:{port}/drain?wait={wait_s:g}", data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=wait_s + 5.0) as response:
        return response.read().decode("utf-8", "replace")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=int(os.environ.get("BISON_MGMT_PORT") or 9010))
    ap.add_argument("--wait", type=float, default=10.0, help="seconds to wait for in-flight requests (at most 60)")
    args = ap.parse_args(argv)
    if args.port <= 0:
        print("the management port is off (BISON_MGMT_PORT=0); nothing to drain", file=sys.stderr)
        return 0
    try:
        print(drain(args.port, args.wait))
    except (urllib.error.URLError, OSError) as exc:  # the server is already gone: the hook must not fail the stop
        print(f"drain request failed: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

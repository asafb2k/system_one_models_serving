"""The bison-1 HTTP server: `python -m bison.server`.

    app.py         routes, authentication, admission, shutdown; create_app() and main()
    worker.py      ServerState, the model loader and the GPU worker thread (queue, prefix coalescing)
    preprocess.py  the CPU stage: JSON, validation, limits, image decoding, the prefix key
    auth.py        who may call (fail closed without credentials)
    mgmt.py        the management listener: /healthz, /readyz, /metrics, POST /drain
    drain.py       `python -m bison.server.drain`, the preStop hook
    metrics.py     Prometheus metrics
    examples.py    the requests the dashboard offers
    errors.py      Problem, and which exceptions a caller gets to read

Importing this package loads none of them: `python -m bison.server.drain` starts without FastAPI.
"""
from __future__ import annotations

__all__ = ["create_app", "main", "ServerConfig", "ServerState", "Problem"]


def __getattr__(name: str):
    if name in ("create_app", "main", "BisonServer", "shutdown"):
        from . import app

        return getattr(app, name)
    if name == "ServerState":
        from .worker import ServerState

        return ServerState
    if name == "Problem":
        from .errors import Problem

        return Problem
    if name in ("ServerConfig", "config_from_env"):
        from .. import config

        return getattr(config, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

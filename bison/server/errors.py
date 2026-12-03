"""Problem: an HTTP error with a message that is safe to show the caller, and the mapping of exceptions to one."""
from __future__ import annotations

import json
import logging
from typing import Any

log = logging.getLogger("bison.server")

OOM_MESSAGE = "This request does not fit in the GPU's memory. Use a shorter state, fewer pictures or fewer questions."
INTERNAL_MESSAGE = "internal error; the server log has the details"


class Problem(Exception):
    """What a request ends with when it does not end with an answer. It carries no traceback of the code that
    failed, so it is the only exception that travels from the GPU worker thread back to the event loop."""

    def __init__(self, status: int, message: Any, headers: dict[str, str] | None = None, oom: bool = False):
        super().__init__(str(message))
        self.status = status
        self.message = message
        self.headers = headers or {}
        self.oom = oom


def is_oom(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfMemoryError"


OURS = ("bison", "qev")  # packages whose ValueErrors are written for the caller to read


def _ours(exc: BaseException) -> bool:
    """The exception is one of this server's or qev's own (a limit, a media error, a validation message): its
    class is defined there or it was raised there. A ValueError out of torch or transformers is not."""
    if type(exc).__module__.split(".")[0] in OURS:
        return True
    tb, last = exc.__traceback__, None
    while tb is not None:
        tb, last = tb.tb_next, tb
    return last is not None and str(last.tb_frame.f_globals.get("__name__", "")).split(".")[0] in OURS


def to_problem(exc: BaseException, where: str = "request") -> Problem:
    """A Problem for any exception. Only what the caller caused is described to them (400 / 422 with the reason);
    anything else is logged here with its traceback and becomes a 500 that says nothing about the code."""
    if isinstance(exc, Problem):
        return exc
    if is_oom(exc):
        return Problem(507, OOM_MESSAGE, oom=True)
    if type(exc).__name__ == "ValidationError" and hasattr(exc, "errors"):
        return Problem(422, [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()])
    if isinstance(exc, json.JSONDecodeError):
        return Problem(400, "the body is not valid JSON")
    if isinstance(exc, ValueError) and _ours(exc):
        return Problem(422, str(exc))
    log.error("%s failed", where, exc_info=(type(exc), exc, exc.__traceback__))
    return Problem(500, INTERNAL_MESSAGE)

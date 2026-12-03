"""Who may call the API and the dashboard. Fail closed: without credentials only a local caller gets in.

    credentials   BISON_API_KEY and/or BISON_UI_PASSWORD are set: every request must present one of them
    open          BISON_ALLOW_UNAUTHENTICATED=1: nobody is asked (an explicit decision, for a private network)
    loopback      no credentials, bound to 127.0.0.1 / ::1: the peer address must be loopback and the request
                  must carry no proxy header (a reverse proxy on the same machine would make every caller local)
    closed        no credentials on any other bind (0.0.0.0): every request is refused with 403
"""
from __future__ import annotations

import base64
import hmac
from dataclasses import dataclass
from typing import Mapping

from ..config import ServerConfig, is_loopback

# A request that came through a proxy, tunnel or CDN carries at least one of these.
FORWARDED_HEADERS = ("x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "forwarded", "x-real-ip", "via",
                     "true-client-ip", "cf-connecting-ip", "tailscale-funnel-request")
NO_CREDENTIALS = ("This server has no credentials configured, so it only answers local callers. Set BISON_API_KEY "
                  "or BISON_UI_PASSWORD (or BISON_ALLOW_UNAUTHENTICATED=1 to serve anyone who can reach it).")


@dataclass(frozen=True)
class Denial:
    status: int        # 401: present credentials; 403: none would help
    message: str
    tried: bool = False  # a wrong credential was presented (the caller is slowed down)


def _same(given: bytes, secret: str) -> bool:
    return bool(secret) and hmac.compare_digest(given, secret.encode())


def check(cfg: ServerConfig, headers: Mapping[str, str], peer: str | None) -> Denial | None:
    """None when the request may proceed. `headers` has lower-case names; `peer` is the socket's remote address."""
    mode = cfg.auth_mode
    if mode == "open":
        return None
    if mode == "closed":
        return Denial(403, NO_CREDENTIALS)
    if mode == "loopback":
        if is_loopback(peer) and not any(headers.get(h) for h in FORWARDED_HEADERS):
            return None
        return Denial(403, NO_CREDENTIALS)

    tried = False
    x_api_key = (headers.get("x-api-key") or "").strip()
    if x_api_key:
        tried = True
        if _same(x_api_key.encode(), cfg.api_key):
            return None
    kind, _, token = (headers.get("authorization") or "").partition(" ")
    kind, token = kind.lower(), token.strip()
    if kind in ("bearer", "api-key") and token:
        tried = True
        if _same(token.encode(), cfg.api_key):
            return None
    elif kind == "basic" and token:
        try:
            given = base64.b64decode(token, validate=True).partition(b":")[2]
        except ValueError:
            given = None
        if given is not None:
            tried = True
            if _same(given, cfg.ui_password):
                return None
    return Denial(401, "Send the API key as `Authorization: Bearer KEY`.", tried)

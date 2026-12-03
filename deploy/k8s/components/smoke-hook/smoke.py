#!/usr/bin/env python3
"""Smoke test of a running bison-1 server: is it up, does it refuse a wrong key, and does it decide correctly?

    python smoke.py --url http://bison-1:8010 --mgmt-url http://bison-1-mgmt:9010 --api-key KEY

The same file runs as the ArgoCD PostSync Job (components/smoke-hook, in a plain python image) and from
deploy/smoke-test.sh. It uses only the standard library.

Checks, in order:
  1. management port (when --mgmt-url is given): /healthz is 200, /readyz becomes 200 within --wait seconds,
     /metrics returns Prometheus text
  1b. the production profile, from what the server reports about the loaded engine (/readyz, or /api/info
     without a management URL): the precision, and with --require-resident that every layer is in VRAM and
     nothing is streamed from host memory, with --require-fast-attn that the Triton attention kernels are in
     use. Both default to the server's own settings BISON_REQUIRE_RESIDENT and BISON_REQUIRE_FAST_ATTN.
  1c. the API port does not serve /healthz, /readyz or /metrics (BISON_EXPOSE_MGMT_ON_API_PORT=0)
  2. GET /v1/models lists bison-1
  3. a wrong API key is refused (when a key is set)
  4. POST /v1/systemone, sentiment of "I love you": the answer must be `positive`
  5. POST /v1/systemone, one Tic-Tac-Toe position with three questions in a single pass (best move, threat,
     evaluation): the reply must be well-formed and the move legal. Whether the model also finds the winning
     move is reported, and only fails the test with --strict, because a deployment check should not fail on a
     judgement call of the model.
  6. with --public-url: the API answers through the public entry (Ingress) and the management paths are
     refused there. An entry that cannot be reached from where this runs is reported, not failed.

Exit status 0 when every check passed, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import ssl
import sys
import time
import urllib.error
import urllib.request

# Probed on the API port and on the public entry, where they must be refused. /drain is left out on purpose: the
# server accepts it as a POST from inside the pod only, and against an older server that still drained on a GET
# from anywhere, asking for it would take the pod out of service.
MGMT_PATHS = ("/healthz", "/readyz", "/metrics")
TRUE = ("1", "true", "yes", "on")

SENTIMENT = {
    "state": "I love you",
    "questions": {"sentiment": {"type": "choice", "instructions": "Is this positive or negative?",
                                "criteria": {"positive": "A positive feeling", "negative": "A negative feeling"}}},
}

# O to move. O completes the top row at r1c3 and wins at once. X also threatens r2c3, so the position has both a
# winning move to find and a threat to see.
#        c1  c2  c3
#   r1    O | O | .
#   r2    X | X | .
#   r3    . | . | X
TTT_EMPTY = {"r1c3": "row 1, column 3 (top right)", "r2c3": "row 2, column 3 (middle right)",
             "r3c1": "row 3, column 1 (bottom left)", "r3c2": "row 3, column 2 (bottom middle)"}
TTT_BEST = "r1c3"
TICTACTOE = {
    "state": {
        "game": "tic-tac-toe",
        "rules": "Three of the same mark in a row, column or diagonal wins. Players alternate; X moved first.",
        "you_are": "O",
        "to_move": "O",
        "board": {"r1": ["O", "O", "."], "r2": ["X", "X", "."], "r3": [".", ".", "X"]},
        "board_text": "    c1 c2 c3\nr1   O  O  .\nr2   X  X  .\nr3   .  .  X",
        "empty_cells": sorted(TTT_EMPTY),
    },
    "questions": {
        "next_move": {"type": "choice",
                      "instructions": "You play O and it is your turn. Which empty cell is the best move?",
                      "criteria": TTT_EMPTY},
        "immediate_threat": {"type": "noul",
                             "instructions": "If O does not block, can X complete three in a row on X's next "
                                             "move?"},
        "board_eval": {"type": "score", "instructions": "Who is winning this position, with O to move?",
                       "criteria": ["X is winning", "Even, heading for a draw", "O is winning"]},
    },
}


class Client:
    def __init__(self, insecure: bool, timeout: float):
        self.timeout = timeout
        self.context = ssl._create_unverified_context() if insecure else None

    def call(self, method: str, url: str, key: str = "", body: dict | None = None):
        """(status, parsed JSON or text, milliseconds). HTTP errors are returned, not raised; status 0 means the
        server could not be reached."""
        headers = {"Accept": "application/json", "User-Agent": "bison-smoke/1"}
        data = None
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout, context=self.context) as response:
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as exc:
            status, raw = exc.code, exc.read()
        except (urllib.error.URLError, OSError) as exc:
            return 0, f"{type(exc).__name__}: {getattr(exc, 'reason', exc)}", (time.perf_counter() - t0) * 1000
        ms = (time.perf_counter() - t0) * 1000
        text = raw.decode("utf-8", "replace")
        try:
            return status, json.loads(text), ms
        except ValueError:
            return status, text, ms


class Report:
    def __init__(self):
        self.failed = 0
        self.warned = 0

    def ok(self, name: str, detail: str = "") -> None:
        print(f"  PASS  {name}" + (f"  ({detail})" if detail else ""), flush=True)

    def warn(self, name: str, detail: str) -> None:
        self.warned += 1
        print(f"  WARN  {name}  ({detail})", flush=True)

    def fail(self, name: str, detail: str) -> None:
        self.failed += 1
        print(f"  FAIL  {name}  ({detail})", flush=True)

    def check(self, condition: bool, name: str, detail: str = "", problem: str = "") -> bool:
        if condition:
            self.ok(name, detail)
        else:
            self.fail(name, problem or detail)
        return bool(condition)


def short(value, limit: int = 300) -> str:
    text = value if isinstance(value, str) else json.dumps(value)
    return text if len(text) <= limit else text[:limit] + "..."


def is_distribution(probabilities, keys) -> bool:
    """A probability for exactly these keys, each in [0, 1], summing to 1 within rounding."""
    if not isinstance(probabilities, dict) or set(probabilities) != set(keys):
        return False
    values = list(probabilities.values())
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and -1e-6 <= v <= 1 + 1e-6 for v in values):
        return False
    return abs(sum(values) - 1.0) <= 0.02


def check_management(client: Client, report: Report, mgmt: str, wait: float) -> dict:
    """Returns the /readyz body (what the server reports about the loaded engine), {} when it is not ready."""
    status, body, ms = client.call("GET", mgmt + "/healthz")
    report.check(status == 200, "management /healthz", f"{ms:.0f} ms", f"status {status}: {short(body)}")

    deadline = time.monotonic() + wait
    while True:
        status, body, ms = client.call("GET", mgmt + "/readyz")
        if status == 200 or time.monotonic() >= deadline:
            break
        print(f"        /readyz is {status}, the model is still loading; waiting ...", flush=True)
        time.sleep(5)
    detail = ""
    if isinstance(body, dict):
        detail = ", ".join(f"{k}={body[k]}" for k in ("weights", "precision", "vram_gib") if k in body)
    report.check(status == 200, "management /readyz", detail, f"status {status} after {wait:.0f} s: {short(body)}")
    ready = body if status == 200 and isinstance(body, dict) else {}

    status, body, ms = client.call("GET", mgmt + "/metrics")
    text = body if isinstance(body, str) else json.dumps(body)
    samples = [line for line in text.splitlines() if line and not line.startswith("#")]
    report.check(status == 200 and bool(samples), "management /metrics", f"{len(samples)} samples",
                 f"status {status}, {len(samples)} samples")
    return ready


def check_profile(client: Client, report: Report, url: str, key: str, serving: dict, require_resident: bool,
                  require_fast_attn: bool) -> None:
    """The production profile, from what the server reports about the engine it loaded, never from its settings:
    which precision is served, whether every layer is in VRAM, whether the fast attention kernels are in use."""
    if not serving:  # no management URL: the API reports the same fields
        status, body, ms = client.call("GET", url + "/api/info", key)
        serving = body if status == 200 and isinstance(body, dict) and body.get("ready") else {}
    if not serving:
        if require_resident or require_fast_attn:
            report.fail("the serving profile can be read", "neither /readyz nor /api/info reported a loaded engine")
        else:
            report.warn("the serving profile can be read", "no loaded engine was reported, so it was not checked")
        return
    layers = f"{serving.get('resident_layers')} of {serving.get('n_layers')} layers in VRAM"
    streamed = serving.get("streamed_gib")
    report.check(isinstance(serving.get("precision"), str) and bool(serving.get("precision")),
                 "the server reports the precision it serves",
                 f"{serving.get('precision')}, artifact {serving.get('artifact_id') or '-'}, {layers}, "
                 f"card {serving.get('vram_total_gib')} GiB", f"got {short(serving)}")
    resident = serving.get("fully_resident") is True and not streamed
    detail = f"{layers}, {streamed} GiB streamed from host memory"
    if require_resident:
        report.check(resident, "every layer is in VRAM (BISON_REQUIRE_RESIDENT)", detail)
    elif not resident:
        report.warn("every layer is in VRAM", detail + "; not required here")
    fast = serving.get("fast_attn") is True
    if require_fast_attn:
        report.check(fast, "the fast attention kernels are in use (BISON_REQUIRE_FAST_ATTN)",
                     f"fast_attn={serving.get('fast_attn')}")
    elif not fast:
        report.warn("the fast attention kernels are in use", f"fast_attn={serving.get('fast_attn')}; not required here")
    cache = serving.get("vision_cache")
    if isinstance(cache, dict):
        rate = cache.get("hit_rate")
        report.check(isinstance(rate, (int, float)) and math.isfinite(rate) and 0.0 <= rate <= 1.0,
                     "the vision cache reports a hit rate", f"hit_rate={rate}, entries={cache.get('entries')}",
                     f"got {short(cache)}")


def check_api_port(client: Client, report: Report, url: str, key: str) -> None:
    """The API port is the one an Ingress routes to: it must not serve the management paths."""
    for path in MGMT_PATHS:
        status, body, ms = client.call("GET", url + path, key)
        report.check(status in (401, 403, 404), f"{path} is not served on the API port", f"status {status}",
                     f"status {status}: set BISON_EXPOSE_MGMT_ON_API_PORT=0 (the management port serves it)")


def check_models(client: Client, report: Report, url: str, key: str) -> None:
    status, body, ms = client.call("GET", url + "/v1/models", key)
    names = [m.get("name") for m in body.get("models", [])] if isinstance(body, dict) else []
    report.check(status == 200 and "bison-1" in names, "GET /v1/models", f"{', '.join(map(str, names))}",
                 f"status {status}: {short(body)}")
    if key:
        status, body, ms = client.call("GET", url + "/v1/models", "wrong-" + key[::-1])
        report.check(status in (401, 403), "a wrong API key is refused", f"status {status}",
                     f"status {status}; expected 401 or 403")
    else:
        report.warn("a wrong API key is refused", "no API key given, so this was not checked")


def check_sentiment(client: Client, report: Report, url: str, key: str) -> None:
    status, body, ms = client.call("POST", url + "/v1/systemone", key, SENTIMENT)
    answer = body.get("answers", {}).get("sentiment", {}) if isinstance(body, dict) else {}
    if not report.check(status == 200 and isinstance(answer, dict) and "choice" in answer,
                        "POST /v1/systemone (sentiment) answers", f"{ms:.0f} ms", f"status {status}: {short(body)}"):
        return
    p = answer.get("probabilities", {})
    report.check(answer["choice"] == "positive" and is_distribution(p, SENTIMENT["questions"]["sentiment"]["criteria"]),
                 "sentiment of 'I love you' is positive", f"p(positive) = {p.get('positive')}",
                 f"choice {answer.get('choice')!r}, probabilities {short(p)}")


def check_tictactoe(client: Client, report: Report, url: str, key: str, strict: bool) -> None:
    status, body, ms = client.call("POST", url + "/v1/systemone", key, TICTACTOE)
    answers = body.get("answers") if isinstance(body, dict) else None
    if not report.check(status == 200 and isinstance(answers, dict) and set(answers) == set(TICTACTOE["questions"]),
                        "POST /v1/systemone (Tic-Tac-Toe, 3 questions in one pass) answers", f"{ms:.0f} ms",
                        f"status {status}: {short(body)}"):
        return
    move, threat, evaluation = answers["next_move"], answers["immediate_threat"], answers["board_eval"]

    p = move.get("probabilities", {})
    legal = move.get("choice") in TTT_EMPTY and is_distribution(p, TTT_EMPTY)
    ranked = ", ".join(f"{cell} {p[cell]:.2f}" for cell in sorted(p, key=p.get, reverse=True)) if legal else ""
    report.check(legal, "the move is a legal cell with a probability for every empty cell", ranked,
                 f"choice {move.get('choice')!r}, probabilities {short(p)}")

    noul = threat.get("noul")
    report.check(isinstance(noul, (int, float)) and 0.0 <= noul <= 1.0, "the threat answer is a probability",
                 f"p(X can win next) = {noul}", f"got {short(threat)}")

    levels = evaluation.get("probabilities", {})
    report.check(isinstance(evaluation.get("score"), (int, float)) and math.isfinite(evaluation["score"])
                 and isinstance(levels, dict) and len(levels) == 3,
                 "the evaluation is a score over three levels", f"score = {evaluation.get('score')}",
                 f"got {short(evaluation)}")

    if legal:
        found = move["choice"] == TTT_BEST
        detail = f"chose {move['choice']}, the winning move is {TTT_BEST} (p = {p.get(TTT_BEST)})"
        if found:
            report.ok("the model plays the winning move", detail)
        elif strict:
            report.fail("the model plays the winning move", detail)
        else:
            report.warn("the model plays the winning move", detail)
    usage = body.get("usage", {})
    print(f"        one pass: {usage.get('input_tokens')} input tokens, {usage.get('output_tokens')} generated, "
          f"{ms:.0f} ms round trip", flush=True)


def check_public(client: Client, report: Report, public: str, key: str) -> None:
    """The public entry (Ingress): the API answers through it, and the management paths do not."""
    status = 0
    for _ in range(6):  # a new Ingress takes a few seconds to be served
        status, body, ms = client.call("GET", public + "/v1/models", key)
        if status == 200:
            break
        time.sleep(5)
    if status == 0:
        report.warn("public entry", f"{public} is not reachable from here, so it was not checked: {short(body, 120)}")
        return
    report.check(status == 200, "GET /v1/models through the public entry", f"{ms:.0f} ms",
                 f"status {status}: {short(body, 160)}")
    for path in MGMT_PATHS:
        status, body, ms = client.call("GET", public + path)
        report.check(status in (401, 403, 404), f"{path} is refused on the public entry", f"status {status}",
                     f"status {status}: {short(body, 120)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default=os.environ.get("BISON_URL", "http://127.0.0.1:8010"),
                    help="API base URL (default: $BISON_URL or http://127.0.0.1:8010)")
    ap.add_argument("--mgmt-url", default=os.environ.get("BISON_MGMT_URL", ""),
                    help="management base URL, port 9010 (default: $BISON_MGMT_URL; empty skips those checks)")
    ap.add_argument("--public-url", default=os.environ.get("BISON_PUBLIC_URL", ""),
                    help="public entry (Ingress) to check that it does not serve the management paths")
    ap.add_argument("--api-key", default=os.environ.get("BISON_API_KEY", ""), help="default: $BISON_API_KEY")
    ap.add_argument("--wait", type=float, default=float(os.environ.get("BISON_SMOKE_WAIT", "0")),
                    help="seconds to wait for /readyz to turn 200 (default 0)")
    ap.add_argument("--timeout", type=float, default=120.0, help="seconds per request (default 120)")
    ap.add_argument("--insecure", action="store_true", default=os.environ.get("BISON_SMOKE_INSECURE", "") == "1",
                    help="do not verify TLS certificates (self-signed entry)")
    ap.add_argument("--strict", action="store_true", default=os.environ.get("BISON_SMOKE_STRICT", "") == "1",
                    help="also fail when the model misses the winning Tic-Tac-Toe move")
    ap.add_argument("--require-resident", action=argparse.BooleanOptionalAction,
                    default=os.environ.get("BISON_REQUIRE_RESIDENT", "").strip().lower() in TRUE,
                    help="fail unless every layer is in VRAM (default: $BISON_REQUIRE_RESIDENT, the server's setting)")
    ap.add_argument("--require-fast-attn", action=argparse.BooleanOptionalAction,
                    default=os.environ.get("BISON_REQUIRE_FAST_ATTN", "").strip().lower() in TRUE,
                    help="fail unless the Triton attention kernels are in use (default: $BISON_REQUIRE_FAST_ATTN)")
    ap.add_argument("--mgmt-on-api-port", action=argparse.BooleanOptionalAction,
                    default=os.environ.get("BISON_EXPOSE_MGMT_ON_API_PORT", "").strip().lower() in TRUE,
                    help="the server was started with BISON_EXPOSE_MGMT_ON_API_PORT=1 (local use): do not fail "
                         "when the API port serves /healthz, /readyz and /metrics")
    args = ap.parse_args()

    url, mgmt, public = (u.rstrip("/") for u in (args.url, args.mgmt_url, args.public_url))
    client, report = Client(args.insecure, args.timeout), Report()
    print(f"bison-1 smoke test: API {url}" + (f", management {mgmt}" if mgmt else "")
          + (f", public {public}" if public else ""), flush=True)

    serving: dict = {}
    if mgmt:
        serving = check_management(client, report, mgmt, args.wait)
    else:
        print("  SKIP  management checks (no --mgmt-url)", flush=True)
    check_profile(client, report, url, args.api_key, serving, args.require_resident, args.require_fast_attn)
    if args.mgmt_on_api_port:
        print("  SKIP  the API port may serve the management paths (--mgmt-on-api-port)", flush=True)
    else:
        check_api_port(client, report, url, args.api_key)
    check_models(client, report, url, args.api_key)
    check_sentiment(client, report, url, args.api_key)
    check_tictactoe(client, report, url, args.api_key, args.strict)
    if public:
        check_public(client, report, public, args.api_key)

    if report.failed:
        print(f"FAILED: {report.failed} check(s) failed, {report.warned} warning(s)", flush=True)
        return 1
    print(f"OK: all checks passed, {report.warned} warning(s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

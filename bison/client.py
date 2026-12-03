"""Client for the bison-1 API (POST /v1/systemone of bison.server). Standard library only, runs anywhere: the
server hands this file out at /bison_client.py, and scripts/bison_client.py runs it from a checkout.

    export BISON_URL=https://MACHINE.TAILNET.ts.net:8443      # default: http://127.0.0.1:8010
    export BISON_API_KEY=...                                    # printed by scripts/bison_public.ps1

    python bison_client.py --state "I was charged twice, please refund one." --ask "Is this a refund request?"
    python bison_client.py --image invoice.png --ask "Is the invoice paid?" --ask "Is the total above 1000?"
    python bison_client.py --request request.json --image a.png --image b.png
    python bison_client.py --insecure --url https://10.0.0.5:8443 --ask "..."     # self-signed certificate

From code:

    from bison_client import decide, decide_batch, image
    out = decide({"screen": "<image:1>", "task": "Pay the open invoice."},
                 {"pay": {"type": "noul", "instructions": "Is there a pay button on the screen?"}},
                 media=[image("screenshot.png")])
    out["answers"]["pay"]["noul"]          # P(yes)

    outs = decide_batch([{"state": ticket, "questions": questions} for ticket in tickets])   # up to 16 per call
    outs[0]["answers"]

Questions are `noul` (yes or no), `choice` ({name: description}) or `score` (list of levels, lowest first). Each
picture is one `media` item and the state refers to it once, in order, as <image:N>.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:8010"


class ApiError(RuntimeError):
    def __init__(self, status: int, detail):
        super().__init__(f"HTTP {status}: {detail if isinstance(detail, str) else json.dumps(detail)}")
        self.status, self.detail = status, detail


def image(path: str | os.PathLike) -> dict:
    """A media item for a picture file."""
    kind = mimetypes.guess_type(str(path))[0] or "image/png"
    return {"type": "image", "data": f"data:{kind};base64," + base64.b64encode(Path(path).read_bytes()).decode()}


def video(paths, fps: float = 1.0) -> dict:
    """A media item for a clip given as frame files, in order."""
    return {"type": "video", "fps": fps, "frames": [{"data": image(p)["data"]} for p in paths]}


def _post(path: str, body: dict, url: str | None, key: str | None, timeout: float, insecure: bool) -> dict:
    url = (url or os.environ.get("BISON_URL") or DEFAULT_URL).rstrip("/")
    key = key or os.environ.get("BISON_API_KEY") or ""
    headers = {"Content-Type": "application/json", "User-Agent": "bison-client"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers=headers, method="POST")
    context = None
    if insecure and url.lower().startswith("https://"):  # the certificate is not checked: for self-signed test hosts
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(raw).get("detail", raw)
        except (ValueError, AttributeError):
            detail = raw
        raise ApiError(exc.code, detail) from None


def decide(state, questions: dict, media=(), url: str | None = None, key: str | None = None,
           timeout: float = 120.0, insecure: bool = False) -> dict:
    """Answers `questions` about `state`: {"model", "answers": {name: {...}}, "usage", "bison": {"ms", ...}}.
    `insecure=True` skips TLS certificate verification (a self-signed certificate on a test host)."""
    body = {"state": state, "questions": questions}
    if media:
        body["media"] = list(media)
    return _post("/v1/systemone", body, url, key, timeout, insecure)


def decide_batch(requests, url: str | None = None, key: str | None = None, timeout: float = 300.0,
                 insecure: bool = False) -> list[dict]:
    """Several requests in one call (POST /v1/systemone/batch, at most 16 by default). Each is a dict with `state`
    and `questions` (and optionally `media`). Returns one result per request, in order, each shaped like decide()'s.
    The batch is admitted and validated as a whole: one invalid request fails the call (ApiError, with its index).
    Requests that share a state are answered in one pass over it."""
    requests = [dict(r) for r in requests]
    if not requests:
        return []
    return _post("/v1/systemone/batch", {"requests": requests}, url, key, timeout, insecure)["results"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ask bison-1 over its API.")
    ap.add_argument("--url", help=f"server address; default $BISON_URL, then {DEFAULT_URL}")
    ap.add_argument("--key", help="API key; default $BISON_API_KEY")
    ap.add_argument("--insecure", action="store_true",
                    help="do not verify the server's TLS certificate (self-signed test hosts only)")
    ap.add_argument("--timeout", type=float, default=120.0, help="seconds to wait for the answer")
    ap.add_argument("--request", help="a JSON file with state and questions (and optionally media)")
    ap.add_argument("--state", default="", help="the text to decide about")
    ap.add_argument("--ask", action="append", default=[], help="a yes/no question; repeat for more")
    ap.add_argument("--image", action="append", default=[], help="a picture file; repeat for more")
    ap.add_argument("--json", action="store_true", help="print the whole response")
    args = ap.parse_args(argv)

    body = json.loads(Path(args.request).read_text(encoding="utf-8")) if args.request else {}
    state, questions, media = body.get("state", args.state), dict(body.get("questions") or {}), list(body.get("media") or [])
    for i, text in enumerate(args.ask, 1):
        questions[f"q{i}"] = {"type": "noul", "instructions": text}
    if not questions:
        ap.error("give --ask or a --request file with questions")
    first = len(media) + 1
    media += [image(p) for p in args.image]
    tags = [f"<image:{n}>" for n in range(first, len(media) + 1)]
    if tags and tags[0] not in (state if isinstance(state, str) else json.dumps(state)):
        if not isinstance(state, str):
            ap.error("the state in --request must refer to each --image as <image:N>")
        state = "\n".join(tags + ([state] if state else []))  # pictures first, then the text, as the playground does
    try:
        out = decide(state, questions, media, args.url, args.key, timeout=args.timeout, insecure=args.insecure)
    except ApiError as exc:
        print(exc, file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"could not reach the server: {exc.reason}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    for name, a in out["answers"].items():
        label = questions[name].get("instructions") or name
        if a["type"] == "noul":
            print(f"{name}: {'yes' if a['noul'] >= 0.5 else 'no'} (P(yes) {a['noul']:.3f})  {label}")
        else:
            top = a.get("choice", a.get("score"))
            print(f"{name}: {top} (confidence {a['confidence']:.3f})  {label}")
    extra = out.get("bison") or {}
    print(f"{out['usage']['input_tokens']} tokens, {extra.get('ms', '?')} ms on the server ({out['model']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

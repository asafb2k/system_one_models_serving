"""bison-1 playground: a local web page for trying the model with text and pictures.

    docker compose up bison-ui            # then open http://localhost:8010
    docker compose down bison-ui          # stop it and free the GPU

The page (scripts/ui/bison.html) talks to three endpoints of this server:

    GET  /api/info       is the model loaded, which weights, how much VRAM
    GET  /api/examples   a few ready-made requests; the pictures are drawn here, with known answers
    POST /api/decide     {"state": ..., "questions": {...}, "media": [{"type": "image", "data": "data:image/..."}]}

Only the standard library is used for HTTP. The server listens at once and loads the model in the background (about
8 s on 5-bit codes), so the page can show that it is loading. `--exact` streams the released BF16 weights instead.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL = os.environ.get("BISON_MODEL", "/models/bison-1")
PAGE = Path(__file__).parent / "ui" / "bison.html"
MAX_BODY = 64 * 2**20
log = logging.getLogger("bison_ui")
APP = {"engine": None, "error": None, "started": time.time(), "load_s": None, "exact": False}


def _data_uri(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def examples() -> list[dict]:
    """Ready-made requests. The pictures come from the probe set's generators, so their answers are known."""
    from bison_vision_probe import invoice_request, pair_request, shape_request

    out = []
    for name, note, (request, media, labels) in (
            ("Invoice (picture)", "A drawn invoice card. The model has to read the text in the picture.",
             invoice_request(random.Random(4))),
            ("Shapes (picture)", "Coloured shapes on a canvas: presence, counting, colour.",
             shape_request(random.Random(21))),
            ("Two pictures", "Two pictures in one request, compared with each other.",
             pair_request(random.Random(8)))):
        out.append({"name": name, "note": note, "state": request["state"], "questions": request["questions"],
                    "media": [_data_uri(m["image"]) for m in media],
                    "expected": {k: ("yes" if v is True else "no" if v is False else v) for k, v in labels.items()}})
    out.append({
        "name": "Support message (text only)", "note": "The example from the model card. No picture.",
        "state": "I was charged twice this month, please refund one of them.", "media": [],
        "questions": {
            "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
            "team": {"type": "choice", "instructions": "Which team should handle this?",
                     "criteria": {"billing": "Charges, refunds, invoices", "technical": "App or site faults",
                                  "fraud": "Suspected unauthorised use"}},
            "urgency": {"type": "score", "instructions": "How urgent is this?",
                        "criteria": ["Can wait", "Today", "Blocking the customer now"]}},
        "expected": {"refund": "yes", "team": "billing"}})
    return out


def load_engine(exact: bool) -> None:
    try:
        from bison_engine import StreamDecisionEngine

        t0 = time.perf_counter()
        APP["engine"] = StreamDecisionEngine(MODEL, quant_dir=None if exact else MODEL + "-q5",
                                             allow_local_paths=False)
        APP["load_s"] = time.perf_counter() - t0
        log.info("model ready in %.0f s", APP["load_s"])
    except Exception as exc:  # shown on the page instead of a dead server
        log.exception("the model did not load")
        APP["error"] = f"{type(exc).__name__}: {exc}"


def info() -> dict:
    out = {"ready": APP["engine"] is not None, "error": APP["error"], "exact": APP["exact"],
           "waited_s": round(time.time() - APP["started"], 1)}
    if out["ready"]:
        import torch

        extra = APP["engine"].info.extra
        out.update(weights=extra["weights"], load_s=round(APP["load_s"], 1),
                   vram_gib=round(torch.cuda.memory_allocated() / 2**30, 1),
                   vram_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1),
                   max_tokens=APP["engine"].max_branch_tokens, images=bool(extra.get("multimodal")))
    return out


def decide(body: dict) -> dict:
    import torch
    from qev.schema import SystemOneRequest

    engine = APP["engine"]
    if engine is None:
        raise RuntimeError("the model is still loading")
    media = []
    for item in body.get("media") or []:
        data = str(item.get("data", "")) if isinstance(item, dict) else ""
        if not data.startswith("data:image/"):
            raise ValueError("pictures must be sent as base64 data: URIs")
        media.append({"type": "image", "data": data})
    request = SystemOneRequest(state=body.get("state"), questions=body.get("questions") or {})
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    response, meta = engine.decide(request, media=media)
    torch.cuda.synchronize()
    return {"answers": {k: a.model_dump(exclude_none=True) for k, a in response.answers.items()},
            "ms": round((time.perf_counter() - t0) * 1000, 1), "tokens": response.usage.input_tokens,
            "prefix_tokens": meta["prefix_tokens"], "media": meta.get("media"),
            "vram_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}


class Handler(BaseHTTPRequestHandler):
    server_version = "bison-ui"

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj) -> None:
        self._send(status, json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")  # read per request: edits show on reload
        elif path == "/api/info":
            self._json(200, info())
        elif path == "/api/examples":
            self._json(200, self.server.examples)
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path.split("?")[0] != "/api/decide":
            return self._json(404, {"error": "not found"})
        try:
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 < size <= MAX_BODY:
                return self._json(413, {"error": f"the request must be between 1 byte and {MAX_BODY >> 20} MB"})
            self._json(200, decide(json.loads(self.rfile.read(size))))
        except Exception as exc:
            name = type(exc).__name__
            if name == "OutOfMemoryError":
                import torch

                torch.cuda.empty_cache()
                return self._json(507, {"error": "This request does not fit in the GPU's memory. Use a shorter "
                                                 "state, fewer pictures or fewer questions."})
            if name == "ValidationError":  # pydantic: one line per problem
                lines = [": ".join(filter(None, (".".join(str(p) for p in e["loc"]), e["msg"]))) for e in exc.errors()]
                return self._json(400, {"error": "; ".join(lines)})
            if isinstance(exc, (ValueError, KeyError, json.JSONDecodeError)):
                return self._json(400, {"error": str(exc)})
            log.exception("request failed")
            self._json(503 if APP["engine"] is None else 500, {"error": f"{name}: {exc}"})

    def log_message(self, fmt: str, *args) -> None:
        if "/api/info" not in (args[0] if args else ""):  # the page polls it while the model loads
            log.info("%s %s", self.address_string(), fmt % args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", action="store_true", help="stream the released BF16 weights instead of 5-bit codes")
    ap.add_argument("--host", default="0.0.0.0", help="inside the container; compose publishes it on localhost only")
    ap.add_argument("--port", type=int, default=8010)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    APP["exact"] = args.exact
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.examples = examples()
    threading.Thread(target=load_engine, args=(args.exact,), daemon=True).start()
    log.info("bison-1 playground on http://localhost:%d (the model is loading)", args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

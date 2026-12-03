"""The HTTP application of bison-1: routes, authentication, admission and shutdown.

Two listeners:
  * the API and the dashboard on BISON_HOST:BISON_PORT (8010):
      POST /v1/systemone, POST /v1/systemone/batch, GET /v1/models, GET /health,
      GET / (dashboard), /static/*, /api/info, /api/examples, /bison_client.py, POST /api/decide
  * the management listener on BISON_MGMT_HOST:BISON_MGMT_PORT (9010, see mgmt.py):
      GET /healthz, /readyz, /metrics and POST /drain (from the same machine only).
    BISON_EXPOSE_MGMT_ON_API_PORT=1 also answers /healthz, /readyz and /metrics on the API port, for a local
    container that publishes one port. /drain is never on the API port.

A request goes through four stages: admission (a slot of BISON_MAX_QUEUE, taken before the body is read), CPU
preprocessing in a thread pool (JSON, validation, limits, image decoding), the queue, and the one GPU worker
(worker.py), which merges queued requests that share a prefix into one sweep.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.util
import json
import logging
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse

from ..config import ALIASES, MODEL_NAME, PRECISIONS, ServerConfig, config_from_env
from . import auth
from .errors import INTERNAL_MESSAGE, Problem, to_problem
from .examples import build_examples
from .preprocess import json_dumps, parse_batch, prepare, prepare_raw
from .worker import WORKER_DIED, EngineFactory, Outcome, QueueItem, ServerState

log = logging.getLogger("bison.server")

PACKAGE = Path(__file__).resolve().parent.parent
UI_DIR = PACKAGE / "ui"
CLIENT = PACKAGE / "client.py"
STATIC_FILES = {"styles.css": "text/css; charset=utf-8", "app.js": "text/javascript; charset=utf-8"}
# The dashboard loads nothing from anywhere else: no CDN, no inline script.
PAGE_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
                               "script-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
}
REQUEST_ID_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.:")


class FastJSONResponse(Response):
    media_type = "application/json"

    def __init__(self, content: Any, status_code: int = 200, headers: dict[str, str] | None = None):
        super().__init__(content=json_dumps(content), status_code=status_code,
                         headers={"Cache-Control": "no-store", **(headers or {})}, media_type=self.media_type)


class BodySizeLimitMiddleware:
    """BISON_MAX_BODY_MB for every request with a body, whether it announces its length or streams chunks."""

    def __init__(self, app, max_body: int) -> None:
        self.app = app
        self.max_body = max_body

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        limit = Problem(413, f"the request must be at most {self.max_body >> 20} MB")
        declared = dict(scope.get("headers", [])).get(b"content-length")
        if declared is not None:
            try:
                size = int(declared)
            except ValueError:
                size = -1
            if size < 0 or size > self.max_body:
                return await FastJSONResponse({"detail": limit.message}, 413)(scope, receive, send)

        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body:
                    raise limit
            return message

        try:
            await self.app(scope, limited_receive, send)
        except Problem as problem:
            if problem is not limit:
                raise
            await FastJSONResponse({"detail": limit.message}, 413)(scope, receive, send)


class BisonServer(uvicorn.Server):
    """uvicorn's server, with SIGTERM / SIGINT reaching the bison state first: /readyz turns 503 and new requests
    are refused from the moment the signal arrives, while uvicorn lets the open ones finish. Overriding
    handle_exit keeps uvicorn's own signal handling; a handler installed with signal.signal() is replaced by
    uvicorn when it starts serving and never runs."""

    def __init__(self, config: uvicorn.Config, state: ServerState) -> None:
        super().__init__(config)
        self.bison_state = state

    def handle_exit(self, sig, frame) -> None:
        self.bison_state.begin_drain(wait_s=0.0)  # flags only: safe inside a signal handler
        super().handle_exit(sig, frame)


async def shutdown(state: ServerState) -> bool:
    """Drain and stop. The waiting is done in a thread: the event loop stays free, so handlers that are still
    finishing can run and release their slots (waiting on the loop itself would wait for nothing). Returns whether
    everything in flight finished within BISON_DRAIN_TIMEOUT_S, counted from the first drain signal."""
    state.begin_drain()
    left = max(0.0, state.cfg.drain_timeout_s - (time.monotonic() - (state.drain_started or time.monotonic())))
    log.info("shutting down: %d request(s) in flight, waiting up to %.0fs", state.in_flight, left)
    idle = await asyncio.to_thread(state.wait_idle, left)
    if not idle:
        log.warning("%d request(s) still in flight after the drain timeout; stopping anyway", state.in_flight)
    await asyncio.to_thread(state.stop)
    return idle


def _indexed(problem: Problem, index: int) -> Problem:
    """A problem of one request of a batch, saying which."""
    if isinstance(problem.message, str):
        message: Any = f"requests[{index}]: {problem.message}"
    else:
        message = [{**e, "loc": ["requests", index, *e.get("loc", ())]} for e in problem.message]
    return Problem(problem.status, message, problem.headers, problem.oom)


def create_app(cfg: ServerConfig | None = None, engine_factory: EngineFactory | None = None) -> FastAPI:
    """The application. `engine_factory(cfg) -> (engine, ResolvedModel)` replaces the model loader (tests)."""
    cfg = cfg or config_from_env()
    state = ServerState(cfg, engine_factory)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        state.examples = build_examples()
        state.start()
        log.info("bison-1 server on http://%s:%d, %s", cfg.host, cfg.port, {
            "credentials": "credentials required",
            "open": "BISON_ALLOW_UNAUTHENTICATED=1: anyone who can reach the port is served",
            "loopback": "no credentials: only callers on this machine are served",
            "closed": "NO CREDENTIALS on a public bind: every request is refused (403)",
        }[cfg.auth_mode])
        try:
            yield
        finally:
            await shutdown(state)

    app = FastAPI(title="bison-1 System One API", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.add_middleware(BodySizeLimitMiddleware, max_body=cfg.max_body)
    app.state.bison = state

    # ---------------------------------------------------------------- helpers
    def request_id(request: Request) -> str:
        given = request.headers.get("x-typesafe-request-id", "")
        if given and len(given) <= 128 and REQUEST_ID_CHARS.issuperset(given):
            return given
        return f"bison-{uuid.uuid4().hex[:16]}"

    def failure(problem: Problem, api: bool, rid: str) -> Response:
        headers = {**problem.headers, "x-typesafe-request-id": rid}
        if api:
            body: dict[str, Any] = {"detail": problem.message}
            if problem.status == 500:
                body["request_id"] = rid
            return FastJSONResponse(body, problem.status, headers)
        if isinstance(problem.message, str):
            text = problem.message
        else:
            text = "; ".join(": ".join(filter(None, (".".join(str(x) for x in e.get("loc", ())), e.get("msg", ""))))
                             for e in problem.message)
        return FastJSONResponse({"error": text}, 400 if problem.status == 422 else problem.status, headers)

    async def denied(request: Request, api: bool) -> Response | None:
        """None when the caller may proceed, else the response that turns them away."""
        denial = auth.check(cfg, request.headers, request.client.host if request.client else None)
        if denial is None:
            return None
        if denial.tried:
            await asyncio.sleep(1.0)  # a wrong key costs a second
        if denial.status == 401 and api:
            return FastJSONResponse({"detail": denial.message}, 401, {"WWW-Authenticate": "Bearer"})
        if denial.status == 401:
            return Response(content=b"Password required.", status_code=401, media_type="text/plain; charset=utf-8",
                            headers={"WWW-Authenticate": 'Basic realm="bison-1 playground", charset="UTF-8"'})
        return FastJSONResponse({"detail" if api else "error": denial.message}, denial.status)

    def require_json(request: Request) -> None:
        kind = request.headers.get("content-type", "").partition(";")[0].strip().lower()
        if kind != "application/json" and not kind.endswith("+json"):
            raise Problem(415, "send the body as JSON with the header `Content-Type: application/json`")

    def require_ready() -> None:
        if state.draining:
            raise Problem(503, "the server is shutting down", {"Retry-After": "5"})
        if state.error is not None:
            raise Problem(503, state.error, {"Retry-After": "30"})
        if state.worker_dead():
            raise Problem(503, WORKER_DIED, {"Retry-After": "30"})
        if not state.ready or state.engine is None:
            raise Problem(503, "the model is warming up" if state.warming else "the model is still loading",
                          {"Retry-After": "5"})

    def admit(n: int = 1) -> None:
        if not state.try_admit(n):
            raise Problem(429, f"{cfg.max_queue} requests are already in progress; try again shortly",
                          {"Retry-After": "2"})

    def timeout_of(request: Request) -> float:
        raw = request.headers.get("x-request-timeout-ms")
        if raw:
            try:
                value = float(raw) / 1000.0
            except ValueError:
                value = float("nan")
            if value == value:
                return max(1.0, min(600.0, value))
        return cfg.request_timeout_s

    async def wait_for(request: Request, items: list[QueueItem], timeout_s: float) -> list[Outcome]:
        """The worker's outcome for every item. A timeout, a disconnect or the first item that fails ends the wait
        and cancels the others: what is still queued is dropped, what is on the GPU keeps its slot until done."""
        pending = {item.future for item in items}
        deadline = max(item.deadline for item in items)
        try:
            while pending:
                done, pending = await asyncio.wait(pending, timeout=0.5, return_when=asyncio.FIRST_EXCEPTION)
                for index, item in enumerate(items):
                    if item.future in done and item.future.exception() is not None:
                        problem = to_problem(item.future.exception())
                        raise _indexed(problem, index) if len(items) > 1 else problem
                if not pending:
                    break
                if time.monotonic() > deadline:
                    raise Problem(504, f"the request took longer than its timeout of {timeout_s:.1f} s")
                if await request.is_disconnected():
                    raise Problem(499, "the client disconnected")
            return [item.future.result() for item in items]
        except BaseException:
            for item in items:
                state.cancel(item)
            raise

    async def decide_one(request: Request) -> Outcome:
        require_json(request)
        require_ready()
        admit()  # before the body is read: a full server does not parse or decode anything
        held = 1
        try:
            raw = await request.body()
            loop = asyncio.get_running_loop()
            started = time.monotonic()
            prepared = await loop.run_in_executor(state.cpu_pool, prepare_raw, raw, state.limits)
            spent = time.monotonic() - started
            state.metrics.observe_stage("preprocess", spent)
            timeout_s = timeout_of(request)
            item = QueueItem(state, prepared, round(spent * 1000.0, 1), timeout_s, loop)
            state.enqueue([item])
            held = 0  # the slot is the item's now; the GPU worker gives it back
            return (await wait_for(request, [item], timeout_s))[0]
        finally:
            if held:
                state.release(held)

    async def decide_batch(request: Request) -> list[Outcome]:
        require_json(request)
        require_ready()
        admit()
        held = 1
        try:
            raw = await request.body()
            loop = asyncio.get_running_loop()
            started = time.monotonic()
            bodies = await loop.run_in_executor(state.cpu_pool, parse_batch, raw, cfg.max_batch_items)
            if len(bodies) > state.max_slots:
                raise Problem(422, f"a batch of {len(bodies)} requests can never be admitted: BISON_MAX_QUEUE is "
                                   f"{cfg.max_queue}")
            if len(bodies) > 1:  # the whole batch is admitted, or none of it
                if not state.try_admit(len(bodies) - 1):
                    raise Problem(429, f"the batch needs {len(bodies)} of the {cfg.max_queue} request slots and "
                                       f"they are not free; try again shortly", {"Retry-After": "2"})
                held = len(bodies)
            results = await asyncio.gather(
                *[loop.run_in_executor(state.cpu_pool, prepare, body, state.limits) for body in bodies],
                return_exceptions=True)
            for index, result in enumerate(results):  # nothing is queued unless every request of the batch is valid
                if isinstance(result, BaseException):
                    raise _indexed(to_problem(result), index)
            spent = time.monotonic() - started
            state.metrics.observe_stage("preprocess", spent)
            timeout_s = timeout_of(request)
            items = [QueueItem(state, prepared, round(spent * 1000.0, 1), timeout_s, loop) for prepared in results]
            state.enqueue(items)
            held = 0
            return await wait_for(request, items, timeout_s)
        finally:
            if held:
                state.release(held)

    def timing(outcome: Outcome) -> dict:
        return {"queue_ms": outcome.queue_ms, "preprocess_ms": outcome.preprocess_ms, "gpu_ms": outcome.gpu_ms,
                "prefix_tokens": outcome.meta["prefix_tokens"], "media": outcome.meta.get("media"),
                "coalesced": outcome.coalesced, "vision_cache_hits": outcome.vision_cache_hits}

    def serving() -> dict:
        precision = (state.runtime_status().get("precision")
                     or (state.resolved.precision if state.resolved else None))
        return {"weights": state.engine.info.extra.get("weights"), "precision": precision}

    async def inference(request: Request, endpoint: str, api: bool, respond) -> Response:
        """Authentication, the request id, error mapping and the request metrics around one inference route."""
        turned_away = await denied(request, api)
        if turned_away is not None:
            state.metrics.inc_request(endpoint, turned_away.status_code)
            return turned_away
        rid = request_id(request)
        started = time.monotonic()
        status = 200
        try:
            body, count = await respond(started)
            total_ms = round((time.monotonic() - started) * 1000.0, 1)
            state.requests_total += count
            state.recent_ms.append(total_ms)
            return FastJSONResponse(body, 200, {"x-typesafe-request-id": rid,
                                                "x-bison-server-time-ms": f"{total_ms:.1f}"})
        except Exception as exc:
            problem = to_problem(exc, f"{endpoint} [{rid}]")
            status = problem.status
            return failure(problem, api, rid)
        finally:
            state.metrics.inc_request(endpoint, status)
            state.metrics.observe_request(endpoint, time.monotonic() - started)
            log.info(json.dumps({"rid": rid, "endpoint": endpoint, "status": status,
                                 "ms": round((time.monotonic() - started) * 1000.0, 1)}))

    # ---------------------------------------------------------------- inference routes
    @app.post("/v1/systemone")
    async def v1_systemone(request: Request):
        async def respond(started: float):
            outcome = await decide_one(request)
            outcome.response.model = MODEL_NAME
            out = outcome.response.model_dump()
            out["bison"] = {"ms": round((time.monotonic() - started) * 1000.0, 1), **timing(outcome), **serving()}
            return out, 1

        return await inference(request, "/v1/systemone", True, respond)

    @app.post("/api/decide")
    async def api_decide(request: Request):
        async def respond(started: float):
            outcome = await decide_one(request)
            response = outcome.response
            return {
                "answers": {k: a.model_dump(exclude_none=True) for k, a in response.answers.items()},
                "ms": round((time.monotonic() - started) * 1000.0, 1),
                **timing(outcome),
                "tokens": response.usage.input_tokens,
                "vram_peak_gib": round(state.vram_stats()["peak_gib"], 1),
            }, 1

        return await inference(request, "/api/decide", False, respond)

    @app.post("/v1/systemone/batch")
    async def v1_systemone_batch(request: Request):
        async def respond(started: float):
            outcomes = await decide_batch(request)
            results = []
            for outcome in outcomes:
                outcome.response.model = MODEL_NAME
                entry = outcome.response.model_dump()
                entry["bison"] = timing(outcome)
                results.append(entry)
            return {
                "model": MODEL_NAME,
                "results": results,
                "bison": {"ms": round((time.monotonic() - started) * 1000.0, 1), "count": len(results),
                          "coalesced": sum(1 for o in outcomes if o.coalesced > 1), **serving()},
            }, len(results)

        return await inference(request, "/v1/systemone/batch", True, respond)

    # ---------------------------------------------------------------- status routes
    @app.get("/health")
    async def health(request: Request):
        turned_away = await denied(request, api=True)
        if turned_away is not None:
            return turned_away
        ready = state.ready and state.engine is not None and not state.draining and state.error is None
        word = "ok" if ready else "error" if state.error else "draining" if state.draining else "loading"
        return FastJSONResponse({"status": word, "model": MODEL_NAME, "error": state.error}, 200 if ready else 503)

    @app.get("/v1/models")
    async def v1_models(request: Request):
        turned_away = await denied(request, api=True)
        if turned_away is not None:
            return turned_away
        return FastJSONResponse({"models": [
            {"name": MODEL_NAME, "description": "bison-1 (31B) decision model, served by bison.server",
             "release_date": ""},
            *[{"name": a, "description": f"alias for {MODEL_NAME}", "release_date": ""} for a in ALIASES],
        ]})

    if cfg.expose_mgmt_on_api_port:
        @app.get("/healthz")
        async def healthz():
            code, payload = state.liveness_payload(detail=False)
            return FastJSONResponse(payload, code)

        @app.get("/readyz")
        async def readyz():
            code, payload = state.readiness_payload(detail=False)
            return FastJSONResponse(payload, code)

        @app.get("/metrics")
        async def metrics(request: Request):
            if cfg.metrics_auth:
                turned_away = await denied(request, api=True)
                if turned_away is not None:
                    return turned_away
            state.refresh_gauges()
            raw, content_type = state.metrics.render()
            return Response(content=raw, status_code=200, media_type=content_type)

    # ---------------------------------------------------------------- the dashboard
    @app.get("/")
    @app.get("/index.html")
    async def index(request: Request):
        turned_away = await denied(request, api=False)
        if turned_away is not None:
            return turned_away
        return FileResponse(str(UI_DIR / "index.html"), media_type="text/html; charset=utf-8", headers=PAGE_HEADERS)

    @app.get("/static/{name}")
    async def static(name: str, request: Request):
        turned_away = await denied(request, api=False)
        if turned_away is not None:
            return turned_away
        media_type = STATIC_FILES.get(name)
        if media_type is None:
            return FastJSONResponse({"detail": "Not Found"}, 404)
        return FileResponse(str(UI_DIR / name), media_type=media_type,
                            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @app.get("/bison_client.py")
    async def bison_client(request: Request):
        turned_away = await denied(request, api=False)
        if turned_away is not None:
            return turned_away
        return FileResponse(str(CLIENT), media_type="text/x-python; charset=utf-8",
                            headers={"Cache-Control": "no-store"})

    @app.get("/api/info")
    async def api_info(request: Request):
        turned_away = await denied(request, api=False)
        if turned_away is not None:
            return turned_away
        return FastJSONResponse(state.info_payload())

    @app.get("/api/examples")
    async def api_examples(request: Request):
        turned_away = await denied(request, api=False)
        if turned_away is not None:
            return turned_away
        return FastJSONResponse(state.examples)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        rid = request_id(request)
        log.error("unhandled error [%s] %s %s", rid, request.method, request.url.path,
                  exc_info=(type(exc), exc, exc.__traceback__))
        return FastJSONResponse({"detail": INTERNAL_MESSAGE, "request_id": rid}, 500)

    return app


def main(argv: list[str] | None = None) -> int:
    cfg = config_from_env()
    ap = argparse.ArgumentParser(prog="python -m bison.server", description="The bison-1 API and dashboard server")
    ap.add_argument("--host", default=cfg.host)
    ap.add_argument("--port", type=int, default=cfg.port)
    ap.add_argument("--mgmt-host", default=cfg.mgmt_host)
    ap.add_argument("--mgmt-port", type=int, default=cfg.mgmt_port, help="management listener port (0 turns it off)")
    ap.add_argument("--model", default=cfg.model, help="the released BF16 checkpoint (default: <model-dir>/bison-1)")
    ap.add_argument("--model-dir", default=cfg.model_dir, help="directory that holds the artifacts")
    ap.add_argument("--artifact-id", default=cfg.artifact_id, help="artifact directory under --model-dir")
    ap.add_argument("--quant-dir", default=cfg.quant_dir, help="a quantized artifact directory, given directly")
    ap.add_argument("--precision", default=cfg.precision, choices=("", *PRECISIONS),
                    help="the precision that must be served; the load fails if the weights hold another")
    ap.add_argument("--exact", action="store_true", default=cfg.exact, help="serve the released BF16 weights")
    ap.add_argument("--max-queue", type=int, default=cfg.max_queue)
    ap.add_argument("--vision-cache-mib", type=int, default=cfg.vision_cache_mib,
                    help="vision cache size (default: 2048 MiB from 38 GiB of VRAM, else 256)")
    ap.add_argument("--no-warmup", action="store_true", help="skip the warm-up requests")
    args = ap.parse_args(argv)

    cfg.host, cfg.port = args.host, args.port
    cfg.mgmt_host, cfg.mgmt_port = args.mgmt_host, args.mgmt_port
    cfg.model, cfg.model_dir = args.model, args.model_dir
    cfg.artifact_id, cfg.quant_dir = args.artifact_id, args.quant_dir
    cfg.precision, cfg.exact = args.precision, args.exact
    cfg.max_queue, cfg.vision_cache_mib = args.max_queue, args.vision_cache_mib
    if args.no_warmup:
        cfg.warmup = False

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [bison.server] %(levelname)s %(message)s",
                        datefmt="%Y-%m-%dT%H:%M:%S")
    if cfg.auth_mode == "closed":
        log.error("refusing to start: no credentials are configured and the server would listen on %s. %s",
                  cfg.host, auth.NO_CREDENTIALS.partition(". ")[2] + " Or bind 127.0.0.1 (--host 127.0.0.1).")
        return 2

    app = create_app(cfg)
    server = BisonServer(uvicorn.Config(
        app,
        host=cfg.host,
        port=cfg.port,
        loop="uvloop" if (sys.platform != "win32" and importlib.util.find_spec("uvloop")) else "auto",
        http="httptools" if importlib.util.find_spec("httptools") else "auto",
        access_log=False,
        server_header=False,
        proxy_headers=False,  # request.client stays the socket's peer: the loopback check relies on it
        timeout_graceful_shutdown=max(1, int(cfg.drain_timeout_s)),
    ), app.state.bison)
    server.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

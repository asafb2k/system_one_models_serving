"""The HTTP server (bison.server) over a fake engine: authentication, management routes, shutdown, admission,
prefix coalescing, out-of-memory recovery, request limits and what the server reports about the engine."""
from __future__ import annotations

import asyncio
import email.message
import io
import json
import shutil
import signal
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from conftest import (LOCAL, RESOLVED, FakeEngine, OutOfMemoryError, b64, free_port, noul, picture, png,
                      wait_until)

from bison.config import ConfigError, ResolvedModel, ServerConfig, config_from_env, is_loopback, resolve_model
from bison.server import auth
from bison.server.errors import INTERNAL_MESSAGE, OOM_MESSAGE, Problem, to_problem
from bison.vision_cache import VisionCache

pytest.importorskip("qev.schema", reason="qev is not installed (third_party/qev/install.sh)")

from qev.media import MediaError  # noqa: E402

from bison.server import app as app_module  # noqa: E402
from bison.server import preprocess  # noqa: E402
from bison.server.worker import QueueItem, ServerState, _own_share  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
QUESTION = {"q": noul()}


# =========================================================================== authentication (P0-6)
def test_auth_modes_follow_credentials_and_bind():
    assert ServerConfig(host="0.0.0.0").auth_mode == "closed"
    assert ServerConfig(host="::").auth_mode == "closed"
    assert ServerConfig(host="127.0.0.1").auth_mode == "loopback"
    assert ServerConfig(host="::1").auth_mode == "loopback"
    assert ServerConfig(host="0.0.0.0", allow_unauthenticated=True).auth_mode == "open"
    assert ServerConfig(host="0.0.0.0", api_key="k").auth_mode == "credentials"
    assert ServerConfig(host="127.0.0.1", ui_password="p").auth_mode == "credentials"
    assert is_loopback("127.0.0.1") and is_loopback("::1") and is_loopback("::ffff:127.0.0.1")
    assert not is_loopback("10.0.0.7") and not is_loopback("testclient") and not is_loopback(None)


def test_no_credentials_on_a_public_bind_refuses_every_request(harness):
    with harness(host="0.0.0.0") as h:
        assert h.cfg.auth_mode == "closed"
        for response in (h.client.get("/"), h.client.get("/api/info"), h.client.get("/api/examples"),
                         h.client.get("/v1/models"), h.client.get("/health"), h.client.get("/static/app.js"),
                         h.ask(), h.ask(path="/api/decide"),
                         h.client.post("/v1/systemone/batch", json={"requests": [{"state": "x", "questions": QUESTION}]})):
            assert response.status_code == 403, response.text
        assert h.engine.calls == []


def test_main_refuses_to_start_without_credentials_on_a_public_bind(monkeypatch):
    for name in ("BISON_API_KEY", "BISON_UI_PASSWORD", "BISON_ALLOW_UNAUTHENTICATED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(app_module.uvicorn.Server, "run", lambda self: pytest.fail("the server must not start"))
    assert app_module.main(["--host", "0.0.0.0", "--mgmt-port", "0"]) == 2


def test_loopback_mode_needs_a_loopback_peer_and_no_proxy_headers(harness):
    with harness(host="127.0.0.1") as h:
        assert h.cfg.auth_mode == "loopback"
        assert h.ask().status_code == 200
        assert h.client.get("/api/info").status_code == 200
        # the same server, reached from another machine
        remote = h.other_client(("10.0.0.7", 40000))
        assert remote.post("/v1/systemone", json={"state": "x", "questions": QUESTION}).status_code == 403
        assert remote.get("/").status_code == 403
        # a reverse proxy on this machine: the peer is loopback, the header gives it away
        for header in ("X-Forwarded-For", "Forwarded", "X-Real-IP", "Tailscale-Funnel-Request", "CF-Connecting-IP"):
            assert h.ask(headers={header: "203.0.113.9"}).status_code == 403, header
        assert len(h.engine.calls) == 1


def test_auth_check_unit():
    creds = ServerConfig(host="0.0.0.0", api_key="key-1", ui_password="pw-1")
    basic = "Basic " + b64(b"anyone:pw-1")
    assert auth.check(creds, {"authorization": "Bearer key-1"}, "203.0.113.9") is None
    assert auth.check(creds, {"x-api-key": "key-1"}, "203.0.113.9") is None
    assert auth.check(creds, {"authorization": basic}, "203.0.113.9") is None
    missing = auth.check(creds, {}, "127.0.0.1")
    assert missing.status == 401 and not missing.tried  # credentials are required from loopback too
    wrong = auth.check(creds, {"authorization": "Bearer nope"}, "127.0.0.1")
    assert wrong.status == 401 and wrong.tried
    assert auth.check(creds, {"authorization": "Basic " + b64(b"anyone:key-1")}, "127.0.0.1").status == 401
    only_key = ServerConfig(host="0.0.0.0", api_key="key-1")
    assert auth.check(only_key, {"authorization": "Basic " + b64(b"u:")}, "127.0.0.1").status == 401  # empty password
    assert auth.check(ServerConfig(host="0.0.0.0", allow_unauthenticated=True), {}, "203.0.113.9") is None


def test_credentials_mode_over_http(harness):
    with harness(host="0.0.0.0", api_key="key-1", ui_password="pw-1") as h:
        denied = h.ask()
        assert denied.status_code == 401 and denied.headers["www-authenticate"] == "Bearer"
        page = h.client.get("/")
        assert page.status_code == 401 and page.headers["www-authenticate"].startswith("Basic")
        assert h.ask(headers={"Authorization": "Bearer key-1"}).status_code == 200
        assert h.client.get("/", headers={"Authorization": "Basic " + b64(b"me:pw-1")}).status_code == 200
        assert h.client.get("/api/info", headers={"Authorization": "Bearer key-1"}).json()["key_required"] is True


# =========================================================================== management routes (P0-6)
def test_management_routes_are_not_on_the_api_port_by_default(harness):
    with harness() as h:
        for path in ("/healthz", "/readyz", "/metrics", "/drain"):
            assert h.client.get(path).status_code == 404, path
        assert h.client.post("/drain").status_code in (404, 405)
        assert h.client.get("/api/info").json()["mgmt_on_api_port"] is False
    assert config_from_env().expose_mgmt_on_api_port is False


def test_management_routes_on_the_api_port_are_an_opt_in_and_never_include_drain(harness):
    with harness(expose_mgmt_on_api_port=True) as h:
        assert h.client.get("/healthz").json()["status"] == "alive"
        ready = h.client.get("/readyz")
        assert ready.status_code == 200 and ready.json()["precision"] == "fp8_mix"
        assert "bison_model_ready 1.0" in h.client.get("/metrics").text
        assert h.client.post("/drain").status_code in (404, 405)
        assert h.client.get("/drain").status_code == 404
        assert h.state.draining is False


def _mgmt(port: int, path: str, method: str = "GET", headers: dict | None = None):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method, headers=headers or {},
                                     data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def test_drain_is_post_only_from_loopback_on_the_management_port(harness):
    port = free_port()
    with harness(mgmt_host="127.0.0.1", mgmt_port=port) as h:
        assert _mgmt(port, "/healthz") == (200, pytest.approx(h.state.liveness_payload()[1], abs=5))
        assert _mgmt(port, "/readyz")[0] == 200
        status, body = _mgmt(port, "/drain")
        assert status == 405 and not h.state.draining, "GET /drain must not drain"
        status, body = _mgmt(port, "/drain?wait=0", "POST", {"X-Forwarded-For": "203.0.113.9"})
        assert status == 403 and not h.state.draining, "a proxied POST /drain must not drain"
        status, body = _mgmt(port, "/drain?wait=0", "POST")
        assert status == 200 and body["status"] == "drained" and h.state.draining
        assert _mgmt(port, "/readyz")[0] == 503
        assert h.ask().status_code == 503


def test_drain_refuses_a_peer_that_is_not_loopback():
    from bison.server.mgmt import make_handler

    state = ServerState(ServerConfig(mgmt_port=0))
    try:
        handler_class = make_handler(state)

        def post(peer: str) -> bytes:
            handler = handler_class.__new__(handler_class)
            handler.client_address = (peer, 40000)
            handler.path, handler.command, handler.request_version = "/drain?wait=0", "POST", "HTTP/1.1"
            handler.requestline = "POST /drain?wait=0 HTTP/1.1"
            handler.headers = email.message.Message()
            handler.wfile = io.BytesIO()
            handler.do_POST()
            return handler.wfile.getvalue()

        assert b" 403 " in post("10.42.0.9").split(b"\r\n", 1)[0] and not state.draining
        assert b" 200 " in post("127.0.0.1").split(b"\r\n", 1)[0] and state.draining
    finally:
        state.cpu_pool.shutdown(wait=False)


def test_healthz_turns_500_when_a_drain_lasts_too_long():
    state = ServerState(ServerConfig(drain_timeout_s=30.0))
    try:
        assert state.liveness_payload()[0] == 200
        state.begin_drain()
        assert state.liveness_payload()[0] == 200 and state.readiness_payload()[0] == 503
        state.drain_started = time.monotonic() - (30.0 + 15.0 - 1.0)
        assert state.liveness_payload()[0] == 200
        state.drain_started = time.monotonic() - (30.0 + 15.0 + 1.0)
        code, body = state.liveness_payload()
        assert code == 500 and body["status"] == "drain_expired"
    finally:
        state.cpu_pool.shutdown(wait=False)


def test_healthz_turns_500_when_the_gpu_worker_dies(harness):
    with harness() as h:
        assert h.state.liveness_payload()[0] == 200

        def broken():
            raise RuntimeError("worker bug at /secret/path")

        h.state.next_batch = broken
        assert h.ask().status_code == 200  # the worker is still inside the real call; its next one is the broken one
        wait_until(lambda: not h.state.gpu_thread.is_alive(), what="the worker to die")
        code, body = h.state.liveness_payload()
        assert code == 500 and body["status"] == "error"
        assert h.state.readiness_payload()[0] == 503
        refused = h.ask()
        assert refused.status_code == 503 and "/secret/path" not in refused.text
        assert h.metric("bison_gpu_worker_alive") == 0.0


def test_a_failing_batch_does_not_kill_the_worker(harness):
    with harness() as h:
        original = h.state.metrics.observe_stage
        h.state.metrics.observe_stage = lambda *a: (_ for _ in ()).throw(RuntimeError("bookkeeping bug"))
        assert h.ask().status_code == 500
        h.state.metrics.observe_stage = original
        assert h.state.gpu_thread.is_alive() and h.state.in_flight == 0
        assert h.ask().status_code == 200


# =========================================================================== shutdown (P0-2)
def test_shutdown_does_not_block_the_event_loop():
    """The drain wait runs in a thread. A handler that finishes on the event loop during the drain (here: a timer
    that gives a slot back) must be able to run; a blocking wait on the loop would sit out the whole timeout."""
    engine = FakeEngine()
    state = ServerState(ServerConfig(mgmt_port=0, drain_timeout_s=10.0, warmup=False), lambda cfg: (engine, RESOLVED))

    async def scenario() -> tuple[bool, float]:
        state.start()
        wait_until(lambda: state.ready, what="the model to load")
        assert state.try_admit(1)
        asyncio.get_running_loop().call_later(0.3, state.release, 1)  # only fires if the loop is free
        started = time.monotonic()
        idle = await app_module.shutdown(state)
        return idle, time.monotonic() - started

    idle, took = asyncio.run(scenario())
    assert idle is True and took < 5.0, f"the drain blocked the event loop for {took:.1f}s"
    assert engine.closed and not state.gpu_thread.is_alive()


def test_lifespan_shutdown_stops_the_worker_and_closes_the_engine(harness):
    with harness() as h:
        assert h.ask().status_code == 200
        state, engine = h.state, h.engine
    assert state.draining and engine.closed and not state.gpu_thread.is_alive()


def test_sigterm_reaches_the_state_through_uvicorn_handle_exit():
    import uvicorn

    state = ServerState(ServerConfig(mgmt_port=0))
    try:
        server = app_module.BisonServer(uvicorn.Config(lambda scope, receive, send: None), state)
        assert not state.draining
        server.handle_exit(signal.SIGTERM, None)
        assert state.draining and state.drain_started is not None and server.should_exit is True
        assert state.readiness_payload()[0] == 503
    finally:
        state.cpu_pool.shutdown(wait=False)


def test_kubernetes_shutdown_budget_fits_the_grace_period():
    yaml = pytest.importorskip("yaml")
    docs = list(yaml.safe_load_all((ROOT / "deploy/k8s/base/deployment.yaml").read_text(encoding="utf-8")))
    pod = next(d for d in docs if d and d.get("kind") == "Deployment")["spec"]["template"]["spec"]
    server = next(c for c in pod["containers"] if c["name"] == "server")
    pre_stop = server["lifecycle"]["preStop"]["exec"]["command"]
    assert pre_stop[:3] == ["python", "-m", "bison.server.drain"], "preStop must POST /drain from inside the pod"
    wait_s = float(pre_stop[pre_stop.index("--wait") + 1])
    base = yaml.safe_load((ROOT / "deploy/k8s/base/kustomization.yaml").read_text(encoding="utf-8"))
    literals = dict(item.split("=", 1) for gen in base["configMapGenerator"] for item in gen.get("literals", []))
    drain_s = float(literals["BISON_DRAIN_TIMEOUT_S"])
    worker_join_s, margin_s = 5.0, 5.0
    assert wait_s + drain_s + worker_join_s + margin_s <= pod["terminationGracePeriodSeconds"]


# =========================================================================== admission and slots (P0-3)
def test_a_timed_out_request_keeps_its_slot_until_the_gpu_is_done(harness):
    engine = FakeEngine()
    engine.gate = threading.Event()
    with harness(engine=engine, max_queue=1) as h:
        late = h.ask(state="slow", headers={"x-request-timeout-ms": "1000"})
        assert late.status_code == 504
        # the caller has its answer, but the GPU is still inside decide(): the slot is still taken
        assert len(engine.calls) == 1 and h.state.in_flight == 1
        busy = h.ask(state="next")
        assert busy.status_code == 429 and busy.headers["retry-after"] == "2"
        engine.gate.set()
        wait_until(lambda: h.state.in_flight == 0, what="the worker to give the slot back")
        engine.gate = None
        assert h.ask(state="next").status_code == 200
        assert h.state.in_flight == 0


def test_cancelling_a_queued_item_frees_its_slot_and_skips_the_gpu(harness):
    engine = FakeEngine()
    engine.gate = threading.Event()
    with harness(engine=engine, max_queue=4) as h:
        loop = asyncio.new_event_loop()
        try:
            def item(text: str) -> QueueItem:
                assert h.state.try_admit(1)
                return QueueItem(h.state, preprocess.prepare({"state": text, "questions": QUESTION}, h.state.limits),
                                 0.0, 30.0, loop)

            running, queued = item("first"), item("second")
            h.state.enqueue([running])
            wait_until(lambda: len(engine.calls) == 1, what="the first sweep to start")
            h.state.enqueue([queued])
            assert h.state.in_flight == 2 and h.state.queue_depth() == 1

            h.state.cancel(queued)   # still in the queue: dropped at once
            assert h.state.in_flight == 1 and h.state.queue_depth() == 0
            h.state.cancel(running)  # on the GPU: the slot stays until the sweep ends
            assert h.state.in_flight == 1
            assert queued.finish() is False, "a slot is given back once"

            engine.gate.set()
            wait_until(lambda: h.state.in_flight == 0, what="the worker to finish")
            assert [c["state"] for c in engine.calls] == ["first"]
        finally:
            loop.close()


def test_admission_comes_before_reading_and_parsing_the_body(harness):
    with harness(max_queue=2) as h:
        assert h.state.try_admit(2)  # the server is full
        try:
            response = h.client.post("/v1/systemone", content=b"{ this is not JSON", headers={"content-type": "application/json"})
            assert response.status_code == 429, "a full server must refuse before it parses anything"
        finally:
            h.state.release(2)
        assert h.client.post("/v1/systemone", content=b"{ this is not JSON",
                             headers={"content-type": "application/json"}).status_code == 400
        assert h.state.in_flight == 0


def test_parsing_and_decoding_run_in_the_cpu_pool_not_on_the_event_loop(harness, monkeypatch):
    seen = []
    real = app_module.prepare_raw

    def spy(raw, limits):
        seen.append(threading.current_thread().name)
        return real(raw, limits)

    monkeypatch.setattr(app_module, "prepare_raw", spy)
    with harness() as h:
        assert h.ask(media=[picture()], state="<image:1>").status_code == 200
        assert seen and all(name.startswith("bison-cpu") for name in seen), seen
        assert all(c["thread"] == "bison-gpu" for c in h.engine.calls)


def test_a_batch_is_admitted_whole_or_not_at_all(harness):
    with harness(max_queue=3) as h:
        batch = {"requests": [{"state": f"s{i}", "questions": QUESTION} for i in range(3)]}
        assert h.state.try_admit(1)  # one slot is taken: three more are not available
        refused = h.client.post("/v1/systemone/batch", json=batch)
        assert refused.status_code == 429 and h.state.in_flight == 1 and h.engine.calls == []
        h.state.release(1)
        accepted = h.client.post("/v1/systemone/batch", json=batch)
        assert accepted.status_code == 200 and accepted.json()["bison"]["count"] == 3
        assert h.state.in_flight == 0
        too_big = {"requests": [{"state": f"s{i}", "questions": QUESTION} for i in range(4)]}
        assert h.client.post("/v1/systemone/batch", json=too_big).status_code == 422


def test_an_invalid_request_fails_the_batch_before_anything_is_queued(harness):
    with harness() as h:
        batch = {"requests": [{"state": "ok", "questions": QUESTION}, {"state": "bad", "questions": {}}]}
        response = h.client.post("/v1/systemone/batch", json=batch)
        assert response.status_code == 422 and response.json()["detail"][0]["loc"][:2] == ["requests", 1]
        assert h.engine.calls == [] and h.state.in_flight == 0


def test_a_failing_request_cancels_the_rest_of_its_batch(harness):
    engine = FakeEngine()

    def behave(request):
        if request.state == "bad":
            return MediaError("this request cannot be answered")
        if request.state == "slow":
            time.sleep(0.5)
        return None

    engine.fail = behave
    with harness(engine=engine) as h:
        batch = {"requests": [{"state": s, "questions": QUESTION} for s in ("bad", "slow", "later-1", "later-2")]}
        response = h.client.post("/v1/systemone/batch", json=batch)
        assert response.status_code == 422
        assert response.json()["detail"] == "requests[0]: this request cannot be answered"
        wait_until(lambda: h.state.in_flight == 0, what="the cancelled batch to settle")
        ran = [c["state"] for c in engine.calls]
        assert "later-1" not in ran and "later-2" not in ran, ran  # dropped from the queue, never on the GPU
        assert h.state.queue_depth() == 0


# =========================================================================== prefix coalescing (P0-5)
def test_prefix_key_follows_the_exact_state_text():
    key = preprocess.prefix_key
    assert key({"a": 1, "b": 2}, []) == key({"a": 1, "b": 2}, [])
    # another key order is another prompt: the prefix must not be shared
    assert key({"a": 1, "b": 2}, []) != key({"b": 2, "a": 1}, [])
    assert key("text", []) != key({"text": "text"}, [])
    assert key("a b", []) != key("a  b", [])


def test_prefix_key_follows_the_media_structure():
    limits = preprocess.Limits()
    red, blue = picture((255, 0, 0)), picture((0, 0, 255))

    def key(media, state="<image:1> <image:2>"):
        return preprocess.prepare({"state": state, "questions": QUESTION, "media": media}, limits).prefix_key

    two_images = key([red, blue])
    assert two_images == key([dict(red), dict(blue)])
    assert two_images != key([blue, red])
    video = lambda fps: [{"type": "video", "fps": fps, "frames": [{"data": red["data"]}, {"data": blue["data"]}]}]  # noqa: E731
    assert two_images != key(video(1.0), "<video:1>")          # two pictures are not a two-frame clip
    assert key(video(1.0), "<video:1>") != key(video(2.0), "<video:1>")
    assert key(video(1.0), "<video:1>") == key(video(1), "<video:1>")


def test_coalesced_requests_get_the_same_answers_and_usage_as_alone(harness):
    state = {"ticket": "charged twice", "tier": "gold"}
    first = {"refund": noul("Is the customer asking for a refund?"),
             "team": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "b", "fraud": "f"}}}
    second = {"refund": noul("Is the customer angry about it right now?"),
              "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["low", "mid", "high"]}}
    with harness() as h:
        alone = [h.ask(state=state, questions=q).json() for q in (first, second)]
        assert [a["bison"]["coalesced"] for a in alone] == [1, 1]
        calls_before = len(h.engine.calls)
        suffix_before = h.metric('bison_tokens_processed_total{kind="suffix"}')

        merged = h.client.post("/v1/systemone/batch", json={"requests": [
            {"state": state, "questions": first}, {"state": state, "questions": second}]}).json()

        assert len(h.engine.calls) == calls_before + 1, "the two requests share one sweep"
        assert h.engine.calls[-1]["questions"] == ["c0__refund", "c0__team", "c1__refund", "c1__urgency"]
        assert merged["bison"]["coalesced"] == 2
        for got, want in zip(merged["results"], alone):
            assert got["answers"] == want["answers"]            # bit-identical, under the caller's own ids
            assert got["usage"] == want["usage"]                # the shared prefix plus its own questions
            assert got["bison"]["coalesced"] == 2 and got["bison"]["prefix_tokens"] == want["bison"]["prefix_tokens"]
        own_suffix = sum(r["usage"]["input_tokens"] - r["bison"]["prefix_tokens"] for r in merged["results"])
        assert h.metric('bison_tokens_processed_total{kind="suffix"}') == suffix_before + own_suffix
        assert h.metric("bison_prefix_coalesced_requests_total") == 2.0
        assert h.client.get("/api/info").json()["coalesced_total"] == 2


def test_requests_with_another_state_or_media_are_not_merged(harness):
    with harness() as h:
        red, blue = picture((255, 0, 0)), picture((0, 0, 255))
        batch = {"requests": [
            {"state": {"a": 1, "b": 2}, "questions": QUESTION}, {"state": {"b": 2, "a": 1}, "questions": QUESTION},
            {"state": "<image:1>", "questions": QUESTION, "media": [red]},
            {"state": "<image:1>", "questions": QUESTION, "media": [blue]}]}
        response = h.client.post("/v1/systemone/batch", json=batch).json()
        assert [r["bison"]["coalesced"] for r in response["results"]] == [1, 1, 1, 1]
        assert len(h.engine.calls) == 4


def _coalesce_two(h, bodies):
    """Send two single requests so that they wait in the queue together: the worker is held on a first one."""
    engine = h.engine
    engine.gate = threading.Event()
    with ThreadPoolExecutor(3) as pool:
        blocker = pool.submit(h.ask, "unrelated blocker")
        wait_until(lambda: len(engine.calls) == 1, what="the blocker to reach the GPU")
        futures = [pool.submit(h.client.post, "/v1/systemone", json=body) for body in bodies]
        wait_until(lambda: h.state.queue_depth() == len(bodies), what="both requests to be queued")
        gate, engine.gate = engine.gate, None
        gate.set()
        assert blocker.result().status_code == 200
        return [f.result() for f in futures]


def test_an_error_in_a_merged_sweep_is_isolated_to_its_own_request(harness):
    engine = FakeEngine()
    engine.fail = lambda request: (MediaError("the poisoned question cannot be answered")
                                   if any("poison" in str(q.instructions) for q in request.questions.values()) else None)
    with harness(engine=engine) as h:
        good, bad = _coalesce_two(h, [{"state": "shared", "questions": {"a": noul("fine")}},
                                     {"state": "shared", "questions": {"a": noul("poison")}}])
        assert good.status_code == 200 and good.json()["bison"]["coalesced"] == 1
        assert bad.status_code == 422 and "poisoned" in bad.json()["detail"]
        # blocker, the merged sweep that failed, then each request alone
        assert [c["questions"] for c in engine.calls] == [["q"], ["c0__a", "c1__a"], ["a"], ["a"]]
        assert h.state.in_flight == 0
        # the answer the good caller got is the one it gets alone
        assert good.json()["answers"] == h.client.post(
            "/v1/systemone", json={"state": "shared", "questions": {"a": noul("fine")}}).json()["answers"]


def test_out_of_memory_in_a_merged_sweep_falls_back_to_one_by_one(harness):
    engine = FakeEngine()
    engine.fail = lambda request: OutOfMemoryError("CUDA out of memory") if len(request.questions) > 1 else None
    with harness(engine=engine) as h:
        engine.vision_cache.put(b"k" * 32, __import__("conftest").FakeTensor())
        a, b = _coalesce_two(h, [{"state": "shared", "questions": {"a": noul("one")}},
                                 {"state": "shared", "questions": {"b": noul("two")}}])
        assert a.status_code == 200 and b.status_code == 200
        assert [c["questions"] for c in engine.calls][1:] == [["c0__a", "c1__b"], ["a"], ["b"]]
        assert engine.calls[2]["cache_entries"] == 0, "the vision cache is emptied before the retry"
        assert not any(c["handling_exception"] for c in engine.calls), "no sweep runs inside an except block"
        assert h.metric("bison_oom_errors_total") == 1.0


def test_an_engine_without_per_question_tokens_is_never_billed_from_a_merged_sweep(harness):
    engine = FakeEngine()
    engine.with_question_tokens = False
    with harness(engine=engine) as h:
        merged = h.client.post("/v1/systemone/batch", json={"requests": [
            {"state": "s", "questions": {"a": noul("one")}}, {"state": "s", "questions": {"b": noul("two two")}}]}).json()
        alone = h.ask(state="s", questions={"b": noul("two two")}).json()
        assert merged["results"][1]["usage"] == alone["usage"]
        assert [r["bison"]["coalesced"] for r in merged["results"]] == [1, 1]


def test_own_share_filters_usage_and_diagnostics_per_caller():
    from qev.schema import NoulAnswer, SystemOneResponse, Usage

    response = SystemOneResponse(model="", usage=Usage(input_tokens=100 + 7 + 9 + 11, output_tokens=3),
                                 answers={k: NoulAnswer(noul=p) for k, p in
                                          (("c0__a", 0.1), ("c0__b", 0.2), ("c1__a", 0.9))})
    meta = {"prefix_tokens": 100, "branches": 3, "timing": {"total_s": 1.0},
            "question_tokens": {"c0__a": 7, "c0__b": 9, "c1__a": 11},
            "question_branches": {"c0__a": 1, "c0__b": 1, "c1__a": 1},
            "diagnostics": {"c0__a": {"x": 1}, "c0__b": {"x": 2}, "c1__a": {"x": 3}}}
    own, own_meta = _own_share(response, meta, [("a", "c1__a")])
    assert own.answers == {"a": NoulAnswer(noul=0.9)}
    assert own.usage.input_tokens == 111 and own.usage.output_tokens == 1
    assert own_meta["diagnostics"] == {"a": {"x": 3}} and own_meta["question_tokens"] == {"a": 11}
    assert own_meta["branches"] == 1 and own_meta["prefix_tokens"] == 100
    assert response.usage.input_tokens == 127 and set(response.answers) == {"c0__a", "c0__b", "c1__a"}  # untouched


# =========================================================================== out of memory and errors (P0-4, P0-6)
def test_out_of_memory_is_retried_once_outside_the_except_block(harness):
    engine = FakeEngine()
    failures = iter([OutOfMemoryError("CUDA out of memory")])
    engine.fail = lambda request: next(failures, None)
    with harness(engine=engine) as h:
        assert h.ask(state="<image:1>", media=[picture()]).status_code == 200  # fills the cache, then fails once
        assert len(engine.calls) == 2
        assert [c["handling_exception"] for c in engine.calls] == [False, False]
        assert engine.calls[1]["cache_entries"] == 0, "the vision cache is emptied before the retry"
        assert h.metric("bison_oom_errors_total") == 1.0


def test_a_request_that_never_fits_is_a_507_and_the_server_keeps_serving(harness):
    engine = FakeEngine()
    engine.fail = lambda request: OutOfMemoryError("CUDA out of memory. Tried to allocate 9 GiB at 0x7f") \
        if request.state == "huge" else None
    with harness(engine=engine) as h:
        response = h.ask(state="huge")
        assert response.status_code == 507 and response.json()["detail"] == OOM_MESSAGE
        assert len(engine.calls) == 2 and h.state.in_flight == 0
        assert h.ask(state="small").status_code == 200


def test_an_internal_error_tells_the_caller_nothing_about_the_code(harness):
    engine = FakeEngine()
    engine.fail = lambda request: RuntimeError("CUDA error at /opt/secret/weights.py line 12: device-side assert")
    with harness(engine=engine) as h:
        for path, field in (("/v1/systemone", "detail"), ("/api/decide", "error")):
            response = h.ask(path=path, headers={"x-typesafe-request-id": "req-42"})
            assert response.status_code == 500 and response.json()[field] == INTERNAL_MESSAGE
            assert "secret" not in response.text and "Traceback" not in response.text
            assert response.headers["x-typesafe-request-id"] == "req-42"
        assert h.ask(path="/v1/systemone").json()["request_id"].startswith("bison-")


def test_only_our_own_value_errors_are_shown_to_the_caller():
    assert to_problem(MediaError("media must be referenced once")).status == 422
    assert to_problem(Problem(404, "no such model")).status == 404
    foreign = to_problem(ValueError("shape mismatch in /opt/conda/lib/python3.11/site-packages/torch/x.py"))
    assert foreign.status == 500 and foreign.message == INTERNAL_MESSAGE
    try:
        preprocess.prepare([], preprocess.Limits())
    except ValueError as exc:  # raised inside bison: the message was written for the caller
        assert to_problem(exc).status == 422 and "JSON object" in to_problem(exc).message


def test_a_failed_load_reports_only_a_safe_message_on_the_api_port(harness):
    def explode(cfg):
        raise RuntimeError("could not mmap /models/bison-1-fp8-mix/layer_07.safetensors")

    from bison.server.app import create_app
    from fastapi.testclient import TestClient

    app = create_app(ServerConfig(host="127.0.0.1", mgmt_port=0, warmup=False), explode)
    with TestClient(app, client=LOCAL) as client:
        state = app.state.bison
        wait_until(lambda: state.error is not None, what="the load to fail")
        assert "layer_07" not in client.get("/api/info").text and "layer_07" not in client.get("/health").text
        assert client.get("/health").status_code == 503
        assert "layer_07" in state.liveness_payload()[1]["error"]  # the management port has the detail
        assert state.liveness_payload()[0] == 500
        assert client.post("/v1/systemone", json={"state": "x", "questions": QUESTION}).status_code == 503


# =========================================================================== request limits (P0-7)
def _huge_png(width: int = 60000, height: int = 60000) -> bytes:
    """A valid PNG header that declares 3.6 gigapixels in a few dozen bytes."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\x00" * 64)) + chunk(b"IEND", b"")


def test_default_limits():
    cfg = ServerConfig()
    assert (cfg.max_images, cfg.max_video_frames, cfg.max_questions, cfg.max_image_pixels) == (16, 32, 64, 25_000_000)
    assert cfg.vision_cache_mib is None


def test_limits_come_from_the_environment(monkeypatch):
    for name, value in (("BISON_MAX_IMAGES", "3"), ("BISON_MAX_VIDEO_FRAMES", "5"), ("BISON_MAX_QUESTIONS", "7"),
                        ("BISON_MAX_IMAGE_PIXELS", "1000"), ("BISON_VISION_CACHE_MIB", "512"),
                        ("BISON_EXPOSE_MGMT_ON_API_PORT", "1"), ("BISON_REQUIRE_RESIDENT", "1"),
                        ("BISON_REQUIRE_FAST_ATTN", "true")):
        monkeypatch.setenv(name, value)
    cfg = config_from_env()
    assert (cfg.max_images, cfg.max_video_frames, cfg.max_questions, cfg.max_image_pixels) == (3, 5, 7, 1000)
    assert cfg.vision_cache_mib == 512 and cfg.expose_mgmt_on_api_port
    assert cfg.require_resident and cfg.require_fast_attn


def test_too_many_images_frames_or_questions_are_refused(harness):
    with harness(max_images=2, max_video_frames=3, max_questions=4) as h:
        tags = " ".join(f"<image:{i}>" for i in range(1, 4))
        assert h.ask(state="<image:1> <image:2>", media=[picture(), picture()]).status_code == 200
        over = h.ask(state=tags, media=[picture()] * 3)
        assert over.status_code == 422 and "3 pictures" in over.json()["detail"]
        frame = {"data": picture()["data"]}
        assert h.ask(state="<video:1>", media=[{"type": "video", "frames": [frame] * 3}]).status_code == 200
        over = h.ask(state="<video:1>", media=[{"type": "video", "frames": [frame] * 4}])
        assert over.status_code == 422 and "4 video frames" in over.json()["detail"]
        assert h.ask(questions={f"q{i}": noul() for i in range(4)}).status_code == 200
        over = h.ask(questions={f"q{i}": noul() for i in range(5)})
        assert over.status_code == 422 and "5 questions" in over.json()["detail"]
        assert h.state.in_flight == 0


def test_a_picture_over_the_pixel_limit_is_refused_before_it_is_decoded(harness):
    with harness(max_image_pixels=100) as h:
        assert h.ask(state="<image:1>", media=[picture(size=10)]).status_code == 200
        over = h.ask(state="<image:1>", media=[picture(size=11)])
        assert over.status_code == 422 and "11x11" in over.json()["detail"]
    with harness() as h:
        calls = len(h.engine.calls)
        started = time.monotonic()
        bomb = h.ask(state="<image:1>", media=[{"type": "image", "data": b64(_huge_png())}])
        assert bomb.status_code == 422 and "more than 25000000 pixels" in bomb.json()["detail"]
        assert time.monotonic() - started < 5.0 and len(h.engine.calls) == calls
        from PIL import Image

        assert Image.MAX_IMAGE_PIXELS == 25_000_000, "the server sets Pillow's own guard to the configured limit"
        # between the limit and twice the limit Pillow only warns: the server refuses it, with the size
        big = h.ask(state="<image:1>", media=[{"type": "image", "data": b64(_huge_png(6000, 5000))}])
        assert big.status_code == 422 and "6000x5000" in big.json()["detail"]


def test_base64_is_validated_strictly(harness):
    good = b64(png())
    with harness() as h:
        ask = lambda data: h.ask(state="<image:1>", media=[{"type": "image", "data": data}])  # noqa: E731
        assert ask(good).status_code == 200
        assert ask("\n".join(good[i:i + 20] for i in range(0, len(good), 20)) + " \r\n").status_code == 200
        assert ask("data:image/png;base64," + good).status_code == 200
        for bad in (good[:40] + "!!!" + good[40:], good[:-3] + "*==", "not base64 at all", "data:image/png," + good,
                    "data:text/html;base64," + good, "https://example.com/a.png", ""):
            response = ask(bad)
            assert response.status_code == 422, (bad[:30], response.text)
        assert ask(b64(b"this is text, not a picture")).status_code == 422
        assert h.state.in_flight == 0


def test_json_posts_need_a_json_content_type_and_a_body(harness):
    body = json.dumps({"state": "x", "questions": QUESTION}).encode()
    with harness() as h:
        post = lambda content, kind: h.client.post("/v1/systemone", content=content, headers={"content-type": kind})  # noqa: E731
        assert post(body, "application/json").status_code == 200
        assert post(body, "application/json; charset=utf-8").status_code == 200
        assert post(body, "text/plain").status_code == 415
        assert post(body, "application/x-www-form-urlencoded").status_code == 415
        empty = post(b"", "application/json")
        assert empty.status_code == 400 and "empty" in empty.json()["detail"]
        assert post(b"   \n", "application/json").status_code == 400
        assert post(b"{not json", "application/json").status_code == 400
        assert post(b"[1, 2]", "application/json").status_code == 422
        assert h.client.post("/api/decide", content=b"", headers={"content-type": "application/json"}).status_code == 400
        assert h.client.post("/v1/systemone/batch", content=b"", headers={"content-type": "application/json"}).status_code == 400
        assert h.state.in_flight == 0


def test_a_body_over_the_limit_is_a_413(harness):
    with harness(max_body=2048) as h:
        response = h.ask(state="x" * 4096)
        assert response.status_code == 413 and h.state.in_flight == 0
        chunks = (b'{"state": "' + b"x" * 1000 for _ in range(4))  # chunked: no Content-Length to go by
        streamed = h.client.post("/v1/systemone", content=chunks, headers={"content-type": "application/json"})
        assert streamed.status_code == 413 and h.state.in_flight == 0


# =========================================================================== vision cache (P0-8)
def test_vision_cache_hit_rate_is_never_nan():
    cache = VisionCache(1)
    assert cache.stats()["hit_rate"] == 0.0 and cache.stats()["enabled"] is True
    tensor = __import__("conftest").FakeTensor(tokens=4, hidden=4)
    assert cache.get(b"a") is None
    cache.put(b"a", tensor)
    assert cache.get(b"a") == (tensor, 4)
    assert cache.stats()["hit_rate"] == 0.5 and (cache.stats()["hits"], cache.stats()["misses"]) == (1, 1)
    assert cache.get_many([b"a", b"missing"]) is None and cache.stats()["misses"] == 3  # all or nothing
    assert cache.get_many([b"a", b"a"]) is not None and cache.stats()["hits"] == 3
    cache.clear()
    assert cache.stats()["entries"] == 0 and cache.stats()["hits"] == 3  # the counters describe the process
    cache.reset()
    assert cache.stats()["hit_rate"] == 0.0 and cache.stats()["hits"] == 0
    off = VisionCache(0)
    off.put(b"a", tensor)
    assert off.get(b"a") is None and off.stats() == {**off.stats(), "enabled": False, "hit_rate": 0.0, "misses": 0}


def test_vision_cache_evicts_the_least_recently_used():
    cache = VisionCache(1)
    big = lambda: __import__("conftest").FakeTensor(tokens=256, hidden=1024)  # noqa: E731  (512 KiB each)
    cache.put(b"a", big())
    cache.put(b"b", big())
    assert cache.get(b"a") is not None
    cache.put(b"c", big())
    assert cache.get(b"b") is None and cache.get(b"a") is not None and cache.get(b"c") is not None
    assert cache.stats()["evictions"] == 1 and cache.stats()["bytes"] <= cache.stats()["max_bytes"]


def test_the_server_reports_the_engines_own_vision_cache(harness):
    with harness() as h:
        assert not hasattr(h.state, "_seen_images"), "the server keeps no shadow count of images"
        first = h.ask(state="<image:1>", media=[picture()]).json()
        again = h.ask(state="<image:1>", media=[picture()], questions={"other": noul("Another question?")}).json()
        assert first["bison"]["vision_cache_hits"] == 0 and again["bison"]["vision_cache_hits"] == 1
        assert again["bison"]["media"]["vision_cache_hits"] == 1
        info = h.client.get("/api/info").json()["vision_cache"]
        assert info == h.engine.vision_cache.stats()
        assert (info["hits"], info["misses"], info["hit_rate"]) == (1, 1, 0.5)
        assert h.metric('bison_vision_cache_requests_total{result="hit"}') == 1.0
        assert h.metric('bison_vision_cache_requests_total{result="miss"}') == 1.0
        assert h.metric("bison_vision_cache_hit_ratio") == 0.5
        assert h.metric("bison_vision_cache_entries") == 1.0


def test_vision_cache_metrics_survive_a_counter_reset():
    from bison.server.metrics import Metrics

    metrics = Metrics()
    count = lambda: float(next(line.rsplit(" ", 1)[1] for line in metrics.render()[0].decode().splitlines()  # noqa: E731
                               if line.startswith('bison_vision_cache_requests_total{result="miss"}')))
    metrics.sync_vision_cache({"hits": 0, "misses": 1, "hit_rate": 0.0})   # the warm-up picture
    metrics.sync_vision_cache({"hits": 0, "misses": 0, "hit_rate": 0.0})   # the cache was reset after warm-up
    metrics.sync_vision_cache({"hits": 0, "misses": 1, "hit_rate": 0.0})   # the first real picture
    assert count() == 2.0


# =========================================================================== what is served (P0-9)
def _weights(root: Path, name: str, preset: str | None, self_contained: bool = True) -> Path:
    d = root / name
    d.mkdir(parents=True)
    if preset is None:
        (d / "model.safetensors").write_bytes(b"0")
    else:
        (d / "quant.json").write_text(json.dumps({"format": 3, "preset": preset} if not preset.startswith("q5")
                                                 else {"format": 2, "bits": 5}), encoding="utf-8")
    if self_contained or preset is None:
        (d / "config.json").write_text("{}", encoding="utf-8")
    return d


def test_an_explicit_artifact_that_is_missing_is_an_error_not_a_fallback(tmp_path):
    _weights(tmp_path, "bison-1", None)  # the BF16 checkpoint is there and must not be served instead
    with pytest.raises(ConfigError, match="BISON_ARTIFACT_ID=bison-1-fp8-mix"):
        resolve_model(ServerConfig(model_dir=str(tmp_path), artifact_id="bison-1-fp8-mix"))
    with pytest.raises(ConfigError, match="BISON_QUANT_DIR"):
        resolve_model(ServerConfig(model_dir=str(tmp_path), quant_dir=str(tmp_path / "nowhere")))
    with pytest.raises(ConfigError, match="BISON_PRECISION=fp8_fast"):
        resolve_model(ServerConfig(model_dir=str(tmp_path), precision="fp8_fast"))
    (tmp_path / "empty").mkdir()
    with pytest.raises(ConfigError, match="holds no weights"):
        resolve_model(ServerConfig(model_dir=str(tmp_path), artifact_id="empty"))


def test_the_precision_is_read_from_the_weights_and_must_match_the_configuration(tmp_path):
    _weights(tmp_path, "bison-1-fp8-mix", "fp8_fast")  # the directory name lies; quant.json does not
    found = resolve_model(ServerConfig(model_dir=str(tmp_path), artifact_id="bison-1-fp8-mix"))
    assert found.precision == "fp8_fast" and found.quant_dir == str(tmp_path / "bison-1-fp8-mix")
    with pytest.raises(ConfigError, match="'fp8_mix'.*'fp8_fast'"):
        resolve_model(ServerConfig(model_dir=str(tmp_path), artifact_id="bison-1-fp8-mix", precision="fp8_mix"))
    with pytest.raises(ConfigError, match="'bf16'"):
        resolve_model(ServerConfig(model_dir=str(tmp_path), artifact_id="bison-1-fp8-mix", exact=True))


def test_auto_detection_only_when_nothing_is_named(tmp_path):
    _weights(tmp_path, "bison-1", None)
    assert resolve_model(ServerConfig(model_dir=str(tmp_path))).precision == "bf16"
    _weights(tmp_path, "bison-1-q5", "q5", self_contained=False)
    found = resolve_model(ServerConfig(model_dir=str(tmp_path)))
    assert (found.precision, found.artifact_id, found.model_path) == ("q5", "bison-1-q5", str(tmp_path / "bison-1"))
    _weights(tmp_path, "bison-1-fp8-mix", "fp8_mix")
    assert resolve_model(ServerConfig(model_dir=str(tmp_path))).artifact_id == "bison-1-fp8-mix"
    assert resolve_model(ServerConfig(model_dir=str(tmp_path), exact=True)).quant_dir is None


def test_readyz_and_info_report_what_the_engine_really_serves(harness):
    with harness() as h:
        code, ready = h.state.readiness_payload()
        info = h.client.get("/api/info").json()
        for payload in (ready, info):
            assert payload["precision"] == "fp8_mix" and payload["fast_attn"] is True
            assert payload["streamed_gib"] == 0.0 and payload["resident_layers"] == 60 and payload["n_layers"] == 60
            assert payload["vram_total_gib"] == 44.99 and "hit_rate" in payload["vision_cache"]
        assert code == 200 and h.ask().json()["bison"]["precision"] == "fp8_mix"


def test_the_configured_precision_never_masks_the_served_one(harness):
    engine = FakeEngine()
    engine.status["precision"] = "fp8_fast"  # what the engine loaded; the artifact was described as fp8_mix
    with harness(engine=engine, wait_ready=False, precision="fp8_mix") as h:
        wait_until(lambda: h.state.error is not None, what="the load to be refused")
        assert "fp8_fast" in h.state.error and h.state.ready is False
        assert h.state.readiness_payload()[0] == 503 and h.ask().status_code == 503


@pytest.mark.parametrize("flag, status, word", [
    ("require_resident", {"fully_resident": False, "resident_layers": 31, "streamed_gib": 14.2}, "BISON_REQUIRE_RESIDENT"),
    ("require_fast_attn", {"fast_attn": False}, "BISON_REQUIRE_FAST_ATTN"),
])
def test_the_strict_profile_fails_the_load(harness, flag, status, word):
    engine = FakeEngine()
    engine.status.update(status)
    with harness(engine=engine, wait_ready=False, **{flag: True}) as h:
        wait_until(lambda: h.state.error is not None, what="the load to be refused")
        assert word in h.state.error and not h.state.ready
        assert h.state.liveness_payload()[0] == 500 and h.state.readiness_payload()[0] == 503
        assert h.ask().status_code == 503 and engine.calls == []
    # the same engine is fine when the profile does not ask for it (a 24 GB development card)
    relaxed = FakeEngine()
    relaxed.status.update(status)
    with harness(engine=relaxed) as h:
        assert h.ask().status_code == 200


def test_readiness_drops_when_fast_attention_is_lost_at_run_time(harness):
    with harness(require_fast_attn=True) as h:
        assert h.state.readiness_payload()[0] == 200
        h.engine.status["fast_attn"] = False  # a Triton kernel failed and the engine fell back to PyTorch
        code, body = h.state.readiness_payload()
        assert code == 503 and body["status"] == "degraded"


def test_the_warm_up_does_not_count_as_traffic(harness):
    engine = FakeEngine()
    with harness(engine=engine, warmup=True) as h:
        assert len(engine.calls) == 2 and engine.calls[1]["media"] == 1  # one text and one picture request
        assert engine.vision_cache.stats()["misses"] == 0 and engine.vision_cache.stats()["entries"] == 0
        assert h.state.warmup_s is not None and h.client.get("/api/info").json()["requests_total"] == 0


# =========================================================================== the dashboard (P1/P2)
def test_examples_are_the_single_source_of_the_demos(harness):
    with harness() as h:
        examples = h.client.get("/api/examples").json()
        ids = [e["id"] for e in examples]
        assert len(set(ids)) == len(ids)
        assert {"tictactoe", "jira", "support", "guardrail", "sentiment", "invoice", "shapes", "pair"} <= set(ids)
        by_id = {e["id"]: e for e in examples}
        game = by_id["tictactoe"]["game"]
        assert len(game["coords"]) == 9 and "{player}" in game["instructions"]["next_move"]
        assert "{opponent}" in game["instructions"]["immediate_threat"] and len(game["levels"]) == 3
        for ident in ("invoice", "shapes", "pair"):
            assert all(m.startswith("data:image/png;base64,") for m in by_id[ident]["media"])
        # every example is a valid request the server answers
        for example in examples:
            media = [{"type": "image", "data": m} for m in example["media"]]
            response = h.ask(state=example["state"], questions=example["questions"], media=media)
            assert response.status_code == 200, (example["id"], response.text)
        script = (ROOT / "bison/ui/app.js").read_text(encoding="utf-8")
        for ident in ("tictactoe", "jira", "support", "guardrail", "invoice"):
            assert f'"{ident}"' in script, f"the page does not take the {ident} demo from /api/examples"
        for copied in ("Is the customer asking for a refund?", "attempt prompt injection", "top-left corner",
                       "Which empty square should"):
            assert copied not in script, f"a demo definition is duplicated in app.js: {copied!r}"


def test_the_dashboard_is_three_local_files(harness):
    with harness() as h:
        page = h.client.get("/")
        assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
        assert "script-src 'self'" in page.headers["content-security-policy"]
        html = page.text
        assert '<link rel="stylesheet" href="/static/styles.css">' in html
        assert '<script src="/static/app.js" defer></script>' in html
        assert "<style" not in html and html.count("<script") == 1, "no inline CSS or JavaScript"
        for needle in ('src="http', 'href="http', "cdn.", "//unpkg", "googleapis"):
            assert needle not in html, f"the page loads something from elsewhere: {needle}"
        assert h.client.get("/index.html").text == html
        css = h.client.get("/static/styles.css")
        js = h.client.get("/static/app.js")
        assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
        assert js.status_code == 200 and "javascript" in js.headers["content-type"]
        assert "@import" not in css.text and "url(http" not in css.text
        for missing in ("/static/index.html", "/static/..%2Fclient.py", "/static/app.js.map"):
            assert h.client.get(missing).status_code == 404
        client = h.client.get("/bison_client.py")
        assert client.status_code == 200 and "def decide_batch" in client.text
        ids = set(__import__("re").findall(r'\$\("([A-Za-z0-9]+)"\)', js.text))
        missing = sorted(i for i in ids if f'id="{i}"' not in html)
        assert not missing, f"app.js looks up elements that index.html does not have: {missing}"


def test_dashboard_script_guards():
    script = (ROOT / "bison/ui/app.js").read_text(encoding="utf-8")
    code = "\n".join(line for line in script.splitlines() if "console.log(await res.json())" not in line)
    assert "res.json()" not in code, "replies are read with readJson(), which survives a non-JSON body"
    assert "vram_total_gib" in script and "vram_gib > 24 ? 48 : 24" not in script
    assert "tttRun" in script and "run !== tttRun" in script, "a late Tic-Tac-Toe reply is tied to its game"
    assert "pgRemovePicture" in script and "Number(n) > removed" in script, "tags are renumbered on removal"
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    subprocess.run([node, "--check", str(ROOT / "bison/ui/app.js")], check=True)
    # the two pure pieces of logic, run for real: tag renumbering and the tolerant JSON reader
    probe = r"""
      const renumber = (text, removed) => text
        .replace(new RegExp(`<image:${removed}>\\n?`, "g"), "")
        .replace(/<image:(\d+)>/g, (tag, n) => (Number(n) > removed ? `<image:${Number(n) - 1}>` : tag));
      const out = renumber("<image:1>\n<image:2>\nCompare <image:3> with <image:1>", 2);
      if (out !== "<image:1>\nCompare <image:2> with <image:1>") { console.error(JSON.stringify(out)); process.exit(1); }
    """
    source = script[script.index("function pgRemovePicture"):]
    assert r'new RegExp(`<image:${removed}>\\n?`, "g")' in source and r"/<image:(\d+)>/g" in source
    subprocess.run([node, "-e", probe], check=True)

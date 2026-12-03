"""The standard-library client (bison/client.py) against the real application on a real socket, and the thin
scripts/ shims that keep the old entry points working."""
from __future__ import annotations

import importlib
import json
import ssl
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import pytest
from conftest import RESOLVED, FakeEngine, free_port, noul, png, wait_until

import bison.client as client
from bison.config import ServerConfig

ROOT = Path(__file__).resolve().parent.parent
KEY = "test-key-1"


@pytest.fixture
def live():
    """The application served by uvicorn on a loopback port, with an API key. Yields (url, engine, state)."""
    pytest.importorskip("qev.schema", reason="qev is not installed (third_party/qev/install.sh)")
    import uvicorn

    from bison.server.app import BisonServer, create_app

    port, engine = free_port(), FakeEngine()
    cfg = ServerConfig(host="127.0.0.1", port=port, mgmt_port=0, warmup=False, api_key=KEY, drain_timeout_s=2.0)
    app = create_app(cfg, lambda _cfg: (engine, RESOLVED))
    state = app.state.bison
    server = BisonServer(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", proxy_headers=False,
                                        lifespan="on", timeout_graceful_shutdown=2), state)
    thread = threading.Thread(target=server.run, name="uvicorn-under-test", daemon=True)
    thread.start()
    try:
        wait_until(lambda: server.started and (state.ready or state.error), timeout=20, what="the server to start")
        assert state.error is None, state.error_detail
        yield f"http://127.0.0.1:{port}", engine, state
    finally:
        server.handle_exit(15, None)  # what SIGTERM does
        thread.join(timeout=20)
    assert not thread.is_alive(), "the server did not stop after handle_exit"
    assert state.draining and engine.closed, "shutdown must drain, stop the worker and close the engine"


def test_decide_and_decide_batch_over_http(live, tmp_path):
    url, engine, _state = live
    out = client.decide("I was charged twice.", {"refund": noul("Is this a refund request?")}, url=url, key=KEY)
    assert set(out["answers"]) == {"refund"} and 0.0 <= out["answers"]["refund"]["noul"] <= 1.0
    assert out["model"] == "bison-1" and out["usage"]["input_tokens"] > 0

    picture = tmp_path / "shot.png"
    picture.write_bytes(png())
    item = client.image(picture)
    assert item["type"] == "image" and item["data"].startswith("data:image/png;base64,")
    with_picture = client.decide("<image:1>", {"q": noul()}, media=[item], url=url, key=KEY)
    assert with_picture["bison"]["media"]["images"] == 1
    clip = client.video([picture, picture], fps=2.0)
    assert clip == {"type": "video", "fps": 2.0, "frames": [{"data": item["data"]}] * 2}
    assert client.decide("<video:1>", {"q": noul()}, media=[clip], url=url, key=KEY)["bison"]["media"]["videos"] == 1

    requests = [{"state": "shared ticket", "questions": {"a": noul("First question?")}},
                {"state": "shared ticket", "questions": {"b": noul("Second, longer question?")}},
                {"state": "another ticket", "questions": {"a": noul("First question?")}}]
    before = len(engine.calls)
    results = client.decide_batch(requests, url=url, key=KEY)
    assert [set(r["answers"]) for r in results] == [{"a"}, {"b"}, {"a"}], "one result per request, in order"
    assert len(engine.calls) == before + 2, "the two requests that share a state share one sweep"
    assert [r["bison"]["coalesced"] for r in results] == [2, 2, 1]
    alone = client.decide("shared ticket", {"b": noul("Second, longer question?")}, url=url, key=KEY)
    assert results[1]["answers"] == alone["answers"] and results[1]["usage"] == alone["usage"]
    assert client.decide_batch([], url="http://127.0.0.1:1") == [], "an empty batch makes no call"


def test_errors_are_api_errors_with_the_servers_detail(live, monkeypatch):
    url, _engine, _state = live
    with pytest.raises(client.ApiError) as wrong_key:
        client.decide("x", {"q": noul()}, url=url, key="wrong")
    assert wrong_key.value.status == 401
    with pytest.raises(client.ApiError) as invalid:
        client.decide("x", {"q": {"type": "choice", "instructions": "?", "criteria": {}}}, url=url, key=KEY)
    assert invalid.value.status == 422
    with pytest.raises(client.ApiError) as in_batch:
        client.decide_batch([{"state": "ok", "questions": {"q": noul()}}, {"state": "bad", "questions": {}}],
                            url=url, key=KEY)
    assert in_batch.value.status == 422 and "requests" in json.dumps(in_batch.value.detail)
    # the address and key also come from the environment
    monkeypatch.setenv("BISON_URL", url + "/")
    monkeypatch.setenv("BISON_API_KEY", KEY)
    assert client.decide("x", {"q": noul()})["answers"]["q"]["type"] == "noul"


def test_the_command_line(live, tmp_path, capsys, monkeypatch):
    url, engine, _state = live
    monkeypatch.delenv("BISON_URL", raising=False)
    monkeypatch.delenv("BISON_API_KEY", raising=False)
    picture = tmp_path / "shot.png"
    picture.write_bytes(png())
    assert client.main(["--url", url, "--key", KEY, "--state", "Pay the invoice.", "--ask", "Is it paid?",
                        "--image", str(picture)]) == 0
    printed = capsys.readouterr().out
    assert "q1:" in printed and "Is it paid?" in printed and "tokens" in printed
    assert engine.calls[-1]["state"].startswith("<image:1>"), "pictures are referenced before the text"
    assert client.main(["--url", url, "--key", KEY, "--ask", "Is it so?", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["answers"]["q1"]["type"] == "noul"
    assert client.main(["--url", url, "--key", "wrong", "--ask", "Is it so?"]) == 1
    assert "HTTP 401" in capsys.readouterr().err
    assert client.main(["--url", "http://127.0.0.1:1", "--timeout", "2", "--ask", "Is it so?"]) == 1
    assert "could not reach the server" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        client.main(["--url", url])  # nothing to ask


def test_insecure_skips_certificate_checks_only_when_asked_and_only_for_https(monkeypatch):
    seen: list = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, *args):
            return b'{"results": [], "answers": {}}'

    def fake_urlopen(request, timeout=None, context=None):
        seen.append((request.full_url, timeout, context, dict(request.header_items())))
        return Reply()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client.decide("x", {"q": noul()}, url="https://10.0.0.5:8443", key="k")
    client.decide("x", {"q": noul()}, url="https://10.0.0.5:8443", key="k", insecure=True, timeout=7.0)
    client.decide("x", {"q": noul()}, url="http://10.0.0.5:8010", insecure=True)
    client.decide_batch([{"state": "x", "questions": {"q": noul()}}], url="https://10.0.0.5:8443", insecure=True)
    assert client.main(["--insecure", "--url", "https://10.0.0.5:8443", "--ask", "Is it so?", "--json"]) == 0

    assert seen[0][2] is None, "certificates are verified by default"
    for call in (seen[1], seen[3], seen[4]):
        assert isinstance(call[2], ssl.SSLContext)
        assert call[2].verify_mode == ssl.CERT_NONE and call[2].check_hostname is False
    assert seen[2][2] is None, "plain http needs no TLS context"
    assert seen[1][1] == 7.0 and seen[1][0] == "https://10.0.0.5:8443/v1/systemone"
    assert seen[3][0].endswith("/v1/systemone/batch") and seen[3][1] == 300.0
    headers = {k.lower(): v for k, v in seen[0][3].items()}
    assert headers["content-type"] == "application/json" and headers["authorization"] == "Bearer k"
    assert "authorization" not in {k.lower() for k in seen[2][3]}


def test_the_client_needs_only_the_standard_library():
    probe = ("import sys, runpy\n"
             "before = set(sys.modules)\n"
             "sys.argv = ['bison_client.py', '--help']\n"
             "try:\n"
             "    runpy.run_path('bison/client.py', run_name='__main__')\n"
             "except SystemExit as exc:\n"
             "    assert exc.code == 0, exc.code\n"
             "extra = {m.split('.')[0] for m in set(sys.modules) - before} - set(sys.stdlib_module_names)\n"
             "assert extra <= {'__main__', '<run_path>'}, sorted(extra)\n")
    done = subprocess.run([sys.executable, "-I", "-c", probe], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert "--insecure" in done.stdout and "--timeout" in done.stdout


# =========================================================================== the scripts/ shims
@pytest.mark.parametrize("shim, module", [
    ("bison_client", "bison.client"), ("bison_artifact", "bison.artifact"), ("bison_server", "bison.server.app"),
    ("bison_ui", "bison.server.app"),
])
def test_scripts_shims_are_the_package_modules(monkeypatch, shim, module):
    """`import bison_client` from scripts/ (the old layout) gives the package module itself: one implementation."""
    if shim in ("bison_server", "bison_ui"):
        pytest.importorskip("fastapi")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.delitem(sys.modules, shim, raising=False)
    loaded = importlib.import_module(shim)
    assert loaded is importlib.import_module(module)
    source = (ROOT / "scripts" / f"{shim}.py").read_text(encoding="utf-8")
    assert len(source.splitlines()) <= 15, f"scripts/{shim}.py is a shim, not a copy"


def test_the_client_script_runs_from_a_checkout(live):
    url, _engine, _state = live
    done = subprocess.run([sys.executable, "scripts/bison_client.py", "--url", url, "--key", KEY, "--state",
                           "I was charged twice.", "--ask", "Is this a refund request?"],
                          cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert "q1:" in done.stdout and "bison-1" in done.stdout


def test_legacy_ui_script_starts_the_one_server(monkeypatch):
    """scripts/bison_ui.py used to be a second server. It is now the same main() as scripts/bison_server.py."""
    pytest.importorskip("fastapi")
    from bison.server import app as app_module

    for name in ("BISON_API_KEY", "BISON_UI_PASSWORD", "BISON_ALLOW_UNAUTHENTICATED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.delitem(sys.modules, "bison_ui", raising=False)
    assert importlib.import_module("bison_ui").main is app_module.main
    argv = ["scripts/bison_ui.py", "--host", "0.0.0.0", "--port", str(free_port()), "--mgmt-port", "0"]
    probe = f"import runpy, sys; sys.argv = {argv!r}\nrunpy.run_path('scripts/bison_ui.py', run_name='__main__')\n"
    env = {k: v for k, v in __import__("os").environ.items() if not k.startswith("BISON_")}
    done = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True, timeout=120, env=env)
    assert done.returncode == 2, (done.returncode, done.stderr[-2000:])   # fail closed: a public bind, no credentials
    assert "BISON_API_KEY" in done.stderr

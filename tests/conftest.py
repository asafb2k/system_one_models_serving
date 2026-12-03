"""Shared fixtures of the CPU test suite: no GPU and no torch are needed.

The server tests run the real application (bison.server) over a fake engine that answers deterministically from the
state and the question, so a request answered alone and the same request answered inside a merged sweep can be
compared bit for bit. qev is needed for its request and response types (qev.schema, qev.prompt, qev.media, which
import pydantic only): install it with third_party/qev/install.sh, or put a checkout on PYTHONPATH.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bison.config import ResolvedModel, ServerConfig  # noqa: E402
from bison.vision_cache import VisionCache  # noqa: E402


class OutOfMemoryError(RuntimeError):
    """Named like torch.OutOfMemoryError, which is how the server recognizes one without importing torch."""


class FakeTensor:
    """Enough of a tensor for VisionCache: a size in bytes and a first dimension."""

    def __init__(self, tokens: int = 256, hidden: int = 64) -> None:
        self.shape = (tokens, hidden)

    def numel(self) -> int:
        return self.shape[0] * self.shape[1]

    def element_size(self) -> int:
        return 2


class _Info:
    def __init__(self) -> None:
        self.extra = {"weights": "fp8_mix (fake)", "multimodal": True}


class FakeEngine:
    """Stands in for StreamDecisionEngine. Answers are a pure function of (rendered state, question), token counts
    of the texts, and images go through a real VisionCache, as in the engine."""

    max_branch_tokens = 32768

    def __init__(self) -> None:
        self.info = _Info()
        self.vision_cache = VisionCache(64)
        self.calls: list[dict] = []
        self.status = {"precision": "fp8_mix", "resident_layers": 60, "n_layers": 60, "resident_gib": 20.5,
                       "streamed_gib": 0.0, "fully_resident": True, "fast_attn": True, "vram_total_gib": 44.99}
        self.closed = False
        self.delay = 0.0
        self.gate: threading.Event | None = None  # decide() waits for it when set
        self.entered = threading.Event()          # set whenever a decide() has started
        self.fail = None                          # callable(request) -> exception to raise, or None
        self.with_question_tokens = True
        self._lock = threading.Lock()

    # ---- what the server calls
    def runtime_status(self) -> dict:
        return {**self.status, "vision_cache": self.vision_cache.stats()}

    def close(self) -> None:
        self.closed = True
        self.vision_cache.clear()

    def decide(self, request, debias: int = 1, debug: bool = False, media=None):
        from qev.prompt import render_state
        from qev.schema import ChoiceAnswer, NoulAnswer, ScoreAnswer, SystemOneResponse, Usage

        text = render_state(request.state)
        record = {"state": text, "questions": list(request.questions), "media": len(media or []),
                  "handling_exception": sys.exc_info()[0] is not None,
                  "cache_entries": self.vision_cache.stats()["entries"], "thread": threading.current_thread().name}
        with self._lock:
            self.calls.append(record)
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(30), "the test never opened the gate"
        if self.delay:
            time.sleep(self.delay)
        if self.fail is not None:
            exc = self.fail(request)
            if exc is not None:
                raise exc

        media_meta = None
        soft = 0
        if media:
            keys = []
            for item in media:
                frames = item["frames"] if item["type"] == "video" else [item]
                # like the engine: the digest the server computed, else one of the pixels (the warm-up picture)
                keys += [bytes.fromhex(f["sha256"]) if f.get("sha256") else hashlib.sha256(f["image"].tobytes()).digest()
                         for f in frames]
                assert all(hasattr(f["image"], "convert") for f in frames), "the server passes decoded images"
            cached = self.vision_cache.get_many(keys)
            if cached is None:
                for key in keys:
                    self.vision_cache.put(key, FakeTensor())
            soft = 256 * len(keys)
            media_meta = {"images": sum(m["type"] == "image" for m in media),
                          "videos": sum(m["type"] == "video" for m in media), "load_s": 0.0, "soft_tokens": soft,
                          "vision_cache_hits": len(keys) if cached is not None else 0,
                          "vision_cache_misses": 0 if cached is not None else len(keys)}

        answers, tokens, diagnostics = {}, {}, {}
        for qid, q in request.questions.items():
            spec = q.model_dump()
            seed = hashlib.sha256((text + "\0" + json.dumps(spec, sort_keys=True, default=str)).encode()).digest()
            p = (seed[0] + 1) / 257.0
            if q.type == "noul":
                answers[qid] = NoulAnswer(noul=p)
            elif q.type == "choice":
                names = list(q.criteria)
                weights = [seed[i + 1] + 1 for i in range(len(names))]
                probs = [w / sum(weights) for w in weights]
                best = max(range(len(names)), key=probs.__getitem__)
                answers[qid] = ChoiceAnswer(choice=names[best], probabilities=dict(zip(names, probs)),
                                            confidence=probs[best])
            else:
                levels = list(q.criteria)
                weights = [seed[i + 1] + 1 for i in range(len(levels))]
                probs = [w / sum(weights) for w in weights]
                answers[qid] = ScoreAnswer(score=sum(i * x for i, x in enumerate(probs)),
                                           legend={str(i): lv for i, lv in enumerate(levels)},
                                           probabilities={str(i): x for i, x in enumerate(probs)},
                                           confidence=max(probs))
            tokens[qid] = 3 + len(str(spec.get("instructions") or "").split())
            diagnostics[qid] = {"slot_logits": [[p]], "allowed_token_mass": 1.0}

        prefix = 5 + len(text.split()) + soft
        meta = {"prompt_version": "fake", "fork_mode": "batched", "prefix_tokens": prefix,
                "branches": len(answers), "timing": {"render_s": 0.0, "forward_s": 0.0, "total_s": 0.0}}
        if self.with_question_tokens:
            meta["question_tokens"] = tokens
            meta["question_branches"] = {qid: 1 for qid in tokens}
        if media_meta is not None:
            meta["media"] = media_meta
        if debug:
            meta["diagnostics"] = diagnostics
        usage = Usage(input_tokens=prefix + sum(tokens.values()), output_tokens=len(answers))
        return SystemOneResponse(model="", answers=answers, usage=usage), meta


RESOLVED = ResolvedModel("/models/bison-1-fp8-mix", "/models/bison-1-fp8-mix", "bison-1-fp8-mix", "fp8_mix")
LOCAL = ("127.0.0.1", 50000)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_until(predicate, timeout: float = 5.0, what: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


def png(width: int = 8, height: int = 8, color=(200, 30, 30)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def picture(color=(200, 30, 30), size: int = 8) -> dict:
    return {"type": "image", "data": "data:image/png;base64," + b64(png(size, size, color))}


def noul(text: str = "Is it so?") -> dict:
    return {"type": "noul", "instructions": text}


class Harness:
    """The application over a FakeEngine, with a test client whose peer address is loopback by default."""

    def __init__(self, engine: FakeEngine | None = None, client=LOCAL, wait_ready: bool = True, **cfg) -> None:
        pytest.importorskip("qev.schema", reason="qev is not installed (third_party/qev/install.sh)")
        from fastapi.testclient import TestClient

        from bison.server.app import create_app

        settings = dict(host="127.0.0.1", mgmt_port=0, warmup=False, drain_timeout_s=2.0, request_timeout_s=10.0)
        settings.update(cfg)
        self.cfg = ServerConfig(**settings)
        self.engine = engine or FakeEngine()
        self.resolved = RESOLVED
        self.app = create_app(self.cfg, lambda _cfg: (self.engine, self.resolved))
        self.state = self.app.state.bison
        self.client = TestClient(self.app, client=client, raise_server_exceptions=False)
        self._wait_ready = wait_ready

    def __enter__(self) -> "Harness":
        self.client.__enter__()
        if self._wait_ready:
            wait_until(lambda: self.state.ready or self.state.error, what="the model to load")
            assert self.state.error is None, self.state.error_detail
        return self

    def __exit__(self, *exc) -> None:
        if self.engine.gate is not None:
            self.engine.gate.set()
        self.client.__exit__(*exc)

    def other_client(self, peer):
        """A client of the same running application that connects from another address."""
        from fastapi.testclient import TestClient

        return TestClient(self.app, client=peer, raise_server_exceptions=False)

    def ask(self, state="hello", questions=None, media=None, path="/v1/systemone", headers=None, **extra):
        body = {"state": state, "questions": questions or {"q": noul()}, **extra}
        if media is not None:
            body["media"] = media
        return self.client.post(path, json=body, headers=headers or {})

    def metric(self, name: str) -> float:
        """The value of one sample line of the Prometheus exposition (0.0 when it is absent)."""
        self.state.refresh_gauges()
        text = self.state.metrics.render()[0].decode()
        for line in text.splitlines():
            if line.startswith(name + " ") or line.startswith(name + "{") and line.split(" ")[0] == name:
                return float(line.rsplit(" ", 1)[1])
        return 0.0


@pytest.fixture(autouse=True)
def _pillow_limit():
    """The server sets PIL.Image.MAX_IMAGE_PIXELS for its process; tests must not leak one server's limit."""
    try:
        from PIL import Image
    except ImportError:
        yield
        return
    before = Image.MAX_IMAGE_PIXELS
    yield
    Image.MAX_IMAGE_PIXELS = before


@pytest.fixture
def harness():
    """Factory: `with harness(max_queue=2) as h: ...`"""
    return Harness

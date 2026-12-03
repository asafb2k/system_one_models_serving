"""The server's state: admission slots, the queue, the model loader and the one GPU worker thread.

Admission is a count of slots (BISON_MAX_QUEUE). A request takes a slot before its body is read, and the slot is
given back exactly once:

  * by the HTTP handler, if the request never reached the queue (bad body, validation error), or
  * by the GPU worker, when it has finished with the request: answered it, failed it, or skipped it because the
    caller had already gone.

A caller that times out or disconnects therefore does not free its slot while the GPU is still working for it, and
the server never holds more than BISON_MAX_QUEUE requests, counted by what the GPU has left to do.
"""
from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import gc
import logging
import os
import statistics
import threading
import time
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from typing import Any, Callable

from ..config import DRAIN_LIVENESS_GRACE_S, GIB, MODEL_NAME, ConfigError, ResolvedModel, ServerConfig, resolve_model
from .errors import Problem, is_oom, to_problem
from .metrics import Metrics
from .preprocess import Limits, Prepared, configure_pillow

log = logging.getLogger("bison.server")

EngineFactory = Callable[[ServerConfig], "tuple[Any, ResolvedModel]"]
LOAD_FAILED = "the model failed to load; the server log has the details"
WORKER_DIED = "the GPU worker stopped unexpectedly; the server log has the details"


@dataclass
class Outcome:
    """What the GPU worker hands back for one request."""

    response: Any  # qev.schema.SystemOneResponse, with this caller's answers and usage
    meta: dict
    queue_ms: float
    preprocess_ms: float
    gpu_ms: float
    coalesced: int  # how many requests shared the sweep (1: it ran alone)

    @property
    def vision_cache_hits(self) -> int:
        return int((self.meta.get("media") or {}).get("vision_cache_hits", 0))


class QueueItem:
    """One admitted request. It owns one admission slot from the moment it is queued until it is settled."""

    def __init__(self, state: "ServerState", prepared: Prepared, preprocess_ms: float, timeout_s: float,
                 loop: asyncio.AbstractEventLoop, debias: int = 1, debug: bool = False) -> None:
        self.state, self.prepared, self.preprocess_ms = state, prepared, preprocess_ms
        self.loop, self.debias, self.debug = loop, debias, debug
        self.enqueued_at = time.monotonic()
        self.deadline = self.enqueued_at + timeout_s
        self.cancelled = False  # the caller has gone (timeout, disconnect, a failed sibling in its batch)
        self.future: asyncio.Future = loop.create_future()
        self.future.add_done_callback(lambda f: f.cancelled() or f.exception())  # an abandoned error is not a leak
        self._lock = threading.Lock()
        self._finished = False

    def finish(self) -> bool:
        """Give the admission slot back. Idempotent; True for the call that did it."""
        with self._lock:
            if self._finished:
                return False
            self._finished = True
        self.state.release(1)
        return True

    def settle(self, result: Outcome | None = None, problem: Problem | None = None) -> bool:
        """Give the slot back and hand the outcome to the caller's event loop. The first call wins. Only a Problem
        crosses to the event loop, never the exception the engine raised."""
        if not self.finish():
            return False

        def deliver() -> None:
            if self.future.done():
                return
            if problem is not None:
                self.future.set_exception(problem)
            else:
                self.future.set_result(result)

        try:
            self.loop.call_soon_threadsafe(deliver)
        except RuntimeError:  # the loop is closed: the server is going down and nobody is waiting
            pass
        return True

    def gone(self, now: float) -> Problem | None:
        """Why this item must not run any more, or None."""
        if self.cancelled:
            return Problem(499, "the client disconnected before the request ran")
        if now > self.deadline:
            return Problem(504, "the request timed out in the queue")
        return None


class ServerState:
    def __init__(self, cfg: ServerConfig, engine_factory: EngineFactory | None = None) -> None:
        self.cfg = cfg
        self.limits = Limits.of(cfg)
        try:
            configure_pillow(self.limits)  # PIL.Image.MAX_IMAGE_PIXELS, for every decode in this process
        except ImportError:  # no Pillow: the server then refuses pictures when it tries to decode one
            pass
        self.metrics = Metrics()
        self.engine_factory: EngineFactory = engine_factory or load_engine
        self.started_wall = time.time()
        self.started_mono = time.monotonic()

        self.engine: Any = None
        self.resolved: ResolvedModel | None = None
        self.error: str | None = None         # safe to show a caller
        self.error_detail: str | None = None  # for the management port and the log
        self.ready = False
        self.warming = False
        self.draining = False
        self.drain_started: float | None = None
        self.load_s: float | None = None
        self.warmup_s: float | None = None

        self.examples: list[dict] = []
        self.recent_ms: collections.deque[float] = collections.deque(maxlen=200)
        self.requests_total = 0
        self.coalesced_total = 0

        self.max_slots = max(1, cfg.max_queue)
        self._slots = 0
        self._slots_lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()

        self._q_cond = threading.Condition()
        self._queue: collections.deque[QueueItem] = collections.deque()
        self._stop = False
        self.gpu_active_since: float | None = None

        self.cpu_pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, cfg.cpu_workers),
                                                              thread_name_prefix="bison-cpu")
        self.gpu_thread: threading.Thread | None = None
        self.loader_thread: threading.Thread | None = None
        self.mgmt_server: ThreadingHTTPServer | None = None
        self.mgmt_thread: threading.Thread | None = None

    # ------------------------------------------------------------------ admission
    def try_admit(self, n: int = 1) -> bool:
        """Take n admission slots, all or none."""
        with self._slots_lock:
            if self._slots + n > self.max_slots:
                return False
            self._slots += n
            self._idle.clear()
            self.metrics.set_gauge("bison_in_flight_requests", self._slots)
            return True

    def release(self, n: int = 1) -> None:
        with self._slots_lock:
            self._slots = max(0, self._slots - n)
            if self._slots == 0:
                self._idle.set()
            self.metrics.set_gauge("bison_in_flight_requests", self._slots)

    @property
    def in_flight(self) -> int:
        """Admitted requests that are not settled: being read, queued, or on the GPU."""
        return self._slots

    @property
    def free_slots(self) -> int:
        return max(0, self.max_slots - self._slots)

    def queue_depth(self) -> int:
        with self._q_cond:
            return len(self._queue)

    def enqueue(self, items: list[QueueItem]) -> None:
        """Queue items that each hold a slot already. Together, so the worker sees a batch whole and can coalesce it."""
        with self._q_cond:
            self._queue.extend(items)
            self.metrics.set_gauge("bison_queue_depth", len(self._queue))
            self._q_cond.notify()

    def cancel(self, item: QueueItem) -> None:
        """The caller of this item has gone. If the item is still queued it is dropped and its slot freed now; if
        the GPU worker already has it, the worker frees the slot when the sweep ends."""
        with self._q_cond:
            item.cancelled = True
            try:
                self._queue.remove(item)
            except ValueError:
                return
            self.metrics.set_gauge("bison_queue_depth", len(self._queue))
        item.finish()

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        from .mgmt import start_mgmt_server

        self.gpu_thread = threading.Thread(target=gpu_worker, args=(self,), name="bison-gpu", daemon=True)
        self.gpu_thread.start()
        self.loader_thread = threading.Thread(target=loader_worker, args=(self,), name="bison-loader", daemon=True)
        self.loader_thread.start()
        if self.cfg.mgmt_port > 0:
            self.mgmt_server, self.mgmt_thread = start_mgmt_server(self)

    def begin_drain(self, wait_s: float = 0.0) -> bool:
        """Stop taking requests. Returns whether nothing is in flight (after waiting up to wait_s). Without a wait
        this only sets flags, so the signal handler may call it."""
        if self.drain_started is None:
            self.drain_started = time.monotonic()
        self.draining = True
        if wait_s > 0:
            return self._idle.wait(timeout=wait_s)
        return self._idle.is_set()

    def wait_idle(self, timeout_s: float) -> bool:
        """Block until nothing is in flight. Blocking: call it from a thread, never from the event loop."""
        return self._idle.wait(timeout=max(0.0, timeout_s))

    def stop(self, join_s: float = 5.0) -> None:
        """Stop the worker, fail what is still queued, close the management listener and the engine."""
        with self._q_cond:
            self._stop = True
            self._q_cond.notify_all()
        if self.gpu_thread is not None:
            self.gpu_thread.join(timeout=join_s)
        self.fail_queued(Problem(503, "the server is shutting down", {"Retry-After": "5"}))
        if self.mgmt_server is not None:
            self.mgmt_server.shutdown()
            self.mgmt_server.server_close()
            self.mgmt_server = None
        self.cpu_pool.shutdown(wait=False, cancel_futures=True)
        engine, worker = self.engine, self.gpu_thread
        if engine is not None and hasattr(engine, "close") and not (worker is not None and worker.is_alive()):
            try:  # with the worker still inside a sweep the weights are in use: the process exit frees them
                engine.close()
            except Exception:
                log.exception("closing the engine failed")

    def fatal(self, message: str, detail: str) -> None:
        self.error, self.error_detail = message, detail
        self.ready = self.warming = False

    def fail_queued(self, problem: Problem) -> None:
        with self._q_cond:
            items = list(self._queue)
            self._queue.clear()
            self.metrics.set_gauge("bison_queue_depth", 0)
        for item in items:
            item.settle(problem=problem)

    def worker_dead(self) -> bool:
        thread = self.gpu_thread
        return thread is not None and not thread.is_alive() and not self._stop

    def next_batch(self) -> list[QueueItem] | None:
        """Block until there is work: the oldest live request and every queued one that shares its prefix (same
        state text and media), up to BISON_MAX_COALESCED_QUESTIONS questions. None when the worker should stop."""
        gone: list[tuple[QueueItem, Problem]] = []
        batch: list[QueueItem] = []
        with self._q_cond:
            while not self._queue and not self._stop:
                self._q_cond.wait(timeout=0.5)
            if self._stop:
                return None
            window = self.cfg.coalesce_window_ms / 1000.0
            if window > 0 and len(self._queue) == 1:
                self._q_cond.wait(timeout=window)

            now = time.monotonic()
            keep: collections.deque[QueueItem] = collections.deque()
            questions = 0
            while self._queue:
                item = self._queue.popleft()
                problem = item.gone(now)
                if problem is not None:
                    gone.append((item, problem))
                elif not batch:
                    batch.append(item)
                    questions = item.prepared.n_questions
                elif (item.prepared.prefix_key == batch[0].prepared.prefix_key and item.debias == batch[0].debias
                      and item.debug == batch[0].debug
                      and questions + item.prepared.n_questions <= self.cfg.max_coalesced_questions):
                    batch.append(item)
                    questions += item.prepared.n_questions
                else:
                    keep.append(item)
            self._queue = keep
            self.metrics.set_gauge("bison_queue_depth", len(keep))
        for item, problem in gone:
            item.settle(problem=problem)
        return batch

    # ------------------------------------------------------------------ what is being served
    def free_gpu_memory(self) -> None:
        """After an out-of-memory sweep: drop the vision cache and PyTorch's cached blocks. Call it outside the
        `except` block, where the failed sweep's tensors are no longer pinned by the traceback."""
        cache = getattr(self.engine, "vision_cache", None)
        if cache is not None and hasattr(cache, "clear"):
            cache.clear()
        gc.collect()
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def vram_stats(self) -> dict[str, float]:
        try:
            import torch

            if torch.cuda.is_available():
                alloc, resv, peak = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved(),
                                     torch.cuda.max_memory_allocated())
                self.metrics.set_gauge("bison_gpu_vram_allocated_bytes", alloc)
                self.metrics.set_gauge("bison_gpu_vram_reserved_bytes", resv)
                self.metrics.set_gauge("bison_gpu_vram_peak_bytes", peak)
                return {"allocated_gib": round(alloc / GIB, 2), "reserved_gib": round(resv / GIB, 2),
                        "peak_gib": round(peak / GIB, 2)}
        except Exception:
            pass
        return {"allocated_gib": 0.0, "reserved_gib": 0.0, "peak_gib": 0.0}

    def runtime_status(self) -> dict:
        """What the loaded engine reports about itself: precision, resident layers, fast attention, vision cache.
        Read from the engine every time; the configuration never stands in for it."""
        engine = self.engine
        if engine is None or not hasattr(engine, "runtime_status"):
            return {}
        status = dict(engine.runtime_status())
        cache = status.get("vision_cache")
        if isinstance(cache, dict):
            self.metrics.sync_vision_cache(cache)
        return status

    def unmet_requirements(self, status: dict) -> str | None:
        """BISON_REQUIRE_RESIDENT / BISON_REQUIRE_FAST_ATTN against what the engine reports."""
        if self.cfg.require_resident and not status.get("fully_resident"):
            return (f"BISON_REQUIRE_RESIDENT=1 but only {status.get('resident_layers')} of {status.get('n_layers')} "
                    f"layers are in VRAM ({status.get('streamed_gib')} GiB would be streamed from host RAM)")
        if self.cfg.require_fast_attn and not status.get("fast_attn"):
            return "BISON_REQUIRE_FAST_ATTN=1 but the Triton attention kernels are not in use"
        return None

    def refresh_gauges(self) -> None:
        self.metrics.set_gauge("bison_model_ready", 1 if (self.ready and not self.draining and not self.error) else 0)
        thread = self.gpu_thread
        self.metrics.set_gauge("bison_gpu_worker_alive", 1 if (thread is not None and thread.is_alive()) else 0)
        self.metrics.set_gauge("bison_in_flight_requests", self._slots)
        self.vram_stats()
        self.runtime_status()

    def watchdog_age_s(self) -> float:
        since = self.gpu_active_since
        return 0.0 if since is None else max(0.0, time.monotonic() - since)

    def liveness_payload(self, detail: bool = True) -> tuple[int, dict]:
        """200 while the process can still do its job. 500 (restart me) when the model failed to load, the GPU
        worker died, a sweep hangs, or a drain has lasted longer than a drain may."""
        up = round(time.monotonic() - self.started_mono, 1)
        if self.error is not None:
            return 500, {"status": "error", "error": (self.error_detail if detail else None) or self.error,
                         "uptime_s": up}
        if self.worker_dead():
            return 500, {"status": "error", "error": WORKER_DIED, "uptime_s": up}
        age = self.watchdog_age_s()
        if age > self.cfg.watchdog_s:
            return 500, {"status": "hung", "watchdog_age_s": round(age, 1), "limit_s": self.cfg.watchdog_s}
        if self.drain_started is not None:
            draining_s = time.monotonic() - self.drain_started
            limit = self.cfg.drain_timeout_s + DRAIN_LIVENESS_GRACE_S
            if draining_s > limit:
                return 500, {"status": "drain_expired", "draining_s": round(draining_s, 1), "limit_s": limit,
                             "in_flight": self.in_flight}
        return 200, {"status": "alive", "uptime_s": up, "watchdog_age_s": round(age, 1)}

    def readiness_payload(self, detail: bool = True) -> tuple[int, dict]:
        if self.draining:
            return 503, {"status": "draining", "model": MODEL_NAME, "in_flight": self.in_flight}
        if self.error is not None:
            return 503, {"status": "error", "model": MODEL_NAME,
                         "error": (self.error_detail if detail else None) or self.error}
        if self.worker_dead():
            return 503, {"status": "error", "model": MODEL_NAME, "error": WORKER_DIED}
        if not self.ready or self.engine is None:
            return 503, {"status": "warming" if self.warming else "loading", "model": MODEL_NAME,
                         "waited_s": round(time.time() - self.started_wall, 1)}
        status = self.runtime_status()
        unmet = self.unmet_requirements(status)
        if unmet is not None:
            return 503, {"status": "degraded", "model": MODEL_NAME, "error": unmet}
        vram = self.vram_stats()
        return 200, {"status": "ready", "model": MODEL_NAME, **self._serving(status),
                     "vram_gib": vram["allocated_gib"], "vram_peak_gib": vram["peak_gib"]}

    def _serving(self, status: dict) -> dict:
        extra = self.engine.info.extra
        return {
            "weights": extra.get("weights", "unknown"),
            "precision": status.get("precision") or (self.resolved.precision if self.resolved else None),
            "artifact_id": self.resolved.artifact_id if self.resolved else "",
            "resident_layers": status.get("resident_layers"),
            "n_layers": status.get("n_layers"),
            "resident_gib": status.get("resident_gib"),
            "streamed_gib": status.get("streamed_gib"),
            "fully_resident": status.get("fully_resident"),
            "fast_attn": status.get("fast_attn"),
            "vram_total_gib": status.get("vram_total_gib"),
            "vision_cache": status.get("vision_cache"),
        }

    def info_payload(self) -> dict:
        cfg = self.cfg
        out: dict[str, Any] = {
            "ready": self.ready and self.engine is not None and not self.draining and not self.error,
            "warming": self.warming,
            "draining": self.draining,
            "error": self.error,
            "waited_s": round(time.time() - self.started_wall, 1),
            "key_required": cfg.has_credentials,
            "auth_mode": cfg.auth_mode,
            "mgmt_on_api_port": cfg.expose_mgmt_on_api_port,
            "max_queue": cfg.max_queue,
            "max_body_mb": cfg.max_body >> 20,
            "max_questions": cfg.max_questions,
            "max_images": cfg.max_images,
            "max_video_frames": cfg.max_video_frames,
            "max_image_pixels": cfg.max_image_pixels,
            "max_batch_items": cfg.max_batch_items,
            "queue_depth": self.queue_depth(),
            "in_flight": self.in_flight,
            "requests_total": self.requests_total,
            "coalesced_total": self.coalesced_total,
            "p50_ms": round(statistics.median(self.recent_ms), 1) if self.recent_ms else None,
        }
        if self.engine is not None:
            status = self.runtime_status()
            vram = self.vram_stats()
            out.update(self._serving(status))
            out.update(
                exact=out["precision"] == "bf16",
                load_s=round(self.load_s, 1) if self.load_s is not None else None,
                warmup_s=round(self.warmup_s, 2) if self.warmup_s is not None else None,
                vram_gib=round(vram["allocated_gib"], 1),
                vram_peak_gib=round(vram["peak_gib"], 1),
                max_tokens=getattr(self.engine, "max_branch_tokens", None),
                images=bool(self.engine.info.extra.get("multimodal")),
            )
        return out


# --------------------------------------------------------------------------- loading
def load_engine(cfg: ServerConfig) -> tuple[Any, ResolvedModel]:
    """The engine over the weights the configuration selects. Raises ConfigError when they are not there."""
    found = resolve_model(cfg)
    log.info("loading bison-1: model_path=%s quant_dir=%s artifact=%s precision=%s", found.model_path,
             found.quant_dir, found.artifact_id, found.precision)
    from ..engine import StreamDecisionEngine

    engine = StreamDecisionEngine(found.model_path, quant_dir=found.quant_dir, allow_local_paths=False,
                                  vision_cache_mib=cfg.vision_cache_mib)
    return engine, found


def run_warmup(state: ServerState) -> None:
    """One text request and one picture request before /readyz turns 200: cuBLAS, the CUDA kernels and the Triton
    variants are compiled and their plans chosen, so the first real request is not the slow one."""
    from qev.schema import SystemOneRequest

    engine = state.engine
    t0 = time.monotonic()
    state.warming = True
    log.info("running the warm-up requests")
    engine.decide(SystemOneRequest(
        state="Warmup check: customer reported a duplicate charge on their credit card statement.",
        questions={"refund": {"type": "noul", "instructions": "Is the customer asking about a billing issue?"}}))
    if engine.info.extra.get("multimodal"):
        from PIL import Image

        engine.decide(SystemOneRequest(state={"picture": "<image:1>"},
                                       questions={"ok": {"type": "noul", "instructions": "Is the image blank?"}}),
                      media=[{"type": "image", "image": Image.new("RGB", (256, 256), (220, 220, 220))}])
    cache = getattr(engine, "vision_cache", None)
    if cache is not None and hasattr(cache, "reset"):
        cache.reset()  # the warm-up picture is not traffic
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass
    state.warmup_s = time.monotonic() - t0
    state.warming = False
    log.info("warm-up done in %.2fs", state.warmup_s)


def loader_worker(state: ServerState) -> None:
    try:
        t0 = time.monotonic()
        state.engine, state.resolved = state.engine_factory(state.cfg)
        state.load_s = time.monotonic() - t0
        status = state.runtime_status()
        served, expected = status.get("precision"), state.resolved.precision
        if served and expected and served != expected:
            raise ConfigError(f"{state.resolved.artifact_id} is described as {expected!r} but the engine loaded "
                              f"{served!r} weights")
        log.info("model loaded in %.1fs: %s", state.load_s, {k: v for k, v in status.items() if k != "vision_cache"})
        if state.cfg.warmup:
            run_warmup(state)
        unmet = state.unmet_requirements(state.runtime_status())  # after the warm-up: it compiles the kernels
        if unmet is not None:
            raise ConfigError(unmet)
        state.ready = True
        state.refresh_gauges()
        log.info("server READY (load=%.1fs, warmup=%.2fs)", state.load_s, state.warmup_s or 0.0)
    except BaseException as exc:
        log.exception("fatal error loading bison-1")
        public = str(exc) if isinstance(exc, ConfigError) else LOAD_FAILED
        state.fatal(public, f"{type(exc).__name__}: {exc}")
        if state.cfg.exit_on_load_error:
            log.error("BISON_EXIT_ON_LOAD_ERROR=1: exiting so the orchestrator restarts the container")
            os._exit(1)


# --------------------------------------------------------------------------- the GPU worker
def _decide(state: ServerState, request: Any, media: list[dict], debias: int, debug: bool) -> tuple[Any, dict]:
    """engine.decide(), tried once more after an out-of-memory error with the caches freed. The retry happens
    after the `except` block has ended: inside it the traceback still holds the failed sweep's tensors."""
    try:
        return state.engine.decide(request, debias=debias, debug=debug, media=media)
    except Exception as exc:
        if not is_oom(exc):
            raise
    state.metrics.inc_oom()
    log.warning("out of GPU memory; freed the caches and retrying the request once")
    state.free_gpu_memory()
    return state.engine.decide(request, debias=debias, debug=debug, media=media)


def _account(state: ServerState, response: Any, meta: dict, gpu_s: float) -> None:
    prefix = int(meta.get("prefix_tokens", 0))
    per_question = meta.get("question_tokens")
    suffix = (sum(per_question.values()) if per_question
              else max(0, int(getattr(getattr(response, "usage", None), "input_tokens", 0)) - prefix))
    state.metrics.observe_stage("decoder_forward", gpu_s)
    state.metrics.inc_tokens("prefix", prefix)
    state.metrics.inc_tokens("suffix", suffix)
    state.metrics.inc_tokens("vision_soft", int((meta.get("media") or {}).get("soft_tokens", 0)))
    state.runtime_status()  # brings the vision cache metrics up to the engine cache's counters


def _run_solo(state: ServerState, item: QueueItem) -> None:
    now = time.monotonic()
    problem = item.gone(now)
    if problem is not None:
        item.settle(problem=problem)
        return
    queue_s = max(0.0, now - item.enqueued_at)
    state.metrics.observe_stage("queue_wait", queue_s)
    state.gpu_active_since = now
    problem = None
    try:
        response, meta = _decide(state, item.prepared.request, item.prepared.media, item.debias, item.debug)
    except Exception as exc:
        problem = to_problem(exc, "decide")  # built here: the exception itself stays in this thread
    finally:
        state.gpu_active_since = None
    if problem is not None:
        if problem.oom:
            state.metrics.inc_oom()
            state.free_gpu_memory()
        item.settle(problem=problem)
        return
    gpu_s = time.monotonic() - now
    _account(state, response, meta, gpu_s)
    item.settle(Outcome(response, meta, round(queue_s * 1000.0, 1), item.preprocess_ms, round(gpu_s * 1000.0, 1), 1))


def _own_share(response: Any, meta: dict, pairs: list[tuple[str, str]]) -> tuple[Any, dict]:
    """One caller's part of a merged sweep: its answers under its own question ids, its usage (the shared prefix
    plus its own question tokens, as if it had been sent alone) and its own diagnostics."""
    tokens = meta["question_tokens"]
    prefix = int(meta["prefix_tokens"])
    usage = response.usage.model_copy(update={"input_tokens": prefix + sum(tokens[key] for _, key in pairs),
                                              "output_tokens": len(pairs)})
    own = response.model_copy(update={"answers": {qid: response.answers[key] for qid, key in pairs}, "usage": usage})
    shared = ("diagnostics", "question_tokens", "question_branches", "branches")
    own_meta = {k: v for k, v in meta.items() if k not in shared}
    own_meta["question_tokens"] = {qid: tokens[key] for qid, key in pairs}
    counts = meta.get("question_branches")
    if counts is not None:
        own_meta["branches"] = sum(counts[key] for _, key in pairs)
    if "diagnostics" in meta:
        own_meta["diagnostics"] = {qid: meta["diagnostics"][key] for qid, key in pairs if key in meta["diagnostics"]}
    return own, own_meta


def _run_coalesced(state: ServerState, batch: list[QueueItem]) -> list[QueueItem]:
    """Answer several requests that share a prefix in one sweep. Returns the items that still have to run alone:
    all of them when the merged sweep failed for any reason, so one caller's request never fails another's."""
    from qev.schema import SystemOneRequest

    now = time.monotonic()
    live = []
    for item in batch:
        problem = item.gone(now)
        if problem is not None:
            item.settle(problem=problem)
        else:
            live.append(item)
    if len(live) < 2:
        return live

    head = live[0]
    merged: dict[str, Any] = {}
    owners: list[tuple[QueueItem, list[tuple[str, str]]]] = []
    for idx, item in enumerate(live):
        pairs = []
        for qid, question in item.prepared.request.questions.items():
            key = f"c{idx}__{qid}"  # question ids never reach the prompt, so the answers do not depend on them
            merged[key] = question
            pairs.append((qid, key))
        owners.append((item, pairs))

    state.gpu_active_since = now
    failure, oom = None, False
    try:
        request = SystemOneRequest(state=head.prepared.request.state, questions=merged)
        response, meta = state.engine.decide(request, debias=head.debias, debug=head.debug, media=head.prepared.media)
        shares = [_own_share(response, meta, pairs) for _, pairs in owners]
    except Exception as exc:
        failure, oom = f"{type(exc).__name__}: {exc}", is_oom(exc)
    finally:
        state.gpu_active_since = None
    if failure is not None:
        if oom:
            state.metrics.inc_oom()
            state.free_gpu_memory()
        log.warning("the merged sweep of %d requests failed (%s); running them one by one", len(live), failure)
        return live

    gpu_s = time.monotonic() - now
    _account(state, response, meta, gpu_s)
    state.metrics.inc_coalesced(len(live))
    state.coalesced_total += len(live)
    for (item, _), (own, own_meta) in zip(owners, shares):
        queue_s = max(0.0, now - item.enqueued_at)
        state.metrics.observe_stage("queue_wait", queue_s)
        item.settle(Outcome(own, own_meta, round(queue_s * 1000.0, 1), item.preprocess_ms,
                            round(gpu_s * 1000.0, 1), len(live)))
    return []


def run_batch(state: ServerState, batch: list[QueueItem]) -> None:
    """Answer a batch and settle every item of it, whatever happens."""
    try:
        for item in (_run_coalesced(state, batch) if len(batch) > 1 else batch):
            _run_solo(state, item)
    except Exception as exc:  # a bug in the bookkeeping around a sweep: fail this batch, keep serving
        problem = to_problem(exc, "GPU worker")
        for item in batch:
            item.settle(problem=problem)  # a no-op for the items that were settled before the failure
    except BaseException:
        for item in batch:
            item.settle(problem=Problem(503, WORKER_DIED, {"Retry-After": "10"}))
        raise
    finally:
        state.gpu_active_since = None


def gpu_worker(state: ServerState) -> None:
    """The one thread that runs sweeps. If it ever ends without being asked to, the failure is recorded: /healthz
    turns 500, every queued request is failed and new ones are refused, instead of waiting for a dead thread."""
    try:
        while True:
            batch = state.next_batch()
            if batch is None:
                return
            if batch:
                run_batch(state, batch)
    except BaseException as exc:
        log.critical("the GPU worker died", exc_info=True)
        state.fatal(WORKER_DIED, f"GPU worker: {type(exc).__name__}: {exc}")
        state.fail_queued(Problem(503, WORKER_DIED, {"Retry-After": "10"}))

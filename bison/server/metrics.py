"""Prometheus metrics of the server: `prometheus_client` when it is installed, a small text emitter otherwise."""
from __future__ import annotations

import collections
import threading

try:
    import prometheus_client as _prom
except ImportError:
    _prom = None

DURATION_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
GAUGES = {
    "bison_queue_depth": "Queued inference items",
    "bison_in_flight_requests": "Admitted requests the GPU worker has not finished with",
    "bison_model_ready": "1 when loaded and warmed up",
    "bison_vision_cache_bytes": "Vision cache VRAM bytes",
    "bison_vision_cache_entries": "Vision cache entries",
    "bison_vision_cache_hit_ratio": "Vision cache hits / lookups since start",
    "bison_gpu_vram_allocated_bytes": "Allocated VRAM",
    "bison_gpu_vram_reserved_bytes": "Reserved VRAM",
    "bison_gpu_vram_peak_bytes": "Peak allocated VRAM",
    "bison_gpu_worker_alive": "1 while the GPU worker thread runs",
}

_Key = tuple[str, tuple[tuple[str, str], ...]]


class _FallbackMetrics:
    """Thread-safe zero-dependency Prometheus 0.0.4 text emitter when `prometheus_client` is absent."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[_Key, float] = collections.defaultdict(float)
        self.gauges: dict[str, float] = {}
        self.hist_counts: dict[_Key, list[int]] = {}
        self.hist_sums: dict[_Key, float] = collections.defaultdict(float)
        self.hist_totals: dict[_Key, int] = collections.defaultdict(int)

    def inc(self, name: str, labels: dict[str, str] | None = None, amount: float = 1.0) -> None:
        key = (name, tuple(sorted((labels or {}).items())))
        with self._lock:
            self.counters[key] += amount

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self.gauges[name] = float(value)

    def observe(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        key = (name, tuple(sorted((labels or {}).items())))
        with self._lock:
            buckets = self.hist_counts.get(key)
            if buckets is None:
                buckets = [0] * len(DURATION_BUCKETS)
                self.hist_counts[key] = buckets
            for i, b in enumerate(DURATION_BUCKETS):
                if value <= b:
                    buckets[i] += 1
            self.hist_sums[key] += value
            self.hist_totals[key] += 1

    @staticmethod
    def _fmt_labels(items: tuple[tuple[str, str], ...], extra: tuple[str, str] | None = None) -> str:
        all_items = list(items) + ([extra] if extra else [])
        if not all_items:
            return ""
        return "{" + ",".join(f'{k}="{v}"' for k, v in all_items) + "}"

    def render(self) -> tuple[bytes, str]:
        lines: list[str] = []
        with self._lock:
            seen_types: set[str] = set()
            for (name, labels), val in sorted(self.counters.items()):
                if name not in seen_types:
                    lines.append(f"# TYPE {name} counter")
                    seen_types.add(name)
                lines.append(f"{name}{self._fmt_labels(labels)} {val}")
            for name, val in sorted(self.gauges.items()):
                lines.append(f"# TYPE {name} gauge")
                lines.append(f"{name} {val}")
            for (name, labels), buckets in sorted(self.hist_counts.items()):
                if name not in seen_types:
                    lines.append(f"# TYPE {name} histogram")
                    seen_types.add(name)
                for b, cnt in zip(DURATION_BUCKETS, buckets):
                    lines.append(f"{name}_bucket{self._fmt_labels(labels, ('le', str(b)))} {cnt}")
                total = self.hist_totals[(name, labels)]
                lines.append(f"{name}_bucket{self._fmt_labels(labels, ('le', '+Inf'))} {total}")
                lines.append(f"{name}_sum{self._fmt_labels(labels)} {self.hist_sums[(name, labels)]:.6f}")
                lines.append(f"{name}_count{self._fmt_labels(labels)} {total}")
        return ("\n".join(lines) + "\n").encode("utf-8"), "text/plain; version=0.0.4; charset=utf-8"


class Metrics:
    """One facade over both emitters. Every instance has its own registry, so several apps can live in a process."""

    def __init__(self, force_fallback: bool = False) -> None:
        self._fb = _FallbackMetrics() if (_prom is None or force_fallback) else None
        self._vc_lock = threading.Lock()
        self._vc_seen = {"hit": 0, "miss": 0}
        if self._fb is None:
            reg = self._reg = _prom.CollectorRegistry()
            self._req_total = _prom.Counter("bison_requests_total", "Total HTTP requests", ["endpoint", "status"],
                                            registry=reg)
            self._req_dur = _prom.Histogram("bison_request_duration_seconds", "End-to-end request duration",
                                            ["endpoint"], buckets=DURATION_BUCKETS, registry=reg)
            self._stage_dur = _prom.Histogram("bison_stage_duration_seconds", "Per-stage latency", ["stage"],
                                              buckets=DURATION_BUCKETS, registry=reg)
            self._tokens = _prom.Counter("bison_tokens_processed_total", "Processed tokens", ["kind"], registry=reg)
            self._vcache_req = _prom.Counter("bison_vision_cache_requests_total",
                                             "Images served from (hit) or encoded past (miss) the vision cache",
                                             ["result"], registry=reg)
            self._coalesced = _prom.Counter("bison_prefix_coalesced_requests_total",
                                            "Requests coalesced into a shared-prefix sweep", registry=reg)
            self._ooms = _prom.Counter("bison_oom_errors_total", "CUDA OOM errors", registry=reg)
            self._gauges = {name: _prom.Gauge(name, text, registry=reg) for name, text in GAUGES.items()}

    def inc_request(self, endpoint: str, status: int) -> None:
        if self._fb is not None:
            self._fb.inc("bison_requests_total", {"endpoint": endpoint, "status": str(status)})
        else:
            self._req_total.labels(endpoint=endpoint, status=str(status)).inc()

    def observe_request(self, endpoint: str, seconds: float) -> None:
        if self._fb is not None:
            self._fb.observe("bison_request_duration_seconds", seconds, {"endpoint": endpoint})
        else:
            self._req_dur.labels(endpoint=endpoint).observe(seconds)

    def observe_stage(self, stage: str, seconds: float) -> None:
        if self._fb is not None:
            self._fb.observe("bison_stage_duration_seconds", seconds, {"stage": stage})
        else:
            self._stage_dur.labels(stage=stage).observe(seconds)

    def inc_tokens(self, kind: str, count: int) -> None:
        if count <= 0:
            return
        if self._fb is not None:
            self._fb.inc("bison_tokens_processed_total", {"kind": kind}, count)
        else:
            self._tokens.labels(kind=kind).inc(count)

    def inc_coalesced(self, count: int = 1) -> None:
        if count <= 0:
            return
        if self._fb is not None:
            self._fb.inc("bison_prefix_coalesced_requests_total", amount=count)
        else:
            self._coalesced.inc(count)

    def inc_oom(self) -> None:
        if self._fb is not None:
            self._fb.inc("bison_oom_errors_total")
        else:
            self._ooms.inc()

    def set_gauge(self, name: str, value: float) -> None:
        if self._fb is not None:
            self._fb.set_gauge(name, value)
        elif name in self._gauges:
            self._gauges[name].set(value)

    def sync_vision_cache(self, stats: dict) -> None:
        """Bring the vision cache metrics up to the engine cache's own counters (VisionCache.stats()). The server
        keeps no count of its own: the counters advance by what the cache counted since the last sync."""
        with self._vc_lock:
            for result, key in (("hit", "hits"), ("miss", "misses")):
                current = int(stats.get(key, 0))
                if current < self._vc_seen[result]:  # the cache's counters were reset (after warm-up)
                    self._vc_seen[result] = 0
                delta = current - self._vc_seen[result]
                if delta > 0:
                    self._vc_seen[result] += delta
                    if self._fb is not None:
                        self._fb.inc("bison_vision_cache_requests_total", {"result": result}, delta)
                    else:
                        self._vcache_req.labels(result=result).inc(delta)
        self.set_gauge("bison_vision_cache_bytes", stats.get("bytes", 0))
        self.set_gauge("bison_vision_cache_entries", stats.get("entries", 0))
        self.set_gauge("bison_vision_cache_hit_ratio", stats.get("hit_rate", 0.0))

    def render(self) -> tuple[bytes, str]:
        if self._fb is not None:
            return self._fb.render()
        return _prom.generate_latest(self._reg), _prom.CONTENT_TYPE_LATEST

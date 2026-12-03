"""VisionCache: the soft tokens of images the engine has already encoded, kept on the GPU.

The one cache of the process: the engine fills and reads it, and the server reports these numbers (its metrics, the
`vision_cache` block of /readyz and /api/info) instead of keeping a count of its own. No torch import: a value is
anything with `numel()`, `element_size()` and `shape`.
"""
from __future__ import annotations

import threading
from collections import OrderedDict

MIB = 2**20


class VisionCache:
    """Bounded LRU cache of vision-tower soft tokens, keyed by image SHA-256. `max_mib` 0 turns it off."""

    def __init__(self, max_mib: int):
        self.max_bytes = max(0, int(max_mib)) * MIB
        self._store: OrderedDict[bytes, tuple[object, int]] = OrderedDict()
        self.used_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._lock = threading.Lock()

    @staticmethod
    def _nbytes(tensor) -> int:
        return tensor.numel() * tensor.element_size()

    def get(self, key: bytes):
        """(soft tokens, number of them) or None. Counts a hit or a miss unless the cache is off."""
        if self.max_bytes <= 0:
            return None
        with self._lock:
            val = self._store.get(key)
            if val is None:
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return val

    def get_many(self, keys: list[bytes]) -> list | None:
        """Every key's entry, or None unless all are cached: a request either skips the vision tower for all of
        its images or encodes all of them. Counts one hit per image served and one miss per image left to
        encode, so hits and misses add up to images, not to lookups."""
        if self.max_bytes <= 0 or not keys:
            return None
        with self._lock:
            vals = [self._store.get(k) for k in keys]
            if any(v is None for v in vals):
                self.misses += len(keys)
                return None
            for k in keys:
                self._store.move_to_end(k)
            self.hits += len(keys)
            return vals

    def put(self, key: bytes, tensor) -> None:
        if self.max_bytes <= 0:
            return
        nbytes = self._nbytes(tensor)
        if nbytes > self.max_bytes:
            return
        with self._lock:
            if key in self._store:
                old, _ = self._store.pop(key)
                self.used_bytes -= self._nbytes(old)
            while self.used_bytes + nbytes > self.max_bytes and self._store:
                _, (evicted, _) = self._store.popitem(last=False)
                self.used_bytes -= self._nbytes(evicted)
                self.evictions += 1
            self._store[key] = (tensor, int(tensor.shape[0]))
            self.used_bytes += nbytes

    def clear(self) -> None:
        """Drop every entry (the counters stay: they describe the process, not the current contents)."""
        with self._lock:
            self._store.clear()
            self.used_bytes = 0

    def reset(self) -> None:
        """Drop every entry and zero the counters, as the server does after its warm-up requests."""
        with self._lock:
            self._store.clear()
            self.used_bytes = 0
            self.hits = self.misses = self.evictions = 0

    def stats(self) -> dict:
        """Counters and sizes. `hit_rate` is hits / lookups and 0.0 before the first lookup, never NaN."""
        with self._lock:
            lookups = self.hits + self.misses
            return {
                "enabled": self.max_bytes > 0,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": (self.hits / lookups) if lookups else 0.0,
                "evictions": self.evictions,
                "entries": len(self._store),
                "bytes": self.used_bytes,
                "max_bytes": self.max_bytes,
            }

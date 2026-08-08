"""Memory-aware cache for loaders called inside the V3 all-in-one nodes.

Ordinary Comfy graphs cache Loader node outputs. The consolidated H3 nodes call
those loaders from Python, so without this layer every seed change reconstructs
tens of gigabytes of modules. Keep at most one release per component kind and
only retain DiT/Qwen when the worker has enough host RAM.
"""
from __future__ import annotations

import gc
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .h3_settings import (
    ALL_IN_ONE_HEAVY_CACHE_MIN_RAM,
    OPT_ALL_IN_ONE_COMPONENT_CACHE,
)

LOGGER = logging.getLogger(__name__)


def _read_limit(path: str) -> int | None:
    try:
        raw = Path(path).read_text(encoding="utf-8").strip()
        if raw and raw != "max":
            value = int(raw)
            return value if value > 0 else None
    except (OSError, TypeError, ValueError):
        pass
    return None


def host_memory_limit() -> int | None:
    """Return the cgroup limit when present, otherwise physical RAM."""
    for path in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        value = _read_limit(path)
        if value is not None and value < (1 << 60):
            return value
    try:
        import os

        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _offload_wrapper(value: Any) -> None:
    handle = value.get("handle") if isinstance(value, dict) else None
    for candidate in (handle, value):
        if candidate is None:
            continue
        offload = getattr(candidate, "offload_after_inference", None) or getattr(
            candidate, "offload", None
        )
        if callable(offload):
            try:
                offload()
            except Exception as exc:
                LOGGER.warning("component cache eviction offload failed: %s", exc)
            break


@dataclass
class _Entry:
    key: str
    value: Any


class AllInOneComponentCache:
    """One-entry-per-kind cache with a host-memory admission gate."""

    def __init__(self, *, memory_limit: int | None = None) -> None:
        self.memory_limit = (
            host_memory_limit() if memory_limit is None else int(memory_limit)
        )
        self._entries: dict[str, _Entry] = {}
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def _admit(self, kind: str) -> bool:
        if not OPT_ALL_IN_ONE_COMPONENT_CACHE:
            return False
        if kind == "vae":
            return True
        return self.memory_limit is None or self.memory_limit >= int(
            ALL_IN_ONE_HEAVY_CACHE_MIN_RAM
        )

    def get_or_load(
        self, kind: str, key: str, loader: Callable[[], Any]
    ) -> tuple[Any, bool]:
        kind = str(kind)
        key = str(key)
        with self._lock:
            entry = self._entries.get(kind)
            if entry is not None and entry.key == key:
                self._hits += 1
                LOGGER.info(
                    "all-in-one component cache HIT kind=%s key=%s",
                    kind,
                    key[:80],
                )
                return entry.value, True
            self._misses += 1
            if entry is not None:
                self._entries.pop(kind, None)
                _offload_wrapper(entry.value)
                del entry
                gc.collect()

            value = loader()
            if self._admit(kind):
                self._entries[kind] = _Entry(key=key, value=value)
                LOGGER.info(
                    "all-in-one component cache PUT kind=%s key=%s host_limit_gib=%s",
                    kind,
                    key[:80],
                    None
                    if self.memory_limit is None
                    else round(self.memory_limit / 2**30, 2),
                )
            return value, False

    def clear(self) -> None:
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
        for entry in entries:
            _offload_wrapper(entry.value)
        gc.collect()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "entries": sorted(self._entries),
                "hits": self._hits,
                "misses": self._misses,
                "host_limit": self.memory_limit,
            }


_CACHE: AllInOneComponentCache | None = None
_CACHE_LOCK = threading.RLock()


def get_component_cache() -> AllInOneComponentCache:
    global _CACHE
    with _CACHE_LOCK:
        if _CACHE is None:
            _CACHE = AllInOneComponentCache()
        return _CACHE


__all__ = ["AllInOneComponentCache", "get_component_cache", "host_memory_limit"]

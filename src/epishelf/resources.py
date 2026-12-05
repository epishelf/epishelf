"""Process-local idle LRUs; acquisition never waits for resource capacity."""

from __future__ import annotations

import logging
import os
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Generator, Hashable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Generic, TypeVar

if TYPE_CHECKING:
    from types import TracebackType
    from typing import TypeAlias

    _Pooled: TypeAlias = Any  # a pooled value; its type is fixed by the pool's kind, at run time

_T = TypeVar("_T")

_LOGGER = logging.getLogger(__name__)


def _close_discarded(close: Callable[[], object]) -> bool:
    try:
        close()
    except BaseException:
        _LOGGER.warning("Failed to close discarded resource", exc_info=True)
        return False
    return True


@dataclass(frozen=True)
class ResourceLimits:
    """Idle retention ceilings, not RSS limits. Configure separately in spawn workers."""

    decoders: int = 8
    arrow_bytes: int = 64 << 20
    parquet_footers: int = 256
    shard_indices: int = 1024
    shard_descriptors: int = 16

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not isinstance(value, int) or isinstance(value, bool) or value < (0 if name == "arrow_bytes" else 1):
                raise ValueError(f"Invalid resource limit: {name}={value!r}")


class _Owner:
    retired = False


def owner_for(instance: object) -> _Owner:
    owner = _Owner()
    weakref.finalize(instance, setattr, owner, "retired", True)
    return owner


@dataclass(eq=False)
class _Entry(Generic[_T]):
    owner: _Owner
    key: Hashable
    limit: float  # inf: no per-owner limit
    value: _T | None = None
    size: int = 0
    released: bool = False
    retired: bool = False
    cleanup: Callable[[], object] | None = None


class _Lease(Generic[_T]):
    def __init__(self, pool: _Pool, entry: _Entry[_T]) -> None:
        self.pool, self.entry = pool, entry
        weakref.finalize(self, setattr, entry, "retired", True)

    def __enter__(self) -> _T:
        # _Pool.lease sets the value (create() may itself return None) before the lease is returned
        return self.entry.value  # ty: ignore[invalid-explicit-return]  # None also means unset; the pool tracks which

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> None:
        self.release(failed=exc_type is not None)

    def release(self, failed: bool = False) -> None:
        pool, entry = self.pool, self.entry
        if pool.pid != os.getpid():
            return
        with pool.section(lambda: self.release(failed)) as outer:
            if not outer or entry.released:
                return
            entry.released = True
        if entry.cleanup is not None:
            failed |= not _close_discarded(entry.cleanup)
            entry.cleanup = None
        with pool.section():
            pool.active.pop(entry, None)
            closing: list[_Entry[_Pooled] | None]
            if failed or entry.owner.retired or entry.value is None or entry.size > min(entry.limit, pool.limit):
                closing = [entry]
            else:
                closing = [pool.idle.pop((entry.owner, entry.key), None)]
                pool.idle[entry.owner, entry.key] = entry
        pool.trim(closing)


class _Pool:
    owner: int | None  # the thread inside `section`
    pending: list[Callable[[], object]]
    idle: OrderedDict[tuple[_Owner, Hashable], _Entry[_Pooled]]
    active: dict[_Entry[_Pooled], _Entry[_Pooled]]
    snapshot: tuple[tuple[_Entry[_Pooled], ...], tuple[_Entry[_Pooled], ...], int, int]

    def __init__(
        self,
        limit: int,
        close: Callable[[_Pooled], object] = lambda value: None,
        size: Callable[[_Pooled], int] = lambda value: 1,
    ) -> None:
        self.pid, self.limit, self.close, self.size = os.getpid(), limit, close, size
        self.lock, self.owner, self.pending = threading.RLock(), None, []
        self.idle, self.active, self.snapshot = OrderedDict(), {}, ((), (), 0, 0)
        self.opens = self.evictions = self.version = 0

    @contextmanager
    def section(self, deferred: Callable[[], object] | None = None) -> Generator[bool]:
        pending = []
        try:
            with self.lock:
                if self.owner == threading.get_ident():
                    if deferred is not None:
                        self.pending.append(deferred)
                    yield False
                    return
                self.owner = threading.get_ident()
                try:
                    yield True
                    # Values and sizes are fixed before admission; publish both collections together.
                    self.snapshot = tuple(self.idle.values()), tuple(self.active), self.opens, self.evictions
                finally:
                    pending, self.pending = self.pending, []
                    self.owner = None
        finally:
            for operation in pending:
                operation()  # Deferred mutations and all closes run after unlocking.

    def admit(self, entry: _Entry[_Pooled], opened: bool) -> None:
        with self.section(lambda: self.admit(entry, opened)) as outer:
            if outer and not entry.released:
                self.active[entry] = entry
                self.opens += opened

    def trim(
        self, closing: list[_Entry[_Pooled] | None] | None = None, limit: int | None = None, version: int = 0
    ) -> None:
        closing = [] if closing is None else closing
        with self.section(lambda: self.trim(closing, limit, version)) as outer:
            if not outer:
                return
            if limit is not None and version > self.version:  # a stale configuration never wins
                self.limit, self.version = limit, version
            for entry in list(self.active):
                if entry.retired and not entry.released:
                    entry.released = True
                    closing.append(self.active.pop(entry))
            totals, total = {}, sum(e.size for e in self.idle.values())
            for entry in self.idle.values():
                totals[entry.owner] = totals.get(entry.owner, 0) + entry.size
            for key, entry in list(self.idle.items()):
                if entry.owner.retired or totals[entry.owner] > entry.limit or total > self.limit:
                    closing.append(self.idle.pop(key))
                    total -= entry.size
                    totals[entry.owner] -= entry.size
                    self.evictions += 1
        for entry in filter(None, closing):
            if entry.cleanup is not None:
                _close_discarded(entry.cleanup)
                entry.cleanup = None
            if entry.value is not None:
                _close_discarded(lambda: self.close(entry.value))

    def lease(self, owner: _Owner, key: Hashable, create: Callable[[], _T], limit: int | None = None) -> _Lease[_T]:
        self.trim()
        entry = _Entry(owner, key, float("inf") if limit is None else limit)
        lease = _Lease(self, entry)
        with self.section() as outer:
            old = self.idle.pop((owner, key), None) if outer else None
            if not outer:
                entry.limit = -1  # Reentrant acquisitions are never reused or retained.
        try:
            entry.value = old.value if old is not None else create()
            entry.size = self.size(entry.value)
            self.admit(entry, old is None)
            return lease
        except BaseException:
            lease.release(failed=True)
            raise

    def values(self, owner: _Owner) -> OrderedDict[Hashable, _Pooled]:
        idle, active, *_ = self.snapshot
        return OrderedDict((e.key, e.value) for e in idle + active if e.owner is owner)


class _Manager:
    def __init__(self, limits: ResourceLimits) -> None:
        self.pid, self.limits = os.getpid(), limits
        self.pools = {kind: _Pool(limit) for kind, limit in vars(limits).items()}
        self.configuring, self.version = threading.RLock(), 0  # never held while taking a pool lock
        self.pools["decoders"].close = lambda value: value[1].close()
        self.pools["arrow_bytes"].size = lambda value: value.get_total_buffer_size()
        self.pools["shard_descriptors"].close = lambda value: value.close()

    def lease(
        self, kind: str, owner: _Owner, key: Hashable, create: Callable[[], _T], limit: int | None = None
    ) -> _Lease[_T]:
        return self.pools[kind].lease(owner, key, create, limit)

    def cached(
        self, kind: str, owner: _Owner, key: Hashable, create: Callable[[], _T], limit: int | None = None
    ) -> _T:
        with self.lease(kind, owner, key, create, limit) as value:
            return value

    def retire(self, owner: _Owner) -> None:
        owner.retired = True
        for pool in self.pools.values():
            pool.trim()

    def statistics(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "pid": self.pid,
            "limits": vars(self.limits).copy(),
            "quarantined_managers": len(_INHERITED),
        }
        for kind, pool in self.pools.items():
            idle, active, opens, evictions = pool.snapshot
            stats[kind] = sum(e.size for e in idle + active)
            stats[f"{kind}_idle"], stats[f"{kind}_in_use"] = sum(e.size for e in idle), len(active)
            if kind == "decoders":
                stats.update(decoder_opens=opens, decoder_evictions=evictions)
        return stats


_INHERITED: list[_Manager] = []
_MANAGER, _MANAGER_LOCK = _Manager(ResourceLimits()), threading.Lock()


def _after_fork() -> None:
    global _MANAGER, _MANAGER_LOCK
    _INHERITED.append(_MANAGER)  # Quarantine native objects without touching inherited locks or closing them.
    _MANAGER = _Manager(_MANAGER.limits)
    _MANAGER_LOCK = threading.Lock()


def manager() -> _Manager:
    if _MANAGER.pid != os.getpid():
        with _MANAGER_LOCK:  # Fallback for platforms without register_at_fork.
            if _MANAGER.pid != os.getpid():
                _after_fork()
    return _MANAGER


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def configure_resources(**limits: int) -> ResourceLimits:
    """Set process-wide idle ceilings; unspecified limits stay unchanged."""
    current = manager()
    while True:  # build outside the lock (GC may configure re-entrantly), commit only onto what it was built from
        with current.configuring:  # a consistent pair
            base = current.limits
            version = current.version
        new = replace(base, **limits)
        with current.configuring:  # no container allocation in here, so no GC re-entry
            if current.version == version:
                version += 1
                current.limits = new
                current.version = version
                break
    for kind, pool in current.pools.items():
        pool.trim(limit=getattr(new, kind), version=version)
    return new


def resource_stats() -> dict[str, Any]:
    """Snapshot retained weights and in-use lease counts; returned arrays are caller-owned."""
    return manager().statistics()

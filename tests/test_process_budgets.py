"""Process-wide idle retention and lease lifetimes, including GC and worker boundaries."""

import gc
import io
import multiprocessing as mp
import os
import pickle
import shutil
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from blobpack import PackWriter
from builders import lerobot_v3

from epishelf import ResourceLimits, RobotDataset, configure_resources, resource_stats, resources
from epishelf.columnar import ParquetCache
from epishelf.lerobot import ParquetReader
from epishelf.media import BlobMedia, VideoReader


@pytest.fixture(autouse=True)
def isolated_manager(monkeypatch):
    current = resources._Manager(ResourceLimits())
    monkeypatch.setattr(resources, "_MANAGER", current)
    yield current
    gc.collect()
    for pool in current.pools.values():
        for entry in [*pool.idle.values(), *pool.active]:
            entry.owner.retired = True
        pool.trim()
        assert not pool.idle and not pool.active


@pytest.fixture
def media(tmp_path):
    with PackWriter(tmp_path / "media") as writer:
        ref = writer.add("payload", b"payload")
    return BlobMedia(str(tmp_path / "media"), ref)


@pytest.fixture
def fake_decoder(monkeypatch):
    class Decoder:
        def __init__(self, source, *args):
            self.source, self.closed = source, False

        def played_at(self, seconds):
            assert not self.closed and not self.source.closed
            return [np.zeros((2, 2, 3), dtype=np.uint8) for _ in seconds], seconds

        def frame_count(self, rate):
            assert not self.closed
            return 3

        def close(self):
            self.closed = True

    monkeypatch.setattr("epishelf.media.reader.Decoder", Decoder)


def assert_limits():
    stats = resource_stats()
    assert all(stats[f"{kind}_idle"] <= limit for kind, limit in stats["limits"].items())
    return stats


def test_hundreds_of_lerobot_folders_and_blob_readers(tmp_path, media, fake_decoder):
    root = lerobot_v3(tmp_path / "source", lengths=(3,), rate=10)
    configure_resources(decoders=3, arrow_bytes=128, parquet_footers=5, shard_indices=7, shard_descriptors=2)
    owners = []
    for i in range(200):
        folder = shutil.copytree(root, tmp_path / str(i), copy_function=os.link)
        dataset, reader = RobotDataset.open(folder), VideoReader()
        owners.extend((dataset, reader))
        assert dataset[0]["index"][2] == 2
        assert dataset[0]["cam"][0].shape == (2, 2, 3)
        assert reader.frame_count(media, 10) == 3
        assert_limits()
    stats = assert_limits()
    assert stats["decoder_opens"] == 400 and stats["decoders_idle"] == 3
    assert stats["parquet_footers_idle"] == 5 and stats["shard_indices_idle"] == 7


def test_lru_weights_local_limits_and_configure_shrinking(isolated_manager):
    pool, owner = isolated_manager.pools["arrow_bytes"], resources._Owner()
    configure_resources(arrow_bytes=32)
    for key in [0, 1, 0, 2]:
        with pool.lease(owner, key, lambda: pa.array([key], type=pa.int64()), limit=16):
            pass
    assert list(pool.values(owner)) == [0, 2]
    with pool.lease(owner, 9, lambda: pa.array(range(10)), limit=16) as large:
        assert len(large) == 10
    assert list(pool.values(owner)) == [0, 2]
    configure_resources(arrow_bytes=8)
    assert list(pool.values(owner)) == [2]
    held = pool.lease(owner, 2, lambda: pytest.fail("expected reuse"))
    configure_resources(arrow_bytes=0)
    assert len(pool.active) == 1 and held.__enter__().to_pylist() == [2]
    held.release()
    assert not pool.values(owner)
    for limits in ({"decoders": 0}, {"arrow_bytes": -1}, {"shard_indices": True}):
        with pytest.raises(ValueError):
            configure_resources(**limits)


def test_overlapping_configuration_keeps_the_last_limit(isolated_manager, monkeypatch):
    pool, paused, resume = isolated_manager.pools["decoders"], threading.Event(), threading.Event()
    trim = pool.trim

    def slow_trim(closing=None, limit=None, version=0):
        if limit == 8 and not paused.is_set():
            paused.set()
            resume.wait(5)
        return trim(closing, limit, version)

    monkeypatch.setattr(pool, "trim", slow_trim)
    first = threading.Thread(target=configure_resources, kwargs={"decoders": 8})
    first.start()
    assert paused.wait(5)
    second = threading.Thread(target=configure_resources, kwargs={"decoders": 1})
    second.start()
    resume.set()
    first.join(5), second.join(5)
    assert pool.limit == 1 and resource_stats()["limits"]["decoders"] == 1


def test_reentrant_configuration_during_replace_is_kept(isolated_manager, monkeypatch):
    real, calls = resources.replace, []

    def replace_with_finalizer(*args, **kwargs):  # a GC finalizer configuring while the outer call builds
        if not calls:
            calls.append(1)
            configure_resources(arrow_bytes=0)
        return real(*args, **kwargs)

    monkeypatch.setattr(resources, "replace", replace_with_finalizer)
    limits = configure_resources(decoders=2)
    assert (limits.decoders, limits.arrow_bytes) == (2, 0) == (resource_stats()["limits"]["decoders"], 0)
    assert isolated_manager.pools["arrow_bytes"].limit == 0 and isolated_manager.pools["decoders"].limit == 2


def test_configuration_from_a_locked_section_does_not_deadlock(isolated_manager):
    pool, entered, done = isolated_manager.pools["parquet_footers"], threading.Event(), threading.Event()

    def holder():  # stands in for a GC finalizer that configures inside a pool's locked section
        with pool.section():
            entered.set()
            time.sleep(0.2)  # lets the other thread start configuring and wait on this pool
            configure_resources(parquet_footers=3)
        done.set()

    thread = threading.Thread(target=holder)
    thread.start()
    assert entered.wait(5)
    other = threading.Thread(target=configure_resources, kwargs={"parquet_footers": 2})
    other.start()
    assert done.wait(5), "deadlocked"
    thread.join(5), other.join(5)
    assert not other.is_alive() and pool.limit == resource_stats()["limits"]["parquet_footers"]


def _concurrent_leases(media):
    configure_resources(decoders=1, shard_descriptors=1)
    reader = VideoReader(max_shards=1)
    with ExitStack() as stack:
        handles = [stack.enter_context(reader.open_media(media)) for _ in range(8)]
        assert resource_stats()["shard_descriptors_in_use"] == 8
        with ThreadPoolExecutor(8) as executor:
            assert executor.submit(handles[0].read).result(3) == b"payload"
            list(executor.map(lambda _: handles[0].close(), range(32)))
        assert resource_stats()["shard_descriptors_in_use"] == 7
        fresh = stack.enter_context(reader.open_media(media))
        handles[0].close()  # A stale release must not affect the new lease.
        assert fresh.read() == b"payload"
        reader.close()
        assert handles[-1].read() == b"payload"
    assert resource_stats()["shard_descriptors_in_use"] == 0


def run_process(method, target, *args, timeout=20):
    process = mp.get_context(method).Process(target=target, args=args)
    process.start()
    process.join(timeout)
    if process.is_alive():
        process.terminate()
        process.join(5)
        pytest.fail("resource operation blocked")
    assert process.exitcode == 0


def test_handoff_nested_acquisition_and_concurrent_release(media):
    run_process("spawn", _concurrent_leases, media)


def test_exactly_once_release_and_nonblocking_creation():
    closed, owner = [], resources._Owner()
    pool = resources._Pool(1, close=closed.append)

    def create():
        assert pool.lock.acquire(timeout=2)
        pool.lock.release()
        return object()

    first = pool.lease(owner, 0, create)
    nested = pool.lease(owner, 0, object)
    barrier = threading.Barrier(8)

    def release():
        barrier.wait(3)
        first.release(failed=True)

    with ThreadPoolExecutor(8) as executor:
        futures = [executor.submit(release) for _ in range(8)]
        for future in futures:
            future.result(3)
    assert closed == [first.__enter__()] and len(pool.active) == 1
    nested.release()
    current = pool.lease(owner, 0, object)
    first.release()
    assert len(pool.active) == 1
    current.release(failed=True)
    assert len(closed) == 2


@pytest.mark.parametrize("kind", ["reader", "cache", "handle", "lease"])
def test_gc_only_retires_then_next_operation_reclaims(tmp_path, media, fake_decoder, kind):
    if kind == "cache":
        path = tmp_path / "data.parquet"
        pq.write_table(pa.table({"x": [1, 2]}), path)
        obj = ParquetCache()
        values = obj.chunk(path, "x", 0)
        pool = resources.manager().pools["arrow_bytes"]
    else:
        reader = VideoReader()
        if kind == "reader":
            reader.frame_count(media, 10)
            obj, pool = reader, resources.manager().pools["decoders"]
        elif kind == "handle":
            obj, pool = reader.open_media(media), resources.manager().pools["shard_descriptors"]
        else:
            obj, pool = reader._decoder(media), resources.manager().pools["decoders"]
        del reader
    ref = weakref.ref(obj)
    obj.cycle = obj
    del obj
    with pool.lock:
        gc.collect()  # Library finalizers only mark retirement, even inside a locked section.
    assert ref() is None and (pool.idle or pool.active)
    with pytest.raises(ZeroDivisionError):
        pool.lease(resources._Owner(), "sweep", lambda: 1 / 0)
    assert not pool.idle and not pool.active
    if kind == "cache":
        assert values.to_pylist() == [1, 2]


def test_gc_during_eviction_and_reentrant_close(caplog):
    pool = resources._Pool(1)
    victim = ParquetCache()
    victim.cycle = victim
    owner = victim._owner
    del victim
    calls = []

    def close(value):
        gc.collect()
        assert owner.retired
        with pool.lease(resources._Owner(), "nested", lambda: None):
            pass
        calls.append(value)
        raise RuntimeError("close failed")

    pool.close = close
    with pool.lease(resources._Owner(), 0, object) as first:
        pass
    with pool.lease(resources._Owner(), 1, object):
        pass
    assert calls == [first]
    assert "close failed" in caplog.text and not pool.active
    pool.close = lambda value: None
    pool.limit = 0
    pool.trim()


def test_creation_and_use_failures_do_not_poison_pool():
    pool, owner = resources._Pool(1, close=lambda value: value.close()), resources._Owner()
    with pytest.raises(ZeroDivisionError):
        pool.lease(owner, 0, lambda: 1 / 0)
    with pytest.raises(ValueError):
        with pool.lease(owner, 0, io.BytesIO) as value:
            raise ValueError("use failed")
    assert value.closed and not pool.active and not pool.idle


def _fork_child(lease, pool):
    assert resources._MANAGER.pid == os.getpid()
    assert resources._INHERITED[-1].pools["parquet_footers"] is pool
    fresh = resources.manager()
    assert fresh.pid == os.getpid() and not fresh.pools["decoders"].active
    lease.release(failed=True)  # Must not acquire the inherited, held lock.
    assert not lease.__enter__().closed
    assert len(pool.active) == 1
    with fresh.lease("parquet_footers", resources._Owner(), 0, lambda: "child") as value:
        assert value == "child"


@pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="requires fork")
def test_fork_quarantines_inherited_entries_and_locks(isolated_manager):
    pool = isolated_manager.pools["parquet_footers"]
    pool.close = lambda value: value.close()
    lease = pool.lease(resources._Owner(), 0, io.BytesIO)
    with pool.lock:
        run_process("fork", _fork_child, lease, pool)
    assert resources.manager() is isolated_manager and not lease.__enter__().closed
    lease.release()


def _spawn_child(reader, parquet, media, path):
    assert resource_stats()["limits"] == vars(ResourceLimits())
    assert not reader._decoders and not reader._shards.shards and not parquet._tables and not parquet.store.cache
    assert reader.random_access and parquet.max_footers == 2
    with reader.open_media(media) as handle:
        assert handle.read() == b"payload"
    assert parquet.values(path, [1], "x") == [2]


def test_spawn_pickles_configuration_only(tmp_path, media, fake_decoder):
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"x": [1, 2]}), path)
    reader, parquet = VideoReader(random_access=True), ParquetReader(max_footers=2)
    reader.frame_count(media, 10)
    parquet.values(path, [0], "x")
    configure_resources(decoders=1)
    assert set(reader._shards.__getstate__()) == {"limit", "max_open_files", "random_access"}
    assert not pickle.loads(pickle.dumps(parquet))._tables
    run_process("spawn", _spawn_child, reader, parquet, media, path)
    reader.close()
    parquet.close()


def test_concurrent_cache_misses_retain_one_copy(isolated_manager):
    barrier, owner = threading.Barrier(2), resources._Owner()

    def load():
        barrier.wait(3)
        return object()

    with ThreadPoolExecutor(2) as executor:
        futures = [executor.submit(isolated_manager.cached, "parquet_footers", owner, 0, load) for _ in range(2)]
        values = [future.result(3) for future in futures]
    assert values[0] is not values[1]
    assert resource_stats()["parquet_footers_idle"] == 1
    assert resource_stats()["parquet_footers_in_use"] == 0


def _gc_reentry_in_snapshot(operation):
    resources._MANAGER = resources._Manager(ResourceLimits())
    pool, reader = resources.manager().pools["parquet_footers"], ParquetReader()
    owner, closed, errors, completed = reader.store._owner, [], [], []

    def close(value):
        assert not pool.lock._is_owned()
        closed.append(value)

    pool.close = close
    with pool.lease(owner, "idle", object) as idle:
        pass
    held = pool.lease(owner, "held", object)
    other_owner = resources._Owner()
    with pool.lease(other_owner, "idle", object) as spare:
        pass
    expected_values, expected_stats = pool.values(owner), resource_stats()

    class Finalizer:
        def __del__(self):
            try:
                assert pool.lock._is_owned()
                reader.close()
                assert pool.values(owner) == expected_values
                assert resource_stats() == expected_stats
                held.release(failed=True)
                nested = pool.lease(other_owner, "idle", object)
                assert nested.__enter__() is not spare
                nested.release()
                nested.release()  # Deferred duplicate releases still close exactly once.
                configure_resources(parquet_footers=1)
                assert not closed
                completed.append(nested.__enter__())
            except BaseException as error:
                errors.append(error)

    gc.collect()
    gc.disable()
    victim = Finalizer()
    victim.cycle = victim
    del victim
    armed = True
    builtin = list if operation == "trim" else tuple

    def snapshot(values):
        nonlocal armed
        result = builtin(values)
        if armed:
            armed = False
            gc.collect()
        return result

    setattr(resources, builtin.__name__, snapshot)
    if operation == "trim":
        pool.trim()
    else:
        held.release(failed=True)
    delattr(resources, builtin.__name__)
    gc.enable()
    assert not errors, errors
    assert len(completed) == 1 and not armed
    assert len(closed) == 3 and set(closed) == {idle, held.__enter__(), completed[0]}
    assert not pool.active and not pool.values(owner)
    assert pool.values(other_owner) == {"idle": spare}
    assert resource_stats()["parquet_footers"] == 1
    resources.manager().retire(other_owner)
    assert closed[-1] is spare and not pool.idle


@pytest.mark.parametrize("operation", ["trim", "release"])
def test_gc_finalizer_reentry_during_locked_snapshot(operation):
    run_process("spawn", _gc_reentry_in_snapshot, operation, timeout=5)


def _concurrent_manager_access():
    original, barrier = resources._Manager, threading.Barrier(8)
    constructed = []

    def slow_manager(limits):
        time.sleep(0.02)  # Widen the old lazy-initialization race.
        result = original(limits)
        constructed.append(result)
        return result

    resources._Manager = slow_manager

    def first_access(_):
        barrier.wait(3)
        return resources.manager()

    with ThreadPoolExecutor(8) as executor:
        managers = list(executor.map(first_access, range(8)))
    assert all(manager is managers[0] for manager in managers)
    assert managers[0] is resources._MANAGER and managers[0].pid == os.getpid()
    return constructed


@pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="requires fork")
def test_fork_concurrent_first_manager_access():
    run_process("fork", _concurrent_manager_access, timeout=5)


def test_concurrent_manager_fallback(isolated_manager, monkeypatch):
    monkeypatch.setattr(isolated_manager, "pid", -1)
    with monkeypatch.context() as patch:
        patch.setattr(resources, "_Manager", resources._Manager)
        patch.setattr(resources, "_INHERITED", [])
        patch.setattr(resources, "_MANAGER_LOCK", threading.Lock())
        assert len(_concurrent_manager_access()) == 1
        assert resources._INHERITED == [isolated_manager]

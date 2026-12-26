"""Executing a conversion: the workspace beside the destination, units run in this process or in spawned worker
processes, and committed in episode order into one steps table and one Blob Pack writer."""

from __future__ import annotations

import json
import multiprocessing
import os
import pickle
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path
from types import TracebackType
from typing import IO, TYPE_CHECKING, Any, Self

import numpy as np
import pyarrow as pa

from ..core import DataError
from ..fsio import atomic_json
from .unit import STEPS, _byte_bounded, _fingerprint, _StepWriter, _unit

if TYPE_CHECKING:
    from blobpack import PackWriter

    from .._typing import JSON
    from ..dataset import RobotDataset
    from .unit import Plan, UnitResult, UnitShared, UnitTask

    Unit = tuple[int, int]  # episode positions [first, end)
    Task = tuple[str, Any]  # (kind in _TASKS, its arguments): a unit task, or a tuple for "media" and "fingerprint"
    Progress = Callable[[dict[str, JSON]], object]


class _Workspace:
    """`.<destination>.partial/`: `dataset/` (what is published), `units/` (one receipt per finished unit),
    `stage/` (units in progress) and `plan.json` (the conversion's key and units). A lock keeps a second conversion
    out; a different conversion's leftovers are an error, never silently replaced."""

    def __init__(self, root: Path, key: str, destination: Path) -> None:
        self.root, self.key, self.destination = root, key, destination
        self.dataset, self.receipts, self.stage = root / "dataset", root / "units", root / "stage"
        self.resumed = 0
        self._lock: IO[str] | None = None
        self.publish_seconds, self.staged_bytes = 0.0, 0

    def __enter__(self) -> Self:
        import fcntl  # POSIX only; importing epishelf must not need it

        self.root.mkdir(exist_ok=True)
        self._lock = open(self.root / "lock", "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise DataError(f"{self.root}: another conversion is writing here") from None
        if self.destination.exists():  # published by a conversion that held the lock before this one
            self._lock.close()
            raise DataError(f"{self.destination} exists: a conversion is written once, into a new directory")
        plan = self.root / "plan.json"
        if plan.exists():
            found = json.loads(plan.read_text())["key"]
            if found != self.key:
                self._lock.close()
                raise DataError(
                    f"{self.root} holds another conversion's partial work (different source, selection, streams or "
                    "options); remove it to start this one"
                )
        shutil.rmtree(self.dataset, ignore_errors=True)  # rebuilt from the units' receipts and staged output
        shutil.rmtree(self.stage, ignore_errors=True)  # units in progress when interrupted restart
        for path in (self.dataset, self.receipts):
            path.mkdir(parents=True, exist_ok=True)
        return self

    def __exit__(self, *exc: object) -> None:
        assert self._lock is not None  # opened by __enter__
        self._lock.close()

    def publish(self) -> None:
        """Rename the dataset into place and remove the workspace, still holding the lock: a conversion waiting for
        it then finds the destination published, not a workspace to resume."""
        os.rename(self.dataset, self.destination)  # complete or absent: never a partial directory at the destination
        shutil.rmtree(self.root, ignore_errors=True)

    def discard(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)  # under the lock, as publish

    def units(self, plan: Plan, executor: _Executor) -> list[Unit]:
        """The work units ([first, end) episode positions), recorded once: fixed chunks, or with `copy` chunks
        widened until no source video is shared across a boundary (planned by reading each episode's video names)."""
        path = self.root / "plan.json"
        if path.exists():
            return [tuple(u) for u in json.loads(path.read_text())["units"]]
        n, size = plan["count"], plan["unit_episodes"]
        chunks = [(lo, min(n, lo + size)) for lo in range(0, n, size)]
        if plan["encoding"].codec == "copy" and plan["images"]:
            tasks = [("media", (lo, hi, plan["images"])) for lo, hi in chunks]
            names = [name for result in _map(executor, tasks) for name in result]
            units = _closed_units(names, size)
        else:
            units = chunks
        atomic_json(path, {"key": self.key, "identity": plan["identity"], "units": units})
        return [tuple(u) for u in units]

    def run(
        self, plan: Plan, units: Sequence[Unit], executor: _Executor, progress: Progress | None, started: float
    ) -> tuple[list[UnitResult], int]:
        """Convert the units without a receipt; commit all of them in order into the dataset's steps table and packs.
        -> (unit results in order, pack groups split)."""
        results: dict[int, UnitResult] = {}
        pending: dict[Future[UnitResult], int] = {}
        for k in range(len(units)):
            path = self.receipts / f"{k:05d}.json"
            if path.exists():
                result = json.loads(path.read_text())
                if result.get("key") == self.key:
                    results[k] = result
                    self.resumed += 1
        _check_resumed(results, units, plan["names"], plan["every"], executor)
        todo = [k for k in range(len(units)) if k not in results]
        from blobpack import PackWriter

        resources = ExitStack()
        packs = resources.enter_context(PackWriter(self.dataset / "media", ref_base="media"))
        steps = _StepWriter(resources, self.dataset / STEPS)
        commit = _Commit(plan, units, progress, started, self.receipts, packs, steps)
        commit.resumed = sum(len(results[k]["ids"]) for k in results)
        task: UnitShared = {
            "names": plan["names"],
            "every": plan["every"],
            "images": plan["images"],
            "records": plan["records"],
            "rate": plan["rate"],
            "encoding": str(plan["encoding"]),
            "threads": plan["threads"],
            "verify": plan["verify"],
            "columns": plan["columns"],
            "units": len(units),
            "key": self.key,
            "root": str(self.root),
        }
        window = 2 * executor.workers
        try:
            commit.advance(results)
            while todo or pending:
                while todo and len(pending) < window:
                    k = todo.pop(0)
                    lo, hi = units[k]
                    ids = plan["qualified"][lo:hi] if plan["qualified"] else None
                    unit: UnitTask = {**task, "index": k, "lo": lo, "hi": hi, "ids": ids}
                    pending[executor.submit(_task, ("unit", unit))] = k
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    results[pending.pop(future)] = future.result()
                commit.advance(results)
            steps.flush()
            resources.close()
        except BaseException:
            for future in pending:
                future.cancel()
            resources.__exit__(None, None, None)
            raise
        self.publish_seconds, self.staged_bytes = commit.publish_seconds, commit.staged_bytes
        return [results[k] for k in range(len(units))], packs.groups_split


def _closed_units(names: Sequence[Sequence[str]], size: int) -> list[Unit]:
    """Episode runs of at least `size` episodes (the last may be shorter), cut only where no video name is used both
    before and after the cut."""
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    for position, used in enumerate(names):
        for name in used:
            first.setdefault(name, position)
            last[name] = position
    spans = np.zeros(len(names) + 1, np.int64)  # spans[i] > 0: a video is used on both sides of the cut before i
    for name in first:
        spans[first[name] + 1] += 1
        spans[last[name] + 1] -= 1
    crossing = np.cumsum(spans)
    units: list[Unit] = []
    lo = 0
    for cut in range(1, len(names)):
        if cut - lo >= size and not crossing[cut]:
            units.append((lo, cut))
            lo = cut
    units.append((lo, len(names)))
    return units


class _Commit:
    """Units committed in episode order: IDs unique across units, kinds, units, clocks and value types equal to the
    first unit's, and each episode's first step placed."""

    def __init__(
        self,
        plan: Plan,
        units: Sequence[Unit],
        progress: Progress | None,
        started: float,
        receipts: Path,
        packs: PackWriter,
        steps: _StepWriter,
    ) -> None:
        self.plan, self.units, self.progress, self.started = plan, units, progress, started
        self.receipts, self.packs, self.steps_writer = receipts, packs, steps
        self.publish_seconds, self.staged_bytes = 0.0, 0
        self.next = 0
        self.seen: set[str] = set()
        self.steps, self.episodes = 0, 0
        self.first: UnitResult | None = None
        self.resumed = 0

    def advance(self, results: Mapping[int, UnitResult]) -> None:
        while self.next in results:
            self._check(results[self.next])
            self._publish(results[self.next])
            self.next += 1
            if self.progress is not None:
                self.progress(
                    {
                        "units": self.next,
                        "units_total": len(self.units),
                        "episodes": self.episodes,
                        "episodes_total": self.plan["count"],
                        "episodes_resumed": self.resumed,
                        "steps": self.steps,
                        "seconds": round(time.monotonic() - self.started, 3),
                    }
                )

    def _check(self, result: UnitResult) -> None:
        for out_id in result["ids"]:
            if out_id in self.seen:
                raise DataError(f"Episode ID {out_id!r} repeats; convert the sources separately")
            self.seen.add(out_id)
        if self.first is None:
            self.first = result
        else:
            first, label = self.first, f"{result['ids'][0]}"
            for name, spec in result["specs"].items():
                if any(spec[k] != first["specs"][name][k] for k in ("kind", "units", "clock")):
                    raise DataError(f"{label}/{name}: kind, units or clock differ from the first episode")
            for name, column in result["columns"].items():
                if column != first["columns"][name]:
                    raise DataError(f"{name}: sample shape or dtype differs from the first episode")
            if result["schema"] != first["schema"]:
                raise DataError(f"{label}: value types differ from the first episode ({result['schema_text']} vs "
                                f"{first['schema_text']})")  # fmt: skip
        result["start"] = self.steps
        self.steps += sum(result["lengths"])
        self.episodes += len(result["ids"])

    def _publish(self, result: UnitResult) -> None:
        """Copy the unit's staged blobs, in order, into the dataset's packs (a byte copy: the same members, groups
        and shard sizes as one writer over every episode), and append its rows to the steps table, references
        rewritten, re-batched per episode exactly as a single writer batches them."""
        started = time.monotonic()
        unit = self.receipts / f"{result['unit']:05d}"
        self.staged_bytes += sum(size for _, _, size, _ in result["blobs"])
        refs = {path: self.packs.add_file(key, unit / path, group=group) for key, path, _, group in result["blobs"]}
        result["refs"] = {  # blob paths -> pack references; frame maps are text, kept as they are
            column: [refs[p] for p in paths] if column.startswith("video.") else paths
            for column, paths in result["refs"].items()
        }
        with pa.memory_map(str(unit / STEPS)) as source:
            table = pa.ipc.open_stream(source).read_all()
        generated = {f"frames.{n}" for n in self.plan["images"]} if self.plan["encoding"].frames else set()
        frames = [i for i, name in enumerate(table.column_names) if name in generated]  # PNG references only
        offsets = np.r_[0, np.cumsum(result["lengths"])].tolist()
        for episode, lo, hi in zip(result["ids"], offsets[:-1], offsets[1:]):
            rows = table.slice(lo, hi - lo)
            for i in frames:
                mapped = [refs[p] for p in rows.column(i).to_pylist()]
                rows = rows.set_column(i, table.column_names[i], pa.array(mapped, pa.string()))
            for piece in _byte_bounded(rows):
                self.steps_writer.add(piece, episode)
        self.publish_seconds += time.monotonic() - started


# --- execution: a process pool, or the same tasks in this process ---


_DATASET: RobotDataset | None = None  # a worker's dataset, unpickled once by its initializer


def _init_worker(payload: bytes, threads: int) -> None:
    pa.set_cpu_count(threads)  # Arrow's pools default to one thread per core, in every process
    pa.set_io_thread_count(threads)
    global _DATASET
    _DATASET = pickle.loads(payload)


def _task(task: Task) -> Any:  # the result of the task kind: a unit receipt, names or a digest
    kind, arguments = task
    assert _DATASET is not None  # set by _init_worker in this worker process
    return _TASKS[kind](_DATASET, arguments)


class _Executor:
    def __init__(
        self, workers: int, pool: ProcessPoolExecutor | None = None, dataset: RobotDataset | None = None
    ) -> None:
        self.workers, self.pool, self.dataset = workers, pool, dataset

    def submit(self, fn: Callable[[Task], Any], task: Task) -> Future[Any]:
        if self.pool is not None:
            return self.pool.submit(fn, task)
        future: Future[Any] = Future()
        kind, arguments = task
        assert self.dataset is not None  # an executor without a pool runs tasks on its own dataset
        try:
            future.set_result(_TASKS[kind](self.dataset, arguments))
        except BaseException as exc:
            future.set_exception(exc)
        return future

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)


def _executor(dataset: RobotDataset, workers: int, threads: int) -> _Executor:
    if workers == 1:
        return _Executor(1, dataset=dataset)
    try:
        payload = pickle.dumps(dataset)
    except Exception as exc:
        raise DataError(
            f"workers > 1 sends the dataset to spawned processes, and it does not pickle ({exc}); make its reader "
            "picklable or convert with workers=1"
        ) from exc
    context = multiprocessing.get_context("spawn")  # fork would copy decoder, Arrow and lock state mid-use
    pool = ProcessPoolExecutor(workers, mp_context=context, initializer=_init_worker, initargs=(payload, threads))
    return _Executor(workers, pool=pool)


def _map(executor: _Executor, tasks: Sequence[Task]) -> list[Any]:
    futures = [executor.submit(_task, task) for task in tasks]
    return [future.result() for future in futures]


class _Stale(DataError):
    """Partial work that the source no longer reads the same: kept, not discarded, so the user decides."""


def _check_resumed(
    results: Mapping[int, UnitResult], units: Sequence[Unit], names: Sequence[str], every: bool, executor: _Executor
) -> None:
    """Resumed units are not converted again, so their source must still read the same."""
    found = _map(executor, [("fingerprint", (*units[k], names, every)) for k in sorted(results)])
    for k, fingerprint in zip(sorted(results), found):
        if results[k]["source_fingerprint"] != fingerprint:
            raise _Stale(
                f"Unit {k} (episodes {units[k][0]}-{units[k][1] - 1}) was converted from a source that read "
                "differently (other reader options or files under the same spec); remove the partial directory to "
                "convert again"
            )


def _video_names(dataset: RobotDataset, arguments: tuple[int, int, Sequence[str]]) -> list[list[str]]:
    """Each episode's source video names (for `copy` planning): one list per episode of [first, end)."""
    lo, hi, images = arguments
    names: list[list[str]] = []
    for e in range(lo, hi):
        episode = dataset[e]
        used: list[str] = []
        for name in images:
            if name not in episode.streams:
                raise DataError(f"{episode.id}: no stream {name!r}")
            found = episode[name].encoded
            if found is None:
                raise DataError(f"{name}: the source holds no RGB video to copy; choose an encoding")
            used.append(str(found[0]))
        names.append(used)
    return names


_TASKS: dict[str, Callable[[RobotDataset, Any], Any]] = {
    "unit": _unit,
    "media": _video_names,
    "fingerprint": _fingerprint,
}

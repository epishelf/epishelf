"""Convert an opened dataset into a BRCD dataset (per-step rows) that reads efficiently both by episode and flat.

Run only on request (`epishelf convert` or `convert()`); readers never convert on their own. Values go to an Arrow
steps table (memory-mapped when read). RGB image streams go to Blob Packs as `encoding` says (see media/encode.py):
one video per episode and stream, its stored frame times in a `pts.<stream>` steps column; one PNG per step,
referenced from a `frames.<stream>` steps column; or with `copy` the source's own video files, unchanged. The result
carries its own mapping (`mapping.json`) and a receipt (`epishelf-conversion.json`, written last). Open it with

    RobotDataset.open(destination)

Execution. The episodes are split into work units, contiguous runs of `unit_episodes` episodes fixed before any
work starts (with `copy`, widened so that no source video spans two units). A unit is converted by one process: it
reads its episodes, encodes their media into staged blob files, writes their step rows to a unit table, reads its
output back, and records a unit receipt last. The coordinator commits units in episode order: it checks that they
agree (stream kinds and value types, unique IDs), copies their staged blobs into one Blob Pack writer and their rows
into one steps table, in order, so shards and record batches are exactly a single writer's; then it writes the
episode table, the mapping and the receipt. Nothing depends on the number of workers, the unit size or completion
order. Work happens in `.<destination>.partial/` beside the destination; an interrupted conversion resumes there,
keeping units whose receipt matches and rebuilding the table and packs from them, and the finished dataset is
renamed into place.

Modules: this one plans a conversion and finishes the dataset; `run` executes it (workspace, worker processes, units
committed in order); `unit` writes one unit (step rows, media, read-back verification).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from .. import layers
from ..core import DataError, ForwardingReader, RecordStream
from ..fsio import write_arrow
from ..media import encode
from .run import _executor, _Stale, _Workspace
from .unit import SCHEMA, STEPS, TIME_COLUMN, _column, _columns, _json_safe, _mapping

if TYPE_CHECKING:
    from .._typing import JSON, PathLike, Row, Spec
    from ..dataset import RobotDataset
    from ..media.encode import Encoding
    from .run import Unit
    from .unit import Column, Plan, UnitResult

RECEIPT = "epishelf-conversion.json"
MAPPING = "mapping.json"
UNIT_EPISODES = 16

__all__ = ["MAPPING", "RECEIPT", "SCHEMA", "STEPS", "TIME_COLUMN", "UNIT_EPISODES", "convert"]


def convert(
    dataset: RobotDataset,
    destination: PathLike,
    *,
    streams: Sequence[str] | None = None,
    rate: float | None = None,
    encoding: str | Encoding = encode.DEFAULT,
    verify: bool = True,
    workers: int = 1,
    threads: int | None = None,
    unit_episodes: int = UNIT_EPISODES,
    progress: Callable[[dict[str, JSON]], object] | None = None,
) -> dict[str, JSON]:
    """Write `dataset` (its selected episodes) to `destination`, a new directory, and return the receipt.

    streams: the streams to convert (default: every stream). In each episode the step streams must share one clock
        and length, since a per-step row holds one step of each; record streams on that clock go to the annotation
        layer `layers/source/` with their scope, availability and evidence. Non-RGB images are not converted: leave them out.
    rate: steps per second. Given, the mapping states it (a time index i / rate); without it the steps keep only
        their order, and each source time index is kept in the `time_ns` column of the steps table.
    encoding: how RGB image streams are stored, `<container>/<codec>[:key=value...]` or `copy` (media/encode.py;
        default mkv/ffv1:gop=1, lossless). A read decodes from the keyframe before it, so a short gop keeps random
        reads cheap at some size.
    verify: each unit reads back the first, middle and last step of every stream of each of its episodes: values and
        lossless images must be equal; for lossy images the receipt records the PSNR and the largest difference.
    workers: processes converting units at once. Above 1 they are spawned and receive the dataset pickled, as a
        spawned DataLoader worker does; a dataset that does not pickle is an error, not a reason to run in one process.
    threads: encoder threads per worker (FFmpeg's thread count; SVT-AV1 takes only 1). workers x threads may not
        exceed the CPUs this process may run on. Default: the available CPUs divided among the workers (all of them
        for one worker), 1 for AV1. H.264 output depends on it, so it is part of the conversion's identity; the
        worker count is not. Give it explicitly for bytes that do not depend on the machine or the worker count.
    unit_episodes: episodes per work unit: the granularity of parallelism and resumption (not of the output).
    progress: called after each committed unit with a dict (units, episodes and steps done and in total, seconds)."""
    encoding = encode.parse(encoding) if isinstance(encoding, str) else encoding
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    workers, unit_episodes = int(workers), int(unit_episodes)
    if threads is None:  # every CPU busy, none oversubscribed
        threads = 1 if encoding.codec == "av1" else max(1, cpus // max(1, workers))
    threads = int(threads)
    if workers < 1 or threads < 1 or unit_episodes < 1:
        raise ValueError("workers, threads and unit_episodes are positive")
    if workers * threads > cpus:
        raise ValueError(f"{workers} workers x {threads} encoder threads exceed the {cpus} CPUs available")
    if encoding.codec == "av1" and threads != 1:
        raise ValueError("SVT-AV1 takes no exact thread count: convert AV1 with threads=1 and more workers")
    destination = Path(destination).absolute()
    if destination.exists():
        raise DataError(f"{destination} exists: a conversion is written once, into a new directory")
    if not len(dataset):
        raise DataError("No episodes to convert")
    started = time.monotonic()
    plan = _plan(dataset, streams, rate, encoding, verify, threads, unit_episodes)
    work = destination.parent / f".{destination.name}.partial"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _Workspace(work, plan["key"], destination) as space:
        try:
            with _executor(dataset, workers, threads) as executor:
                units = space.units(plan, executor)
                results, groups_split = space.run(plan, units, executor, progress, started)
            receipt = _finish(dataset, space.dataset, plan, units, results, groups_split, space.receipts)
            receipt.update(workers=workers, seconds=round(time.monotonic() - started, 3))
            receipt["publish_seconds"] = round(space.publish_seconds, 3)  # copying staged blobs and rows in order
            receipt["staged_media_bytes"] = space.staged_bytes  # held beside the packs until publication
            receipt["resumed_units"] = space.resumed
            receipt["completed_at"] = datetime.now(UTC).isoformat()
            (space.dataset / RECEIPT).write_text(json.dumps(receipt, indent=2))
            space.publish()
        except DataError as exc:
            if not isinstance(exc, _Stale):
                space.discard()  # the source breaks the contract: the same conversion would fail again
            raise
    return receipt


def _plan(
    dataset: RobotDataset,
    names: Sequence[str] | None,
    rate: float | None,
    encoding: Encoding,
    verify: bool,
    threads: int,
    unit_episodes: int,
) -> Plan:
    """What the conversion is, from the coordinator's view: streams, IDs, metadata, and the key that identifies its
    output (a resumed conversion must match it)."""
    from .. import __version__
    from ..composed import ComposedReader

    rows = _metadata_rows(dataset)
    reader = dataset.reader
    while isinstance(reader, ForwardingReader):
        reader = reader.base.reader
    if rows is None and isinstance(reader, ComposedReader):
        raise DataError(
            "Composed conversion requires complete indexed metadata; supply authoritative metadata through "
            "collection(metadata=...).dataset() or convert parts separately"
        )
    first = dataset[0]
    every = names is None  # all streams: then every episode must hold the same ones
    names = list(first.streams) if every else list(names)
    if not names:
        raise DataError("No streams to convert")
    if TIME_COLUMN in names:
        raise DataError(f"A stream named {TIME_COLUMN!r} would share the steps table's time column; rename it")
    missing = [n for n in names if n not in first.streams]
    if missing:
        raise DataError(f"{first.id}: no stream {missing[0]!r}")
    records = [n for n in names if isinstance(first[n], RecordStream)]
    if len(records) == len(names):
        raise DataError("Records index the steps of converted streams; choose at least one step stream too")
    images = sorted(n for n in names if first[n].spec.kind == "image")
    generated = {_image_column(encoding, n) for n in images} | (
        {f"pts.{n}" for n in images} if encoding.video else set()
    )
    if generated & set(names):
        raise DataError(f"Streams {sorted(generated & set(names))} would share the image columns; rename them")
    columns: dict[
        str, Column
    ] = {}  # each value stream's sample shape and dtype, from the first episode, for every unit
    for name in names:
        stream = first[name]
        if name not in images and not isinstance(stream, RecordStream):
            _column(stream, range(min(len(stream), 1)), columns)  # an empty first episode is an error
    metadata = _metadata_columns(rows)
    qualified = _qualified_ids(dataset)
    reserved = (
        {"id", "start", "length"}
        | {f"video.{n}" for n in images}
        | ({f"framemap.{n}" for n in images} if encoding.video else set())
        | ({"source_episode_id"} if qualified else set())
    )
    if metadata.keys() & reserved:
        raise DataError(f"Episode metadata conflicts with generated columns: {sorted(metadata.keys() & reserved)}")
    identity = {
        "schema": SCHEMA,
        "epishelf": __version__,
        "source": _json_safe(dataset.spec),
        "episodes": len(dataset),
        "ids": qualified or ([str(row.get("id")) for row in rows] if rows is not None else None),
        "streams": names,
        "every": every,
        "rate": rate,
        "encoding": str(encoding),
        "threads": threads if encoding.codec == "h264" else None,  # only x264's bytes depend on it
        "encoder": encode.REVISION if encoding.video and encoding.codec != "copy" else None,
        "unit_episodes": unit_episodes,
        "verify": verify,
    }
    if encoding.video:  # units written without frame maps (or in another format) are not resumed
        identity["frame_maps"] = encode.FRAME_MAP
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return {
        "key": key,
        "identity": identity,
        "names": names,
        "every": every,
        "images": images,
        "records": records,
        "rate": rate,
        "encoding": encoding,
        "threads": threads,
        "verify": verify,
        "unit_episodes": unit_episodes,
        "metadata": metadata,
        "columns": {n: [list(shape), dtype.str] for n, (shape, dtype) in columns.items()},
        "qualified": qualified,
        "count": len(dataset),
    }


# --- the dataset ---


def _finish(
    dataset: RobotDataset,
    target: Path,
    plan: Plan,
    units: Sequence[Unit],
    results: Sequence[UnitResult],
    groups_split: int,
    unit_dirs: Path,
) -> dict[str, JSON]:
    """Episode table and mapping from the committed units; a structural check of the whole; the receipt."""
    from .. import __version__

    names, encoding = plan["names"], plan["encoding"]
    first = results[0]
    specs = {n: _Spec(**first["specs"][n]) for n in names}
    semantics = {n: [s for r in results for s in r["semantics"][n]] for n in names}
    frame_shapes = {n: {tuple(s) for r in results for s in r["frame_shapes"].get(n, [])} for n in plan["images"]}
    mapping, varying = _mapping(
        dataset.spec, specs, semantics, _columns(first), frame_shapes, encoding, plan["rate"], plan["records"]
    )
    episodes: dict[str, list[JSON]] = {
        "id": [i for r in results for i in r["ids"]],
        "start": [r["start"] + s for r in results for s in np.r_[0, np.cumsum(r["lengths"])[:-1]].tolist()],
        "length": [n for r in results for n in r["lengths"]],
    }
    for column in first["refs"]:
        episodes[column] = [ref for r in results for ref in r["refs"][column]]
    map_columns = list(first.get("maps", []))
    if plan["qualified"]:
        episodes["source_episode_id"] = [i for r in results for i in r["source_ids"]]
    metadata = plan["metadata"]
    collisions = metadata.keys() & (episodes.keys() | varying.keys())
    if collisions:
        raise DataError(f"Episode metadata conflicts with generated columns: {sorted(collisions)}")
    table = pa.table({**episodes, **varying, **metadata})
    if map_columns:  # frame maps streamed from the units' tables in fixed batches: bounded memory at any scale
        _write_with_maps(target / "episodes.arrow", table, map_columns, unit_dirs, results)
    else:
        write_arrow(target / "episodes.arrow", table.combine_chunks())
    (target / MAPPING).write_text(json.dumps(mapping, indent=2))
    _check_structure(target, episodes)
    if plan["records"]:
        _source_layer(target, plan, results, semantics, episodes, dataset.spec)
    receipt: dict[str, JSON] = {
        "schema": SCHEMA,
        "epishelf": __version__,
        "source": _json_safe(dataset.spec),
        "streams": names,
        "images": plan["images"],
        "records": plan["records"],
        "encoding": str(encoding) if plan["images"] else None,
        "rate": plan["rate"],
        "episodes": len(episodes["id"]),
        "steps": sum(episodes["length"]),
        "threads": plan["threads"],
        "unit_episodes": plan["unit_episodes"],
        "units": len(units),
        "media_groups_split": groups_split,
        "bytes": sum(p.stat().st_size for p in target.rglob("*") if p.is_file()),
        "open": "RobotDataset.open(path)",
    }
    if plan["verify"]:
        checks = []
        for r in results:
            check = r["verification"]
            assert check is not None  # every unit verified: verify is part of the conversion's key
            checks.append(check)
        receipt["verification"] = _merge_verification(checks)
    return receipt


def _source_layer(
    target: Path,
    plan: Plan,
    results: Sequence[UnitResult],
    semantics: Mapping[str, Sequence[Mapping[str, JSON]]],
    episodes: Mapping[str, Sequence[JSON]],
    source: Spec,
) -> None:
    """The source's record streams as the dataset's annotation layer `layers/source`: the units' layers merged, in
    order, against the converted episodes (identity join, every episode covered)."""
    records: dict[str, dict[str, JSON]] = {name: {} for name in plan["records"]}
    for result in results:
        unit = layers.Layer(target.parent / "units" / f"{result['unit']:05d}" / "layer")
        for name in plan["records"]:
            for episode in result["ids"]:
                records[name][episode] = unit.records(name, episode)
    shared: dict[str, dict[str, JSON]] = {}
    for name in plan["records"]:
        rows = [{k: v for k, v in row.items() if k != "index_kind"} for row in semantics[name]]
        common = {k: rows[0][k] for k in rows[0] if all(k in r and r[k] == rows[0][k] for r in rows)} if rows else {}
        shared[name] = common
        if any(set(r) != set(common) for r in rows):
            shared[name]["per_episode"] = {
                e: {k: v for k, v in r.items() if k not in common} for e, r in zip(episodes["id"], rows)
            }
    steps = [n for n in plan["names"] if n not in plan["records"]]
    from ..brcd import BRCDReader
    from ..dataset import RobotDataset

    converted = RobotDataset(BRCDReader(target, mapping=target / MAPPING), spec={})
    annotated = [
        (e, n, layers.episode_fingerprint(converted, i))
        for i, (e, n) in enumerate(zip(episodes["id"], episodes["length"]))
    ]
    layers.write_layer_rows(
        target / "layers" / "source",
        annotated,
        "episode/frame",
        steps[0],
        records,
        name="source",
        revision=plan["key"],
        join={"evidence": "identity: written by the conversion from the same source episodes", "method": "convert"},
        semantics=shared,
        provenance={"source": _json_safe(source), "conversion": SCHEMA},
        clock_renames={},
        release=_release(source),
    )


def _release(spec: Spec) -> dict[str, JSON] | None:
    """The catalog collection (address and pinned source) a source was loaded from, as layer provenance."""
    if not isinstance(spec, dict) or "address" not in spec:
        return None
    return {"address": spec["address"], **spec["source"]}


class _Spec:
    """A stream's first spec as a unit recorded it (what the mapping needs)."""

    def __init__(self, kind: str, units: str | None, clock: str, dtype: str, shape: Sequence[int]) -> None:
        self.kind, self.units, self.clock, self.dtype, self.shape = kind, units, clock, dtype, tuple(shape)


def _check_structure(target: Path, episodes: Mapping[str, Sequence[JSON]]) -> None:
    """The assembled dataset opens, in order, with every episode's ID and length, and the steps table holds exactly
    their steps. Unit verification already read each unit's media and values back."""
    from ..brcd import BRCDReader

    reader = BRCDReader(target, mapping=target / MAPPING)
    if reader.ids != episodes["id"]:
        raise DataError("The assembled episode table differs from the converted units")
    total = sum(episodes["length"])
    steps = reader.step_table
    assert steps is not None  # a conversion writes the per-step layout
    if len(steps) != total:
        raise DataError(f"The steps table holds {len(steps)} rows for {total} steps")


EPISODE_BATCH = 65536  # episode-table rows per record batch when frame maps are streamed


def _write_with_maps(
    path: Path, table: pa.Table, columns: list[str], unit_dirs: Path, results: Sequence[UnitResult]
) -> None:
    """The episode table with its frame-map columns as Arrow IPC, in batches of EPISODE_BATCH rows. Units' map
    tables are read one at a time and released once written; every batch is gathered into fresh buffers
    (``take``), so its bytes depend on neither the unit split nor the buffers it came from."""
    schema = pa.schema([*table.schema, *(pa.field(c, pa.large_string()) for c in columns)])
    units = iter(results)
    pending: list[pa.Table] = []
    have = done = 0
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, schema) as writer:
        while done < len(table):
            while have < min(EPISODE_BATCH, len(table) - done):
                pending.append(_unit_maps(unit_dirs, next(units)["unit"]).select(columns))
                have += len(pending[-1])
            n = min(EPISODE_BATCH, len(table) - done)
            maps = pa.concat_tables(pending)
            part = pa.Table.from_arrays([*table.slice(done, n).columns, *maps.slice(0, n).columns], schema=schema)
            writer.write_table(part.take(pa.array(np.arange(n))))
            rest = maps.slice(n)
            del part, maps  # the written batch's inputs, before the next one fills
            pending, have, done = ([rest] if len(rest) else []), have - n, done + n
            del rest
        if not len(table):
            writer.write_table(schema.empty_table())


def _unit_maps(unit_dirs: Path, unit: int) -> pa.Table:
    """A committed unit's frame maps, read into memory (no mapping kept open per unit)."""
    from .unit import FRAME_MAPS

    with pa.OSFile(str(unit_dirs / f"{unit:05d}" / FRAME_MAPS), "rb") as f:
        return pa.ipc.open_stream(f).read_all()


def _image_column(encoding: Encoding, name: str) -> str:
    return f"frames.{name}" if encoding.frames else f"video.{name}"


def _metadata_rows(dataset: RobotDataset) -> list[Row] | None:
    """The reader's metadata-only episode index (a collection's, when converting one), or None without one."""
    rows = dataset._reader.episode_metadata()
    if rows is None:
        return None
    if len(rows) != len(dataset):
        raise DataError(f"Episode metadata has {len(rows)} rows for {len(dataset)} episodes")
    return rows


def _metadata_columns(rows: Sequence[Row] | None) -> dict[str, pa.Array]:
    """Metadata rows as episode-table columns: scalars kept, anything else (or a column of mixed types) as JSON
    text."""
    if rows is None:
        return {}
    keys = sorted(
        k
        for k in {k for row in rows for k in row}
        if k not in {"id", "start", "length"} and not k.startswith("video.")
    )
    columns: dict[str, pa.Array] = {}
    for key in keys:
        values = [row.get(key) for row in rows]
        try:
            if any(isinstance(v, (dict, list, tuple)) for v in values):
                raise TypeError
            columns[key] = pa.array(values)
        except (TypeError, pa.ArrowException):
            columns[key] = pa.array([json.dumps(_json_safe(v), sort_keys=True) for v in values])
    return columns


def _qualified_ids(dataset: RobotDataset) -> list[str] | None:
    """For a collection whose episodes repeat a local ID (a union of sources), IDs qualified by source and revision;
    else None (the episodes keep their own IDs)."""
    collection = getattr(dataset.reader, "collection", None)
    if collection is None:
        return None
    keys = collection.keys
    if len({k.episode for k in keys}) == len(keys):
        return None
    return [f"{k.source}@{k.revision}/{k.episode}" for k in keys]


def _merge_verification(units: Sequence[Mapping[str, JSON]]) -> dict[str, JSON]:
    """Unit verifications as one: counts summed, the worst PSNR and the largest difference per lossy stream."""
    lossy: dict[str, dict[str, JSON]] = {}
    for unit in units:
        for name, stats in unit["lossy"].items():
            merged = lossy.setdefault(name, {"psnr_db_min": None, "max_abs_diff": 0})
            merged["max_abs_diff"] = max(merged["max_abs_diff"], stats["max_abs_diff"])
            if stats["psnr_db_min"] is not None:
                low = merged["psnr_db_min"]
                merged["psnr_db_min"] = stats["psnr_db_min"] if low is None else min(low, stats["psnr_db_min"])
    result: dict[str, JSON] = {
        "episodes": sum(u["episodes"] for u in units),
        "samples_compared": sum(u["samples_compared"] for u in units),
        "result": "equal",
    }
    if "records_compared" in units[0]:
        result["records_compared"] = sum(u["records_compared"] for u in units)
    if lossy:
        result.update(result="values and lossless images equal; lossy images measured", lossy=lossy)
    return result

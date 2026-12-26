"""Writing one work unit: its episodes' step rows, media blobs and records, staged and read back against the source."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from .. import layers
from ..brcd import SCHEMA as BRCD_SCHEMA
from ..brcd import STREAM_KINDS
from ..core import DataError, EvidenceRef, RecordStream
from ..fsio import atomic_json, write_arrow
from ..media import encode

SCHEMA = "epishelf/conversion@2"
STEPS = "steps.arrow"
FRAME_MAPS = "framemaps.arrow"  # a unit's frame maps, one row per episode
_READ_CHUNK = 256  # samples per read: bounds memory for long image streams
_BATCH_ROWS = 1 << 16
_BATCH_BYTES = 16 << 20  # Arrow payload per pending batch; a single larger row is indivisible
_READ_BYTES = 16 << 20
TIME_COLUMN = "time_ns"  # the steps table's source time index; no converted stream may take the name

if TYPE_CHECKING:
    from typing import NotRequired, TypedDict

    from .._typing import JSON, MediaFile, PathLike, Samples
    from ..core import Episode, Record, Stream, StreamSpec
    from ..dataset import RobotDataset
    from ..media.encode import Encoding
    from . import _Spec

    Column = tuple[tuple[int, ...], np.dtype]  # a value stream's sample shape and dtype
    # one PNG reference per step, or a video's (reference, stored PTS, frame map)
    Frames = list[str] | tuple[str, list[float], str | None]
    Blob = list[JSON]  # [member key, staged relative path, size, placement group]

    class Plan(TypedDict):
        """A conversion as the coordinator plans it (`_plan`): its identity and key, and what every unit shares."""

        key: str
        identity: dict[str, JSON]
        names: list[str]
        every: bool
        images: list[str]
        records: list[str]
        rate: float | None
        encoding: Encoding
        threads: int
        verify: bool
        unit_episodes: int
        metadata: dict[str, pa.Array]  # episode-table columns from the reader's metadata
        columns: dict[str, list[JSON]]  # [shape, dtype string] per value stream
        qualified: list[str] | None
        count: int

    class UnitShared(TypedDict):
        """What every unit's task holds: the plan's part a worker needs."""

        names: list[str]
        every: bool
        images: list[str]
        records: list[str]
        rate: float | None
        encoding: str
        threads: int
        verify: bool
        columns: dict[str, list[JSON]]  # [shape, dtype string] per value stream
        units: int
        key: str
        root: str

    class UnitTask(UnitShared):
        """What a worker needs to convert one unit (pickled to it): the shared part and the unit's episodes."""

        index: int
        lo: int
        hi: int
        ids: list[str] | None

    class UnitResult(TypedDict):
        """A unit's receipt (`units/<unit>.json`), as written and read back; `start` is set when it is committed."""

        key: str
        unit: int
        lo: int
        hi: int
        ids: list[str]
        source_ids: list[str]
        lengths: list[int]
        refs: dict[str, list[str]]  # video references
        maps: list[str]  # frame-map columns, in the unit's FRAME_MAPS table
        semantics: dict[str, list[dict[str, JSON]]]
        specs: dict[str, dict[str, JSON]]
        columns: dict[str, list[JSON]]
        frame_shapes: dict[str, list[list[int]]]
        schema: str
        schema_text: str
        blobs: list[Blob]
        verification: dict[str, JSON] | None
        source_fingerprint: str
        start: NotRequired[int]


def _fingerprint(dataset: RobotDataset, arguments: tuple[int, int, Sequence[str], bool]) -> str:
    """A digest of what the source gives for episodes [lo, hi): IDs, lengths, every stream's spec, semantics and time
    index, and the samples at the first, middle and last step. A resumed unit must match it; a reader opened with other options
    (another mapping column, say) usually does not, even under an unchanged spec."""
    lo, hi, names, every = arguments
    digest = hashlib.sha256()
    for e in range(lo, hi):
        episode = dataset[e]
        digest.update(json.dumps([str(episode.id), {n: len(episode[n]) for n in names}]).encode())
        if every:  # all streams: one more or fewer is another conversion
            digest.update(json.dumps(sorted(episode.streams)).encode())
        for name in names:
            stream = episode[name]
            spec = {**_spec_fields(stream.spec), "semantics": _json_safe(dict(stream.spec.semantics))}
            digest.update(json.dumps(spec, sort_keys=True).encode())
            if isinstance(stream, RecordStream):  # every record, as its layer stores it
                digest.update(json.dumps(layers.canonical(stream.records)).encode())
                continue
            times = stream.time_index  # converted into time_ns (or stated by rate): part of what a unit holds
            digest.update(b"no time index" if times is None else times.clock.encode() + times.ns.tobytes())
            n = len(stream)
            for value in stream.read_many(sorted({0, n // 2, n - 1}) if n else []):
                value = np.asarray(value)
                digest.update(f"{value.dtype.str}{value.shape}".encode())
                digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


# --- one work unit ---


class _Blobs:
    """A unit's encoded media, staged as files under `blobs/` in the order and with the placement groups a single
    pack writer would receive them: `added` lists (member key, relative path, size, group)."""

    def __init__(self, root: Path) -> None:
        self.root: Path = root
        self.added: list[Blob] = []

    def _path(self, key: str) -> str:
        parts = key.split("/")
        if "\\" in key or any(part in {"", ".", ".."} for part in parts):  # stream names reach the key
            raise DataError(f"blob key {key!r}: empty, '.' or '..' path segments or backslashes")
        relative = f"blobs/{key}"
        target = (self.root / relative).resolve()
        if not target.is_relative_to((self.root / "blobs").resolve()):
            raise DataError(f"blob key {key!r} leaves the unit's staging directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        return relative

    def add(self, key: str, data: bytes, *, group: str | None = None) -> str:
        relative = self._path(key)
        (self.root / relative).write_bytes(data)
        self.added.append([key, relative, len(data), group])
        return relative

    def add_file(self, key: str, source: PathLike | MediaFile, *, group: str | None = None) -> str:
        relative = self._path(key)
        if isinstance(source, (str, os.PathLike)):
            os.replace(source, self.root / relative)  # a temporary encode: moved, not copied
        else:
            with open(self.root / relative, "wb") as out:
                shutil.copyfileobj(source, out, 1 << 20)
        self.added.append([key, relative, (self.root / relative).stat().st_size, group])
        return relative


def _unit(dataset: RobotDataset, task: UnitTask) -> UnitResult:
    """Convert episodes [lo, hi) into `stage/<unit>/`, a BRCD dataset of their own: the unit's step rows
    (`steps.arrow`), its encoded media as staged blob files (`blobs/`, referenced by relative path) and an episode
    table used to read them back. Then rename it to `units/<unit>/` and write the unit receipt, last. The
    coordinator later copies the blobs, in episode order, into the dataset's packs."""
    k, lo, hi = task["index"], task["lo"], task["hi"]
    root = Path(task["root"])
    stage = root / "stage" / f"{k:05d}"
    shutil.rmtree(stage, ignore_errors=True)
    encoding = encode.parse(task["encoding"])
    names, images, rate, every = task["names"], set(task["images"]), task["rate"], task["every"]
    records = task["records"]
    steps = [n for n in names if n not in records]  # step streams: one row holds one step of each
    stage.mkdir(parents=True)
    specs: dict[str, StreamSpec] = {}
    semantics: dict[str, list[dict[str, JSON]]] = {n: [] for n in names}
    frame_shapes: dict[str, set[tuple[int, ...]]] = {}
    columns: dict[str, Column] = {n: (tuple(shape), np.dtype(dtype)) for n, (shape, dtype) in task["columns"].items()}
    refs: dict[str, list[str]] = {} if encoding.frames else {f"video.{n}": [] for n in sorted(images)}
    maps: dict[str, list[str | None]] = {} if encoding.frames else {f"framemap.{n}": [] for n in sorted(images)}
    unit_records: dict[str, dict[str, Sequence[Record]]] = {n: {} for n in records}  # stream -> output ID -> records
    ids: list[str] = []
    source_ids: list[str] = []
    lengths: list[int] = []
    seen: set[str] = set()
    copied: dict[str, tuple[str, list[float], encode.SpanMap | None]] = {}
    encode_rate = float(rate) if rate is not None else 1.0  # blob timing: frame i at i / encode_rate
    packs = _Blobs(stage)
    with ExitStack() as resources:
        writer = _StepWriter(resources, stage / STEPS)
        for position in range(lo, hi):
            episode = dataset[position]
            if every and set(episode.streams) != set(names):
                raise DataError(
                    f"{episode.id}: streams {sorted(set(episode.streams) ^ set(names))} are in some episodes only; "
                    "choose streams="
                )
            out_id = task["ids"][position - lo] if task["ids"] else str(episode.id)
            if out_id in seen:
                raise DataError(f"Episode ID {out_id!r} repeats; convert the sources separately")
            seen.add(out_id)
            length = _check_episode(episode, steps)
            step_clock = episode[steps[0]].spec.clock
            table: dict[str, pa.Array] = {}
            for name in names:
                stream = episode[name]
                spec = specs.setdefault(name, stream.spec)
                if any(getattr(stream.spec, key) != getattr(spec, key) for key in ("kind", "units", "clock")):
                    raise DataError(f"{episode.id}/{name}: kind, units or clock differ from the first episode")
                semantics[name].append(_json_safe(dict(stream.spec.semantics)))
                if name in records:
                    unit_records[name][out_id] = _records(episode, name, step_clock)
                elif name in images:
                    prefix = f"{position:08d}/{name}"
                    cells, size = _images(
                        stream, length, packs, prefix, stage, encode_rate, encoding, copied, task["threads"]
                    )
                    if encoding.frames:
                        table[f"frames.{name}"] = pa.array(cells, pa.string())
                    else:
                        ref, pts, frame_map = cells
                        refs[f"video.{name}"].append(ref)
                        maps[f"framemap.{name}"].append(frame_map)
                        table[f"pts.{name}"] = pa.array(pts, pa.float64())
                    shapes = frame_shapes.setdefault(name, set())
                    if size is not None:  # an empty PNG stream has no frame to size
                        shapes.add(tuple(size))
                else:
                    _column(stream, range(min(length, 1)), columns)  # actual dtype/shape, never inferred from spec
            for batch in _step_batches(episode, steps, length, table, columns):
                writer.add(batch, episode.id)
            ids.append(out_id)
            source_ids.append(str(episode.id))
            lengths.append(length)
        writer.flush()
        schema = writer.schema
        assert schema is not None  # a unit has episodes, and each writes at least one (possibly empty) batch
    starts = np.r_[0, np.cumsum(lengths)[:-1]].astype(np.int64).tolist()
    episodes = pa.table(
        {"id": ids, "start": pa.array(starts, pa.int64()), "length": lengths, **refs}
        | {c: pa.array(v, pa.large_string()) for c, v in maps.items()}
    )
    if maps:  # read back by the coordinator from disk, so it never holds every map in memory
        write_arrow(stage / FRAME_MAPS, pa.table({c: pa.array(v, pa.large_string()) for c, v in maps.items()}))
    if records:  # the unit's records as a layer of its own; the coordinator merges them into layers/source
        layers.write_layer_rows(
            stage / "layer", [(i, n, "") for i, n in zip(ids, lengths)], "episode/frame", steps[0], unit_records,
            name="source", revision="unit", join={"evidence": "identity: the converted episodes"}, semantics={},
            provenance={},
            clock_renames={step_clock: "episode/frame"},
        )  # fmt: skip
    result: UnitResult = {
        "key": task["key"],
        "unit": k,
        "lo": lo,
        "hi": hi,
        "ids": ids,
        "source_ids": source_ids,
        "lengths": lengths,
        "refs": refs,
        "maps": sorted(maps),
        "semantics": semantics,
        "specs": {n: _spec_fields(s) for n, s in specs.items()},
        "columns": {n: [list(shape), dtype.name] for n, (shape, dtype) in columns.items()},
        "frame_shapes": {n: sorted(list(s) for s in shapes) for n, shapes in frame_shapes.items()},
        "schema": schema.serialize().to_pybytes().hex(),
        "schema_text": str(schema),
        "blobs": packs.added,
        "verification": None,
        "source_fingerprint": _fingerprint(dataset, (lo, hi, names, every)),
    }
    if task["verify"]:
        write_arrow(stage / "episodes.arrow", episodes)
        mapping, _ = _mapping({}, specs, semantics, _columns(result), frame_shapes, encoding, rate, records)
        result["verification"] = _verify(dataset, lo, stage, mapping, ids, sorted(images), encoding, records)
    done = root / "units" / f"{k:05d}"
    shutil.rmtree(done, ignore_errors=True)  # an earlier attempt that wrote no receipt
    os.replace(stage, done)
    atomic_json(root / "units" / f"{k:05d}.json", result)  # last: a unit without its receipt is converted again
    return result


def _spec_fields(spec: StreamSpec) -> dict[str, JSON]:
    return {
        "kind": spec.kind,
        "units": spec.units,
        "clock": spec.clock,
        "dtype": spec.dtype,
        "shape": list(spec.shape),
    }


def _columns(result: UnitResult) -> dict[str, Column]:
    return {n: (tuple(shape), np.dtype(dtype)) for n, (shape, dtype) in result["columns"].items()}


# --- per episode ---


def _byte_bounded(rows: pa.Table) -> Iterator[pa.Table]:
    """An episode's rows in pieces of at most _BATCH_BYTES (a single larger row is indivisible) and _BATCH_ROWS."""
    if not len(rows):
        yield rows
        return
    per_row = max(1, -(-rows.nbytes // len(rows)))
    size = max(1, min(_BATCH_ROWS, _BATCH_BYTES // per_row))
    for lo in range(0, len(rows), size):
        yield rows.slice(lo, size)


def _step_batches(
    episode: Episode,
    names: Sequence[str],
    length: int,
    media_columns: Mapping[str, pa.Array],
    columns: dict[str, Column],
) -> Iterator[pa.Table]:
    """Yield bounded Arrow tables; media references/PTS have already been prepared."""
    numeric = [name for name in names if name in columns]
    time_index = episode[names[0]].time_index
    row_bytes = 8 + sum(int(np.prod(columns[n][0])) * columns[n][1].itemsize for n in numeric)
    row_bytes += sum(max(1, c.nbytes // max(1, len(c))) for c in media_columns.values())
    chunk_rows = max(1, min(_BATCH_ROWS, _BATCH_BYTES // max(1, row_bytes)))
    for lo in range(0, max(1, length), chunk_rows):
        hi = min(length, lo + chunk_rows)
        batch = {key: col.slice(lo, hi - lo) for key, col in media_columns.items()}
        for name in numeric:
            batch[name] = _column(episode[name], range(lo, hi), columns)
        batch[TIME_COLUMN] = pa.array(
            time_index.ns[lo:hi] if time_index is not None else np.full(hi - lo, -1), pa.int64()
        )
        yield pa.table(batch)


def _mapping(
    source: JSON,
    specs: Mapping[str, StreamSpec | _Spec],
    semantics: Mapping[str, Sequence[Mapping[str, JSON]]],
    columns: Mapping[str, Column],
    frame_shapes: Mapping[str, set[tuple[int, ...]]],
    encoding: Encoding,
    rate: float | None,
    records: Sequence[str] = (),
) -> tuple[dict[str, JSON], dict[str, pa.Array]]:
    """Build the stream mapping and episode-specific semantics without writing files. Record streams are not in the
    mapping: they go to the annotation layer."""
    specs = {n: s for n, s in specs.items() if n not in records}
    shared, varying = _split_semantics({n: v for n, v in semantics.items() if n not in records})
    mapping: dict[str, JSON] = {
        "schema": BRCD_SCHEMA,
        "episodes": {"table": "episodes.arrow", "id": "id"},
        "steps": {"table": STEPS, "start": "start", "length": "length"},
        "streams": {
            name: _stream_mapping(
                name,
                spec,
                shared[name],
                encoding if spec.kind == "image" else None,
                columns.get(name),
                frame_shapes.get(name),
            )
            for name, spec in specs.items()
        },
        "provenance": {"source": _json_safe(source), "conversion": SCHEMA, "encoding": str(encoding)},
    }
    for column in varying:
        mapping["streams"][column.removeprefix("semantics.")]["semantics"]["per_episode"] = f"episodes.{column}"
    if rate is not None:
        mapping["rate"] = float(rate)
    return mapping, varying


def _check_episode(episode: Episode, names: Sequence[str]) -> int:
    missing = [n for n in names if n not in episode.streams]
    if missing:
        raise DataError(f"{episode.id}: no stream {missing[0]!r}")
    for name in names:
        if isinstance(episode[name], RecordStream):
            raise DataError(f"{name}: a record stream holds intervals, not steps; leave it out with streams=")
    clocks = {episode[n].spec.clock for n in names}
    lengths = {len(episode[n]) for n in names}
    if len(clocks) > 1 or len(lengths) > 1:
        detail = ", ".join(f"{n}: {episode[n].spec.clock}, {len(episode[n])}" for n in names)
        raise DataError(
            f"{episode.id}: a per-step row needs one clock and length for every stream ({detail}); choose streams="
        )
    times = [episode[n].time_index for n in names]
    first = times[0]
    for name, other in zip(names[1:], times[1:]):
        if first is None or other is None:
            same = first is None and other is None
        else:
            same = other.clock == first.clock and np.array_equal(other.ns, first.ns)
        if not same:  # one time column per row: a stream with other times would lose them
            raise DataError(f"{episode.id}: {name} has other timestamps than {names[0]}; convert them separately")
    return lengths.pop()


class _StepWriter:
    """Coalesce small episodes without buffering an episode or an unbounded number of bytes."""

    def __init__(self, resources: ExitStack, path: Path) -> None:
        self.resources, self.path = resources, path
        self.writer: pa.RecordBatchStreamWriter | None = None
        self.schema: pa.Schema | None = None
        self.pending: list[pa.Table] = []
        self.rows, self.bytes = 0, 0

    def add(self, table: pa.Table, episode: str) -> None:
        if self.schema is None:
            self.schema = table.schema
            sink = self.resources.enter_context(pa.OSFile(str(self.path), "wb"))
            self.writer = self.resources.enter_context(pa.ipc.new_stream(sink, self.schema))
        elif not table.schema.equals(self.schema):
            raise DataError(f"{episode}: value types differ from the first episode ({table.schema} vs {self.schema})")
        if self.rows + len(table) > _BATCH_ROWS or self.bytes + table.nbytes > _BATCH_BYTES:
            self.flush()
        self.pending.append(table)
        self.rows += len(table)
        self.bytes += table.nbytes
        if self.rows >= _BATCH_ROWS or self.bytes >= _BATCH_BYTES:
            self.flush()

    def flush(self) -> None:
        if self.pending:
            assert self.writer is not None  # opened by the first add
            self.writer.write_table(pa.concat_tables(self.pending).combine_chunks(), max_chunksize=_BATCH_ROWS)
            self.pending.clear()
            self.rows = self.bytes = 0


def _chunks(stream: Stream, length: int) -> Iterator[Samples]:
    if not length:
        return
    first = stream.read_many([0])
    yield first
    rows = max(1, min(_READ_CHUNK, _READ_BYTES // max(1, np.asarray(first[0]).nbytes)))
    for lo in range(1, length, rows):
        yield stream.read_many(range(lo, min(length, lo + rows)))


def _column(stream: Stream, indices: range, seen: dict[str, Column]) -> pa.Array:
    """One stream of one episode as an Arrow column: fixed-size lists for each dimension of the sample shape."""
    length = len(indices)
    values = stream.read_many(indices)
    name = stream.spec.name
    if len(values):
        arrays = values if isinstance(values, np.ndarray) else [np.asarray(v) for v in values]
        shapes = {(v.shape, v.dtype.str) for v in arrays}
        if len(shapes) > 1:
            raise DataError(f"{name}: samples of different shapes or dtypes {sorted(shapes)[:3]}; not one column")
        shape, dtype = arrays[0].shape, arrays[0].dtype
        if dtype.kind not in "biuf":
            raise DataError(f"{name}: {dtype} values are not numeric; leave the stream out with streams=")
        if seen.setdefault(name, (shape, dtype)) != (shape, dtype):
            raise DataError(f"{name}: sample shape or dtype differs from the first episode")
        stacked = arrays.copy() if isinstance(arrays, np.ndarray) else np.stack(arrays)
        flat = stacked.reshape(-1)  # own the buffer until the pending batch is written
    elif name in seen:
        shape, dtype = seen[name]
        flat = np.empty(0, dtype)
    else:
        raise DataError(f"{name}: the first episode converted is empty; its sample shape is unknown")
    array = pa.array(flat)
    if (
        0 in shape
    ):  # no values in any row: empty lists (Arrow has no zero-size fixed list); the mapping holds the shape
        return pa.ListArray.from_arrays(pa.array(np.zeros(length + 1, np.int32), pa.int32()), array)
    for size in reversed(shape):
        array = pa.FixedSizeListArray.from_arrays(array, size)
    return array


def _images(
    stream: Stream,
    length: int,
    packs: _Blobs,
    prefix: str,
    work: Path,
    rate: float,
    encoding: Encoding,
    copied: dict[str, tuple[str, list[float], encode.SpanMap | None]],
    threads: int,
) -> tuple[Frames, tuple[int, ...] | None]:
    """An RGB image stream of one episode -> its blobs. Returns ((reference, stored PTS, frame map) of a video, or one
    reference per step), and the frame shape."""
    name = stream.spec.name
    try:
        if encoding.codec == "copy":
            return _copy(stream, length, packs, prefix, copied)
        frames = (frame for chunk in _chunks(stream, length) for frame in chunk)
        if encoding.frames:
            refs: list[str] = []
            shape = None
            for step, frame in enumerate(frames):
                frame = np.asarray(frame)
                if shape is not None and frame.shape != shape:
                    raise DataError("frame size changes within an episode")
                shape = frame.shape
                refs.append(
                    packs.add(
                        f"{prefix}/{step:06d}.png", encode.encode_png(encoding, frame), group=prefix.split("/", 1)[0]
                    )
                )
            return refs, shape
        path = work / f"encode.{encoding.container}"
        try:
            height, width = encode.encode_video(encoding, frames, path, rate, threads=threads)
            pts = encode.stored_pts(path)
            if len(pts) != length:
                raise DataError(f"the video holds {len(pts)} frames, not {length}")
            if length > 1 and min(np.diff(pts)) <= 0:  # reads select by time: every frame needs its own
                raise DataError(f"{encoding.container} stores frames {rate} Hz apart at one time; choose mp4")
            frame_map = encode.frame_map(path)
            ref = packs.add_file(f"{prefix}.{encoding.container}", path, group=prefix.split("/", 1)[0])
            return (ref, pts, frame_map), (
                height,
                width,
                3,
            )
        finally:
            path.unlink(missing_ok=True)
    except DataError as exc:
        raise DataError(f"{name}: {exc}") from exc


def _copy(
    stream: Stream,
    length: int,
    packs: _Blobs,
    prefix: str,
    copied: dict[str, tuple[str, list[float], encode.SpanMap | None]],
) -> tuple[tuple[str, list[float], str | None], tuple[int, ...]]:
    """The source's video, added to the packs once (episodes may share it) with each step's stored PTS and its frame
    map."""
    from ..media import VideoReader

    found = stream.encoded
    if found is None:
        raise DataError("the source holds no RGB video to copy; choose an encoding")
    media, seconds, tolerance = found
    if len(seconds) != length:
        raise DataError("the source's frame times do not cover the stream")
    key = str(media)
    if key not in copied:
        reader = VideoReader()
        try:
            with reader.open_media(media) as handle:
                stored = encode.stored_pts(handle)
                handle.seek(0)
                frame_map = encode.frame_map(handle)
                handle.seek(0)
                suffix = Path(key.split("::")[0] if "::" in key else key).suffix or ".video"
                ref = packs.add_file(f"{prefix}{suffix}", handle, group=prefix.split("/", 1)[0])
                copied[key] = ref, stored, None if frame_map is None else encode.SpanMap(frame_map)
        finally:
            reader.close()
    ref, stored, spans = copied[key]
    pts = encode.match_pts(stored, seconds, tolerance).tolist()
    frame_map = None if spans is None else spans.span(pts)  # the shared video's map, cut to this episode
    shape = np.asarray(stream.read_many([0])[0]).shape if length else stream.spec.shape
    return (ref, pts, frame_map), tuple(shape)


def _split_semantics(
    per_episode: Mapping[str, Sequence[Mapping[str, JSON]]],
) -> tuple[dict[str, dict[str, JSON]], dict[str, pa.Array]]:
    """Each stream's semantics: the fields equal in every episode (for the mapping), and per episode the others, as
    JSON text in an episode-table column `semantics.<stream>` (only for streams that have such fields)."""
    shared: dict[str, dict[str, JSON]] = {}
    varying: dict[str, pa.Array] = {}
    for name, rows in per_episode.items():
        keys = {k for row in rows for k in row}
        common = {k for k in keys if all(k in row and row[k] == rows[0][k] for row in rows)}
        shared[name] = {k: rows[0][k] for k in sorted(common)}
        if keys - common:
            column = [json.dumps({k: row.get(k) for k in sorted(keys - common)}, sort_keys=True) for row in rows]
            varying[f"semantics.{name}"] = pa.array(column)
    return shared, varying


def _stream_mapping(
    name: str,
    spec: StreamSpec | _Spec,
    semantics: Mapping[str, JSON],
    encoding: Encoding | None,
    sample: Column | None,
    frame_shapes: set[tuple[int, ...]] | None,
) -> dict[str, JSON]:
    entry: dict[str, JSON] = {"kind": spec.kind if spec.kind in STREAM_KINDS else "source"}
    if encoding is not None:
        assert frame_shapes is not None  # recorded for every image stream
        entry.update(
            {"frames": f"frames.{name}"}
            if encoding.frames
            else {"ref": f"video.{name}", "pts": f"pts.{name}", "frame_map": f"framemap.{name}"}
        )
        if len(frame_shapes) == 1:  # one frame size in every episode: the stream's sample shape
            entry["shape"] = list(next(iter(frame_shapes)))
    else:
        assert sample is not None  # every value stream has its column
        shape, dtype = sample
        entry.update({"column": name, "dtype": dtype.name, "shape": list(shape)})
    if spec.units is not None:
        entry["units"] = spec.units
    semantics = {
        **semantics,
        "converted_from": {"kind": spec.kind, "clock": spec.clock, "dtype": spec.dtype, "shape": list(spec.shape)},
    }
    entry["semantics"] = semantics
    return entry


def _records(episode: Episode, name: str, step_clock: str) -> tuple[Record, ...]:
    """An episode's records, which must count the steps' ordinals (evidence on that clock is renamed with it)."""
    stream = episode[name]
    if not isinstance(stream, RecordStream):
        raise DataError(f"{episode.id}/{name}: a record stream in the first episode, not in this one")
    kind = stream.index_kind
    if stream.spec.clock != step_clock or kind != "ordinal":
        raise DataError(
            f"{episode.id}/{name}: records on {stream.spec.clock} ({kind}); only records counting the converted "
            f"steps ({step_clock}, ordinal) convert"
        )
    clocks = {e.clock for r in stream.records for e in (r.evidence or ()) if isinstance(e, EvidenceRef)}
    if step_clock != "episode/frame" and "episode/frame" in clocks:  # renaming would merge two clocks
        raise DataError(
            f"{episode.id}/{name}: evidence on episode/frame would merge with the steps' clock {step_clock}, which "
            "converts to episode/frame; rename one of them"
        )
    return stream.records


def _json_safe(value: object) -> JSON:
    return json.loads(json.dumps(value, default=str))


def _verify(
    dataset: RobotDataset,
    lo: int,
    root: Path,
    mapping: dict[str, JSON],
    ids: Sequence[str],
    images: Sequence[str],
    encoding: Encoding,
    records: Sequence[str] = (),
) -> dict[str, JSON]:
    """Read a unit's output (the BRCD dataset at `root`, its records a layer at `root/layer`) back against source
    episodes lo, lo + 1, ...: sampled steps of step streams, every record of record streams."""
    from ..brcd import BRCDReader
    from ..dataset import RobotDataset

    converted = RobotDataset(BRCDReader(root, mapping=mapping), spec={})
    layer = layers.Layer(root / "layer") if records else None
    names = list(mapping["streams"])
    checked, compared = 0, 0
    lossy: dict[str, dict[str, JSON]] = {
        n: {"psnr_db_min": None, "max_abs_diff": 0} for n in images if not encoding.lossless
    }
    for e in range(len(ids)):
        source, target = dataset[lo + e], converted[e]
        if target.id != ids[e]:
            raise DataError(f"Converted episode {lo + e} is {target.id}, not {ids[e]}")
        for name in records:
            assert layer is not None  # opened above when there are records
            stream = source[name]
            assert isinstance(stream, RecordStream)  # checked when the unit was converted (_records)
            want = layers.canonical(stream.records, {source[names[0]].spec.clock: "episode/frame"})
            want.sort(key=lambda record: record[1])  # a layer stores records by start (stable)
            if layers.canonical(layer.records(name, ids[e])) != want:
                raise DataError(f"{source.id}/{name}: converted records differ from the source")
            compared += len(want)
        length = len(source[names[0]])
        steps = sorted({0, length // 2, length - 1}) if length else []
        for name in names:
            declared = source[name].spec.shape, target[name].spec.shape  # () on the target: per-episode sizes
            if all(declared) and declared[0] != declared[1]:
                raise DataError(f"{source.id}/{name}: converted sample shape {target[name].spec.shape} differs")
            if len(target[name]) != length:
                raise DataError(f"{source.id}/{name}: converted length differs")
            for want, got in zip(source[name].read_many(steps), target[name].read_many(steps)):
                want, got = np.asarray(want), np.asarray(got)
                if want.shape != got.shape:
                    raise DataError(f"{source.id}/{name}: converted sample shape {got.shape} differs")
                if name in lossy:
                    _difference(lossy[name], want, got)
                else:
                    nan = want.dtype.kind in "fc" and got.dtype.kind in "fc"  # an unchanged NaN is no difference
                    if not np.array_equal(want, got, equal_nan=nan):
                        raise DataError(f"{source.id}/{name}: converted samples differ from the source")
                checked += 1
    result = {"episodes": len(ids), "samples_compared": checked, "lossy": lossy}
    return {**result, "records_compared": compared} if records else result


def _difference(stats: dict[str, JSON], want: np.ndarray, got: np.ndarray) -> None:
    """Running worst PSNR (dB; null while every frame is equal) and largest absolute difference of 8-bit frames."""
    diff = np.abs(want.astype(np.int16) - got.astype(np.int16))
    stats["max_abs_diff"] = max(stats["max_abs_diff"], int(diff.max(initial=0)))
    mse = float(np.mean(diff.astype(np.float64) ** 2)) if diff.size else 0.0
    if mse:
        psnr = round(float(10 * np.log10(255.0**2 / mse)), 2)
        stats["psnr_db_min"] = psnr if stats["psnr_db_min"] is None else min(stats["psnr_db_min"], psnr)

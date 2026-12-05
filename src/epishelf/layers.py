"""Annotation layers: scoped record streams persisted beside (or apart from) the episodes they annotate.

A layer is a directory, inside a BRCD dataset at `layers/<name>/` or standalone:

    layer.json                  schema, name, revision, base {clock, stream, release?}, join,
                                streams {<name>: {table, payload, index_kind, semantics}}, provenance
    episodes.arrow              base_episode_id | length | fingerprint: one row per annotated episode
    records/NNNN.arrow          per stream (named by position; layer.json maps streams to tables): one row per record,
                                grouped by base episode in base order, then by start

A row in `episodes.arrow` is coverage: that episode is annotated (no records: an empty stream); a base episode with
no row gets no such stream. Opening checks each covered episode's `length` (of `base.stream`) against the base's
length index, so a layer opens on any selection of its base without opening episodes; reading an episode first
checks its `fingerprint` (see `episode_fingerprint`).

Record columns map 1:1 to `Record` / `EvidenceRef`: base_episode_id, record_id, start, stop, available_at
(nullable), evidence (nullable list of struct{source, available_at, clock, privileged}; a plain-string evidence
has a null clock), provenance (JSON text). The payload is typed: one `payload.<key>` column per key (strings stay
strings, NumPy arrays become fixed-size lists of their dtype); a key whose values cannot share one Arrow type is
stored as JSON text, which `layer.json` declares ("json"). Records count steps of the base's ordinal
clock (`base.clock`, measured by `base.stream`); there is no clock mapping yet, and records outside an episode are
an error. Records are keyed by base episode ID: there is no join table, and the join's evidence is a statement.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from .columnar import numpy_dtype
from .core import DataError, Episode, EvidenceRef, ForwardingReader, Record, RecordStream, index_of, split_batch
from .fsio import resolve_within, write_arrow

if TYPE_CHECKING:
    from ._typing import JSON, Episodes, FlatRead, Lengths, Media, PathLike, Payload, Samples, StreamIndex
    from .dataset import RobotDataset

SCHEMA = "epishelf/annotation-layer@1"
LAYER = "layer.json"
EVIDENCE = pa.list_(
    pa.struct(
        [("source", pa.string()), ("available_at", pa.int64()), ("clock", pa.string()), ("privileged", pa.bool_())]
    )
)
_COMMON = ("base_episode_id", "record_id", "start", "stop", "available_at", "evidence", "provenance")
_NULLABLE = {"available_at", "evidence"}


# --- the base an annotation layer is written against ---


def episode_fingerprint(dataset: Episodes, e: int) -> str:
    """A content hash of base episode `e`, computed without decoding video: the reader's `episode_fingerprint(e)`
    when it has one (BRCD: the episode's step-table values, frame times and blob references), else the default:
    every dense stream's kind, dtype, shape, clock and length, its values' bytes for value streams, and for an RGB
    stream read from a video its file name and every frame's time (`Stream.encoded`). Record streams are annotations,
    not base content, and are left out. It cannot see pixels that change under unchanged references (a re-encoded
    video under the same name and times) or images without such references beyond their count."""
    from .dataset import RobotDataset  # a collection's members may be any sequence of episodes

    opened = dataset if isinstance(dataset, RobotDataset) else RobotDataset(dataset, spec={})
    found = opened._reader.episode_fingerprint(e)
    return found if found is not None else default_fingerprint(dataset[e])


def default_fingerprint(episode: Episode) -> str:
    digest = hashlib.sha256()
    for name in sorted(episode.streams):
        stream = episode[name]
        if isinstance(stream, RecordStream):
            continue
        spec = stream.spec
        digest.update(json.dumps([name, spec.kind, spec.dtype, list(spec.shape), spec.clock, len(stream)]).encode())
        encoded = stream.encoded if spec.kind == "image" else None
        if encoded is not None:
            media, seconds, _ = encoded
            digest.update(_media_name(media).encode() + np.asarray(seconds, np.float64).tobytes())
        elif spec.kind not in {"image", "depth"}:
            _digest_values(digest, stream.read_many(range(len(stream))))
    return digest.hexdigest()


def _media_name(media: Media) -> str:
    text = str(media)
    return text if text.startswith("zip://") else Path(text.split("::")[0]).name


def _digest_values(digest: hashlib._Hash, values: Samples) -> None:
    if isinstance(values, np.ndarray) and values.dtype.kind in "biufc":
        digest.update(values.dtype.str.encode() + str(values.shape).encode() + np.ascontiguousarray(values).tobytes())
        return
    for value in values:
        array = np.asarray(value)
        if array.dtype.kind in "biufc":
            digest.update(array.dtype.str.encode() + str(array.shape).encode() + np.ascontiguousarray(array).tobytes())
        else:
            digest.update(json.dumps(value, default=str, sort_keys=True).encode())


def _episode_ids(dataset: RobotDataset) -> list[str]:
    ids = dataset._reader.ids
    if ids is not None:
        return [str(i) for i in ids]
    rows = dataset._reader.episode_metadata()
    return [str(r["id"]) for r in rows] if rows is not None else [str(dataset[e].id) for e in range(len(dataset))]


# --- writing ---


def write_layer(
    destination: PathLike,
    *,
    base: RobotDataset,
    stream: str,
    records: Mapping[str, Mapping[str, RecordStream | Sequence[Record]]],
    name: str,
    revision: str,
    join: dict[str, JSON],
    episodes: Iterable[str] | None = None,
    semantics: Mapping[str, Mapping[str, JSON]] | None = None,
    provenance: Mapping[str, JSON] | None = None,
    clock_renames: Mapping[str, str] | None = None,
    release: JSON = None,
) -> dict[str, JSON]:
    """Write an annotation layer to `destination` (a new directory) and return its `layer.json` content.

    base: the RobotDataset the records annotate; stream: one of its dense streams on the clock the records count
        (its lengths bound them). records: {stream name: {base episode ID: RecordStream or [Record, ...]}}; any
        number of streams, none mandatory. join: {"evidence": how layer records were matched to base episodes, plus
        "method" or provenance}. episodes: the base episode IDs annotated (default: every episode of `base`); an
        annotated episode may have no records, one not listed is not annotated. clock_renames: evidence clocks to
        rename, e.g. a source step clock to the base's. release: provenance of the base (catalog preset and pinned
        revision), not checked."""
    ids = _episode_ids(base)
    lengths = [int(n) for n in base.stream_lengths(stream)]
    annotated = ids if episodes is None else [str(e) for e in episodes]
    position = {episode: i for i, episode in enumerate(ids)}
    unknown = [e for e in annotated if e not in position]
    if unknown:
        raise DataError(f"Annotated episodes the base does not hold: {unknown[:5]}")
    clock = base[0][stream].spec.clock if len(base) else "episode/frame"
    rows = [(e, lengths[position[e]], episode_fingerprint(base, position[e])) for e in annotated]
    return write_layer_rows(
        Path(destination),
        rows,
        clock,
        stream,
        records,
        name=name,
        revision=revision,
        join=join,
        semantics=semantics or {},
        provenance=provenance or {},
        clock_renames=clock_renames or {},
        release=release,
    )


def write_layer_rows(
    destination: Path,
    episodes: Sequence[tuple[str, int, str]],
    clock: str,
    base_stream: str,
    records: Mapping[str, Mapping[str, RecordStream | Sequence[Record]]],
    *,
    name: str,
    revision: str,
    join: dict[str, JSON],
    semantics: Mapping[str, Mapping[str, JSON]],
    provenance: Mapping[str, JSON],
    clock_renames: Mapping[str, str],
    release: JSON = None,
) -> dict[str, JSON]:
    """`write_layer` for a base already described: `episodes` holds (base episode ID, length, fingerprint) of every
    annotated episode, in base order; `clock` is the clock the records count and `base_stream` the stream bounding
    them."""
    if destination.exists():
        raise DataError(f"{destination} exists: a layer is written once, into a new directory")
    if not name or not revision or not isinstance(join, dict) or not join.get("evidence"):
        raise DataError("A layer needs a name, an immutable revision and join evidence")
    position = {episode: i for i, (episode, _, _) in enumerate(episodes)}
    if len(position) != len(episodes):
        raise DataError("An annotated episode is listed twice")
    lengths = [n for _, n, _ in episodes]
    work = destination.with_name(f".{destination.name}.tmp")
    shutil.rmtree(work, ignore_errors=True)
    (work / "records").mkdir(parents=True)
    try:
        entries = {}
        for number, (stream, per_episode) in enumerate(records.items()):
            rows, kind, stream_semantics, own = [], "ordinal", dict(semantics.get(stream, {})), {}
            for episode, found in per_episode.items():
                episode = str(episode)
                if episode not in position:
                    raise DataError(f"{stream}: episode {episode!r} has records but is not an annotated base episode")
                if isinstance(found, RecordStream):
                    if clock_renames.get(found.spec.clock, found.spec.clock) != clock:
                        raise DataError(f"{stream}/{episode}: records on {found.spec.clock}, the base on {clock}")
                    kind = found.index_kind
                    own[episode] = {k: v for k, v in found.spec.semantics.items() if k != "index_kind"}
                    found = found.records
                if kind != "ordinal":
                    raise DataError(f"{stream}: {kind} records need a clock mapping, which layers do not have yet")
                n = lengths[position[episode]]
                for record in found:
                    if not 0 <= record.start < record.stop <= n:
                        raise DataError(
                            f"{stream}/{episode}/{record.id}: [{record.start}, {record.stop}) outside the episode's "
                            f"{n} steps"
                        )
                    rows.append((position[episode], record.start, len(rows), episode, record))
            rows.sort(key=lambda r: r[:3])  # base order, start; equal starts keep their order
            if own:  # stream semantics: what every episode states alike; the rest per episode
                first = next(iter(own.values()))
                common = {k: v for k, v in first.items() if all(k in o and o[k] == v for o in own.values())}
                stream_semantics.update(common)
                rest = {e: {k: v for k, v in o.items() if k not in common} for e, o in own.items()}
                if any(rest.values()):
                    stream_semantics["per_episode"] = {e: r for e, r in rest.items() if r}
            table, payload = _table([r[3] for r in rows], [r[4] for r in rows], clock_renames, stream)
            relative = f"records/{number:04d}.arrow"  # named by position: stream names never reach a path
            write_arrow(work / relative, table)
            entries[stream] = {
                "table": relative,
                "payload": payload,
                "index_kind": "ordinal",
                "semantics": json.loads(json.dumps(stream_semantics, default=str)),
            }
        layer = {
            "schema": SCHEMA,
            "name": name,
            "revision": revision,
            "base": {"clock": clock, "stream": base_stream, **({"release": release} if release else {})},
            "join": join,
            "streams": entries,
            "provenance": json.loads(json.dumps(provenance, default=str)),
        }
        write_arrow(
            work / "episodes.arrow",
            pa.table(
                {
                    "base_episode_id": pa.array([e for e, _, _ in episodes], pa.string()),
                    "length": pa.array(lengths, pa.int64()),
                    "fingerprint": pa.array([f for _, _, f in episodes], pa.string()),
                }
            ),
        )
        (work / LAYER).write_text(json.dumps(layer, indent=2))
        os.rename(work, destination)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return layer


def _table(
    episodes: Sequence[str], records: Sequence[Record], clock_renames: Mapping[str, str], stream: str
) -> tuple[pa.Table, dict[str, JSON]]:
    columns = {
        "base_episode_id": pa.array(episodes, pa.string()),
        "record_id": pa.array([str(r.id) for r in records], pa.string()),
        "start": pa.array([int(r.start) for r in records], pa.int64()),
        "stop": pa.array([int(r.stop) for r in records], pa.int64()),
        "available_at": pa.array([r.available_at for r in records], pa.int64()),
        "evidence": pa.array([_evidence(r.evidence, clock_renames) for r in records], EVIDENCE),
        "provenance": pa.array([_json(r.provenance, f"{stream}/{r.id} provenance") for r in records], pa.string()),
    }
    typed = _typed_payload([dict(r.payload) for r in records], stream)
    columns.update({k: v.array if isinstance(v, (_JsonColumn, _EmptyArrays)) else v for k, v in typed.items()})
    payload = {
        "encoding": "columns",
        "columns": {
            k.removeprefix("payload."): "json"
            if isinstance(v, _JsonColumn)
            else v.declaration
            if isinstance(v, _EmptyArrays)
            else str(v.type)
            for k, v in typed.items()
            if k != "payload_keys"
        },
    }
    if "payload_keys" in typed:
        payload["keys_column"] = "payload_keys"
    return pa.table(columns), payload


def _evidence(
    evidence: tuple[str | EvidenceRef, ...] | None, renames: Mapping[str, str]
) -> list[dict[str, JSON]] | None:
    if evidence is None:
        return None
    return [
        {"source": e, "available_at": None, "clock": None, "privileged": None}
        if isinstance(e, str)
        else {
            "source": e.source,
            "available_at": e.available_at,
            "clock": renames.get(e.clock, e.clock),
            "privileged": e.privileged,
        }
        for e in evidence
    ]


def _json(value: Mapping[str, JSON], label: str) -> str:
    try:
        return json.dumps(_plain(dict(value)), sort_keys=True)
    except TypeError as exc:
        raise DataError(f"{label}: {exc}") from None


def _plain(value: object) -> JSON:
    """JSON values only: tuples become lists; NumPy values and other objects are refused, not converted."""
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise TypeError("mapping keys must be strings")
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (str, bool, int, float)) and not isinstance(value, np.generic):
        return value
    raise TypeError(f"{type(value).__name__} values do not convert to JSON")


def _typed_payload(
    payloads: Sequence[Mapping[str, Payload]], label: str
) -> dict[str, pa.Array | _JsonColumn | _EmptyArrays]:
    """{column: Arrow array}: one `payload.<key>` column per key any payload has, each key's values sharing one Arrow
    type, or, when they cannot (or Arrow would change them, as nested mappings with different keys), that key as JSON
    text. Absent keys are null; a `payload_keys` column lists each record's keys when they differ. A key neither
    typed nor JSON is an error."""
    if not payloads:
        return {}
    if any(not isinstance(k, str) for p in payloads for k in p):
        raise DataError(f"{label}: payload keys must be strings")
    keys = sorted({k for p in payloads for k in p})
    columns = {}
    for key in keys:
        present = [key in p for p in payloads]
        values = [p.get(key) for p in payloads]
        column = _typed(values, present)
        if column is None or not _round_trips(column, values, present):
            # e.g. nested mappings with different keys, which Arrow would fill with nulls: this key as JSON text
            try:
                column = pa.array([json.dumps(_plain(v), sort_keys=True) if here else None
                                   for v, here in zip(values, present)], pa.string())  # fmt: skip
            except TypeError as exc:
                raise DataError(f"{label}: payload key {key!r} has no single Arrow type and {exc}") from None
            column = _JsonColumn(column)
        columns[f"payload.{key}"] = column
    if any(set(p) != set(keys) for p in payloads):
        columns["payload_keys"] = pa.array([sorted(p) for p in payloads], pa.list_(pa.string()))
    return columns


class _JsonColumn:
    """A payload key stored as JSON text (declared "json" in layer.json)."""

    def __init__(self, array: pa.Array) -> None:
        self.array = array


class _EmptyArrays:
    """A payload key whose arrays have a zero-sized dimension (no values to store): declared
    "ndarray<dtype>[shape]", a boolean column marking where it is present."""

    def __init__(self, array: pa.Array, declaration: str) -> None:
        self.array, self.declaration = array, declaration


def _round_trips(column: pa.Array | _EmptyArrays, values: Sequence[Payload], present: Sequence[bool]) -> bool:
    """The column reads back exactly the given values (where present)."""
    if isinstance(column, _EmptyArrays):
        return True
    read = _values(column)
    return all(not here or canonical_value(r) == canonical_value(v) for r, v, here in zip(read, values, present))


def _typed(values: Sequence[Payload], present: Sequence[bool]) -> pa.Array | _EmptyArrays | None:
    given = [v for v, here in zip(values, present) if here]
    if given and all(isinstance(v, (np.ndarray, np.generic)) for v in given):
        arrays = [np.asarray(v) for v in given]
        if len({(a.dtype.str, a.shape) for a in arrays}) != 1 or arrays[0].dtype.kind not in "biuf":
            return None
        if 0 in arrays[0].shape:  # nothing to store but dtype and shape
            declaration = f"ndarray<{arrays[0].dtype.str}>{list(arrays[0].shape)}"
            return _EmptyArrays(pa.array([True if here else None for here in present], pa.bool_()), declaration)
        full = np.zeros((len(values), *arrays[0].shape), arrays[0].dtype)
        full[np.asarray(present)] = np.stack(arrays)
        if not arrays[0].shape:  # NumPy scalars: a column of their dtype
            return pa.array(full, mask=~np.asarray(present))
        column = pa.array(full.reshape(-1))
        for i, size in enumerate(reversed(arrays[0].shape)):
            outermost = i == len(arrays[0].shape) - 1
            mask = pa.array(~np.asarray(present)) if outermost and not all(present) else None
            column = pa.FixedSizeListArray.from_arrays(column, size, mask=mask)
        return column
    if any(isinstance(v, (np.ndarray, np.generic)) for v in given):
        return None
    try:
        return pa.array([_plain(v) if here else None for v, here in zip(values, present)])
    except (TypeError, pa.ArrowException):
        return None


# --- reading ---


class Layer:
    """An opened layer: its declaration and memory-mapped record tables."""

    def __init__(self, path: PathLike) -> None:
        self.path = Path(path).resolve()  # tables must resolve inside it, symlinked roots included
        self.spec = json.loads((self.path / LAYER).read_text())
        if self.spec.get("schema") != SCHEMA:
            raise DataError(f"{self.path}: layer schema must be {SCHEMA!r}")
        for key in ("name", "revision", "base", "join", "streams"):
            if key not in self.spec:
                raise DataError(f"{self.path}: layer.json lacks {key!r}")
        with pa.memory_map(str(self.path / "episodes.arrow")) as source:
            episodes = pa.ipc.open_stream(source).read_all()
        _no_nulls(episodes, ("base_episode_id", "length", "fingerprint"), f"{self.path}: episodes.arrow")
        ids = [str(i) for i in episodes.column("base_episode_id").to_pylist()]
        if len(set(ids)) != len(ids):
            raise DataError(f"{self.path}: episodes.arrow lists an episode twice")
        self.episodes = {  # annotated base episode -> (length, fingerprint)
            e: (int(n), f)
            for e, n, f in zip(ids, episodes.column("length").to_numpy(), episodes.column("fingerprint").to_pylist())
        }
        self.tables, self.ranges = {}, {}
        for stream, entry in self.spec["streams"].items():
            if entry.get("index_kind", "ordinal") != "ordinal":
                raise DataError(f"{stream}: only ordinal records on the base clock are supported")
            path = resolve_within(self.path, entry["table"], f"{stream}: table escapes the layer")
            with pa.memory_map(str(path)) as source:
                table = pa.ipc.open_stream(source).read_all()
            missing = set(_COMMON) - set(table.column_names)
            if missing:
                raise DataError(f"{stream}: record table lacks {sorted(missing)}")
            keys = entry.get("payload", {}).get("keys_column")
            _no_nulls(table, [c for c in (*_COMMON, keys) if c and c not in _NULLABLE], stream)
            if not pa.types.is_string(table.schema.field("base_episode_id").type):
                raise DataError(f"{stream}: base_episode_id is not a string column")
            self.tables[stream] = table
            owners = [str(e) for e in table.column("base_episode_id").to_pylist()]  # strings already: no conversion
            self.ranges[stream] = _runs(owners, stream)
            outside = set(self.ranges[stream]) - self.episodes.keys()
            if outside:
                raise DataError(f"{stream}: records of episodes the layer does not annotate: {sorted(outside)[:5]}")
            starts, stops = table.column("start").to_numpy(), table.column("stop").to_numpy()
            lengths = np.asarray([self.episodes[e][0] for e in owners], np.int64)
            if ((starts < 0) | (stops <= starts) | (stops > lengths)).any():
                raise DataError(f"{stream}: records outside their episode")

    @property
    def streams(self) -> tuple[str, ...]:
        return tuple(self.spec["streams"])

    def covers(self, episode_id: str) -> bool:
        return episode_id in self.episodes

    def records(self, stream: str, episode_id: str) -> tuple[Record, ...]:
        """The stream's records of one base episode (an empty tuple for an annotated episode without any)."""
        lo, hi = self.ranges[stream].get(episode_id, (0, 0))
        table = self.tables[stream].slice(lo, hi - lo)
        payloads = _payloads(table, self.spec["streams"][stream]["payload"])
        rows = table.select(list(_COMMON)).to_pylist()
        return tuple(
            Record(
                row["record_id"],
                row["start"],
                row["stop"],
                payload,
                available_at=row["available_at"],
                evidence=None
                if row["evidence"] is None
                else tuple(
                    e["source"]
                    if e["clock"] is None
                    else EvidenceRef(e["source"], e["available_at"], e["clock"], bool(e["privileged"]))  # fmt: skip
                    for e in row["evidence"]
                ),
                provenance=json.loads(row["provenance"]),
            )
            for row, payload in zip(rows, payloads)
        )


def _no_nulls(table: pa.Table, columns: Iterable[str], label: str) -> None:
    """Columns a layer writes without nulls: a null is a damaged layer, not some other value."""
    for column in columns:
        if table.column(column).null_count:
            raise DataError(f"{label}: null cells in {column}")


def _runs(ids: Sequence[str], stream: str) -> dict[str, tuple[int, int]]:
    """{episode ID: (first row, end row)}; every episode's rows must be contiguous."""
    ranges, lo = {}, 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or ids[i] != ids[lo]:
            if ids[lo] in ranges:
                raise DataError(f"{stream}: records of episode {ids[lo]!r} are not contiguous")
            ranges[ids[lo]] = (lo, i)
            lo = i
    return ranges


def _payloads(table: pa.Table, payload: Mapping[str, JSON]) -> list[dict[str, Payload]]:
    if payload.get("encoding") != "columns":
        raise DataError(f"unknown payload encoding {payload.get('encoding')!r}")
    keys = list(payload["columns"])
    columns = {k: _decode(table.column(f"payload.{k}"), kind) for k, kind in payload["columns"].items()}
    if "keys_column" in payload:  # records with different keys: each keeps its own
        own = table.column(payload["keys_column"]).to_pylist()
        return [{k: columns[k][i] for k in own[i]} for i in range(len(table))]  # ty: ignore[not-iterable]  # checked non-null when the layer opens
    return [{k: columns[k][i] for k in keys} for i in range(len(table))]


def _values(column: pa.Array | pa.ChunkedArray) -> list[Payload]:
    """A payload column's values: fixed-size lists of numbers as NumPy arrays of their dtype, else Python values."""
    shape, kind = [], column.type
    while pa.types.is_fixed_size_list(kind):
        shape.append(kind.list_size)
        kind = kind.value_type
    if shape and (pa.types.is_integer(kind) or pa.types.is_floating(kind) or pa.types.is_boolean(kind)):
        flat = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
        while isinstance(flat, pa.FixedSizeListArray):  # every row's slots, null rows included (flatten drops them)
            size = flat.type.list_size
            flat = flat.values.slice(flat.offset * size, len(flat) * size)
        values = flat.to_numpy(zero_copy_only=False).reshape(len(column), *shape)
        valid = column.is_valid().to_numpy(zero_copy_only=False)
        return [v.copy() if ok else None for v, ok in zip(values, valid)]
    values = column.to_pylist()
    if pa.types.is_integer(kind) or pa.types.is_floating(kind):  # a dtype other than Python's numbers: kept
        dtype = numpy_dtype(kind)
        if dtype not in (np.dtype(np.int64), np.dtype(np.float64)):
            return [None if v is None else dtype.type(v) for v in values]
    return values


# --- a dataset with a layer ---


class LayerReader(ForwardingReader):
    """A base dataset's episodes with a layer's record streams added to the annotated ones. Opening compares the
    annotated episodes' lengths with the base's length index; reading an annotated episode first compares its
    fingerprint."""

    def __init__(self, base: RobotDataset, layer: Layer) -> None:
        self.base, self.layer = base, layer
        spec = layer.spec["base"]
        ids = _episode_ids(base)
        lengths = base.stream_lengths(spec["stream"])
        self.covered = np.asarray([e in layer.episodes for e in ids], bool)
        for e, n in zip(ids, lengths):
            if e in layer.episodes and layer.episodes[e][0] != int(n):
                raise DataError(
                    f"{e}: {spec['stream']} has {int(n)} steps, the layer annotates {layer.episodes[e][0]}"
                )
        self._ids, self._checked = ids, set()
        index = base._stream_index([spec["stream"]]) if len(base) else None
        clocks = (
            {index[spec["stream"]]["clock"]}
            if index is not None
            else {base[e][spec["stream"]].spec.clock for e in range(len(base))}
        )
        if clocks - {spec["clock"]}:
            raise DataError(f"{layer.path}: records count {spec['clock']}, the base's {spec['stream']} is on {clocks}")
        if len(base):
            clash = set(layer.streams) & set(base[0].streams)
            if clash:
                raise DataError(f"Layer streams {sorted(clash)} would overwrite base streams")

    def stream_lengths(self, stream: str) -> Lengths | None:  # the base's; a layer stream holds records
        return None if stream in self.layer.streams else super().stream_lengths(stream)

    def flat_reader(self, stream: str, lengths: Lengths) -> FlatRead | None:
        return None if stream in self.layer.streams else super().flat_reader(stream, lengths)

    def stream_index(self, names: Sequence[str]) -> StreamIndex | None:
        own = [n for n in names if n in self.layer.streams]
        rest = [n for n in names if n not in own]
        index = super().stream_index(rest) if rest else {}
        if index is None:
            return None
        clock = self.layer.spec["base"]["clock"]
        index.update({n: {"record": True, "clock": clock, "lengths": None, "present": self.covered} for n in own})
        return index

    def __getitem__(self, index: int) -> Episode:
        position = index_of(index, len(self))
        episode = self.base[position]
        if not self.covered[position]:
            return episode
        if position not in self._checked:
            if episode_fingerprint(self.base, position) != self.layer.episodes[episode.id][1]:
                raise DataError(f"{episode.id}: the base episode's content differs from the one the layer annotates")
            self._checked.add(position)
        clash = set(self.layer.streams) & set(episode.streams)
        if clash:
            raise DataError(f"{episode.id}: layer streams {sorted(clash)} would overwrite base streams")
        clock = self.layer.spec["base"]["clock"]
        added = {
            name: RecordStream(
                name,
                self.layer.records(name, episode.id),
                clock=clock,
                semantics=_episode_semantics(
                    self.layer.spec["streams"][name].get("semantics", {}), episode.id, self.layer.spec["name"]
                ),  # fmt: skip
            )
            for name in self.layer.streams
        }
        metadata = dict(episode.metadata)
        metadata.setdefault("layers", {})
        metadata["layers"] = {**metadata["layers"], self.layer.spec["name"]: {
            "revision": self.layer.spec["revision"], "join": self.layer.spec["join"], "path": str(self.layer.path)}}  # fmt: skip
        reader = episode.batch_reader
        if reader is not None:  # the base's batch reader knows its own streams only
            reader = partial(split_batch, reader, added)
        return Episode(episode.id, {**episode.streams, **added}, metadata, batch_reader=reader)


def canonical(records: Iterable[Record], clock_renames: Mapping[str, str] | None = None) -> list[list[JSON]]:
    """Records as JSON-able values that are equal exactly when a layer stores them equally: arrays by dtype, shape
    and bytes, NumPy scalars and tuples as the Python values a layer reads back. For read-back checks and
    fingerprints."""
    renames = clock_renames or {}
    out = []
    for r in records:
        evidence = None
        if r.evidence is not None:
            evidence = [
                e if isinstance(e, str) else [e.source, e.available_at, renames.get(e.clock, e.clock), e.privileged]
                for e in r.evidence
            ]
        out.append([str(r.id), int(r.start), int(r.stop), r.available_at, evidence, canonical_value(dict(r.provenance)),
                    canonical_value(dict(r.payload))])  # fmt: skip
    return out


def canonical_value(v: object) -> JSON:
    if isinstance(v, (float, np.floating)) and v != v:  # NaN equals itself here, as stored
        return ["nan"]
    if isinstance(v, np.ndarray):
        return ["ndarray", v.dtype.str, list(v.shape), np.ascontiguousarray(v).tobytes().hex()]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {k: canonical_value(x) for k, x in sorted(v.items())}
    if isinstance(v, (list, tuple)):
        return [canonical_value(x) for x in v]
    return v


def _episode_semantics(semantics: Mapping[str, JSON], episode_id: str, layer: str) -> dict[str, JSON]:
    """A stream's semantics in one episode: the shared ones and that episode's own."""
    shared = {k: v for k, v in semantics.items() if k != "per_episode"}
    return {**shared, **semantics.get("per_episode", {}).get(episode_id, {}), "layer": layer}


def _decode(column: pa.ChunkedArray, kind: str) -> list[Payload]:
    if kind == "json":
        return [None if v is None else json.loads(v) for v in column.to_pylist()]
    if kind.startswith("ndarray<"):  # zero-sized arrays: dtype and shape only
        dtype, shape = kind[len("ndarray<") :].split(">", 1)
        return [None if v is None else np.zeros(json.loads(shape), np.dtype(dtype)) for v in column.to_pylist()]
    return _values(column)

"""Read Blob-Referenced Columnar Datasets (the BRCD layout of blobpack SPEC 1.0): columnar tables through Hugging Face
Datasets' Arrow files or parquet, media in Blob Packs referenced from string cells.

The layout says how tables and media are stored, not which table holds episodes or what a column means. The reader
therefore takes a mapping (a dict or a JSON file, kept wherever the caller likes): the episode and step tables, and
each stream's column, kind, units and meaning. Nothing is inferred from shapes; dtype and shape default to the
column's Arrow type. Two row layouts:

- per-step: an episodes table (one row per episode, its first step and step count) and a steps table (one row per
  step, episodes contiguous in order). Every step stream shares the episode's step clock.
- per-episode: each stream nested in its episode's row, as a list of samples or a struct holding one list and its
  rate. Streams at different rates get different clocks.

Video streams read one blob per episode, addressed by a reference cell: step i is the frame whose presentation time
is i / rate, or per step the time in a `pts` column of the steps table. Per-step image streams may instead hold one
encoded image per step, a reference in a `frames` column of the steps table.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import mmap
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .columnar import ParquetTable, concatenate, is_list, leaf, numpy_dtype, take_chunks
from .core import DataError, Episode, Reader, Stream, StreamSpec, index_of
from .fsio import resolve_within
from .media import BlobMedia, VideoReader
from .media.reader import TOLERANCE_S

if TYPE_CHECKING:
    from ._typing import JSON, Encoded, Int64Array, Lengths, Media, PathLike, Row, Samples, StreamIndex
    from .time import TimeIndex

    _Values: TypeAlias = "np.ndarray | list[np.ndarray]"  # one ndarray at a fixed shape, else one array per row

SCHEMA = "epishelf/brcd-mapping@1"
_TOP = {"schema", "episodes", "steps", "rate", "streams", "provenance"}
_STREAM = {
    "frame_map",
    "kind",
    "column",
    "dtype",
    "shape",
    "units",
    "semantics",
    "values",
    "rate",
    "item",
    "ref",
    "length",
    "pts",
    "frames",
}
STREAM_KINDS = {"image", "state", "action", "source"}  # kinds read as dense streams on the step clock
_PTS_TOLERANCE = 1e-6  # a stored PTS is read back exactly; this covers its float rounding


# Mapped tables are advised for random access, so a page fault reads its own page, not the kernel's readahead window
# around it (megabytes on some filesystems, for a few rows). A long run of rows asks for exactly its byte range at
# once (MADV_WILLNEED) instead.
_RANDOM, _WILLNEED = getattr(mmap, "MADV_RANDOM", None), getattr(mmap, "MADV_WILLNEED", None)
_PREFETCH_BYTES = 256 << 10
_LIBC = None
if _WILLNEED is not None:
    _LIBC = ctypes.CDLL(None, use_errno=True)
    _LIBC.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]


def _advise_random(m: mmap.mmap) -> None:
    if _RANDOM is not None:
        m.madvise(_RANDOM)


def _willneed(address: int, size: int) -> None:
    """Ask the kernel to read the mapped bytes [address, address + size) now (best effort)."""
    assert _LIBC is not None  # loaded wherever MADV_WILLNEED exists; _prefetch checks
    start = address - address % mmap.PAGESIZE
    _LIBC.madvise(start, address + size - start, _WILLNEED)


def _prefetch(run: pa.ChunkedArray) -> None:
    """The mapped bytes of a long run of fixed-width rows, asked for in one request."""
    if _LIBC is None:
        return
    for values in run.chunks:
        while isinstance(values, pa.FixedSizeListArray):
            values = values.flatten()  # keeps the slice's offset
        if not (pa.types.is_integer(values.type) or pa.types.is_floating(values.type)):
            continue
        width = values.type.bit_width // 8
        if len(values) * width >= _PREFETCH_BYTES:
            data = values.buffers()[1]  # a numeric array's data buffer: never None, and not checked on the read path
            _willneed(data.address + values.offset * width, len(values) * width)  # ty: ignore[missing-union-attribute]


def _map(path: Path) -> pa.NativeFile:
    """A read-only map of an Arrow file, advised for random access."""
    with open(path, "rb") as f:
        if os.fstat(f.fileno()).st_size == 0:
            return pa.memory_map(str(path))  # mmap refuses an empty file; Arrow reports it as invalid
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)  # the map outlives the descriptor
    _advise_random(m)
    return pa.BufferReader(pa.py_buffer(m))  # the buffer keeps the map alive


def _table(path: Path, root: Path) -> pa.Table | ParquetTable:
    """An Arrow table from a parquet file, an Arrow IPC stream or file (HF Datasets' `.arrow`), or a
    `save_to_disk` directory of `data-*.arrow` shards, each of which must resolve inside `root`. Arrow files are
    memory-mapped, not loaded, and advised for random access (see `_map`)."""
    if path.suffix == ".parquet" and not path.is_dir():
        return ParquetTable(path)
    return _arrow_table(path, root)


def _arrow_table(path: Path, root: Path) -> pa.Table:
    if path.is_dir():
        shards = [p.resolve() for p in sorted(path.glob("data-*.arrow"))]
        if not shards:
            raise DataError(f"{path}: no data-*.arrow shards")
        if any(not p.is_relative_to(root) for p in shards):
            raise DataError(f"{path}: a table shard escapes the dataset root")
        return pa.concat_tables([_arrow_table(p, root) for p in shards])
    source = _map(path)
    try:
        return pa.ipc.open_stream(source).read_all()
    except pa.ArrowInvalid:
        source.seek(0)
        return pa.ipc.open_file(source).read_all()


def _schema_spec(arrow_type: pa.DataType) -> tuple[str, tuple[int, ...] | None]:
    """(dtype, shape) an Arrow type fixes: fixed-size lists give the shape; a variable list leaves it open (None)."""
    shape = []
    while is_list(arrow_type):
        if not pa.types.is_fixed_size_list(arrow_type):
            return str(numpy_dtype(leaf(arrow_type))), None
        shape.append(arrow_type.list_size)
        arrow_type = arrow_type.value_type
    return str(numpy_dtype(arrow_type)), tuple(shape)


def _ragged_inner(arrow_type: pa.DataType) -> tuple[int, ...]:
    """Trailing dims of a list type whose outermost variable level is the only one: list<fixed<3>> -> (3,)."""
    inner, seen_variable = [], False
    while is_list(arrow_type):
        if pa.types.is_fixed_size_list(arrow_type):
            inner.append(arrow_type.list_size)
        elif seen_variable or inner:
            raise DataError("nested variable-length lists need a mapped shape")
        else:
            seen_variable = True
        arrow_type = arrow_type.value_type
    return tuple(inner)


def _numpy(values: pa.Array, dtype: str | None, shape: Sequence[int] | None) -> _Values:
    """Rows of a (nested) list or scalar column -> one sample per row: with a shape (mapped, or fixed by the type) an
    ndarray (rows, *shape) every row must fit; without one (a variable-length list) a list of arrays, each row its own
    length. Values never move between rows."""
    rows = len(values)
    arrow_type = values.type
    counts = np.ones(rows, np.int64)  # values per row, through every list level
    while True:
        if values.null_count:  # NumPy would fill nulls with some value, or cast integers through float64
            raise DataError("null values: a mapped stream holds no missing samples")
        if isinstance(values, pa.FixedSizeListArray):
            counts *= values.type.list_size
        elif isinstance(values, (pa.ListArray, pa.LargeListArray)) and not isinstance(values, pa.MapArray):
            lengths = pc.fill_null(pc.list_value_length(values), 0).to_numpy()
            row_bounds = np.r_[0, np.cumsum(counts)]
            offsets = np.r_[0, np.cumsum(lengths)]
            counts = np.diff(offsets[row_bounds])
        else:
            break
        values = values.flatten()
    array = values.to_numpy(zero_copy_only=False)
    if dtype is not None:
        array = array.astype(dtype, copy=False)
    if shape is None:
        inner = _ragged_inner(arrow_type)
        bounds = np.concatenate([[0], np.cumsum(counts)])
        return [array[bounds[i] : bounds[i + 1]].reshape(-1, *inner) for i in range(rows)]
    per_row = int(np.prod(shape, dtype=np.int64))
    if np.any(counts != per_row):
        bad = int(np.flatnonzero(counts != per_row)[0])
        raise DataError(f"a row holds {counts[bad]} values; the shape {tuple(shape)} needs {per_row}")
    return array.reshape(rows, *shape)  # a sequence of rows, without a Python object per row


class BRCDReader(Reader):
    ids: list[str]

    def __init__(
        self,
        root: PathLike,
        *,
        mapping: dict[str, JSON] | PathLike | None = None,
        episodes: Iterable[object] | None = None,
        random_access: bool = False,
    ) -> None:
        """`mapping`: a dict, or the path of a JSON file, in the form of `docs/usage.md` (BRCD datasets); by default
        the dataset's `mapping.json`.
        `random_access`: its videos are read for short spans at random places (training windows): no kernel
        readahead on their files (VideoReader's random_access). Off by default, for reading episodes in order."""
        self.root = Path(root).absolute()
        if mapping is None:
            mapping = self.root / "mapping.json"
        if not isinstance(mapping, dict):
            mapping = json.loads(Path(mapping).read_text())
        self.mapping: dict[str, JSON] = mapping
        self._validate()
        spec = mapping["episodes"]
        self.episodes = _table(self._path(spec["table"]), self.root.resolve())
        for column in [spec["id"]] + ([self.steps["start"], self.steps["length"]] if self.steps else []):
            if column not in self.episodes.column_names:
                raise DataError(f"{spec['table']}: absent column {column}")
        cells = self.episodes.column(spec["id"]).to_pylist()
        if None in cells:  # not an episode named "None"
            raise DataError(f"{spec['table']}: null cells in {spec['id']}")
        ids = [str(i) for i in cells]
        if len(set(ids)) != len(ids):
            raise DataError("Duplicate episode IDs")
        rows = list(range(len(ids)))
        if episodes is not None:
            wanted = [str(e) for e in episodes]
            unknown = set(wanted) - set(ids)
            if unknown:
                raise DataError(f"Unknown episode IDs: {sorted(unknown)[:5]}")
            position = {e: i for i, e in enumerate(ids)}
            rows = [position[e] for e in wanted]
        self.rows, self.ids = rows, [ids[i] for i in rows]
        self.step_table = _table(self._path(self.steps["table"]), self.root.resolve()) if self.steps else None
        for name, stream in self.streams.items():
            if self.steps and stream["kind"] != "image":
                needed = [(self._steps_table, stream["column"])]
            elif self.steps:
                needed = [(self.episodes, stream[k]) for k in ("ref", "frame_map") if k in stream]
                needed += [(self._steps_table, stream[k]) for k in ("pts", "frames") if k in stream]
            else:
                needed = [(self.episodes, stream["column"])]
            for table, column in needed:
                if column not in table.column_names:
                    raise DataError(f"stream {name}: absent column {column}")
        self.video = VideoReader(random_access=random_access)
        self._bounds: dict[
            str, np.ndarray | Sequence[np.integer]
        ] = {}  # step column -> cumulative record-batch lengths
        self._shards: dict[str, str] = {}  # a reference's shard path -> its checked directory
        self._specs: dict[tuple[str, pa.DataType], tuple[str, tuple[int, ...] | None]] = {}  # dtype, shape

    def _validate(self) -> None:
        d = self.mapping
        if d.get("schema") != SCHEMA:
            raise DataError(f"Mapping schema must be {SCHEMA!r}")
        if set(d) - _TOP:
            raise DataError(f"Unknown mapping fields {sorted(set(d) - _TOP)}")
        if not {"table", "id"} <= set(d.get("episodes", {})):
            raise DataError("Mapping episodes needs table and id")
        self.steps: dict[str, str] | None = d.get("steps")
        if self.steps is not None and set(self.steps) != {"table", "start", "length"}:
            raise DataError("Mapping steps needs exactly table, start and length")
        self.streams: dict[str, dict[str, JSON]] = d.get("streams") or {}
        if not self.streams:
            raise DataError("Mapping names no streams")
        for name, s in self.streams.items():
            if set(s) - _STREAM:
                raise DataError(f"stream {name}: unknown fields {sorted(set(s) - _STREAM)}")
            if "frame_map" in s and s.get("kind") != "image":
                raise DataError(f"stream {name}: only an image stream's video has a frame map")
            if s.get("kind") not in STREAM_KINDS:
                raise DataError(f"stream {name}: kind must be one of {sorted(STREAM_KINDS)}")
            if s["kind"] == "image":
                if self.steps is None and {"pts", "frames"} & set(s):
                    raise DataError(f"stream {name}: pts and frames are steps-table columns (per-step layout)")
                if ("ref" in s) == ("frames" in s) or ("pts" in s and "frames" in s):
                    raise DataError(f"stream {name}: an image stream is a video (ref[, pts]) or per-step frames")
                if self.steps is None and "column" not in s:
                    raise DataError(f"stream {name}: a per-episode video needs ref and column")
                if "frame_map" in s and not ("ref" in s and "pts" in s and self.steps is not None):
                    raise DataError(f"stream {name}: a frame map belongs to a per-step video with pts")
                if "ref" in s and "pts" not in s and s.get("rate", d.get("rate")) is None:
                    raise DataError(f"stream {name}: video needs a rate (a number, or per episode a field name)")
            elif "column" not in s:
                raise DataError(f"stream {name}: needs column")
            if self.steps is not None and (
                {"values", "item", "length"} & set(s) or ("rate" in s and s["kind"] != "image")
            ):
                raise DataError(
                    f"stream {name}: values, item, rate and length are per-episode fields; step streams share the step "
                    "rate (a video's own rate says only where frame i sits in its blob, without pts)"
                )

    def _path(self, relative: str) -> Path:
        path = resolve_within(self.root, relative, f"{relative}: path escapes the dataset root")
        if not path.exists():
            raise DataError(f"{relative}: absent")
        return path

    def _rate(self, stream: Mapping[str, JSON], cell: pa.Scalar | None) -> float | None:
        """A declared number, or per episode the named field of the stream's struct cell."""
        rate = stream.get("rate", self.mapping.get("rate"))
        if isinstance(rate, str):
            if not isinstance(cell, pa.StructScalar) or cell.type.get_field_index(rate) < 0:
                raise DataError(f"rate field {rate!r} absent")
            rate = cell[rate].as_py()
        return None if rate is None else float(rate)

    def __len__(self) -> int:
        return len(self.rows)

    def __getstate__(self) -> dict[str, Any]:  # pickle state
        state = self.__dict__.copy()
        state["episodes"] = state["step_table"] = None  # memory maps reopen in the receiving process
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.episodes = _table(self._path(self.mapping["episodes"]["table"]), self.root.resolve())
        self.step_table = _table(self._path(self.steps["table"]), self.root.resolve()) if self.steps else None
        self._bounds, self._shards, self._specs = {}, {}, {}

    def describe(self) -> dict[str, JSON]:
        """`derived_from`: the catalog collection this dataset was converted from (address and pinned source), when
        its conversion receipt records one."""
        from .convert import RECEIPT  # convert imports this module

        receipt = self.root / RECEIPT
        source = json.loads(receipt.read_text()).get("source", {}) if receipt.is_file() else {}
        return {"derived_from": {k: source[k] for k in ("address", "source") if k in source} or None}

    def layer_path(self, name: str) -> Path | None:
        """`layers/<name>/` (convert writes `source`), when present."""
        path = self.root / "layers" / name
        return path if (path / "layer.json").is_file() else None

    def _mapped_columns(self) -> dict[str, set[str]]:
        """Top-level columns the mapping uses, per table. A per-episode `ref` names a field inside `column`."""
        episodes: set[str] = {self.mapping["episodes"]["id"]}
        steps: set[str] = set()
        if self.steps:
            episodes |= {self.steps["start"], self.steps["length"]}
        for s in self.streams.values():
            if not self.steps:
                episodes.add(s["column"])
            elif s["kind"] == "image":
                episodes |= {s[k] for k in ("ref", "frame_map") if k in s}
                steps |= {s[k] for k in ("pts", "frames") if k in s}
            else:
                steps.add(s["column"])
        return {"episodes": episodes, "steps": steps}

    def episode_metadata(self) -> list[Row]:
        """Episode-table scalar columns that no stream maps, per episode (nested columns stay in the table), and in the
        per-step layout each episode's step count as `length`."""
        used = self._mapped_columns()["episodes"]
        scalar = [
            f.name
            for f in self.episodes.schema
            if f.name not in used and not pa.types.is_nested(f.type) and not pa.types.is_binary(f.type)
        ]
        rows = pa.array(self.rows, pa.int64())
        table = (
            pa.table({name: self.episodes.column(name).take(rows) for name in scalar}).to_pylist()
            if scalar
            else [{} for _ in self.rows]
        )
        if self.steps:  # each episode's step count, as `length`
            lengths = self._step_column(self.steps["length"])
            table = [{**row, "length": int(n)} for row, n in zip(table, lengths)]
        return [{**row, "id": episode} for row, episode in zip(table, self.ids)]

    def stream_lengths(self, stream: str) -> Lengths | None:
        """Per-step: every stream has the episode's step count, from the episodes table. Per-episode: a video's mapped
        `length`; otherwise None (the lengths are inside the cells: the episodes are opened), as for a stream the
        mapping does not name."""
        if stream not in self.streams:
            return None
        if self.steps:
            return self._step_column(self.steps["length"])
        s = self.streams[stream]
        return [int(s["length"])] * len(self) if s["kind"] == "image" and "length" in s else None

    def stream_index(self, names: Sequence[str]) -> StreamIndex | None:
        """Per-step layout: every step stream is dense on the episode/frame clock with the episode's step count, from
        the episodes table. Other layouts and kinds: None (episodes are opened)."""
        if not self.steps or any(self.streams.get(n, {}).get("kind") not in STREAM_KINDS for n in names):
            return None
        lengths = self._step_column(self.steps["length"])
        return {n: {"record": False, "clock": "episode/frame", "lengths": lengths} for n in names}

    def episode_fingerprint(self, index: int) -> str | None:
        """A content hash of a selected episode for annotation layers, from the tables alone (no video decoded): every
        mapped stream's values in its steps, each video's blob reference and stored frame times, each frame's image
        reference. Per-step layout only (else None: the default opens the episode)."""
        if not self.steps:
            return None
        row, episode = self.rows[index_of(index, len(self))], self.ids[index_of(index, len(self))]
        start, length = self._steps(row, episode)
        digest = hashlib.sha256(json.dumps([episode, length]).encode())
        for name in sorted(self.streams):
            s = self.streams[name]
            digest.update(json.dumps([name, s["kind"]]).encode())
            if s["kind"] != "image":
                values = self._step_run(name, start, length) if length else []
                if isinstance(values, np.ndarray):  # dtype and shape too: equal bytes may be other values
                    digest.update(f"{values.dtype.str}{values.shape}".encode())
                digest.update(np.ascontiguousarray(values).tobytes() if isinstance(values, np.ndarray) else
                              json.dumps([np.asarray(v).tolist() for v in values]).encode())  # fmt: skip
                continue
            if "ref" in s:
                digest.update(str(self.episodes.column(s["ref"])[row].as_py()).encode())
                if "frame_map" in s:  # what the reader seeks on
                    digest.update(str(self.episodes.column(s["frame_map"])[row].as_py()).encode())
                if "pts" not in s:  # frame i at i / rate: the rate places every frame
                    digest.update(repr(s.get("rate", self.mapping.get("rate"))).encode())
            for key in ("pts", "frames"):
                if key in s:
                    digest.update(json.dumps(self._step_cells(start, s[key], np.arange(length))).encode())
        return digest.hexdigest()

    def flat_reader(self, stream: str, lengths: Lengths) -> _FlatSteps | None:
        """Per-step value streams read flat straight from the steps table (step i of episode e is table row
        start_e + i), for the given per-episode `lengths`; None for other streams (FlatView then reads through
        episodes)."""
        if not self.steps or self.streams[stream]["kind"] == "image":
            return None
        starts = self._step_column(self.steps["start"]).astype(np.int64)
        table_lengths = self._step_column(self.steps["length"]).astype(np.int64)
        if not np.array_equal(lengths, table_lengths):
            raise DataError(f"{stream}: flat lengths differ from the episodes table")
        if ((starts < 0) | (table_lengths < 0) | (starts + table_lengths > len(self._steps_table))).any():
            raise DataError("an episode's steps lie outside the steps table")
        return _FlatSteps(self, stream, starts, np.r_[0, np.cumsum(table_lengths)])

    # --- per-step ---

    @property
    def _steps_table(self) -> pa.Table | ParquetTable:
        """The steps table; per-step layout only."""
        assert self.step_table is not None, "per-step layout only"
        return self.step_table

    def _step_column(self, column: str) -> np.ndarray:
        """An episodes-table step column (start or length) at the selected rows; a null is no number of steps."""
        values = self.episodes.column(column).take(pa.array(self.rows, pa.int64()))
        if values.null_count:  # NumPy would read it as NaN, then as -2**63 steps
            raise DataError(f"{self.mapping['episodes']['table']}: null cells in {column}")
        return values.to_numpy()

    def _steps(self, row: int, episode: str) -> tuple[int, int]:
        assert self.steps is not None  # per-step layout only
        start = self.episodes.column(self.steps["start"])[row].as_py()
        length = self.episodes.column(self.steps["length"])[row].as_py()
        if start is None or length is None:
            raise DataError(f"{episode}: null step start or count")
        start, length = int(start), int(length)
        if start < 0 or length < 0 or start + length > len(self._steps_table):
            raise DataError(f"{episode}: steps {start}+{length} outside the steps table")
        return start, length

    def _value_spec(self, name: str, arrow_type: pa.DataType) -> tuple[str, tuple[int, ...] | None]:
        """dtype and shape of a value stream: as mapped, else as its Arrow type fixes them (shape None: per row)."""
        key = (name, arrow_type)
        if key not in self._specs:  # once per stream and type, not per read
            s = self.streams[name]
            dtype, shape = _schema_spec(arrow_type)
            self._specs[key] = s.get("dtype", dtype), tuple(s["shape"]) if "shape" in s else shape
        return self._specs[key]

    def _step_values(self, start: int, name: str, indices: Int64Array) -> Samples:
        s = self.streams[name]
        column = self._steps_table.column(s["column"])
        if not len(indices):
            dtype, shape = self._value_spec(name, column.type)
            return [] if shape is None else np.empty((0, *shape), dtype)
        rows = start + np.asarray(indices, np.int64)
        if len(rows) > 1 and rows[-1] - rows[0] == len(rows) - 1 and (np.diff(rows) == 1).all():
            return self._step_run(name, int(rows[0]), len(rows))
        dense = self._dense_step_values(name, rows)
        if dense is not None:
            return dense
        values, positions = self._take(s["column"], rows)
        values = _numpy(values, *self._value_spec(name, column.type))
        if np.array_equal(positions, np.arange(len(positions))):
            return values
        if isinstance(values, np.ndarray):
            out = np.empty_like(values)
            out[positions] = values
            return out
        out: list[np.ndarray | None] = [None] * len(indices)
        for position, value in zip(positions, values):
            out[position] = value
        return out

    def _dense_step_values(self, name: str, rows: Int64Array) -> np.ndarray | None:
        """Gather short strided windows from mapped numeric buffers, without Arrow take.

        Inspect only the covering span. Gaps containing nulls or variable-size values
        fall back to selected-row validation, so unrequested samples cannot fail a read.
        """
        if not isinstance(self.step_table, pa.Table):
            return None
        lo, hi = int(rows.min()), int(rows.max())
        span = hi - lo + 1
        if span > 4 * len(rows):
            return None
        run = self.step_table.column(self.streams[name]["column"]).slice(lo, span)
        for values in run.chunks:
            while isinstance(values, pa.FixedSizeListArray):
                if values.null_count:
                    return None
                values = values.flatten()
            if values.null_count or not (
                pa.types.is_integer(values.type)
                or pa.types.is_floating(values.type)
                or pa.types.is_boolean(values.type)
            ):
                return None
        dtype = self.streams[name].get("dtype")
        if dtype is not None and np.dtype(dtype) != numpy_dtype(values.type):
            return None  # a cast of an unrequested gap could overflow or fail
        run = self._step_run(name, lo, span)
        assert isinstance(run, np.ndarray)  # fixed-width numeric rows (checked above) have a shape
        return run[rows - lo]

    def _take(self, name: str, rows: Int64Array) -> tuple[pa.Array, Int64Array]:
        """Steps-table rows of a column, taken from each record batch they lie in (a window: usually one); taking
        from the whole chunked column would concatenate it. -> (values grouped by batch, their positions in `rows`)."""
        table = self._steps_table
        column = table.column(name)
        if name not in self._bounds:
            self._bounds[name] = (
                table.bounds
                if isinstance(table, ParquetTable)
                else np.cumsum([0] + [len(chunk) for chunk in table.column(name).chunks])
            )
        return take_chunks(column, self._bounds[name], rows)

    def _step_cells(self, start: int, column: str, indices: Sequence[int] | np.ndarray) -> list[JSON]:
        """Python values of a steps-table column at steps `indices` of an episode, in order (no nulls)."""
        if not len(indices):
            return []
        values, positions = self._take(column, start + np.asarray(indices, np.int64))
        if values.null_count:
            raise DataError(f"{column}: null cells")
        out: list[JSON] = [None] * len(indices)
        for position, value in zip(positions, values.to_pylist()):
            out[position] = value
        return out

    def _pts_frames(
        self,
        media: Media,
        start: int,
        name: str,
        frame_map: str | None,
        indices: Int64Array,
        size: Sequence[int] | None = None,
    ) -> list[np.ndarray]:
        seconds = self._step_cells(start, self.streams[name]["pts"], indices)
        return self.video.frames_at(media, seconds, tolerance=_PTS_TOLERANCE, size=size, frame_map=frame_map)

    def _frame_images(self, start: int, name: str, indices: Int64Array) -> list[np.ndarray]:
        refs = self._step_cells(start, self.streams[name]["frames"], indices)
        if any(not isinstance(ref, str) for ref in refs):
            raise DataError(f"stream {name}: frame references must be strings")
        return self.video.images([self._media(ref) for ref in refs])

    def _step_run(self, name: str, first: int, n: int) -> _Values:
        """Table rows first .. first + n - 1 of a step stream: sliced, not taken (a whole column is one run)."""
        column = self._steps_table.column(self.streams[name]["column"])
        run = column.slice(first, n)
        if isinstance(self.step_table, pa.Table):  # mapped: a long run reads its range at once
            _prefetch(run)
        values = concatenate(run.chunks, column.type)
        return _numpy(values, *self._value_spec(name, column.type))

    # --- per-episode ---

    def _cell(self, row: int, stream: Mapping[str, JSON]) -> pa.Scalar:
        """The stream's Arrow scalar in an episode row (native types kept); `item` picks one struct of a list."""
        cell = self.episodes.column(stream["column"])[row]
        item = stream.get("item")
        if item is not None:
            if not isinstance(cell, pa.ListScalar):
                raise DataError(f"{stream['column']}: item picks a struct from a list column")
            items = cell.values
            if items is None:  # a null list: no items
                items = pa.array([], cell.type.value_type)
            if not isinstance(items, pa.StructArray):
                raise DataError(f"{stream['column']}: item picks a struct from a list column")
            matches = [i for i in range(len(items)) if all(items.field(k)[i].as_py() == v for k, v in item.items())]
            if len(matches) != 1:
                raise DataError(f"{stream['column']}: {len(matches)} items match {item}")
            cell = items[matches[0]]
        return cell

    def _episode_values(self, row: int, name: str) -> tuple[pa.Array, float | None]:
        s = self.streams[name]
        cell = self._cell(row, s)
        values = _struct(cell, s, "values")[s["values"]] if "values" in s else cell
        if not isinstance(values, pa.ListScalar) or isinstance(values, pa.MapScalar):
            raise DataError(f"stream {name}: a per-episode stream is a list of samples")
        samples = values.values
        if samples is None:
            raise DataError(f"stream {name}: null sample list (an empty list is a stream without samples)")
        return samples, self._rate(s, cell)  # Arrow samples, converted when read

    def _sample_values(self, samples: pa.Array, name: str, indices: Int64Array) -> _Values:
        if not len(indices):
            return []
        taken = samples.take(pa.array(indices, pa.int64()))
        return _numpy(taken, *self._value_spec(name, samples.type))

    # --- video ---

    def _frame_map(self, row: int, stream: Mapping[str, JSON]) -> str | None:
        """The video's frame map (``encode.frame_map``), if the dataset stores one: exact seeking without a scan."""
        if "frame_map" not in stream:
            return None
        value = self.episodes.column(stream["frame_map"])[row].as_py()
        if value is not None and not isinstance(value, str):  # null: a video no trustworthy map was made for
            raise DataError(f"{stream['frame_map']}: a frame map is JSON text")
        return value

    def video_references(self, position: int) -> dict[str, str]:
        """{stream: its video reference as the table holds it} for the episode at `position`, without opening media
        (per-step frame columns are not videos and are left out)."""
        row = self.rows[index_of(position, len(self))]
        return {name: self._video_cell(row, stream) for name, stream in self.streams.items() if "ref" in stream}

    def _video_cell(self, row: int, stream: Mapping[str, JSON]) -> str:
        cell = (
            self.episodes.column(stream["ref"])[row].as_py()
            if self.steps
            else _struct(self._cell(row, stream), stream, "ref")[stream["ref"]].as_py()
        )
        if not isinstance(cell, str):
            raise DataError(f"video reference must be a string, found {type(cell).__name__}")
        return cell

    def _video_ref(self, row: int, stream: Mapping[str, JSON]) -> BlobMedia | Path:
        return self._media(self._video_cell(row, stream))

    def _media(self, ref: str) -> BlobMedia | Path:
        if ref.startswith("zip://"):
            from blobpack import parse_ref

            _, pack = parse_ref(ref)
            if pack not in self._shards:  # checked once per shard, not per episode
                self._path(pack)  # the resolved shard must lie in the root, so a symlink cannot lead outside it
                self._shards[pack] = str((self.root / pack).parent)  # the shard as the reference names it
            return BlobMedia(self._shards[pack], ref)
        return self._path(ref)

    # --- episodes ---

    def __getitem__(self, index: int) -> Episode:
        position = index_of(index, len(self))
        row, episode = self.rows[position], self.ids[position]
        streams: dict[str, Stream] = {}
        inventory: dict[str, dict[str, JSON]] = {}
        start = length = None
        if self.steps:
            start, length = self._steps(row, episode)
            step_rate = self.mapping.get("rate")
        for name, s in self.streams.items():
            semantics = {"mapping": s, "source_layout": "per-step" if self.steps else "per-episode"}
            semantics.update(s.get("semantics", {}))
            if s["kind"] == "action":
                semantics.setdefault("action_semantics", "unknown")
            shape = tuple(s.get("shape", ()))
            if s["kind"] == "image" and "frames" in s:
                semantics["normalization"] = "RGB HWC uint8; one encoded image per step"
                spec = StreamSpec(name, "image", "uint8", shape, clock="episode/frame", semantics=semantics)
                assert start is not None and length is not None  # frames are a per-step layout (validated)
                read_many = partial(self._frame_images, start, name)
                streams[name] = Stream(
                    spec, length, None, read_many, time_index=_video_times(length, step_rate)
                )  # fmt: skip
                inventory[name] = {"stream": name, "column": s["frames"], "fidelity": "decoded from source encoding"}
            elif s["kind"] == "image":
                media = self._video_ref(row, s)
                rate = None if "pts" in s else self._rate(s, None if self.steps else self._cell(row, s))
                if "pts" not in s and rate is None:  # a per-episode rate field may hold null
                    raise DataError(f"stream {name}: the video's rate is null")
                n = (
                    length
                    if length is not None  # per-step
                    else int(s["length"])
                    if "length" in s
                    else self.video.frame_count(media, rate)
                )
                if "pts" in s:
                    semantics["normalization"] = "RGB HWC uint8; step i is the frame at the PTS in its pts column"
                    assert start is not None  # pts columns are a per-step layout (validated)
                    frame_map = self._frame_map(row, s)
                    read_many = partial(self._pts_frames, media, start, name, frame_map)
                    encoded = partial(self._encoded_pts, media, start, n, name)
                else:
                    semantics["normalization"] = (
                        "RGB HWC uint8; frame i is the one whose presentation time is i / rate"
                    )
                    assert rate is not None  # checked above
                    read_many = partial(self.video.read_indices, media, rate=rate)
                    encoded = partial(_encoded_rate, media, n, rate)
                spec = StreamSpec(name, "image", "uint8", shape, clock=self._clock(rate, name), semantics=semantics)
                streams[name] = Stream(
                    spec,
                    n,
                    None,
                    read_many,
                    time_index=_video_times(n, step_rate if self.steps else rate),
                    encoded=encoded,
                    resizable=True,
                )
                inventory[name] = {
                    "stream": name,
                    "fidelity": "decoded from source encoding",
                    "native_asset": str(media),
                }
            elif self.steps:
                assert start is not None and length is not None  # set above in the per-step layout
                dtype, shape = self._value_spec(name, self._steps_table.schema.field(s["column"]).type)
                spec = StreamSpec(
                    name, s["kind"], dtype, shape or (), clock="episode/frame", units=s.get("units"),
                    semantics={**semantics, "normalization": "native"},
                )  # fmt: skip
                read_many = partial(self._step_values, start, name)
                streams[name] = Stream(
                    spec, length, None, read_many,
                    time_index=_video_times(length, step_rate),
                )  # fmt: skip
                inventory[name] = {"stream": name, "column": s["column"], "fidelity": "native"}
            else:
                samples, rate = self._episode_values(row, name)
                dtype, shape = self._value_spec(name, samples.type)
                spec = StreamSpec(
                    name, s["kind"], dtype, shape or (), clock=self._clock(rate, name),
                    units=s.get("units"), semantics={**semantics, "normalization": "native"},
                )  # fmt: skip
                read_many = partial(self._sample_values, samples, name)
                streams[name] = Stream(
                    spec, len(samples), None, read_many,
                    time_index=_video_times(len(samples), rate),
                )  # fmt: skip
                inventory[name] = {"stream": name, "column": s["column"], "fidelity": "native"}
        used = self._mapped_columns()
        for table, label in ((self.episodes, "episodes"), (self.step_table, "steps")):
            for column in table.column_names if table is not None else ():
                if column not in used[label]:
                    inventory[f"{label}.{column}"] = {"stream": None, "fidelity": "not mapped; native table column"}
        metadata: dict[str, JSON] = {
            "source_root": str(self.root),
            "mapping": self.mapping,
            "field_inventory": inventory,
            "provenance": self.mapping.get("provenance", {}),
        }
        if self.steps:
            metadata["steps"] = {"start": start, "length": length}
        return Episode(episode, streams, metadata)

    def _encoded_pts(self, media: Media, start: int, n: int, name: str) -> Encoded:
        return media, self._step_cells(start, self.streams[name]["pts"], np.arange(n)), _PTS_TOLERANCE

    def _clock(self, rate: float | None, name: str) -> str:
        """Step streams share the episode's step clock; per-episode streams share a clock only at equal declared rates
        (repr is lossless: 29.97 and 30000/1001 differ), and a stream without a rate has its own."""
        if self.steps:
            return "episode/frame"
        return f"episode/{name}/sample" if rate is None else f"episode/{rate!r}hz"


class _FlatSteps:
    """A step stream over all selected episodes: read(episodes, steps) takes rows; run(lo, hi) slices global indices
    lo .. hi - 1 when the episodes lie in the table in selection order, one after another (else None)."""

    def __init__(self, reader: BRCDReader, name: str, starts: Int64Array, bounds: Int64Array) -> None:
        self.reader, self.name, self.starts = reader, name, starts
        offsets = starts - bounds[:-1]
        self.offset = int(offsets[0]) if len(offsets) and (offsets == offsets[0]).all() else None

    def __call__(self, episodes: Int64Array, steps: Int64Array) -> Samples:
        return self.reader._step_values(0, self.name, self.starts[episodes] + steps)

    def run(self, lo: int, hi: int) -> _Values | None:
        return None if self.offset is None else self.reader._step_run(self.name, lo + self.offset, hi - lo)


def _struct(cell: pa.Scalar, stream: Mapping[str, JSON], field: str) -> pa.StructScalar:
    if not isinstance(cell, pa.StructScalar):
        raise DataError(f"{stream['column']}: {field} names a field of a struct column")
    return cell


def _encoded_rate(media: Media, n: int, rate: float) -> Encoded:
    return media, [i / rate for i in range(n)], TOLERANCE_S  # VideoReader.read_indices' tolerance


def _video_times(n: int, rate: float | None) -> Callable[[], TimeIndex] | None:
    """The time index of `n` samples at `rate` (none: no time index). Step streams, per-step videos included, take
    the step rate; a per-episode stream its own."""
    return partial(_times, n, rate) if rate else None


def _times(n: int, rate: float) -> TimeIndex:
    from .time import TimeIndex

    ns = np.rint(np.arange(n, dtype=np.float64) * (1e9 / rate)).astype(np.int64)
    return TimeIndex(ns, "episode/time", {"source": "declared rate", "rate_hz": rate, "meaning": "i / rate"})

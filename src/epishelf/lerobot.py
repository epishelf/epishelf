"""Read source LeRobot v2/v3 artifacts without importing the training framework."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Hashable, Iterable, Mapping, Sequence
from functools import partial
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from .columnar import ParquetCache, ParquetTable, leaf, numpy_dtype
from .core import DataError, Episode, Reader, Record, RecordStream, Stream, StreamSpec, index_of
from .media import BlobMedia, MemoryMedia, VideoReader
from .media.reader import TOLERANCE_S
from .resources import manager

if TYPE_CHECKING:
    import numpy.typing as npt

    from ._typing import JSON, Encoded, Indices, Media, PathLike, Payload, Row, StreamIndex
    from .time import TimeIndex


def _tolerance(timestamps: Sequence[float]) -> float:
    """TOLERANCE_S, widened to the rounding of a float32 timestamp this late (past 2048 s it exceeds 1e-4 s)."""
    return max(TOLERANCE_S, float(np.spacing(np.float32(max(timestamps, default=0.0)))))


_NON_RGB = ("depth", "segmentation", "seg_instance", "seg_semantic")  # video keys RGB conversion would lose


def _read_frames_at(
    video: VideoReader,
    path: Media,
    timestamps: Sequence[float],
    native_gray12: bool = False,
    size: Sequence[int] | None = None,
) -> list[np.ndarray]:
    """LeRobot's selection: the frame whose PTS is nearest each timestamp, which must lie within _tolerance (media
    frames_at; a float32 timestamp plus the episode's float offset into a shared v3 video can land just below the PTS).
    Native gray12 depth keeps its values; RGB is resized in the decoder to `size` if given."""
    pixel_format = "gray12le" if native_gray12 else None
    return video.frames_at(path, timestamps, tolerance=_tolerance(timestamps), pixel_format=pixel_format, size=size)


class ParquetReader:
    """Python values from multiple files sharing one row-group cache budget. Each file's footer (schema and row-group
    bounds) is read once and kept for the `max_footers` most recently read files; footers hold no file handle."""

    def __init__(self, max_cache_bytes: int = 64 << 20, max_footers: int = 256) -> None:
        self.store = ParquetCache(max_cache_bytes)
        if max_footers < 1:
            raise ValueError("Invalid footer cache limit")
        self.max_footers = max_footers

    def __getstate__(self) -> dict[str, Any]:  # pickle state
        return {"store": self.store, "max_footers": self.max_footers}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.store, self.max_footers = state["store"], state["max_footers"]

    @property
    def _tables(self) -> Mapping[Hashable, object]:
        return manager().pools["parquet_footers"].values(self.store._owner)

    def close(self) -> None:
        self.store.close()

    def _table(self, path: PathLike) -> ParquetTable:
        return ParquetTable(path, cache=self.store, max_footers=self.max_footers)

    def value(self, path: PathLike, row: int, column: str) -> JSON:
        return self.values(path, [row], column)[0]

    def values(self, path: PathLike, rows: Iterable[int], column: str) -> list[JSON]:
        rows = list(rows)
        if any(row < 0 for row in rows):
            raise DataError(f"{path}: negative row offset; source episode/shard metadata is inconsistent")
        if not rows:
            return []
        table = self._table(path)
        if max(rows) >= len(table):
            raise IndexError(f"{path}: requested row outside parquet extent")
        if column not in table.column_names:
            raise DataError(f"{path}: absent column {column}")
        return table.column(column).take(rows).to_pylist()


class LeRobotReader(Reader):
    def __init__(
        self,
        root: PathLike,
        *,
        episodes: Iterable[int] | None = None,
        repair_shard_index: bool = False,
        random_access: bool = False,
    ) -> None:
        self.root = Path(root)
        self.repair_shard_index = repair_shard_index
        self._data_ranges: list[tuple[int, int, Path]] | None = None
        self.info = json.loads((self.root / "meta/info.json").read_text())
        version = self.info.get("codebase_version", "")
        if not version.startswith(("v2.", "v3.")):
            raise DataError(f"Unsupported LeRobot version {version!r}")
        self.v3 = version.startswith("v3.")
        selection = set(episodes) if episodes is not None else None
        if self.v3:
            files = sorted((self.root / "meta/episodes").glob("*/*.parquet"))
            if not files:
                raise DataError(f"{self.root}: missing episode metadata shards")
            rows: list[Row] = []
            for p in files:
                source = pq.ParquetFile(p)
                columns = [k for k in source.schema_arrow.names if not k.startswith("stats/")]
                position = 0
                for batch in source.iter_batches(batch_size=2048, columns=columns, use_threads=False):
                    for row in batch.to_pylist():
                        if selection is None or row["episode_index"] in selection:
                            row["_metadata_file"] = str(p)
                            row["_metadata_row"] = position
                            rows.append(row)
                        position += 1
        else:
            with (self.root / "meta/episodes.jsonl").open() as f:
                rows = [
                    row
                    for line in f
                    if line.strip()
                    for row in [json.loads(line)]
                    if selection is None or row["episode_index"] in selection
                ]
        rows.sort(key=lambda row: row["episode_index"])
        ids = [r["episode_index"] for r in rows]
        if len(set(ids)) != len(ids):
            raise DataError("Duplicate episode IDs")
        if selection is not None and selection - set(ids):
            raise DataError(f"Unknown episode IDs: {selection - set(ids)}")
        self.rows = rows
        self.parquet, self.video = ParquetReader(), VideoReader(random_access=random_access)
        self._dtypes: dict[str, str] = {}  # resolved element dtypes of features declared with one NumPy cannot hold
        modality = self.root / "meta/modality.json"  # GR00T-style slices of state/action/video keys, when published
        self.modality = json.loads(modality.read_text()) if modality.is_file() else None
        self.tasks: dict[int, Row] = {}
        tasks_json = self.root / "meta/tasks.jsonl"
        tasks_parquet = self.root / "meta/tasks.parquet"
        if tasks_json.is_file():
            with tasks_json.open() as source:
                for line in source:
                    if line.strip():
                        task = json.loads(line)
                        self.tasks[int(task["task_index"])] = task
        elif tasks_parquet.is_file():
            for task in pq.read_table(tasks_parquet).to_pylist():
                self.tasks[int(task["task_index"])] = task
        annotated = (
            self.root / "meta/tasks_annotated.parquet"
        )  # re-annotated instructions, per episode, when published
        self.annotated = pq.read_table(annotated).to_pylist() if annotated.is_file() else []

    def __len__(self) -> int:
        return len(self.rows)

    def stream_lengths(self, stream: str) -> list[int] | None:
        """Every feature is on the episode's frame clock: its row length. Other streams (generated annotations):
        None, so their lengths come from the episodes."""
        if stream not in self.info["features"]:
            return None
        return [int(row["length"]) for row in self.rows]

    def stream_index(self, names: Sequence[str]) -> StreamIndex | None:
        """Features are dense on the episode/frame clock with the episode's row count; `annotation.tasks` is a record
        stream when every episode has tasks and rows. Anything else: None (episodes are opened)."""
        index: StreamIndex = {}
        for name in names:
            if name in self.info["features"]:
                index[name] = {"record": False, "clock": "episode/frame", "lengths": [r["length"] for r in self.rows]}
            elif name == "annotation.tasks" and all(r.get("tasks") and int(r["length"]) > 0 for r in self.rows):
                index[name] = {"record": True, "clock": "episode/frame", "lengths": None}
            else:
                return None
        return index

    def episode_fingerprint(self, index: int) -> str:
        """A content hash of a selected episode for annotation layers, without decoding video: every non-video
        feature's values, and per video feature its file relative to the root and every row's time in it."""
        from .layers import _digest_values

        row = self.rows[index_of(index, len(self))]
        episode = self[index]
        digest = hashlib.sha256(json.dumps([row["episode_index"], int(row["length"])]).encode())
        for key in sorted(self.info["features"]):
            stream = episode[key]
            digest.update(key.encode())
            encoded = stream.encoded
            if self.info["features"][key]["dtype"] == "video":
                if encoded is None:  # depth or another non-RGB video: its file and times
                    path, times = self._path(row, key), self._video_times(row, key, range(int(row["length"])))
                else:
                    path, times, _ = encoded
                    assert not isinstance(path, (BlobMedia, MemoryMedia))  # LeRobot videos are files under the root
                digest.update(str(Path(path).relative_to(self.root)).encode())
                digest.update(np.asarray(times, np.float64).tobytes())
            elif self.info["features"][key]["dtype"] == "image":  # the stored image bytes or paths, not decoded
                start = self._row_offset(row)
                for value in self.parquet.values(self._path(row), range(start, start + int(row["length"])), key):
                    digest.update(value.get("bytes") or str(value.get("path")).encode())
            else:
                _digest_values(digest, stream.read_many(range(len(stream))))
        return digest.hexdigest()

    def episode_metadata(self) -> list[Row]:
        """Native metadata only: task lists remain lists, not inferred task IDs."""
        rows = [{**row, "id": str(row["episode_index"])} for row in self.rows]
        if self.annotated:
            by_episode: dict[int, list[JSON]] = {}
            for r in self.annotated:
                by_episode.setdefault(int(r["episode_index"]), []).append(r["task"])
            for row in rows:
                row["tasks_annotated"] = by_episode.get(int(row["episode_index"]), [])
        return rows

    def _time_index(self, row: Row) -> TimeIndex | None:
        from .time import TimeIndex

        if "timestamp" not in self.info["features"]:
            return None
        path, start = self._path(row), self._row_offset(row)
        native = np.asarray(
            self.parquet.values(path, range(start, start + int(row["length"])), "timestamp"),
            dtype=np.float64,
        )
        scaled = np.rint(native * 1_000_000_000)
        if not np.all(np.isfinite(scaled)) or np.any(scaled < -(2**63)) or np.any(scaled >= 2**63):
            raise DataError("Source timestamps cannot be represented as signed nanoseconds")
        return TimeIndex(
            scaled.astype(np.int64),
            "episode/time",
            {
                "source": "timestamp",
                "source_unit": "s",
                "conversion": "rounded to nearest nanosecond; native timestamps preserved",
                "max_rounding_error_ns": float(np.max(np.abs(scaled - native * 1_000_000_000))) if len(native) else 0,
                "meaning": "source-declared row timestamps; pre/post-action timing not inferred",
            },
        )

    def _read_many(self, row: Row, key: str, indices: Indices, size: Sequence[int] | None = None) -> list[Payload]:
        steps = [int(i) for i in indices]
        feature = self.info["features"][key]
        if feature["dtype"] != "video":
            path, start = self._path(row), self._row_offset(row)
            dtype = self._value_dtype(row, key)
            return [
                self._convert_value(dtype, value)
                for value in self.parquet.values(path, [start + i for i in steps], key)
            ]
        if not steps:
            return []
        depth = feature.get("info", {}).get("is_depth_map", False)
        if not depth and not self._rgb_video(key):
            raise DataError(
                f"{key}: RGB conversion would lose non-RGB information; source-specific decoding is not implemented. Native asset: {self._path(row, key)}"
            )
        timestamps = self._video_times(row, key, steps)
        frames = _read_frames_at(self.video, self._path(row, key), timestamps, native_gray12=depth, size=size)
        return [self._decode_depth(pixels, feature["info"]) for pixels in frames] if depth else frames

    def _rgb_video(self, key: str) -> bool:
        """Whether an image video decodes to RGB frames (not a non-RGB map, nor read natively by a subclass)."""
        return not any(token in key.lower() for token in _NON_RGB)

    def _encoded(self, row: Row, key: str) -> Encoded | None:
        """The RGB video a stream reads and each row's time in it (v3 files hold several episodes, at an offset)."""
        if not self._rgb_video(key):
            return None
        seconds = self._video_times(row, key, range(int(row["length"])))
        return self._path(row, key), seconds, _tolerance(seconds)

    def _video_times(self, row: Row, key: str, indices: Iterable[int]) -> list[float]:
        """Where steps `indices` of an episode lie in `key`'s video: their timestamps, plus the episode's offset in
        the file (v3 files hold several episodes)."""
        start, offset = self._row_offset(row), float(row.get(f"videos/{key}/from_timestamp", 0))
        return [
            offset + float(t) for t in self.parquet.values(self._path(row), [start + i for i in indices], "timestamp")
        ]

    def native_episode_metadata(self, index: int) -> Row:
        """An episode's complete source metadata row, including the `stats/*` columns the index leaves out (v3)."""
        row = self.rows[index_of(index, len(self))]
        if not self.v3:
            return dict(row)
        file = pq.ParquetFile(row["_metadata_file"])
        position = row["_metadata_row"]
        for group in range(file.num_row_groups):
            count = file.metadata.row_group(group).num_rows
            if position < count:
                return file.read_row_group(group, use_threads=False).slice(position, 1).to_pylist()[0]
            position -= count
        raise DataError("Invalid metadata row reference")

    def _inside(self, relative: str) -> Path:
        """`relative` under the dataset root, rejected if absolute or climbing with `..`. Lexical on purpose, unlike
        `fsio.safe_target`: resolving per item would stat every path component on each read, so a symlink out of the
        root is followed."""
        if PurePosixPath(relative).is_absolute() or ".." in PurePosixPath(relative).parts:
            raise DataError(f"{relative}: path escapes the dataset root")
        return self.root / relative

    def _path(self, row: Row, video_key: str | None = None) -> Path:
        eid = row["episode_index"]
        if self.v3:
            prefix = "data" if video_key is None else f"videos/{video_key}"
            args = {
                "chunk_index": row[f"{prefix}/chunk_index"],
                "file_index": row[f"{prefix}/file_index"],
            }
        else:
            args = {
                "episode_chunk": eid // self.info.get("chunks_size", 1000),
                "episode_index": eid,
            }
        args["video_key"] = video_key
        template = self.info["data_path" if video_key is None else "video_path"]
        path = self._inside(template.format(**args))
        if video_key is None and self.v3 and self.repair_shard_index:
            if self._data_ranges is None:
                ranges = []
                for candidate in sorted((self.root / "data").glob("*/*.parquet")):
                    file = pq.ParquetFile(candidate)
                    column = file.schema_arrow.names.index("index")
                    lows, highs = [], []
                    for i in range(file.num_row_groups):
                        stats = file.metadata.row_group(i).column(column).statistics
                        if stats is None or not stats.has_min_max or stats.min is None or stats.max is None:
                            break
                        lows.append(stats.min)
                        highs.append(stats.max)
                    if not lows or len(lows) != file.num_row_groups:
                        raise DataError(f"{candidate}: missing index statistics; cannot repair shard mapping")
                    ranges.append((min(lows), max(highs) + 1, candidate))
                self._data_ranges = ranges
            found = [
                p
                for lo, hi, p in self._data_ranges
                if lo <= row["dataset_from_index"] and row["dataset_to_index"] <= hi
            ]
            if len(found) != 1:
                raise DataError(f"Episode {eid}: no unique index-range shard mapping")
            path = found[0]
        return path

    def _row_offset(self, row: Row) -> int:
        if not self.v3:
            return 0
        # v3 dataset offsets are global; shards can start at a nonzero index.
        path = self._path(row)
        first = self.parquet.value(path, 0, "index")
        offset = int(row["dataset_from_index"]) - int(first)
        if offset < 0:
            raise DataError(
                f"Episode {row['episode_index']}: metadata points to {path}, whose indices begin at {first}; use the explicit repair_shard_index profile only after source audit"
            )
        actual = self.parquet.value(path, offset, "episode_index")
        if actual != row["episode_index"]:
            raise DataError(f"{path}: expected episode {row['episode_index']}, found {actual}")
        return offset

    def _read(self, row: Row, key: str, index: int) -> Payload:
        return self._read_many(row, key, [index])[0]

    @staticmethod
    def _decode_depth(pixels: np.ndarray, config: Mapping[str, JSON]) -> npt.NDArray[np.float32]:
        low, high = config["video.depth_min"], config["video.depth_max"]
        values = pixels.astype(np.float32) / 4095.0
        if config["video.use_log"]:
            shift = config["video.shift"]
            values = np.exp(values * (np.log(high + shift) - np.log(low + shift)) + np.log(low + shift)) - shift
        else:
            values = values * (high - low) + low
        return np.clip(values, low, high).astype(np.float32)[..., None]

    def _value_dtype(self, row: Row, key: str) -> str:
        """The feature's declared dtype, or, when NumPy cannot hold values as it (LeRobot v2.0 declares list features
        `object`), the element type of its Parquet column."""
        dtype = self.info["features"][key]["dtype"]
        if dtype in {"image", "video", "string", "language", "bool"}:
            return dtype
        try:
            if np.dtype(dtype) != np.dtype(object):
                return dtype
        except TypeError:
            pass
        if key not in self._dtypes:
            arrow = ParquetTable(self._path(row), cache=self.parquet.store).schema.field(key).type
            element = numpy_dtype(leaf(arrow))
            self._dtypes[key] = dtype if element == np.dtype(object) else element.name
        return self._dtypes[key]

    def _convert_value(self, dtype: str, value: JSON) -> Payload:
        if dtype == "language":
            return value
        if dtype == "image":
            if value.get("bytes") is not None:
                source = BytesIO(value["bytes"])
            else:
                source = self._inside(value["path"])
            with Image.open(source) as image:
                return np.asarray(image.convert("RGB")).copy()
        if isinstance(value, (list, int, float, bool)):
            return np.asarray(value, dtype=dtype if dtype not in {"string", "bool"} else None)
        return value

    def _stream_spec(self, key: str, spec: StreamSpec) -> StreamSpec:
        """A feature's spec as this source declares it; subclasses with a source profile refine it."""
        return spec

    def __getitem__(self, index: int) -> Episode:
        row = self.rows[index_of(index, len(self))]
        streams: dict[str, Stream] = {}
        for key, feature in self.info["features"].items():
            dtype = feature["dtype"]
            depth = feature.get("info", {}).get("is_depth_map", False)
            kind = (
                "depth"
                if depth
                else "image"
                if dtype in {"image", "video"}
                else (
                    "action" if key in {"action", "actions"} or key.startswith(("action.", "actions.")) else "source"
                )
            )
            semantics = {
                "source_feature": feature,
                "normalization": "RGB HWC uint8 for RGB only; non-RGB video rejected" if kind == "image" else "native",
                "action_semantics": "unknown" if kind == "action" else None,
            }
            if depth:
                semantics["normalization"] = "gray12 quantizer inverted to metres; original quantization remains lossy"
            shape = tuple(feature.get("shape", []))
            names = feature.get("names")
            if kind in {"image", "depth"} and isinstance(names, list):
                normalized = [str(n).lower().rstrip("s") for n in names]
                if set(normalized) == {"height", "width", "channel"}:
                    shape = tuple(shape[normalized.index(n)] for n in ("height", "width", "channel"))
            if kind not in {"image", "depth"} and self._value_dtype(row, key) != dtype:
                semantics["declared_dtype"] = dtype
                dtype = self._value_dtype(row, key)
            spec = StreamSpec(
                key,
                kind,
                "float32" if depth else "uint8" if kind == "image" else dtype,
                shape,
                units="m" if depth else None,
                semantics=semantics,
            )
            spec = self._stream_spec(key, spec)
            video = kind == "image" and dtype == "video"
            streams[key] = Stream(
                spec,
                int(row["length"]),
                partial(self._read, row, key),
                read_many=partial(self._read_many, row, key),
                time_index=partial(self._time_index, row),
                encoded=partial(self._encoded, row, key) if video else None,
                resizable=video and self._rgb_video(key),
            )
        tasks = row.get("tasks")
        if tasks and int(row["length"]) > 0:
            streams["annotation.tasks"] = RecordStream(
                "annotation.tasks",
                [
                    Record(
                        f"{row['episode_index']}/tasks",
                        0,
                        int(row["length"]),
                        {"tasks": tasks},
                        provenance={
                            "source": "episode metadata tasks",
                            "availability": "unknown; task union is not per-frame assignment",
                        },
                    )
                ],
            )
        return Episode(
            str(row["episode_index"]),
            streams,
            {
                "source_root": str(self.root),
                "source_episode": row,
                "source_info": self.info,
                "task_catalog": self.tasks,
                **({"source_modality": self.modality} if self.modality is not None else {}),
                "field_inventory": {
                    key: {
                        "stream": key,
                        "source_feature": feature,
                        "fidelity": "decoded from source encoding"
                        if feature["dtype"] in {"video", "image"}
                        else "native",
                        "native_asset": str(self._path(row, key if feature["dtype"] == "video" else None)),
                    }
                    for key, feature in self.info["features"].items()
                },
                "fidelity": "source release; video decoded without resizing",
            },
        )

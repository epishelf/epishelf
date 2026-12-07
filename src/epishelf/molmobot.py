"""MolmoBot-Data (allenai/molmobot-data): per-house packages of HDF5 trajectories and MP4 videos, read from the
publisher's shard tars (zstd packages located by the split's index) or from extracted `house_<N>/` directories.

One episode is one trajectory `traj_<i>` of one `trajectories_batch_<b>_of_<n>.h5`. JSON-per-step datasets become one
stream per leaf with a `<leaf>.present` companion; `obs_scene` becomes the `annotation.tasks` record. The base64
pickle `frozen_config` is never unpickled; depth videos are not read."""

from __future__ import annotations

import io
import json
import os
import re
import tarfile
from collections.abc import Iterable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .core import DataError, Episode, Reader, Record, RecordStream, Stream, StreamSpec, index_of
from .fsio import safe_name, safe_target
from .media import MemoryMedia, VideoReader
from .media.reader import TOLERANCE_S

if TYPE_CHECKING:
    import numpy.typing as npt

    from ._typing import JSON, Int64Array, Media, PathLike, Row, Samples, StreamIndex
    from .time import TimeIndex

TRAJECTORY_INDEX = "valid_trajectory_index.json"  # the publisher's validator output: {house: {h5: {traj_k: length}}}
TASKS = "annotation.tasks"
PRESENT = ".present"  # suffix of the companion stream marking where a JSON key is present at a step
MAX_PACKAGE_BYTES = 1 << 30  # the largest package decompressed in memory to read an episode from shards
_HOUSE_PACKAGE = re.compile(r".+_(house_\d+)\.tar\.zst")
_H5 = re.compile(r"(house_\d+)/trajectories_batch_(\d+)_of_(\d+)\.h5")
_VIDEO = re.compile(r"house_\d+/episode_\d{8}_.+_batch_\d+_of_\d+\.mp4")
_PART = re.compile(r"part(\d+)")
_CUT_JSON = (
    "the stored NUL-padded bytes: rows are JSON objects, but some are not valid JSON (cut at the dataset's "
    "width in the source), so no row is decoded"
)
_DEPTH = "depth video (H.264 gbrp): not read; the publisher does not state its encoding"
ALIGNMENT = (
    "Publisher (molmospaces docs/data_format.md): 'the i-th state corresponds to the i+1-th action. This means that "
    "the first action is dummy and should not be used. Furthermore, a special done sentinel action is used during "
    "datagen, which is also included as the last action.' Rows are kept as stored; nothing is re-aligned."
)


class MolmoBotReader(Reader):
    def __init__(self, path: PathLike, *, episodes: Iterable[str] | None = None) -> None:
        """One split: a directory of shard tars (`<split>_shards/`, its `<split>_pkgs-*.parquet` index beside it) or
        an extracted split (`house_<N>/` directories; `part<N>/<split>/` from the publisher's bulk_download.py).
        Episodes are the trajectories `valid_traj_mask` marks valid, and every trajectory of a file without one.
        episodes: the episode IDs to open."""
        self.path = Path(path)
        self.shards = self.path.name.endswith("_shards") and not any(self.path.glob("house_*"))
        self.packages: list[dict[str, Any]] = []  # part, house, and the shard slice when read from shards
        self.coverage: dict[str, JSON] = {}
        indexes: dict[int | None, dict[str, Any] | None] = {}
        if self.shards:
            self._shard_packages(indexes)
        else:
            found = _PART.fullmatch(self.path.parent.name)
            part = int(found[1]) if found else None
            houses = [h.name for h in self.path.glob("house_*") if h.is_dir() and re.fullmatch(r"house_\d+", h.name)]
            self.packages = [{"part": part, "house": house} for house in houses]
            index = self.path / TRAJECTORY_INDEX
            indexes[part] = json.loads(index.read_text()) if index.is_file() else None
        if not self.packages:
            raise DataError(f"{self.path}: no MolmoBot house packages")
        self.packages.sort(key=lambda p: (-1 if p["part"] is None else p["part"], int(p["house"][6:])))
        self.lengths_from: dict[str, str] = {}
        self.entries = [e for i, p in enumerate(self.packages) for e in self._enumerate(i, p, indexes)]
        if episodes is not None:
            episodes = list(episodes)
            by_id = {e["id"]: e for e in self.entries}
            missing = [e for e in episodes if e not in by_id]
            if missing:
                raise DataError(f"Unknown MolmoBot episode IDs: {missing[:3]}")
            self.entries = [by_id[e] for e in episodes]
        self.video = VideoReader()
        self.first_kinds: dict[str, bool] | None = None
        self._reset()

    # --- layout -----------------------------------------------------------------------------------------------

    def _shard_packages(self, indexes: dict[int | None, dict[str, Any] | None]) -> None:
        """House packages of the local shards; each part's trajectory index package, when its shard (the part's last)
        is local."""
        split = self.path.name.removesuffix("_shards")
        tables = sorted(self.path.parent.glob(f"{split}_pkgs-*.parquet"))
        if not tables:
            raise DataError(f"{self.path}: no {split}_pkgs-*.parquet index beside the shards")
        rows = pa.concat_tables([pq.read_table(t) for t in tables]).to_pylist()
        shards = {int(r["shard_id"]) for r in rows}
        present = {s for s in shards if (self.path / f"{s:05d}.tar").is_file()}
        other, index_rows = set(), {}
        for r in rows:
            r = {**r, "shard": f"{int(r['shard_id']):05d}.tar"}
            found = _HOUSE_PACKAGE.fullmatch(r["path"])
            if r["path"].endswith(f"_{TRAJECTORY_INDEX}.tar.zst"):
                index_rows[r["part"]] = r
            elif found is None:
                other.add(r["path"])
            elif r["shard_id"] in present:
                self.packages.append({**r, "house": found[1]})
        for part in {p["part"] for p in self.packages}:
            row = index_rows.get(part)
            if row is None or row["shard_id"] not in present:
                indexes[part] = None
                continue
            raw = self._decompressed(row)
            members = dict(_tar_spans(raw))
            if set(members) != {TRAJECTORY_INDEX}:
                raise DataError(f"{row['path']}: expected one {TRAJECTORY_INDEX}, found {sorted(members)}")
            offset, size = members[TRAJECTORY_INDEX]
            indexes[part] = json.loads(raw[offset : offset + size])
        self.coverage = {"absent_shards": sorted(shards - present), "non_episode_packages": sorted(other)}

    def _decompressed(self, row: dict[str, Any]) -> bytes:
        """A whole package (an index row), decompressed from its shard slice. The index's inflated_size is the tar's
        size in some configurations and its members' total in others, so it only rejects packages early."""
        name, size = row["path"], row["size"]
        too_large = DataError(
            f"{name}: more than {MAX_PACKAGE_BYTES} bytes decompressed, the most held in memory; extract it (the "
            "publisher's bulk_download.py) and open the extracted split"
        )
        if row["inflated_size"] > MAX_PACKAGE_BYTES:
            raise too_large
        with (self.path / row["shard"]).open("rb") as handle:
            handle.seek(row["offset"])
            data = handle.read(size)
        if len(data) != size:
            raise DataError(f"{name}: truncated in {row['shard']}")
        raw = pa.CompressedInputStream(pa.BufferReader(data), "zstd").read(MAX_PACKAGE_BYTES + 1)
        if len(raw) > MAX_PACKAGE_BYTES:
            raise too_large
        return raw

    def _enumerate(
        self, position: int, package: dict[str, Any], indexes: dict[int | None, dict[str, Any] | None]
    ) -> Iterator[dict[str, Any]]:
        """The package's episodes, in batch and trajectory order: from its part's trajectory index (valid ones), or,
        when that is not local, by reading its HDF5 files."""
        part, house = package["part"], package["house"]
        index = indexes.get(part)
        label = "unknown" if part is None else f"part{part}"
        found: list[tuple[str, int, int, bool | None]] = []  # h5, trajectory, length, valid
        if index is not None:
            self.lengths_from[label] = TRAJECTORY_INDEX
            for h5, trajectories in index.get(house, {}).items():
                found += [
                    (h5, int(key.removeprefix("traj_")), int(length), True) for key, length in trajectories.items()
                ]
        else:
            self.lengths_from[label] = "HDF5 files (every package read)"
            for h5, data in self._h5_files(package):
                with h5py.File(data, "r") as f:
                    mask = f["valid_traj_mask"][()] if "valid_traj_mask" in f else None
                    for key in f:
                        if re.fullmatch(r"traj_\d+", key) and (mask is None or mask[int(key[5:])]):
                            found.append((h5, int(key[5:]), len(f[key]["success"]), None if mask is None else True))
        named = []
        for h5, i, length, valid in found:
            matched = _H5.fullmatch(h5)
            if matched is None or matched[1] != house:
                raise DataError(f"{house}: unexpected trajectory file {h5}")
            named.append((int(matched[2]), int(matched[3]), i, h5, length, valid))
        for batch, batches, i, h5, length, valid in sorted(named):
            yield {
                "id": f"{'' if part is None else f'part{part}/'}{house}/batch_{batch}_of_{batches}/traj_{i}",
                "position": position,
                "part": part,
                "house": house,
                "h5": h5,
                "batch": batch,
                "batches": batches,
                "trajectory": i,
                "length": length,
                "valid": valid,
            }

    def _h5_files(self, package: dict[str, Any]) -> Iterator[tuple[str, Path | io.BytesIO]]:
        """(name, file) of each trajectory file of a package; `.h5.bak` copies are not read. From shards, the package
        is streamed until every batch has been seen, so packages too large to read episodes from can be listed."""
        if not self.shards:
            for file in sorted(safe_target(self.path, package["house"]).glob("trajectories_batch_*.h5")):
                yield f"{package['house']}/{file.name}", file
            return
        seen: set[int] = set()
        with (self.path / package["shard"]).open("rb") as handle:
            handle.seek(package["offset"])
            stream = pa.CompressedInputStream(pa.PythonFile(_Slice(handle, package["size"]), mode="r"), "zstd")
            with tarfile.open(fileobj=stream, mode="r|") as archive:
                for info in archive:
                    matched = _H5.fullmatch(info.name)
                    if not info.isfile() or matched is None:
                        continue
                    opened = archive.extractfile(info)
                    assert opened is not None  # a regular file
                    yield info.name, io.BytesIO(opened.read())
                    seen.add(int(matched[2]))
                    if seen == set(range(1, int(matched[3]) + 1)):
                        return

    # --- per-process package cache -------------------------------------------------------------------------------

    def _reset(self) -> None:
        self.pid = os.getpid()
        self.cached: tuple[int, bytes, dict[str, tuple[int, int]]] | None = None

    def __getstate__(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k not in {"cached", "pid"}}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._reset()

    def _member(self, position: int, name: str) -> Path | bytes:
        """A member of package `position`: a file of the extracted layout, or its bytes in the decompressed package
        (one package per process is kept)."""
        if not self.shards:
            return safe_target(self.path, name)
        if self.pid != os.getpid():
            self._reset()
        if self.cached is None or self.cached[0] != position:
            self.cached = None  # free the previous package first
            raw = self._decompressed(self.packages[position])
            self.cached = (position, raw, dict(_tar_spans(raw)))
        _, raw, members = self.cached
        if name not in members:
            raise DataError(f"{self.packages[position]['path']}: no member {name}")
        offset, size = members[name]
        return raw[offset : offset + size]

    def _media(self, position: int, name: str) -> Media:
        member = self._member(position, name)
        if isinstance(member, Path):
            return member
        package = self.packages[position]
        return MemoryMedia(f"{self.path / package['shard']}@{package['offset']}/{name}", member)

    # --- capabilities -----------------------------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def ids(self) -> list[str]:
        return [e["id"] for e in self.entries]

    def episode_metadata(self) -> list[Row]:
        keys = ("id", "part", "house", "h5", "batch", "batches", "trajectory", "length", "valid")
        return [{k: e[k] for k in keys} for e in self.entries]

    def _kinds(self) -> dict[str, bool]:
        """{stream: is a record stream} of the first episode, opened once: which names are step streams."""
        if self.first_kinds is None:
            self.first_kinds = {n: isinstance(s, RecordStream) for n, s in self[0].streams.items()}
        return self.first_kinds

    def stream_lengths(self, stream: str) -> list[int] | None:
        """A step stream of the first episode: every episode's length (each per-step dataset has the trajectory's
        `success` rows; checked when an episode is opened). Anything else: None."""
        if self._kinds().get(stream, True):
            return None
        return [e["length"] for e in self.entries]

    def stream_index(self, names: Sequence[str]) -> StreamIndex | None:
        """Lengths from the trajectory index or the HDF5 files read at opening, for streams the first episode has
        (whether each is a record, from it); views check each episode when they first read it. None for any other
        name."""
        kinds = self._kinds()
        if any(n not in kinds for n in names):
            return None
        lengths = [e["length"] for e in self.entries]
        return {
            n: {"record": kinds[n], "clock": "episode/frame", "lengths": None if kinds[n] else lengths} for n in names
        }

    def describe(self) -> dict[str, JSON]:
        """Partial coverage when shards of the index are absent locally; where episode lengths came from."""
        out: dict[str, JSON] = {"lengths_from": dict(self.lengths_from)}
        if self.coverage:
            out["shards"] = self.coverage
            if self.coverage["absent_shards"]:
                out["coverage"] = "partial"
        return out

    # --- episodes ---------------------------------------------------------------------------------------------

    def __getitem__(self, index: int) -> Episode:
        entry = self.entries[index_of(index, len(self))]
        eid, position, length = entry["id"], entry["position"], entry["length"]
        member = self._member(position, entry["h5"])
        streams: dict[str, Stream] = {}
        inventory: dict[str, JSON] = {}
        constants: dict[str, JSON] = {}
        with h5py.File(member if isinstance(member, Path) else io.BytesIO(member), "r") as f:
            key = f"traj_{entry['trajectory']}"
            if "valid_traj_mask" in f and not f["valid_traj_mask"][entry["trajectory"]]:
                raise DataError(f"{eid}: valid_traj_mask marks it invalid, the trajectory index lists it")
            group = f[key]
            if len(group["success"]) != length:
                raise DataError(f"{eid}: {len(group['success'])} steps, the index says {length}")
            scene = json.loads(_text(group["obs_scene"][()]))
            stats = _stats(f, key)
            times = _times(length, float(scene["policy_dt_ms"]))
            cameras = {f"obs/sensor_data/{c}": "" for c in group.get("obs/sensor_param", ())}  # unnamed: an error

            def visit(name: str, node: h5py.Group | h5py.Dataset) -> None:
                if not isinstance(node, h5py.Dataset) or name == "obs_scene":
                    return
                if name.startswith("obs/sensor_data/"):
                    cameras[name] = _text(node[()])
                    return
                if node.ndim == 0 or node.shape[0] != length:
                    value = node[()]
                    constants[name] = value.tolist() if isinstance(value, (np.ndarray, np.generic)) else value
                    inventory[name] = {"shape": list(node.shape), "dtype": str(node.dtype), "to": "constants"}
                    return
                values = node[()]
                rows = _json_rows(values) if node.dtype == np.uint8 and node.ndim == 2 else None
                if rows is not None:
                    leaves = _leaf_streams(name, rows, length, times)
                    streams.update(leaves)
                    inventory[name] = {"shape": list(node.shape), "dtype": "JSON per step", "to": list(leaves)}
                    return
                kind = _kind(name)
                semantics = {"source_path": name, "units": "unknown", **_alignment(kind)}
                inventory[name] = {"shape": list(node.shape), "dtype": str(node.dtype), "to": [name]}
                if node.dtype == np.uint8 and node.ndim == 2 and np.all(values[:, 0] == ord("{")):
                    semantics["representation"] = inventory[name]["kept"] = _CUT_JSON
                spec = StreamSpec(name, kind, str(values.dtype), tuple(values.shape[1:]), semantics=semantics)
                streams[name] = Stream(spec, length, None, partial(_take, values), time_index=times)

            group.visititems(visit)
        for name, file in sorted(cameras.items()):
            if name.endswith("_depth"):
                inventory[name] = {"video": file, "to": [], "omitted": _DEPTH}
                continue
            if not file:
                message = (
                    f"{eid}: obs/sensor_data names no video for {name[16:]}: this part was not post-processed by the "
                    "publisher (repair_video_paths.py), so its cameras cannot be read"
                )
                streams[name] = _broken(name, length, message, times)
                inventory[name] = {"to": [name], "video": None, "error": message}
                continue
            video = f"{entry['house']}/{file}"
            if not _VIDEO.fullmatch(video):
                raise DataError(f"{eid}: {name} names an unexpected video {file!r}")
            media = self._media(position, video)
            probe = _probe(media, length, eid, name)
            spec = StreamSpec(
                name,
                "image",
                "uint8",
                (probe["height"], probe["width"], 3),
                semantics={
                    "source_file": video,
                    "encoding": f"H.264 {probe['pix_fmt']} decoded to HWC RGB",
                    "frames": "step i is the video's i-th frame (frame and step counts are checked equal); the "
                    "container's presentation times are i x 20/303 s, not i x policy_dt_ms",
                },
            )
            pts = probe["pts"]
            streams[name] = Stream(
                spec,
                length,
                None,
                partial(self._frames, position, video, pts),
                time_index=times,
                encoded=None if self.shards else lambda media=media, pts=pts: (media, pts, TOLERANCE_S),
                resizable=True,
            )
            inventory[name] = {"video": video, "to": [name]}
        payload = {"tasks": [scene["task_description"]], **{k: v for k, v in scene.items() if k != "frozen_config"}}
        provenance = {"source": f"{entry['h5']}/{key}/obs_scene", "availability": "unknown"}
        streams[TASKS] = RecordStream(TASKS, [Record(f"{eid}/obs_scene", 0, length, payload, provenance=provenance)])
        inventory["obs_scene"] = {"to": [TASKS], "frozen_config": "kept as base64 text in metadata, never unpickled"}
        metadata: dict[str, JSON] = {
            **{k: entry[k] for k in ("part", "house", "h5", "batch", "batches", "trajectory", "length", "valid")},
            "package": self.packages[position].get("path", entry["house"]),
            "policy_dt_ms": float(scene["policy_dt_ms"]),
            "alignment": ALIGNMENT,
            "frozen_config": {
                "encoding": "base64 of a pickle; never unpickled here (loading a pickle runs code)",
                "base64": scene.get("frozen_config"),
            },
            "stats": stats,
            "constants": constants,
            "field_inventory": inventory,
            "omitted": {
                "*.h5.bak": "copies of the trajectory files kept by the publisher's post-processing; not read",
                "obs/sensor_data/*_depth": _DEPTH,
            },
        }
        return Episode(eid, streams, metadata)

    def _frames(
        self, position: int, video: str, pts: npt.NDArray[np.float64], indices: Int64Array, *, size: Any = None
    ) -> Samples:
        return self.video.frames_at(self._media(position, video), pts[indices], size=size)


class _Slice(io.RawIOBase):
    """`size` bytes of an open file from its current position."""

    def __init__(self, handle: io.BufferedReader, size: int) -> None:
        self.handle, self.left = handle, size

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer)[: self.left]
        count = self.handle.readinto(view)
        self.left -= count
        return count


def _tar_spans(raw: bytes) -> Iterator[tuple[str, tuple[int, int]]]:
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        for info in archive:
            if info.isfile():
                safe_name(info.name)
                yield info.name, (info.offset_data, info.size)


def _text(value: Any) -> str:
    raw = value.tobytes() if isinstance(value, np.ndarray) else value
    return raw.rstrip(b"\0").decode() if isinstance(raw, bytes) else str(raw)


def _stats(f: h5py.File, key: str) -> JSON:
    """The publisher's per-trajectory statistics (`stats/traj_<i>`: JSON text, or numbers for array-valued items),
    decoded; None when the file has none."""
    if "stats" not in f or key not in f["stats"]:
        return None
    out: dict[str, JSON] = {}

    def visit(name: str, node: h5py.Group | h5py.Dataset) -> None:
        if isinstance(node, h5py.Dataset):
            value = node[()]
            out[name] = (
                json.loads(_text(value))
                if node.dtype.kind in "OS" or node.dtype == np.uint8
                else np.asarray(value).tolist()
            )

    f["stats"][key].visititems(visit)
    return out


def _json_rows(values: np.ndarray) -> list[dict[str, Any]] | None:
    """Rows of NUL-padded JSON objects, or None when the array is not that."""
    rows = []
    for row in values:
        try:
            decoded = json.loads(row.tobytes().rstrip(b"\0"))
        except (UnicodeDecodeError, ValueError):
            return None
        if not isinstance(decoded, dict):
            return None
        rows.append(decoded)
    return rows


def _leaves(value: Any, prefix: str, out: dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, dict):
        for key, item in value.items():
            _leaves(item, f"{prefix}/{key}", out)
    else:
        out[prefix] = value
    return out


def _leaf_streams(name: str, rows: list[dict[str, Any]], length: int, times: TimeIndex) -> dict[str, Stream]:
    """One stream per JSON leaf: numeric values as float64 (NaN where the key is absent), booleans as bool (False
    where absent), each with a `<leaf>.present` bool stream; leaves of other or varying types as per-step records."""
    steps = [_leaves(row, name, {}) for row in rows]
    out: dict[str, Stream] = {}
    for leaf in sorted({p for step in steps for p in step}):
        present = np.array([leaf in step for step in steps])
        arrays = [np.asarray(step[leaf]) for step in steps if leaf in step]
        kinds = {a.dtype.kind for a in arrays}
        shapes = {a.shape for a in arrays}
        semantics = {"source_path": name, "json_key": leaf.removeprefix(name + "/"), "units": "unknown"}
        if len(shapes) != 1 or not (kinds == {"b"} or kinds <= {"i", "u", "f"}):
            records = [Record(f"{leaf}/{t}", t, t + 1, {"value": s[leaf]}) for t, s in enumerate(steps) if leaf in s]
            out[leaf] = RecordStream(leaf, records, semantics={**semantics, "representation": "JSON value per step"})
            continue
        boolean = kinds == {"b"}
        shape = shapes.pop()
        values = np.full((length, *shape), False if boolean else np.nan, bool if boolean else np.float64)
        values[present] = np.stack(arrays)
        kind = _kind(name)
        semantics["absent"] = f"{'False' if boolean else 'NaN'} where {leaf + PRESENT} is False"
        spec = StreamSpec(leaf, kind, str(values.dtype), shape, semantics={**semantics, **_alignment(kind)})
        out[leaf] = Stream(spec, length, None, partial(_take, values), time_index=times)
        mark = StreamSpec(leaf + PRESENT, "source", "bool", (), semantics={"marks": leaf, "source_path": name})
        out[leaf + PRESENT] = Stream(mark, length, None, partial(_take, present), time_index=times)
    return out


def _kind(name: str) -> str:
    return "action" if name.startswith("actions/") else "state" if name.startswith("obs/agent/") else "source"


def _alignment(kind: str) -> dict[str, str]:
    return {"alignment": ALIGNMENT} if kind in {"action", "state"} else {}


def _take(values: np.ndarray, indices: Int64Array) -> np.ndarray:
    return values[indices]


def _times(length: int, dt_ms: float) -> TimeIndex:
    from .time import TimeIndex

    ns = np.rint(np.arange(length) * dt_ms * 1e6).astype(np.int64)
    return TimeIndex(ns, "episode/time", {"source": "obs_scene.policy_dt_ms", "rule": "step i at i x policy_dt_ms"})


def _probe(media: Media, length: int, eid: str, name: str) -> dict[str, Any]:
    """A video's size, pixel format and frame presentation times in order; its frame count must equal the steps."""
    import av

    with av.open(io.BytesIO(media.data) if isinstance(media, MemoryMedia) else str(media), "r") as container:
        stream = container.streams.video[0]
        assert stream.time_base is not None  # an MP4 video stream
        pts = sorted(p.pts for p in container.demux(stream) if p.size and p.pts is not None)
        if len(pts) != length:
            raise DataError(f"{eid}: {name} has {len(pts)} frames for {length} steps")
        return {
            "width": stream.width,
            "height": stream.height,
            "pix_fmt": stream.codec_context.pix_fmt,
            "pts": np.asarray(pts, np.float64) * float(stream.time_base),  # presentation order
        }


def _broken(name: str, length: int, message: str, times: TimeIndex) -> Stream:
    """A camera stream whose video is not named: reading it raises."""

    def fail(indices: Int64Array) -> Samples:
        raise DataError(message)

    spec = StreamSpec(name, "image", "uint8", semantics={"error": message})
    return Stream(spec, length, None, fail, time_index=times)

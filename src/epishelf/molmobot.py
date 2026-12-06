"""MolmoBot-Data (allenai/molmobot-data): per-house packages of HDF5 trajectories and MP4 videos, read from the
publisher's shard tars (zstd packages located by the split's index) or from extracted `house_<N>/` directories.

One episode is one trajectory `traj_<i>` of one `trajectories_batch_<b>_of_<n>.h5`. JSON-per-step datasets become one
stream per leaf with a `<leaf>.present` companion; `obs_scene` becomes the `annotation.tasks` record. The base64
pickle `frozen_config` is never unpickled."""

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

    from ._typing import JSON, Encoded, Int64Array, Media, PathLike, Row, Samples, StreamIndex
    from .time import TimeIndex

TRAJECTORY_INDEX = "valid_trajectory_index.json"  # the publisher's validator output: {house: {h5: {traj_k: length}}}
TASKS = "annotation.tasks"
PRESENT = ".present"  # suffix of the companion stream marking where a JSON key is present at a step
_HOUSE_PACKAGE = re.compile(r".+_(house_\d+)\.tar\.zst")
_H5 = re.compile(r"(house_(\d+))/trajectories_batch_(\d+)_of_(\d+)\.h5")
_VIDEO = re.compile(r"house_\d+/episode_\d{8}_.+_batch_\d+_of_\d+\.mp4")
_PART = re.compile(r"part(\d+)")
_CUT_JSON = (
    "the stored NUL-padded bytes: rows are JSON objects, but some are not valid JSON (cut at the dataset's "
    "width in the source), so no row is decoded"
)
ALIGNMENT = (
    "Publisher (molmospaces docs/data_format.md): 'the i-th state corresponds to the i+1-th action. This means that "
    "the first action is dummy and should not be used. Furthermore, a special done sentinel action is used during "
    "datagen, which is also included as the last action.' Rows are kept as stored; nothing is re-aligned."
)
_DEPTH = (
    "RGB planes of an H.264 gbrp video, decoded value-preserving. The data does not state the depth encoding; the "
    "generator's code packs depth into 16 bits over R (high byte) and G (low byte), B zero, 0 invalid, linear over "
    "0.05-0.55 m, then encodes lossily (libx264rgb, CRF 23): molmospaces molmo_spaces/utils/depth_utils.py"
)


class MolmoBotReader(Reader):
    def __init__(
        self,
        path: PathLike,
        *,
        include_invalid: bool = False,
        depth: bool = False,
        repair_video_paths: bool = False,
        max_package_bytes: int = 1 << 30,
        episodes: Iterable[str] | None = None,
    ) -> None:
        """One split: a directory of shard tars (`<split>_shards/`, its `<split>_pkgs-*.parquet` index beside it) or
        an extracted split (`house_<N>/` directories; `part<N>/<split>/` from the publisher's bulk_download.py).

        include_invalid: also the trajectories that `valid_traj_mask` marks invalid. depth: read the `*_depth` videos
        as packed_image streams (the RGB planes as stored). repair_video_paths: link a camera that `obs/sensor_data`
        does not name to its video by the publisher's repair_video_paths.py rule (otherwise reading it is an error).
        max_package_bytes: the largest decompressed package held in memory to read an episode from shards. episodes:
        the episode IDs to open."""
        self.path = Path(path)
        self.include_invalid, self.depth, self.repair_video_paths = include_invalid, depth, repair_video_paths
        self.max_package_bytes = max_package_bytes
        self.shards = self.path.name.endswith("_shards") and not any(self.path.glob("house_*"))
        part = _PART.fullmatch(self.path.parent.name)
        self.packages: list[dict[str, Any]] = []  # part, house, and the shard slice or the directory holding it
        self.coverage: dict[str, JSON] = {}
        indexes: dict[int | None, dict[str, Any] | None] = {}
        if self.shards:
            self._shard_packages(indexes)
        else:
            for house in self.path.glob("house_*"):
                if house.is_dir() and re.fullmatch(r"house_\d+", house.name):
                    self.packages.append({"part": int(part[1]) if part else None, "house": house.name})
            index = self.path / TRAJECTORY_INDEX
            indexes[self.packages[0]["part"] if self.packages else None] = (
                json.loads(index.read_text()) if index.is_file() else None
            )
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
        split = self.path.name.removesuffix("_shards")
        tables = sorted(self.path.parent.glob(f"{split}_pkgs-*.parquet"))
        if not tables:
            raise DataError(f"{self.path}: no {split}_pkgs-*.parquet index beside the shards")
        rows = pa.concat_tables([pq.read_table(t) for t in tables]).to_pylist()
        present: dict[int, int] = {}
        for shard in {int(r["shard_id"]) for r in rows}:
            file = self.path / f"{shard:05d}.tar"
            if file.is_file():
                present[shard] = file.stat().st_size
        absent = sorted({int(r["shard_id"]) for r in rows} - present.keys())
        other: list[str] = []
        index_rows = {}
        for r in rows:
            name, shard = str(r["path"]), int(r["shard_id"])
            if int(r["offset"]) + int(r["size"]) > present.get(shard, 1 << 62):
                raise DataError(f"{self.path}/{shard:05d}.tar is shorter than its indexed package {name}")
            found = _HOUSE_PACKAGE.fullmatch(name)
            if name.endswith(f"_{TRAJECTORY_INDEX}.tar.zst"):
                index_rows[int(r["part"])] = r
            elif found is None:
                other.append(name)
            if found is None or shard not in present:
                continue
            self.packages.append(
                {
                    "part": int(r["part"]),
                    "house": found[1],
                    "package": name,
                    "shard": f"{shard:05d}.tar",
                    "offset": int(r["offset"]),
                    "size": int(r["size"]),
                    "inflated_size": int(r["inflated_size"]),
                }
            )
        for part in {p["part"] for p in self.packages}:
            row = index_rows.get(part)
            if row is None or int(row["shard_id"]) not in present:
                indexes[part] = None
                continue
            members = dict(_tar_members(self._decompressed(row["path"], f"{int(row['shard_id']):05d}.tar", row)))
            if set(members) != {TRAJECTORY_INDEX}:
                raise DataError(f"{row['path']}: expected one {TRAJECTORY_INDEX}, found {sorted(members)}")
            indexes[part] = json.loads(members[TRAJECTORY_INDEX])
        self.coverage = {
            "indexed_shards": len(present) + len(absent),
            "local_shards": len(present),
            "absent_shards": absent,
            "non_episode_packages": sorted(set(other)),
        }

    def _decompressed(self, name: str, shard: str, row: dict[str, Any]) -> bytes:
        """A whole package, decompressed from its shard slice."""
        if int(row["inflated_size"]) > self.max_package_bytes:
            raise DataError(
                f"{name}: {row['inflated_size']} bytes decompressed exceed max_package_bytes "
                f"({self.max_package_bytes}); raise it or read the package extracted (bulk_download.py)"
            )
        with (self.path / shard).open("rb") as handle:
            handle.seek(int(row["offset"]))
            data = handle.read(int(row["size"]))
        if len(data) != int(row["size"]):
            raise DataError(f"{name}: truncated in {shard}")
        raw = pa.CompressedInputStream(pa.BufferReader(data), "zstd").read(int(row["inflated_size"]) + 1)
        if len(raw) != int(row["inflated_size"]):
            raise DataError(f"{name}: decompressed to {len(raw)} bytes, the index says {row['inflated_size']}")
        return raw

    def _enumerate(
        self, position: int, package: dict[str, Any], indexes: dict[int | None, dict[str, Any] | None]
    ) -> Iterator[dict[str, Any]]:
        """The package's episodes, in batch and trajectory order: from the split's trajectory index (valid ones), or
        by reading its HDF5 files (`include_invalid`, or no index for its part)."""
        part, house = package["part"], package["house"]
        index = None if self.include_invalid else indexes.get(part)
        label = "unknown" if part is None else f"part{part}"
        found: list[tuple[str, int, int, bool | None]] = []  # h5, trajectory, length, valid
        if index is not None:
            self.lengths_from[label] = TRAJECTORY_INDEX
            for h5, trajectories in index.get(house, {}).items():
                for key, length in trajectories.items():
                    found.append((h5, int(key.removeprefix("traj_")), int(length), True))
        else:
            self.lengths_from[label] = "HDF5 files (every package read)"
            for h5, data in self._h5_files(package):
                with h5py.File(data, "r") as f:
                    mask = f["valid_traj_mask"][()] if "valid_traj_mask" in f else None
                    for key in f:
                        if not re.fullmatch(r"traj_\d+", key):
                            continue
                        i = int(key[5:])
                        valid = None if mask is None else bool(mask[i])
                        if valid is False and not self.include_invalid:
                            continue
                        found.append((h5, i, len(f[key]["success"]), valid))
        for h5, i, length, valid in sorted(found, key=lambda e: (_batch(e[0]), e[1])):
            matched = _H5.fullmatch(h5)
            if matched is None or matched[1] != house:
                raise DataError(f"{house}: unexpected trajectory file {h5}")
            batch, batches = int(matched[3]), int(matched[4])
            prefix = "" if part is None else f"part{part}/"
            yield {
                "id": f"{prefix}{house}/batch_{batch}_of_{batches}/traj_{i}",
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
        is streamed until every batch has been seen, so packages larger than max_package_bytes can be listed."""
        if not self.shards:
            directory = safe_target(self.path, package["house"])
            for file in sorted(directory.glob("trajectories_batch_*.h5")):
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
                    seen.add(int(matched[3]))
                    if seen == set(range(1, int(matched[4]) + 1)):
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

    def _loaded(self, position: int) -> tuple[bytes, dict[str, tuple[int, int]]]:
        """Package `position` decompressed, and its members' spans; one package per process is kept."""
        if self.pid != os.getpid():
            self._reset()
        if self.cached is None or self.cached[0] != position:
            self.cached = None  # free the previous package first
            package = self.packages[position]
            raw = self._decompressed(package["package"], package["shard"], package)
            self.cached = (position, raw, dict(_tar_spans(raw)))
        return self.cached[1], self.cached[2]

    def _member(self, position: int, name: str) -> Path | bytes:
        """A member of package `position`: a file of the extracted layout, or its bytes in the decompressed package."""
        package = self.packages[position]
        if not self.shards:
            return safe_target(self.path, name)
        raw, members = self._loaded(position)
        if name not in members:
            raise DataError(f"{package['package']}: no member {name}")
        offset, size = members[name]
        return raw[offset : offset + size]

    def _has(self, position: int, name: str) -> bool:
        if not self.shards:
            return safe_target(self.path, name).is_file()
        return name in self._loaded(position)[1]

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
            first = self[0]
            self.first_kinds = {n: isinstance(s, RecordStream) for n, s in first.streams.items()}
        return self.first_kinds

    def stream_lengths(self, stream: str) -> list[int] | None:
        """A step stream of the first episode: every episode's length (each per-step dataset has the trajectory's
        `success` rows; checked when an episode is opened). Anything else: None."""
        if not self.entries or self._kinds().get(stream, True):
            return None
        return [e["length"] for e in self.entries]

    def stream_index(self, names: Sequence[str]) -> StreamIndex | None:
        """Lengths from the trajectory index or the HDF5 files read at opening, for streams the first episode has
        (whether each is a record, from it); views check each episode when they first read it. None for any other
        name."""
        kinds = self._kinds() if self.entries else {}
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
            if key not in f:
                raise DataError(f"{eid}: {entry['h5']} has no {key}")
            mask = f["valid_traj_mask"][()] if "valid_traj_mask" in f else None
            valid = None if mask is None else bool(mask[entry["trajectory"]])
            if valid is False and not self.include_invalid or entry["valid"] is not None and valid != entry["valid"]:
                raise DataError(f"{eid}: valid_traj_mask says {valid}, the index {entry['valid']}")
            group = f[key]
            if len(group["success"]) != length:
                raise DataError(f"{eid}: {len(group['success'])} steps, the index says {length}")
            scene = json.loads(_text(group["obs_scene"][()]))
            stats = _stats(f, key)
            dt_ms = float(scene["policy_dt_ms"])
            times = _times(length, dt_ms)
            cameras: dict[str, str] = {}

            def visit(name: str, node: h5py.Group | h5py.Dataset) -> None:
                if not isinstance(node, h5py.Dataset) or name == "obs_scene":
                    return
                if name.startswith("obs/sensor_data/"):
                    cameras[name] = _text(node[()])
                    return
                if node.ndim == 0 or node.shape[0] != length:
                    constants[name] = _json(node[()])
                    inventory[name] = {"shape": list(node.shape), "dtype": str(node.dtype), "to": "constants"}
                    return
                values = node[()]
                rows = _json_rows(values) if node.dtype == np.uint8 and node.ndim == 2 else None
                if rows is None:
                    kind = _kind(name)
                    semantics = {"source_path": name, "units": "unknown", **_alignment(kind)}
                    if node.dtype == np.uint8 and node.ndim == 2 and len(values) and np.all(values[:, 0] == ord("{")):
                        semantics["representation"] = _CUT_JSON
                    spec = StreamSpec(name, kind, str(values.dtype), tuple(values.shape[1:]), semantics=semantics)
                    streams[name] = Stream(spec, length, None, partial(_take, values), time_index=times)
                    inventory[name] = {"shape": list(node.shape), "dtype": str(node.dtype), "to": [name]}
                    if "representation" in semantics:
                        inventory[name]["kept"] = _CUT_JSON
                    return
                inventory[name] = {"shape": list(node.shape), "dtype": "JSON per step", "to": []}
                for leaf, stream in _leaf_streams(name, rows, length, times).items():
                    streams[leaf] = stream
                    inventory[name]["to"].append(leaf)

            group.visititems(visit)
            linked = {}  # stream -> how its video was found
            suffix = entry["h5"].rsplit("/", 1)[1].split("_", 1)[1].removesuffix(".h5")  # batch_<b>_of_<n>
            for camera in group["obs/sensor_param"] if "obs/sensor_param" in group else ():
                for name in (f"obs/sensor_data/{camera}", f"obs/sensor_data/{camera}_depth"):
                    if cameras.get(name):
                        continue
                    file = f"episode_{entry['trajectory']:08d}_{name[16:]}_{suffix}.mp4"
                    if not self.repair_video_paths:
                        if not name.endswith("_depth"):  # whether a depth video exists is unknown without the link
                            cameras[name] = ""
                    elif name.endswith("_depth") and not self._has(position, f"{entry['house']}/{file}"):
                        continue
                    else:
                        cameras[name], linked[name] = file, "repair_video_paths.py rule"
        for name, file in sorted(cameras.items()):
            camera = name.removeprefix("obs/sensor_data/")
            if not file:
                message = (
                    f"{eid}: obs/sensor_data names no video for {camera} (nor its depth video); the publisher's "
                    "repair_video_paths.py adds "
                    "it, or open with repair_video_paths=True to apply its rule"
                )
                streams[name] = _broken(name, length, message, times)
                inventory[name] = {"to": [name], "video": None, "error": message}
                continue
            video = f"{entry['house']}/{file}"
            if not _VIDEO.fullmatch(video):
                raise DataError(f"{eid}: {name} names an unexpected video {file!r}")
            if camera.endswith("_depth") and not self.depth:  # not opened
                inventory[name] = {"video": video, "to": [], "omitted": "depth video; depth=True reads it"}
                continue
            media = self._media(position, video)
            probe = _probe(media, length, eid, name)
            depth = probe["pix_fmt"] == "gbrp"
            if depth != camera.endswith("_depth"):
                raise DataError(f"{eid}: {name} is {probe['pix_fmt']}, not what its name says")
            spec = StreamSpec(
                name,
                "packed_image" if depth else "image",
                "uint8",
                (probe["height"], probe["width"], 3),
                semantics={
                    "source_file": video,
                    "linked_by": linked.get(name, "obs/sensor_data"),
                    "encoding": _DEPTH if depth else f"H.264 {probe['pix_fmt']} decoded to HWC RGB",
                    "frames": "step i is the video's i-th frame (frame and step counts are checked equal); the "
                    "container's presentation times are i x 20/303 s, not i x policy_dt_ms",
                },
            )
            streams[name] = Stream(
                spec,
                length,
                None,
                partial(self._frames, position, video, probe["pts"]),
                time_index=times,
                encoded=None if self.shards else partial(_encoded, media, probe["pts"]),
                resizable=not depth,
            )
            inventory[name] = {"video": video, "to": [name]}
        payload = {"tasks": [scene["task_description"]], **{k: v for k, v in scene.items() if k != "frozen_config"}}
        streams[TASKS] = RecordStream(
            TASKS,
            [
                Record(
                    f"{eid}/obs_scene",
                    0,
                    length,
                    payload,
                    provenance={"source": f"{entry['h5']}/{key}/obs_scene", "availability": "unknown"},
                )
            ],
        )
        inventory["obs_scene"] = {"to": [TASKS], "frozen_config": "kept as base64 text in metadata, never unpickled"}
        metadata: dict[str, JSON] = {
            **{k: entry[k] for k in ("part", "house", "h5", "batch", "batches", "trajectory", "length")},
            "valid": valid,
            "package": self.packages[position].get("package", entry["house"]),
            "policy_dt_ms": dt_ms,
            "alignment": ALIGNMENT,
            "frozen_config": {
                "encoding": "base64 of a pickle; never unpickled here (loading a pickle runs code)",
                "base64": scene.get("frozen_config"),
            },
            "stats": stats,
            "constants": constants,
            "field_inventory": inventory,
            "omitted": {
                "*.h5.bak": "copies of the trajectory files kept by the publisher's post-processing; not read"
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


def _tar_members(raw: bytes) -> Iterator[tuple[str, bytes]]:
    for name, (offset, size) in _tar_spans(raw):
        yield name, raw[offset : offset + size]


def _batch(h5: str) -> int:
    matched = _H5.fullmatch(h5)
    return int(matched[3]) if matched else -1


def _text(value: Any) -> str:
    raw = value.tobytes() if isinstance(value, np.ndarray) else value
    return raw.rstrip(b"\0").decode() if isinstance(raw, bytes) else str(raw)


def _json(value: Any) -> JSON:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value.tolist() if isinstance(value, (np.ndarray, np.generic)) else value


def _stats(f: h5py.File, key: str) -> JSON:
    """The publisher's per-trajectory statistics (`stats/traj_<i>`), decoded; None when the file has none."""
    if "stats" not in f or key not in f["stats"]:
        return None
    out: dict[str, JSON] = {}

    def visit(name: str, node: h5py.Group | h5py.Dataset) -> None:
        if isinstance(node, h5py.Dataset):
            value = node[()]
            out[name] = json.loads(_text(value)) if node.dtype.kind in "OS" or node.dtype == np.uint8 else _json(value)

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


def _leaf_streams(name: str, rows: list[dict[str, Any]], length: int, times: Any) -> dict[str, Stream]:
    """One stream per JSON leaf: numeric values as float64 (NaN where the key is absent), booleans as bool (False
    where absent), each with a `<leaf>.present` bool stream; leaves of other or varying types as per-step records."""
    steps = [_leaves(row, name, {}) for row in rows]
    paths = sorted({p for step in steps for p in step})
    out: dict[str, Stream] = {}
    for leaf in paths:
        present = np.array([leaf in step for step in steps])
        arrays = [np.asarray(step[leaf]) for step in steps if leaf in step]
        kinds = {a.dtype.kind for a in arrays}
        shapes = {a.shape for a in arrays}
        numeric = len(shapes) == 1 and (kinds == {"b"} or kinds <= {"i", "u", "f"})
        semantics = {"source_path": name, "json_key": leaf.removeprefix(name + "/"), "units": "unknown"}
        kind = _kind(name)
        if not numeric:
            records = [
                Record(f"{leaf}/{t}", t, t + 1, {"value": step[leaf]}) for t, step in enumerate(steps) if leaf in step
            ]
            out[leaf] = RecordStream(leaf, records, semantics={**semantics, "representation": "JSON value per step"})
            continue
        boolean = kinds == {"b"}
        shape = shapes.pop()
        values = np.full((length, *shape), False if boolean else np.nan, bool if boolean else np.float64)
        values[present] = np.stack(arrays) if arrays else values[present]
        absent = "False" if boolean else "NaN"
        spec = StreamSpec(
            leaf,
            kind,
            str(values.dtype),
            shape,
            semantics={**semantics, "absent": f"{absent} where {leaf + PRESENT} is False", **_alignment(kind)},
        )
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

    if not dt_ms > 0:
        raise DataError(f"policy_dt_ms must be positive, not {dt_ms}")
    ns = np.rint(np.arange(length) * dt_ms * 1e6).astype(np.int64)
    return TimeIndex(ns, "episode/time", {"source": "obs_scene.policy_dt_ms", "rule": "step i at i x policy_dt_ms"})


def _probe(media: Media, length: int, eid: str, name: str) -> dict[str, Any]:
    """A video's size, pixel format and frame presentation times in order; its frame count must equal the steps."""
    import av

    with av.open(io.BytesIO(media.data) if isinstance(media, MemoryMedia) else str(media), "r") as container:
        stream = container.streams.video[0]
        if stream.time_base is None:
            raise DataError(f"{eid}: {name} has no time base")
        packets = [p.pts for p in container.demux(stream) if p.size]
        out = {"width": stream.width, "height": stream.height, "pix_fmt": stream.codec_context.pix_fmt}
        stamped = [p for p in packets if p is not None]
        if len(packets) != length or len(stamped) != length:
            raise DataError(f"{eid}: {name} has {len(packets)} frames for {length} steps")
        pts = np.asarray(sorted(stamped), np.float64) * float(stream.time_base)  # presentation order
    if np.any(np.diff(pts) <= 0):
        raise DataError(f"{eid}: {name}: presentation times are not strictly increasing")
    return {**out, "pts": pts}


def _encoded(media: Media, pts: npt.NDArray[np.float64]) -> Encoded:
    return media, pts, TOLERANCE_S


def _broken(name: str, length: int, message: str, times: TimeIndex) -> Stream:
    def fail(indices: Int64Array) -> Samples:
        raise DataError(message)

    spec = StreamSpec(name, "image", "uint8", semantics={"error": message})
    return Stream(spec, length, None, fail, time_index=times)

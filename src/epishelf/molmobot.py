"""MolmoBot-Data (allenai/molmobot-data) as its publisher lays it out unpacked: `part<N>/<split>/house_<N>/`
directories of HDF5 trajectories and MP4 videos, each split directory with its valid_trajectory_index.json (as
`epishelf download` and the publisher's bulk_download.py write them).

One episode is one trajectory `traj_<i>` of one `trajectories_batch_<b>_of_<n>.h5` that the trajectory index lists.
JSON-per-step datasets become one stream per leaf with a `<leaf>.present` companion; `obs_scene` becomes the
`annotation.tasks` record. The base64 pickle `frozen_config` is never unpickled; depth videos are not read."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pyarrow.parquet as pq

from .core import DataError, Episode, Reader, Record, RecordStream, Stream, StreamSpec, index_of
from .media import VideoReader
from .media.reader import TOLERANCE_S

if TYPE_CHECKING:
    import numpy.typing as npt

    from ._typing import JSON, Int64Array, PathLike, Row, Samples, StreamIndex
    from .time import TimeIndex

TRAJECTORY_INDEX = "valid_trajectory_index.json"  # the publisher's validator output: {house: {h5: {traj_k: length}}}
TASKS = "annotation.tasks"
PRESENT = ".present"  # suffix of the companion stream marking where a JSON key is present at a step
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
    def __init__(self, path: PathLike, *, split: str | None = None, episodes: Iterable[str] | None = None) -> None:
        """A configuration directory holding `part<N>/<split>/` (`split` names the split; it may be left out when there
        is one), or one split directory. Every split directory needs the publisher's valid_trajectory_index.json, whose
        trajectories (with houses present) are the episodes. episodes: the episode IDs to open."""
        self.path = Path(path)
        self.absent_parts: list[int] = []
        if (self.path / TRAJECTORY_INDEX).is_file() or any(self.path.glob("house_*")):
            if split is not None and _PART.fullmatch(self.path.parent.name) and self.path.name != split:
                raise DataError(f"{self.path} is split {self.path.name!r}, not {split!r}")
            directories = [self.path]
        else:
            splits = sorted({d.name for d in self.path.glob("part*/*") if d.is_dir()})
            if split is None and len(splits) == 1:
                split = splits[0]
            if split is None:
                raise DataError(f"{self.path}: name the split (split=), one of {splits}")
            directories = sorted(self.path.glob(f"part*/{split}"))
            published = sorted(self.path.glob(f"{split}_pkgs-*.parquet"))  # placed by download
            if published:
                rows = pq.read_table(published[0], columns=["path", "part"]).to_pylist()
                processed = {r["part"] for r in rows if r["path"].endswith(f"_{TRAJECTORY_INDEX}.tar.zst")}
                self.absent_parts = sorted(p for p in processed if not (self.path / f"part{p}" / split).is_dir())
        if not directories:
            raise DataError(f"{self.path}: no MolmoBot split directory for {split!r}")
        self.entries: list[dict[str, Any]] = []
        self.absent_houses = 0
        for directory in directories:
            if not (directory / TRAJECTORY_INDEX).is_file():
                raise DataError(
                    f"{directory}: no {TRAJECTORY_INDEX}; the publisher did not post-process this part (no valid "
                    "mask, no video names), and epishelf does not read it"
                )
            self.entries += self._enumerate(directory, json.loads((directory / TRAJECTORY_INDEX).read_text()))
        self.entries.sort(
            key=lambda e: (-1 if e["part"] is None else e["part"], int(e["house"][6:]), e["batch"], e["trajectory"])
        )
        if episodes is not None:
            episodes = list(episodes)
            by_id = {e["id"]: e for e in self.entries}
            missing = [e for e in episodes if e not in by_id]
            if missing:
                raise DataError(f"Unknown MolmoBot episode IDs: {missing[:3]}")
            self.entries = [by_id[e] for e in episodes]
        self.video = VideoReader()
        self.first_kinds: dict[str, bool] | None = None

    def _enumerate(self, directory: Path, index: dict[str, Any]) -> list[dict[str, Any]]:
        """The episodes the index lists in one split directory, of the houses present (a narrowed download has some)."""
        found = _PART.fullmatch(directory.parent.name)
        part = int(found[1]) if found else None
        out = []
        for house, files in index.items():
            if not (directory / house).is_dir():
                self.absent_houses += 1
                continue
            for h5, trajectories in files.items():
                matched = _H5.fullmatch(h5)
                if matched is None or matched[1] != house:
                    raise DataError(f"{directory}: unexpected trajectory file {h5} in {TRAJECTORY_INDEX}")
                batch, batches = int(matched[2]), int(matched[3])
                for key, length in trajectories.items():
                    i = int(key.removeprefix("traj_"))
                    out.append(
                        {
                            "id": f"{'' if part is None else f'part{part}/'}{house}/batch_{batch}_of_{batches}/traj_{i}",
                            "directory": directory,
                            "part": part,
                            "house": house,
                            "h5": h5,
                            "batch": batch,
                            "batches": batches,
                            "trajectory": i,
                            "length": int(length),
                        }
                    )
        return out

    # --- capabilities -----------------------------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def ids(self) -> list[str]:
        return [e["id"] for e in self.entries]

    def episode_metadata(self) -> list[Row]:
        keys = ("id", "part", "house", "h5", "batch", "batches", "trajectory", "length")
        return [{k: e[k] for k in keys} for e in self.entries]

    def _kinds(self) -> dict[str, bool]:
        """{stream: is a record stream} of the first episode, opened once: which names are step streams."""
        if self.first_kinds is None:
            self.first_kinds = {n: isinstance(s, RecordStream) for n, s in self[0].streams.items()}
        return self.first_kinds

    def stream_lengths(self, stream: str) -> list[int] | None:
        """A step stream of the first episode: every episode's length from the trajectory index (each per-step dataset
        has the trajectory's `success` rows; checked when an episode is opened). Anything else: None."""
        if self._kinds().get(stream, True):
            return None
        return [e["length"] for e in self.entries]

    def stream_index(self, names: Sequence[str]) -> StreamIndex | None:
        """Lengths from the trajectory index, for streams the first episode has (whether each is a record, from it);
        views check each episode when they first read it. None for any other name."""
        kinds = self._kinds()
        if any(n not in kinds for n in names):
            return None
        lengths = [e["length"] for e in self.entries]
        return {
            n: {"record": kinds[n], "clock": "episode/frame", "lengths": None if kinds[n] else lengths} for n in names
        }

    def describe(self) -> dict[str, JSON]:
        """Partial coverage when houses a trajectory index lists, or parts with an index in the package index beside the
        split, are absent (a narrowed download)."""
        if not self.absent_houses and not self.absent_parts:
            return {}
        return {"coverage": "partial", "absent_houses": self.absent_houses, "absent_parts": self.absent_parts}

    # --- episodes ---------------------------------------------------------------------------------------------

    def __getitem__(self, index: int) -> Episode:
        entry = self.entries[index_of(index, len(self))]
        eid, directory, length = entry["id"], entry["directory"], entry["length"]
        streams: dict[str, Stream] = {}
        inventory: dict[str, JSON] = {}
        constants: dict[str, JSON] = {}
        with h5py.File(directory / entry["h5"], "r") as f:
            key = f"traj_{entry['trajectory']}"
            if not f["valid_traj_mask"][entry["trajectory"]]:
                raise DataError(f"{eid}: valid_traj_mask marks it invalid, the trajectory index lists it")
            group = f[key]
            if len(group["success"]) != length:
                raise DataError(f"{eid}: {len(group['success'])} steps, the index says {length}")
            scene = json.loads(_text(group["obs_scene"][()]))
            stats = _stats(f, key)
            times = _times(length, float(scene["policy_dt_ms"]))
            cameras: dict[str, str] = {}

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
            video = f"{entry['house']}/{file}"
            if not _VIDEO.fullmatch(video):
                raise DataError(f"{eid}: {name} names an unexpected video {file!r}")
            path = directory / video
            probe = _probe(path, length, eid, name)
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
                partial(self._frames, path, pts),
                time_index=times,
                encoded=lambda path=path, pts=pts: (path, pts, TOLERANCE_S),
                resizable=True,
            )
            inventory[name] = {"video": video, "to": [name]}
        payload = {"tasks": [scene["task_description"]], **{k: v for k, v in scene.items() if k != "frozen_config"}}
        provenance = {"source": f"{entry['h5']}/{key}/obs_scene", "availability": "unknown"}
        streams[TASKS] = RecordStream(TASKS, [Record(f"{eid}/obs_scene", 0, length, payload, provenance=provenance)])
        inventory["obs_scene"] = {"to": [TASKS], "frozen_config": "kept as base64 text in metadata, never unpickled"}
        metadata: dict[str, JSON] = {
            **{k: entry[k] for k in ("part", "house", "h5", "batch", "batches", "trajectory", "length")},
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

    def _frames(self, path: Path, pts: npt.NDArray[np.float64], indices: Int64Array, *, size: Any = None) -> Samples:
        return self.video.frames_at(path, pts[indices], size=size)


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


def _probe(path: Path, length: int, eid: str, name: str) -> dict[str, Any]:
    """A video's size, pixel format and frame presentation times in order; its frame count must equal the steps."""
    import av

    with av.open(str(path), "r") as container:
        stream = container.streams.video[0]
        assert stream.time_base is not None  # an MP4 video stream
        pts = sorted(p.pts for p in container.demux(stream) if p.size and p.pts is not None)
        if len(pts) != length:
            raise DataError(f"{eid}: {name} has {len(pts)} frames for {length} steps")
        return {
            "width": stream.codec_context.width,
            "height": stream.codec_context.height,
            "pix_fmt": stream.codec_context.pix_fmt,
            "pts": np.asarray(pts, np.float64) * float(stream.time_base),  # presentation order
        }

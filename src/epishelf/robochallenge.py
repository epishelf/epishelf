"""Extracted RoboChallenge UR5 episodes, preserving the two releases' native fields."""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, SupportsIndex, TypedDict

import av
import numpy as np

from .core import DataError, Episode, Reader, Record, RecordStream, Stream, StreamSpec, index_of
from .media.reader import TOLERANCE_S, VideoReader

if TYPE_CHECKING:
    import numpy.typing as npt

    from ._typing import JSON, Int64Array, PathLike, Row, Samples, StreamIndex

    class _Video(TypedDict):
        frames: int
        shape: tuple[int, int, int]

    class _Entry(TypedDict):
        path: Path
        videos: dict[str, _Video]
        subtasks: list[Record]
        metadata: Row


CAMERAS = {
    "table30": {"global": "global_realsense_rgb.mp4", "wrist": "handeye_realsense_rgb.mp4"},
    "table30v2": {"global": "cam_global_rgb.mp4", "wrist": "cam_arm_rgb.mp4"},
}
CARDS = {
    "table30": "https://huggingface.co/datasets/RoboChallenge/Table30/blob/d5efc192f7efa5a2d55bdab4b5d74afea49c7afc/README.md",
    "table30v2": "https://huggingface.co/datasets/RoboChallenge/Table30v2/blob/c4034ca5565cfd46cf724fc48cebaf97e331d89f/README.md",
}


def _json(path: Path) -> JSON:
    return json.loads(path.read_text())


def _discover(root: Path) -> list[Path]:
    if (root / "meta/episode_meta.json").is_file():
        return [root]
    patterns = (
        "data/episode_*",
        "*/data/episode_*",
        "raw/*/data/episode_*",
        "task_*/raw/*/data/episode_*",
    )
    return sorted({p for pattern in patterns for p in root.glob(pattern) if p.is_dir()})


def _video_info(path: Path) -> _Video:
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1:
            raise DataError(f"{path.name}: expected one video stream")
        video = container.streams.video[0]
        if video.frames <= 0:
            raise DataError(f"{path.name}: MP4 has no declared frame count")
        return {"frames": video.frames, "shape": (video.height, video.width, 3)}


def _presentation_times(path: Path, length: int) -> npt.NDArray[np.float64]:
    # MP4 sample PTS, sorted into presentation order (H.264 may have B-frames).
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        packets = [packet.pts for packet in container.demux(video) if packet.size]
        stamped = [pts for pts in packets if pts is not None]
        if len(packets) != length or len(stamped) != len(packets):
            raise DataError(f"{path.name}: MP4 sample count/PTS differs from its declared frames")
        if video.time_base is None:
            raise DataError(f"{path.name}: MP4 video stream has no time base")
        times = np.asarray(sorted(stamped), np.float64) * float(video.time_base)
    if np.any(np.diff(times) <= 0):
        raise DataError(f"{path.name}: presentation times are not strictly increasing")
    return times


def _encoded(path: Path, times: npt.NDArray[np.float64]) -> tuple[Path, npt.NDArray[np.float64], float]:
    return path, times, TOLERANCE_S


def _values(values: np.ndarray, indices: Int64Array) -> np.ndarray:
    return values[indices].copy()


def _subtasks(meta: dict[str, JSON], length: int) -> list[Record]:
    labels = meta.get("label_meta")
    if not labels:
        return []
    records = []
    for track, steps in enumerate(labels["steps"]):
        stages = labels["action_stages"][track]["stages"]
        for i, step in enumerate(steps):
            start, end = step["start_frame"], step["end_frame"]
            if (
                type(start) is not int
                or type(end) is not int
                or not 0 <= start <= end < length
                or step.get("frame_count") != end - start + 1
            ):
                raise DataError("label_meta: frame bounds/count do not establish an inclusive interval")
            action = step["action_index"]
            if type(action) is not int or not 0 <= action < len(stages):
                raise DataError("label_meta: action_index is outside its stage list")
            stage = stages[action]
            records.append(
                Record(
                    f"subtask/{track}/{i}",
                    start,
                    end + 1,
                    {"text": stage["content"], "segment": step, "stage": stage, "track": track},
                    provenance={"source": "meta/episode_meta.json", "field": f"label_meta.steps[{track}][{i}]"},
                )
            )
    return sorted(records, key=lambda record: (record.start, record.id))


class RoboChallengeReader(Reader):
    ids: list[str]

    def __init__(
        self,
        root: PathLike,
        *,
        release: str | None = None,
        repo: str | None = None,
        episodes: Iterable[SupportsIndex] | None = None,
    ) -> None:
        """`episodes` selects positions in the sorted discovered directories, before validation/skips."""
        self.root, self.requested = Path(root), episodes
        if release is not None and release not in CAMERAS:
            raise ValueError(f"Unknown RoboChallenge release: {release}")
        paths = _discover(self.root)
        if not paths:
            raise DataError("No extracted RoboChallenge episodes found")
        if episodes is not None:
            selected = [index_of(i, len(paths)) for i in episodes]
            if len(set(selected)) != len(selected):
                raise DataError("Duplicate RoboChallenge episode selection")
            paths = [paths[i] for i in sorted(selected)]
        self.entries: list[_Entry] = []
        self.skipped: list[dict[str, str]] = []
        tasks: dict[Path, tuple[JSON, JSON, Path]] = {}
        for path in paths:
            task = path.parent.parent
            local_repo = next((p.name for p in task.parents if p.name.startswith("task_table30")), None)
            source_repo = repo or (f"RoboChallenge/{local_repo}" if local_repo else None)
            episode_id = "/".join(filter(None, (source_repo, task.name, path.name)))
            try:
                if task not in tasks:
                    descriptions = [p for p in (task / "meta/task_desc.json", task / "task_desc.json") if p.is_file()]
                    if not descriptions:
                        raise DataError("Missing task_desc.json (task root or meta/)")
                    desc = _json(descriptions[0])
                    if any(_json(p) != desc for p in descriptions[1:]):
                        raise DataError("Conflicting task_desc.json files")
                    if not isinstance(desc.get("prompt"), str):
                        raise DataError("task_desc.json has no string prompt")
                    if "UR5" not in desc.get("task_tag", ["UR5"]):
                        raise DataError("Only the UR5 embodiment is supported")
                    info_path = task / "meta/task_info.json"
                    tasks[task] = (desc, _json(info_path) if info_path.is_file() else None, descriptions[0])
                desc, info, desc_path = tasks[task]
                variants = [
                    r
                    for r, cameras in CAMERAS.items()
                    if all((path / "videos" / f).is_file() for f in cameras.values())
                ]
                variant = release or (variants[0] if len(variants) == 1 else None)
                if variant not in variants:
                    raise DataError("Missing or ambiguous UR5 camera pair for the requested release")
                meta = _json(path / "meta/episode_meta.json")
                with (path / "states/states.jsonl").open() as states:
                    length = sum(1 for _ in states)
                videos = {role: _video_info(path / "videos" / filename) for role, filename in CAMERAS[variant].items()}
                counts = {
                    "states": length,
                    "episode_meta": meta["frames"],
                    **{k: v["frames"] for k, v in videos.items()},
                }
                if length == 0 or any(count != length for count in counts.values()):
                    raise DataError(f"Frame count mismatch: {counts}")
                records = _subtasks(meta, length)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                self.skipped.append({"id": episode_id, "reason": str(error)})
                continue
            self.entries.append(
                {
                    "path": path,
                    "videos": videos,
                    "subtasks": records,
                    "metadata": {
                        "id": episode_id,
                        "episode_id": path.name,
                        "task": task.name,
                        "repo": source_repo,
                        "release": variant,
                        "frames": length,
                        "task_desc": desc,
                        "task_desc_path": str(desc_path.relative_to(task)),
                        "task_info": info,
                        "episode_meta": meta,
                        "field_inventory": {
                            "states": "joint_positions, ee_positions, gripper/gripper_width, timestamp; extra fields retained as records",
                            "metadata": "task_desc, task_info and episode_meta retained in full",
                            "videos": sorted(p.name for p in (path / "videos").iterdir() if p.is_file()),
                            "unmapped_videos": sorted(
                                p.name
                                for p in (path / "videos").iterdir()
                                if p.is_file() and p.name not in CAMERAS[variant].values()
                            ),
                        },
                    },
                }
            )
        self.ids = [entry["metadata"]["id"] for entry in self.entries]
        if len(set(self.ids)) != len(self.ids):
            raise DataError("Duplicate RoboChallenge episode IDs; supply distinct repository roots")
        self.video = VideoReader()
        if self.skipped:
            warnings.warn(
                f"RoboChallenge: skipped {len(self.skipped)} episodes; reasons in reader.skipped",
                UserWarning,
                stacklevel=2,
            )

    def __len__(self) -> int:
        return len(self.entries)

    def episode_metadata(self) -> list[Row]:
        return [entry["metadata"] for entry in self.entries]

    def describe(self) -> dict[str, JSON]:
        """The episodes skipped as unreadable, with reasons, and the selection as requested (by position)."""
        return {
            "skipped": self.skipped,
            "selection": {"episodes": self.requested, "order": "sorted directories before skips"},
        }

    def stream_index(self, names: Sequence[str]) -> StreamIndex | None:
        out: StreamIndex = {}
        for name in names:
            lengths: list[int] = []
            present: list[bool] = []
            for entry in self.entries:
                metadata = entry["metadata"]
                gripper = "gripper" if metadata["release"] == "table30" else "gripper_width"
                step_names = {
                    "joint_positions",
                    "ee_position",
                    "ee_quaternion",
                    gripper,
                    "timestamp",
                    "global",
                    "wrist",
                }
                if name in step_names:
                    lengths.append(metadata["frames"])
                    present.append(True)
                elif name in {"annotation.instruction", "annotation.subtasks"}:
                    lengths.append(1 if name == "annotation.instruction" else len(entry["subtasks"]))
                    present.append(True)
                else:
                    return None
            out[name] = {
                "record": name.startswith("annotation."),
                "clock": "episode/frame",
                "lengths": lengths,
                "present": present,
            }
        return out

    def _frames(
        self,
        path: Path,
        times: npt.NDArray[np.float64],
        indices: Int64Array,
        *,
        size: tuple[int, int] | None = None,
    ) -> Samples:
        return self.video.frames_at(path, times[indices], size=size)

    def __getitem__(self, index: int) -> Episode:
        entry = self.entries[index_of(index, len(self))]
        path, metadata = entry["path"], entry["metadata"]
        release, length = metadata["release"], metadata["frames"]
        gripper = "gripper" if release == "table30" else "gripper_width"
        with (path / "states/states.jsonl").open() as states:
            rows = [json.loads(line) for line in states]
        if len(rows) != length:
            raise DataError(f"{metadata['id']}: states changed since indexing")
        streams: dict[str, Stream] = {}
        fields: dict[str, tuple[str, slice | None, tuple[int, ...], str | None, dict[str, str]]] = {
            "joint_positions": ("joint_positions", None, (6,), "rad", {"order": "base to end effector"}),
            "ee_position": (
                "ee_positions",
                slice(0, 3),
                (3,),
                None,
                {"frame": "arm base", "position_units": "not stated in UR5 card"},
            ),
            "ee_quaternion": ("ee_positions", slice(3, 7), (4,), None, {"order": "xyzw", "frame": "arm base"}),
            gripper: (
                gripper,
                None,
                (),
                None if release == "table30" else "m",
                {"meaning": "0 fully open; 255 fully closed" if release == "table30" else "measured gripper width"},
            ),
            "timestamp": (
                "timestamp",
                None,
                (),
                None,
                {
                    "documented_units": "ms",
                    "observed_units": "seconds-like Unix timestamps; not converted or used as a clock",
                },
            ),
        }
        for name, (field, selection, shape, units, semantics) in fields.items():
            try:
                values = np.asarray([row[field] for row in rows])
                source_shape = (7,) if selection is not None else shape
                if values.shape != (length, *source_shape) or values.dtype.kind not in "iuf":
                    raise DataError(f"{field}: invalid numeric shape/type {values.shape}, {values.dtype}")
                if name == "gripper" and values.dtype.kind not in "iu":
                    raise DataError("gripper: expected raw integer values")
                values = values.astype(np.int64 if name == "gripper" else np.float64)
                if selection is not None:
                    values = values[:, selection]
            except (KeyError, TypeError, ValueError) as error:
                raise DataError(f"{metadata['id']}: {error}") from error
            streams[name] = Stream(
                StreamSpec(
                    name,
                    "source" if name == "timestamp" else "state",
                    str(values.dtype),
                    shape,
                    units=units,
                    semantics={"source_field": field, "documentation": CARDS[release], **semantics},
                ),
                length,
                None,
                partial(_values, values),
            )
        for role, filename in CAMERAS[release].items():
            video_path = path / "videos" / filename
            times = _presentation_times(video_path, length)
            streams[role] = Stream(
                StreamSpec(
                    role,
                    "image",
                    "uint8",
                    entry["videos"][role]["shape"],
                    semantics={
                        "source_file": filename,
                        "role": role,
                        "alignment": "state row i and video presentation frame i; per-frame source schema",
                    },
                ),
                length,
                None,
                partial(self._frames, video_path, times),
                encoded=partial(_encoded, video_path, times),
                resizable=True,
            )
        streams["annotation.instruction"] = RecordStream(
            "annotation.instruction",
            [
                Record(
                    "instruction",
                    0,
                    length,
                    {"text": metadata["task_desc"]["prompt"], "task_desc": metadata["task_desc"]},
                    provenance={"source": metadata["task_desc_path"]},
                )
            ],
        )
        streams["annotation.subtasks"] = RecordStream(
            "annotation.subtasks",
            entry["subtasks"],
            semantics={"bounds": "source end_frame inclusive, checked against frame_count", "availability": "unknown"},
        )
        known = {field[0] for field in fields.values()}
        extras = [
            Record(
                f"state/{i}",
                i,
                i + 1,
                {k: v for k, v in row.items() if k not in known},
                provenance={"source": "states/states.jsonl", "line": i + 1},
            )
            for i, row in enumerate(rows)
            if set(row) - known
        ]
        streams["annotation.state_fields"] = RecordStream("annotation.state_fields", extras)
        return Episode(metadata["id"], streams, metadata)

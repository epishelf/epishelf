"""Lossless sparse Cortex overlays; source layout is not inferred from IDs."""

from __future__ import annotations

import json
from array import array
from collections.abc import Iterable, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from .core import (
    DataError,
    Episode,
    MissingSourceError,
    Reader,
    Record,
    RecordStream,
    Stream,
    StreamSpec,
    index_of,
)
from .fsio import resolve_within
from .media import VideoReader

if TYPE_CHECKING:
    from ._typing import JSON, Int64Array, PathLike, Payload, Row
    from .robotwin import RoboTwinReader


class CortexReader(Reader):
    def __init__(
        self,
        path: PathLike,
        *,
        media_root: PathLike | None = None,
        video_keys: Iterable[str] = (),
        limit: int | None = None,
        robotwin_root: PathLike | None = None,
        episodes: Iterable[int] | None = None,
    ) -> None:
        self.path = Path(path)
        self.media_root = Path(media_root) if media_root else None
        self.video_keys = tuple(video_keys)
        self.robotwin_root = Path(robotwin_root) if robotwin_root else None
        self._robotwin_reader: RoboTwinReader | None = None
        self.offsets = array("Q")
        with self.path.open("rb") as f:
            while limit is None or len(self.offsets) < limit:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(offset)
        self.row_ids: Sequence[int] = range(len(self.offsets))
        if episodes is not None:
            episodes = list(episodes)
            selected = []
            for i in episodes:
                if i < 0 or i >= len(self.offsets):
                    raise DataError(f"Unknown Cortex annotation row ID: {i}")
                selected.append(self.offsets[i])
            self.offsets = array("Q", selected)
            self.row_ids = tuple(episodes)
        self.video = VideoReader()

    def __len__(self) -> int:
        return len(self.offsets)

    def _frame(self, row: dict[str, JSON], key: str, frame: int, size: tuple[int, int] | None = None) -> Payload:
        if self.robotwin_root is not None:
            from .robotwin import RoboTwinReader

            path = resolve_within(
                self.robotwin_root, row["task_id"] + ".zip", "Task path escapes RoboTwin source root"
            )
            if not path.is_file():
                raise MissingSourceError(f"Unreleased or missing exact RoboTwin configuration: {path}")
            if self._robotwin_reader is None or self._robotwin_reader.path != path:
                self._robotwin_reader = RoboTwinReader(path)
            reader = self._robotwin_reader
            member = next(
                (i for i, name in enumerate(reader.members) if name.endswith(f"/episode{row['episode_index']}.hdf5")),
                None,
            )
            if member is None:
                raise MissingSourceError(f"No exact native episode {row['episode_index']} in {path}")
            mapping = {
                "observation.images.cam_high": "observation/head_camera/rgb",
                "observation.images.cam_left_wrist": "observation/left_camera/rgb",
                "observation.images.cam_right_wrist": "observation/right_camera/rgb",
            }
            stream = reader[member][mapping[key]]
            if len(stream) != row["length"]:
                raise DataError(
                    f"Cortex/native frame counts disagree: {row['length']} != {len(stream)}; alignment requires a verified mapping"
                )
            return stream[frame]
        if self.media_root is None:
            raise MissingSourceError(
                f"{self.path.name}: supply media_root for exact referenced export; annotations alone do not provide media"
            )
        path = resolve_within(
            self.media_root, row["video_path"].format(video_key=key), "Cortex media path escapes source root"
        )
        if not path.is_file():
            raise MissingSourceError(f"Exact Cortex media not found: {path}; no episode-ID substitution is allowed")
        fps = row.get("fps")
        if fps is None:
            import av

            with av.open(str(path)) as container:
                rate = container.streams.video[0].average_rate
            if not rate:
                raise DataError(f"{path}: unknown frame rate")
            fps = float(rate)
        return self.video.frames_played_at(path, [frame / fps], size=size)[0]

    def _frames(
        self, row: dict[str, JSON], key: str, indices: Int64Array, size: tuple[int, int] | None = None
    ) -> list[Payload]:
        return [self._frame(row, key, int(i), size) for i in indices]

    def episode_metadata(self) -> list[Row]:
        rows = []
        with self.path.open("rb") as handle:
            for offset in self.offsets:
                handle.seek(offset)
                row = json.loads(handle.readline())
                rows.append(
                    {
                        **row,
                        "id": f"{row.get('task_id', row.get('video_path', ''))}:{row['episode_index']}",
                    }
                )
        return rows

    def __getitem__(self, index: int) -> Episode:
        index = index_of(index, len(self))
        with self.path.open("rb") as f:
            f.seek(self.offsets[index])
            row = json.loads(f.readline())
        eid = f"{row.get('task_id', row.get('video_path', ''))}:{row['episode_index']}"
        records, issues = [], []
        previous = 0
        for i, segment in enumerate(row["action_config"]):
            start, stop = segment["start_frame"], segment["end_frame"]
            if start != previous:
                issues.append(f"segment {i}: gap or overlap at {previous}:{start}")
            if stop > row["length"]:
                issues.append(f"segment {i}: stop {stop} exceeds declared length {row['length']}")
            if start < 0 or stop <= start:
                raise DataError(f"{self.path.name}/{eid}: invalid interval {start}:{stop}")
            records.append(
                Record(
                    f"{eid}/subgoal/{i}",
                    start,
                    stop,
                    segment,
                    provenance={
                        "source": str(self.path),
                        "row": self.row_ids[index],
                        "availability": "unknown; offline annotation",
                    },
                )
            )
            previous = stop
        if previous != row["length"]:
            issues.append(f"annotation coverage ends at {previous}, declared length {row['length']}")
        streams: dict[str, Stream] = {"annotation.subgoals": RecordStream("annotation.subgoals", records)}
        memory = [
            Record(
                r.id + "/memory",
                r.start,
                r.stop,
                {"language_memory": r.payload["language_memory"]},
                provenance=r.provenance,
            )
            for r in records
            if "language_memory" in r.payload
        ]
        if memory:
            streams["annotation.memory"] = RecordStream("annotation.memory", memory)
        keys = self.video_keys or (("video",) if "{video_key}" not in row["video_path"] else ())
        for key in keys:
            streams[key] = Stream(
                StreamSpec(
                    key,
                    "image",
                    "uint8",
                    semantics={
                        "source_path": row["video_path"],
                        "fps": row.get("fps"),
                        "availability": "unknown",
                    },
                ),
                row["length"],
                partial(self._frame, row, key),
                read_many=partial(self._frames, row, key),
                resizable=self.robotwin_root is None,  # exported videos; RoboTwin's native frames are images
            )
        return Episode(
            eid,
            streams,
            {
                "source_row": row,
                "source_file": str(self.path),
                "source_row_index": self.row_ids[index],
                "validation_issues": issues,
                "coverage": "annotation overlay; media is a separate checked access",
                "media_resolver": "native RoboTwin task/config + episode + equal frame count"
                if self.robotwin_root
                else "exact video path"
                if self.media_root
                else "unresolved",
            },
        )

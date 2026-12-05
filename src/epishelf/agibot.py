"""Official AgiBot World 2026 LeRobot datasets and their source-declared annotation layers (preparers.py selects
episodes from the archives)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .core import DataError, Record, RecordStream
from .lerobot import LeRobotReader

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ._typing import Indices, Option, PathLike, Payload, Row
    from .core import Episode, Stream, StreamSpec


class Agibot2026Reader(LeRobotReader):
    def __init__(self, root: PathLike, **options: Option) -> None:
        if Path(root).is_file():
            raise DataError("Download selected archive-local episodes (local_dir=) before opening an AgiBot tar")
        super().__init__(root, **options)
        if self.v3:
            raise DataError("The AgiBot World 2026 profile requires a v2 dataset")

    def _native_depth_format(self, key: str) -> str | None:
        feature = self.info["features"][key]
        info = feature.get("video_info", {})
        if info.get("video.is_depth_map"):
            pixel_format = info.get("video.pix_fmt")
            if pixel_format not in {"gray16be", "gray16le"}:
                raise DataError(f"{key}: unverified AgiBot depth encoding {pixel_format!r}")
            return pixel_format
        return None

    def _read(self, row: Row, key: str, index: int) -> Payload:
        if self._native_depth_format(key):
            return self._read_many(row, key, [index])[0]
        return super()._read(row, key, index)

    def _rgb_video(self, key: str) -> bool:  # declared depth is read natively; other non-RGB maps stay rejected
        return self._native_depth_format(key) is None and super()._rgb_video(key)

    def _read_many(self, row: Row, key: str, indices: Indices, size: Sequence[int] | None = None) -> list[Payload]:
        indices = [int(i) for i in indices]
        pixel_format = self._native_depth_format(key)
        if pixel_format is None:
            return super()._read_many(row, key, indices, size)
        timestamps = self._video_times(row, key, indices)
        frames = self.video.frames_played_at(self._path(row, key), timestamps, pixel_format=pixel_format)
        return [pixels.astype(np.uint16)[..., None] for pixels in frames]

    def _stream_spec(self, key: str, spec: StreamSpec) -> StreamSpec:
        if not self._native_depth_format(key):
            return spec
        height, width = self.info["features"][key]["shape"][:2]
        return replace(
            spec,
            kind="depth",
            dtype="uint16",
            shape=(height, width, 1),
            semantics={**spec.semantics, "normalization": "native gray16 depth counts; physical units unknown"},
        )

    def __getitem__(self, index: int) -> Episode:
        episode = super().__getitem__(index)
        streams: dict[str, Stream] = dict(episode.streams)
        row = episode.metadata["source_episode"]
        eid, length = str(row["episode_index"]), int(row["length"])
        layers = {
            "annotation.instructions": (
                self.info.get("instruction_segments", {}).get(eid, []),
                "start_frame_index",
                "end_frame_index",
                "instruction_segments",
            ),
            "annotation.keyframes": (
                self.info.get("key_frame", {}).get(eid, {}).get("dual", []),
                "start",
                "end",
                "key_frame.dual",
            ),
        }
        issues: list[str] = []
        for name, (items, begin, end, source) in layers.items():
            records = []
            for i, payload in enumerate(items):
                start, stop = payload[begin], payload[end]
                if stop > length:
                    issues.append(f"{name}/{i}: stop {stop} exceeds episode length {length}")
                records.append(
                    Record(
                        f"{eid}/{source}/{i}",
                        start,
                        stop,
                        payload,
                        provenance={
                            "source": str(self.root / "meta/info.json"),
                            "field": source,
                            "episode_index": eid,
                            "record_index": i,
                            "availability": "unknown; source annotation",
                        },
                    )
                )
            streams[name] = RecordStream(name, records)
        return replace(
            episode,
            streams=streams,
            metadata={
                **episode.metadata,
                "validation_issues": issues,
                "annotation_profile": "agibot/world2026@1",
            },
        )

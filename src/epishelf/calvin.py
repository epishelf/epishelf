"""CALVIN recording frames; pickle-bearing annotation loading is opt-in."""

from __future__ import annotations

import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .core import DataError, Episode, Reader, Record, RecordStream, Stream, StreamSpec, index_of
from .semantics import CALVIN_OFFICIAL, calvin_action_spec

if TYPE_CHECKING:
    from ._typing import JSON, Int64Array, PathLike, Row


class CalvinReader(Reader):
    def __init__(
        self,
        root: PathLike,
        *,
        trust_pickle: bool = False,
        episodes: Iterable[int] | None = None,
        profile: str | None = None,
    ) -> None:
        self.root = Path(root)
        if profile not in {None, CALVIN_OFFICIAL}:
            raise ValueError(f"Unknown CALVIN profile: {profile}")
        self.profile = profile
        self.bounds = np.load(self.root / "ep_start_end_ids.npy", allow_pickle=False)
        self.recording_ids = list(range(len(self.bounds))) if episodes is None else list(episodes)
        if any(i < 0 or i >= len(self.bounds) for i in self.recording_ids):
            raise DataError("Unknown CALVIN recording ID")
        self.bounds = self.bounds[self.recording_ids]
        self.annotations: dict[str, JSON] | None = None  # the pickled annotation dict, when trusted
        annotation_path = self.root / "lang_annotations/auto_lang_ann.npy"
        if trust_pickle and annotation_path.is_file():
            self.annotations = np.load(annotation_path, allow_pickle=True).item()

    def __len__(self) -> int:
        return len(self.bounds)

    def _read(self, start: int, key: str, index: int) -> np.ndarray:
        with np.load(self.root / f"episode_{start + index:07d}.npz", allow_pickle=False) as frame:
            return frame[key]

    def _read_many(self, start: int, requests: Mapping[str, Int64Array]) -> dict[str, list[np.ndarray]]:
        selected = {key: [int(i) for i in indices] for key, indices in requests.items()}
        by_frame: dict[int, set[str]] = {}
        for key, indices in selected.items():
            for index in indices:
                by_frame.setdefault(index, set()).add(key)
        values: dict[tuple[str, int], np.ndarray] = {}
        for index, keys in sorted(by_frame.items()):
            with np.load(self.root / f"episode_{start + index:07d}.npz", allow_pickle=False) as frame:
                for key in keys:
                    values[key, index] = frame[key]
        return {key: [values[key, i].copy() for i in indices] for key, indices in selected.items()}

    def episode_metadata(self) -> list[Row]:
        return [
            {
                "id": f"{int(start)}:{int(stop) + 1}",
                "source_recording_id": int(recording),
                "start": int(start),
                "stop": int(stop) + 1,
                "length": int(stop - start + 1),
            }
            for recording, (start, stop) in zip(self.recording_ids, self.bounds, strict=True)
        ]

    def __getitem__(self, index: int) -> Episode:
        start, stop = map(int, self.bounds[index_of(index, len(self))])
        streams = {}
        with zipfile.ZipFile(self.root / f"episode_{start:07d}.npz") as first:
            for member in first.namelist():
                if not member.endswith(".npy"):
                    raise DataError(f"Unexpected CALVIN NPZ member: {member}")
                key = member[:-4]
                with first.open(member) as header:
                    version = np.lib.format.read_magic(header)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(header)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(header)
                    else:
                        raise DataError(f"Unsupported NPZ header version {version}")
                if dtype.hasobject:
                    raise DataError("CALVIN frame contains unsafe object dtype")
                semantics = {"representation": "native", "source_frame_start": start}
                if self.profile and key in {"actions", "rel_actions"}:
                    description = calvin_action_spec(key)
                    if shape != (7,):
                        raise DataError("Official CALVIN profile requires a 7-component action")
                    semantics["action"] = asdict(description)
                    semantics["profile"] = self.profile
                kind = (
                    ("image" if len(shape) == 3 and shape[-1] == 3 else "packed_image")
                    if key.startswith("rgb_")
                    else "action"
                    if key in {"actions", "rel_actions"}
                    else "source"
                )
                spec = StreamSpec(
                    key,
                    kind,
                    str(dtype),
                    shape,
                    semantics=semantics,
                )
                streams[key] = Stream(spec, stop - start + 1, partial(self._read, start, key))
        if self.annotations:
            records = []
            for i, (lo, hi) in enumerate(self.annotations["info"]["indx"]):
                if start <= lo and hi <= stop:
                    payload = {k: values[i] for k, values in self.annotations["language"].items()}
                    records.append(Record(f"language/{i}", int(lo) - start, int(hi) - start + 1, payload))
            streams["annotation.language"] = RecordStream("annotation.language", records)
        return Episode(
            f"{start}:{stop + 1}",
            streams,
            {
                "source_root": str(self.root),
                "source_recording_id": self.recording_ids[index_of(index, len(self))],
                "source_bounds_inclusive": [start, stop],
                "language_annotations": "loaded"
                if self.annotations
                else "not loaded; trust_pickle=True required for source NumPy object file",
            },
            batch_reader=partial(self._read_many, start),
        )

"""Lazy native HDF5 episode access for robomimic-style releases."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from .core import DataError, Episode, Reader, Stream, StreamSpec, index_of
from .semantics import MANISKILL_PICKCUBE, check_maniskill_sidecar, maniskill_field

if TYPE_CHECKING:
    from ._typing import JSON, Int64Array, PathLike, Payload, Row


def _json_value(value: object) -> JSON:
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return {"encoding": "hex", "bytes": value.hex()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


class HDF5Reader(Reader):
    def __init__(
        self, path: PathLike, *, episodes: Iterable[str | int] | None = None, profile: str | None = None
    ) -> None:
        self.path = Path(path)
        if profile not in {None, MANISKILL_PICKCUBE}:
            raise ValueError(f"Unknown HDF5 semantic profile: {profile}")
        self.profile = profile
        sidecar = self.path.with_suffix(".json")
        self.sidecar = json.loads(sidecar.read_text()) if sidecar.is_file() else None
        if profile:
            check_maniskill_sidecar(self.sidecar)
        with h5py.File(self.path, "r") as f:
            if "data" in f and isinstance(f["data"], h5py.Group):
                self.groups = [f"data/{k}" for k in f["data"] if isinstance(f["data"][k], h5py.Group)]
            elif any(k.startswith("traj_") for k in f):
                self.groups = [k for k in f if k.startswith("traj_")]
            else:
                self.groups = ["/"]
            self.groups.sort()
        if episodes is not None:
            selected = []
            for episode in episodes:
                candidates = (
                    [episode]
                    if isinstance(episode, str)
                    else [f"traj_{episode}", f"data/demo_{episode}"] + (["/"] if episode == 0 else [])
                )
                matches = [g for g in candidates if g in self.groups]
                if len(matches) != 1:
                    raise DataError(f"Unknown or ambiguous HDF5 source episode ID: {episode}")
                selected.append(matches[0])
            self.groups = selected

    def __len__(self) -> int:
        return len(self.groups)

    def _read(self, path: str, index: int) -> Payload:
        with h5py.File(self.path, "r") as f:
            return f[path][index]

    def _read_many(self, group: str, requests: Mapping[str, Int64Array]) -> dict[str, list[np.ndarray]]:
        selected = {key: [int(i) for i in indices] for key, indices in requests.items()}
        result = {}
        with h5py.File(self.path, "r") as source:
            root = source[group]
            for key, indices in selected.items():
                unique = sorted(set(indices))
                values = root[key][unique] if unique else []
                lookup = dict(zip(unique, values))
                result[key] = [np.array(lookup[i], copy=True) for i in indices]
        return result

    def episode_metadata(self) -> list[Row]:
        return [{"id": group} for group in self.groups]

    def __getitem__(self, index: int) -> Episode:
        group = self.groups[index_of(index, len(self))]
        streams, constants, attrs = {}, {}, {}
        with h5py.File(self.path, "r") as f:
            root = f[group]
            attrs["/"] = {k: _json_value(v) for k, v in f.attrs.items()}
            attrs[group] = {k: _json_value(v) for k, v in root.attrs.items()}
            action_length = len(root["actions"]) if self.profile else None

            def visit(name: str, obj: h5py.Group | h5py.Dataset) -> None:
                if obj.attrs:
                    attrs[name] = {k: _json_value(v) for k, v in obj.attrs.items()}
                if not isinstance(obj, h5py.Dataset):
                    return
                if obj.ndim == 0:
                    constants[name] = _json_value(obj[()])
                    return
                kind = "action" if name in {"actions", "action"} else "source"
                semantics = {
                    "representation": "native",
                    "alignment": "unknown",
                    "source_path": obj.name,
                }
                clock = f"native/{name}"
                if action_length is not None:  # with a profile
                    kind, clock, profiled = maniskill_field(name, obj.shape, action_length)
                    semantics.update(profiled, profile=self.profile)
                spec = StreamSpec(
                    name,
                    kind,
                    str(obj.dtype),
                    tuple(obj.shape[1:]),
                    clock=clock,
                    semantics=semantics,
                )
                streams[name] = Stream(spec, len(obj), partial(self._read, obj.name))

            root.visititems(visit)
        if not streams:
            raise DataError(f"{self.path}/{group}: no streams")
        metadata = {
            "source_path": str(self.path),
            "group": group,
            "attributes": attrs,
            "constants": constants,
            "standardization": self.profile or "native-only; semantic profile required",
        }
        if self.sidecar:
            metadata["sidecar"] = self.sidecar
        return Episode(group, streams, metadata, batch_reader=partial(self._read_many, group))

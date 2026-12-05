"""RoboTwin 2 native ZIP episodes, with bounded worker-local HDF5 buffers."""

from __future__ import annotations

import json
import os
import re
import zipfile
from collections.abc import Iterable
from functools import partial
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import h5py
import numpy as np
from PIL import Image

from .core import DataError, Episode, Reader, Record, RecordStream, Stream, StreamSpec, index_of
from .dataset import SELECTION
from .fsio import safe_target

if TYPE_CHECKING:
    from ._typing import JSON, PathLike, Payload, Row


class RoboTwinReader(Reader):
    def __init__(
        self, path: PathLike, *, max_episode_bytes: int = 128 * 1024 * 1024, episodes: Iterable[int] | None = None
    ) -> None:
        self.path = Path(path)
        self.identity = self.path.stem
        selection = self.path / SELECTION
        if selection.is_file():
            self.identity = json.loads(selection.read_text()).get("source_archive_stem", self.identity)
        self.max_episode_bytes = max_episode_bytes
        if self.path.is_dir():
            self.members = sorted(
                str(p.relative_to(self.path))
                for p in self.path.rglob("episode*.hdf5")
                if re.search(r"/data/episode\d+\.hdf5$", str(p))
            )
        else:
            with zipfile.ZipFile(path) as archive:
                self.members = [
                    i.filename for i in archive.infolist() if re.search(r"/data/episode\d+\.hdf5$", i.filename)
                ]
        self.members.sort(key=lambda n: int(_number(n)))
        # Episode numbers restart in every task/config directory (`<config>/data/episodeN.hdf5`). One directory: IDs
        # are `<identity>/N`, as always. Several (an extracted tree spanning tasks or splits): `<directory>/N`, the
        # directory relative to the opened root, decided before any episode selection so IDs do not depend on it.
        self.containers = len({_container(m) for m in self.members}) > 1
        if self.containers:  # each directory's episodes together, in directory order
            self.members.sort(key=lambda n: (_container(n), int(_number(n))))
        if episodes is not None:
            selected = []
            for eid in episodes:
                matches = [name for name in self.members if int(_number(name)) == eid]
                if len(matches) != 1:
                    raise DataError(f"Unknown or ambiguous RoboTwin source episode: {eid}")
                selected.append(matches[0])
            self.members = selected
        self._reset()

    def _reset(self) -> None:
        self.pid: int = os.getpid()
        self.cached_name: str | None = None
        self.cached_bytes: bytes | None = None

    def __getstate__(self) -> dict[str, object]:
        return {
            "path": self.path,
            "identity": self.identity,
            "members": self.members,
            "containers": self.containers,
            "max_episode_bytes": self.max_episode_bytes,
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self._reset()

    def _buffer(self, member: str) -> Path | BytesIO:
        if self.path.is_dir():
            return safe_target(self.path, member)
        if self.pid != os.getpid():
            self._reset()
        if self.cached_name != member:
            with zipfile.ZipFile(self.path) as archive:
                if archive.getinfo(member).file_size > self.max_episode_bytes:
                    raise DataError(
                        f"{member}: exceeds {self.max_episode_bytes}-byte episode buffer; explicitly extract this episode for HDF5 access"
                    )
                self.cached_bytes = archive.read(member)
            self.cached_name = member
        assert self.cached_bytes is not None  # read with cached_name
        return BytesIO(self.cached_bytes)

    def __len__(self) -> int:
        return len(self.members)

    def _read(self, member: str, key: str, index: int, decode: bool) -> Payload:
        with h5py.File(self._buffer(member), "r") as f:
            value = f[key][index]
        if decode:
            with Image.open(BytesIO(bytes(value))) as image:
                rgb = np.asarray(image.convert("RGB"))
                # Unmarked RoboTwin JPEGs hold RGB encoded as BGR (cv2.imencode); see RoboTwin data/decode_image_bit.py.
                return (rgb if image.info.get("comment") == b"XPL-RGB1" else rgb[..., ::-1]).copy()
        return value

    def _episode_id(self, member: str) -> str:
        eid = _number(member)
        return f"{_container(member) if self.containers else self.identity}/{eid}"

    def episode_metadata(self) -> list[Row]:
        return [{"id": self._episode_id(member), "member": member} for member in self.members]

    def __getitem__(self, index: int) -> Episode:
        member = self.members[index_of(index, len(self))]
        from .hdf5 import _json_value

        streams: dict[str, Stream] = {}
        inventory: dict[str, JSON] = {}
        constants: dict[str, JSON] = {}
        attributes: dict[str, JSON] = {}
        with h5py.File(self._buffer(member), "r") as f:
            attributes["/"] = {k: _json_value(v) for k, v in f.attrs.items()}

            def visit(key: str, value: h5py.Group | h5py.Dataset) -> None:
                if value.attrs:
                    attributes[key] = {k: _json_value(v) for k, v in value.attrs.items()}
                if not isinstance(value, h5py.Dataset):
                    return
                inventory[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
                if not value.ndim:
                    constants[key] = _json_value(value[()])
                    return
                image = key.endswith("/rgb") or key == "third_view_rgb"
                kind = "image" if image else "action" if key.startswith("joint_action/") else "source"
                spec = StreamSpec(
                    key,
                    kind,
                    "uint8" if image else str(value.dtype),
                    () if image else tuple(value.shape[1:]),
                    semantics={
                        "source_layout": "RoboTwin2 native",
                        "encoding": "source JPEG to HWC RGB" if image else "native",
                        "units": "unknown; no controller conversion",
                    },
                )
                streams[key] = Stream(spec, len(value), partial(self._read, member, key, decode=image))

            f.visititems(visit)
        eid = _number(member)
        metadata: dict[str, JSON] = {
            "archive": str(self.path),
            "member": member,
            "inventory": inventory,
            "constants": constants,
            "attributes": attributes,
            "source_episode_index": int(eid),
        }
        name = str(PurePosixPath(member).parent.parent / "instructions" / f"episode{eid}.json")
        if self.path.is_dir():
            path = safe_target(self.path, name)
            if path.is_file():
                metadata["instructions"] = json.loads(path.read_text())
        else:
            with zipfile.ZipFile(self.path) as archive:
                if name in archive.namelist():
                    metadata["instructions"] = json.loads(archive.read(name))
        lengths = {len(stream) for stream in streams.values()}
        if "instructions" in metadata and len(lengths) == 1 and min(lengths) > 0:
            # One instruction file per episode: a record over the whole episode, on the step clock.
            streams["annotation.instructions"] = RecordStream(
                "annotation.instructions",
                [
                    Record(
                        f"{eid}/instructions",
                        0,
                        lengths.pop(),
                        metadata["instructions"],
                        provenance={
                            "source": name,
                            "availability": "unknown; RoboTwin writes one instruction file per episode",
                        },
                    )
                ],
            )
        return Episode(self._episode_id(member), streams, metadata)


def _number(member: str) -> str:
    """The episode number in a member's name (members are `.../data/episode<N>.hdf5`)."""
    found = re.search(r"episode(\d+)", member)
    if found is None:
        raise DataError(f"{member}: not an episode file")
    return found.group(1)


def _container(member: str) -> str:
    """The task/config directory holding an episode: the parent of its `data/` directory."""
    return str(PurePosixPath(member).parent.parent)


_CONFIG = re.compile(
    r"(?P<embodiment>.+)_(?P<split>clean|randomized)(?:_level(?P<level>\d+))?_(?P<count>\d+)"
    r"|demo_(?P<demo>clean|randomized)"
)


def layout_metadata(relative: str) -> dict[str, str | int | None]:
    """Task, config, embodiment and split named by an upstream archive path `<task>/<config>.zip` (configs are
    `<embodiment>_<clean|randomized>_<count>` or `demo_<clean|randomized>`; DOMINO's
    `<embodiment>_<clean|randomized>_level<k>_<count>` also gives `robotwin_level`); {} for other paths."""
    parts = PurePosixPath(relative).parts
    if len(parts) != 2 or not parts[1].endswith(".zip"):
        return {}
    config = parts[1].removesuffix(".zip")
    match = _CONFIG.fullmatch(config)
    if match is None:
        return {}
    return {
        "robotwin_task": parts[0],
        "robotwin_config": config,
        "robotwin_embodiment": match["embodiment"],  # None for demo_* configs
        "robotwin_split": match["split"] or match["demo"],
        **({"robotwin_level": int(match["level"])} if match["level"] else {}),
    }

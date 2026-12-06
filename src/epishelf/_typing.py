"""Names for shapes that recur in annotations. Imported only for type checking (`if TYPE_CHECKING:`)."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, BinaryIO, NotRequired, Protocol, SupportsIndex, TypeAlias, TypedDict

import numpy as np
import numpy.typing as npt

from .core import Episode
from .media.blobs import BlobMedia, MemoryMedia, _Handle

PathLike: TypeAlias = "os.PathLike[str] | str"
JSON: TypeAlias = Any  # a JSON-decoded value: dict, list, str, int, float, bool or None
Row: TypeAlias = "dict[str, JSON]"  # one episode's metadata row, with its `id`
Spec: TypeAlias = "dict[str, Any]"  # a dataset's `spec`: its keys vary by producer (see RobotDataset)
Payload: TypeAlias = Any  # one decoded sample: an ndarray, a Record, an image, a Python value from a table
Option: TypeAlias = Any  # a reader option, forwarded to a reader chosen at run time

Int64Array: TypeAlias = "npt.NDArray[np.int64]"
Indices: TypeAlias = "Iterable[SupportsIndex] | npt.NDArray[np.integer]"  # positions, checked by `indices_of`
Lengths: TypeAlias = "Sequence[int] | npt.NDArray[np.integer]"  # one count per episode
Flags: TypeAlias = "Sequence[bool] | npt.NDArray[np.bool_]"  # one flag per episode
Samples: TypeAlias = "Sequence[Payload] | np.ndarray"  # samples in request order; fixed shapes may be one ndarray
Media: TypeAlias = (
    "os.PathLike[str] | str | BlobMedia | MemoryMedia"  # a video or image file, a Blob Pack member or bytes
)
MediaFile: TypeAlias = "BinaryIO | _Handle"  # an open video or image: a file, a Blob Pack member or bytes
Encoded: TypeAlias = "tuple[Media, Sequence[float] | npt.NDArray[np.floating], float]"  # (video, seconds, tolerance)

ReadOne: TypeAlias = "Callable[[int], Payload]"
ReadMany: TypeAlias = "Callable[..., Samples]"  # (checked int64 indices[, size=(height, width)]) -> samples
BatchReader: TypeAlias = "Callable[[dict[str, Int64Array]], Mapping[str, Samples]]"  # {stream: indices} -> samples
FlatRead: TypeAlias = "Callable[[Int64Array, Int64Array], Samples]"  # (episode positions, steps) -> samples


class StreamIndexEntry(TypedDict):
    """One stream of a reader's `stream_index`: per-episode lengths (None for a record stream) and, for a layer's
    stream, which episodes have it. `RobotDataset._stream_index` makes the lengths int64 arrays."""

    record: bool
    clock: str
    lengths: Lengths | None
    present: NotRequired[Flags]


StreamIndex: TypeAlias = "dict[str, StreamIndexEntry]"


class Episodes(Protocol):
    """What views, collections and conversion read: a `Reader`, a `RobotDataset` or a plain sequence of episodes."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: int, /) -> Episode: ...

"""Storage-neutral episodes and explicitly indexed training views."""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, SupportsIndex, overload

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from ._typing import (
        JSON,
        BatchReader,
        Encoded,
        FlatRead,
        Indices,
        Int64Array,
        Lengths,
        Payload,
        ReadMany,
        ReadOne,
        Row,
        Samples,
        StreamIndex,
    )
    from .dataset import RobotDataset
    from .time import TimeIndex


class DataError(ValueError):
    """Source or selection violates a declared contract."""


class MissingSourceError(FileNotFoundError):
    """The exact source is absent; substitution is not permitted."""


def index_of(index: SupportsIndex, length: int) -> int:
    index = operator.index(index)
    if index < 0:
        index += length
    if not 0 <= index < length:
        raise IndexError(index)
    return index


def indices_of(indices: Indices, length: int) -> Int64Array:
    """index_of over many indices -> a checked int64 array (negatives counted from the end). Integer arrays and
    ranges are checked vectorized (a whole-stream read checks millions); anything else per element, where
    operator.index rejects non-integers."""
    if isinstance(indices, range):
        array = np.arange(indices.start, indices.stop, indices.step, dtype=np.int64)
    elif isinstance(indices, np.ndarray) and indices.dtype.kind in "iu":
        flat = indices.reshape(-1)
        if flat.dtype.kind == "u" and flat.size and int(flat.max()) >= length:
            raise IndexError(int(flat[np.argmax(flat >= length)]))  # before the int64 cast wraps it
        array = flat.astype(np.int64)
    else:
        return np.asarray([index_of(i, length) for i in indices], dtype=np.int64)
    array = np.where(array < 0, array + length, array)
    bad = (array < 0) | (array >= length)
    if bad.any():
        raise IndexError(int(np.asarray(indices).reshape(-1)[np.flatnonzero(bad)[0]]))
    return array


@dataclass(frozen=True)
class StreamSpec:
    """What a stream holds. `kind` is open: readers and source profiles name what the source states. Conventional
    kinds: image (decoded RGB, HWC uint8), packed_image, depth, state, action, observation, privileged_state, source
    (a native field with no further claim), annotation (records); source outcomes keep their names (ManiSkill:
    reward, success, fail, terminated, truncated). BRCD stores only image, state, action and source."""

    name: str
    kind: str
    dtype: str
    shape: tuple[int, ...] = ()
    clock: str = "episode/frame"
    units: str | None = None
    semantics: Mapping[str, Any] = field(default_factory=dict)
    schema: str = "epishelf/stream@1"


class Stream(Sequence):
    def __init__(
        self,
        spec: StreamSpec,
        length: int,
        read: ReadOne | None,
        read_many: ReadMany | None = None,
        *,
        time_index: TimeIndex | Callable[[], TimeIndex | None] | None = None,
        encoded: Callable[[], Encoded | None] | None = None,
        resizable: bool = False,
    ) -> None:
        """`read(i)` returns one sample (None: read through `read_many`); `read_many(indices)` (optional) gets the checked indices as an int64 array
        and returns a sequence of as many samples, in that order (a fixed-shape stream may return one ndarray).
        `encoded` (optional, for an RGB stream read from one video): a callable returning (media, seconds,
        tolerance), the video and each sample's presentation time in it, as the reader selects frames.
        `resizable`: an RGB stream decoded from video whose `read_many` also takes `size=(height, width)`, resized in
        the decoder."""
        self.spec, self.length, self._read = spec, length, read
        self._read_many = read_many
        self._time_index = time_index
        self._encoded = encoded
        self.resizable = resizable
        if length < 0:
            raise DataError("Negative stream length")
        if read is None and read_many is None:
            raise ValueError("A stream reads through read or read_many")
        if resizable and read_many is None:
            raise ValueError("A resizable stream reads through read_many(indices, size=...)")

    def __len__(self) -> int:
        return self.length

    @property
    def time_index(self) -> TimeIndex | None:
        found = self._time_index
        return found() if callable(found) else found  # ty: ignore[invalid-explicit-return]  # a TimeIndex is not callable, but is not final

    @property
    def encoded(self) -> Encoded | None:
        """(media, seconds, tolerance) of the video this stream decodes, or None: what `convert(encoding="copy")`
        keeps unchanged."""
        return self._encoded() if self._encoded is not None else None

    @overload
    def __getitem__(self, index: SupportsIndex) -> Payload: ...

    @overload
    def __getitem__(self, index: slice) -> Samples: ...

    def __getitem__(self, index: SupportsIndex | slice) -> Payload | Samples:  # ty: ignore[incompatible-method-override]  # a slice may be one ndarray, not a typing Sequence
        if isinstance(index, slice):
            return self.read_many(range(*index.indices(len(self))))
        if self._read is None:
            return self.read_many([index_of(index, len(self))])[0]
        return self._read(index_of(index, len(self)))

    def read_many(self, indices: Indices, *, size: Sequence[int] | None = None) -> Samples:
        """Samples at `indices`; `size` (height, width), for a resizable stream, resizes RGB frames in the decoder
        (bilinear, antialiased; the stored size reads the stored frames)."""
        indices = indices_of(indices, len(self))
        if size is not None:
            if not self.resizable:
                raise DataError(
                    f"{self.spec.name}: not decoded from a video here; it cannot be resized in the decoder"
                )
            assert self._read_many is not None  # a resizable stream has read_many (checked in __init__)
            return self._checked(self._read_many(indices, size=image_size(size)), indices)
        if self._read_many is not None:
            return self._checked(self._read_many(indices), indices)
        read = self._read
        assert read is not None  # read or read_many (checked in __init__)
        return [read(i) for i in indices.tolist()]

    def _checked(self, result: Samples, indices: Int64Array) -> Samples:
        if len(result) != len(indices):
            raise DataError(f"{self.spec.name}: batch reader returned the wrong number of samples")
        return result


def image_size(size: Sequence[int]) -> tuple[int, int]:
    """A checked (height, width) of positive integers."""
    size = () if isinstance(size, (str, bytes)) else tuple(size)
    if len(size) != 2 or not all(isinstance(v, (int, np.integer)) and v >= 1 for v in size):
        raise ValueError(f"An image size is a positive (height, width), not {size!r}")
    return int(size[0]), int(size[1])


@dataclass(frozen=True)
class EvidenceRef:
    source: str
    available_at: int | None
    clock: str = "episode/frame"
    privileged: bool = False


@dataclass(frozen=True)
class Record:
    id: str
    start: int
    stop: int
    payload: Mapping[str, Any]
    available_at: int | None = None
    evidence: tuple[str | EvidenceRef, ...] | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)


class RecordStream(Stream):
    def __init__(
        self,
        name: str,
        records: Sequence[Record],
        *,
        clock: str = "episode/frame",
        index_kind: str = "ordinal",
        semantics: Mapping[str, Any] | None = None,
    ) -> None:
        if index_kind not in {"ordinal", "time_ns"}:
            raise ValueError("Record index kind must be ordinal or time_ns")
        self.records, self.index_kind = tuple(records), index_kind
        if any((index_kind == "ordinal" and r.start < 0) or r.stop <= r.start for r in self.records):
            raise DataError(f"{name}: invalid half-open interval")
        semantics = {**(semantics or {}), "index_kind": index_kind}
        super().__init__(
            StreamSpec(name, "annotation", "record", clock=clock, semantics=semantics),
            len(records),
            self.records.__getitem__,
        )

    def at(
        self, frame: int, *, causal: bool = False, available_by: int | None = None, allow_privileged: bool = False
    ) -> list[Record]:
        selected = [r for r in self.records if r.start <= frame < r.stop]
        anchor = frame if available_by is None else available_by
        if causal and any(
            r.available_at is None
            or r.available_at > anchor
            or r.evidence is None
            or any(
                not isinstance(evidence, EvidenceRef)
                or evidence.available_at is None
                or evidence.available_at > anchor
                or evidence.clock != self.spec.clock
                or (evidence.privileged and not allow_privileged)
                for evidence in r.evidence
            )
            for r in selected
        ):
            raise DataError(
                f"{self.spec.name}: availability/evidence is unknown, privileged, unmapped or after anchor {anchor}"
            )
        return selected


@dataclass
class Episode:
    id: str
    streams: Mapping[str, Stream]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # {stream: checked int64 indices} -> {stream: samples}; spelled out so the field resolves at run time
    batch_reader: Callable[[dict[str, np.ndarray]], Mapping[str, Sequence[Any] | np.ndarray]] | None = field(
        default=None, repr=False
    )

    def __getitem__(self, name: str) -> Stream:
        return self.streams[name]

    def read_many(self, requests: Mapping[str, Indices]) -> Mapping[str, Samples]:
        validated = {key: indices_of(indices, len(self[key])) for key, indices in requests.items()}
        if self.batch_reader is None:
            return {key: self[key].read_many(indices) for key, indices in validated.items()}
        result = self.batch_reader(validated)
        if result.keys() != validated.keys() or any(
            len(result[key]) != len(indices) for key, indices in validated.items()
        ):
            raise DataError(f"{self.id}: episode batch reader changed the requested selection")
        return result


class Reader:
    """A sequence of Episodes, `len(reader)` and `reader[i]`, that `RobotDataset` reads.

    A reader may also answer, without opening episodes, what views, collections, layers and conversion would
    otherwise open episodes for. Each capability below is independent, and None (the default here) means "cannot tell
    without opening episodes"; only the consumer decides whether to scan. Ranges and concatenations require complete
    indexed coverage for each capability:

    - `ids`: the episode IDs, in order
    - `episode_metadata()`: one row per episode, with its `id`
    - `stream_lengths(stream)`: each episode's length of a stream
    - `stream_index(names)`: {name: {"record", "clock", "lengths"[, "present"]}} for the named streams
    - `flat_reader(stream, lengths)`: a reader of a step stream across episodes (see flat.py)
    - `episode_fingerprint(index)`: an episode-local content digest that may read the addressed episode (see
      layers.py); None gives the default digest

    `RobotDataset.open` also asks `describe()` for spec fields beyond backend, path and selection, and
    `layer_path(name)` for an annotation layer stored with the episodes. A reader overrides only what it supports.
    Wrappers preserve base identity; a sequence that does not subclass Reader is read through the capabilities it
    defines.
    """

    if TYPE_CHECKING:  # read-only for consumers; a reader assigns it or defines a property

        @property
        def ids(self) -> Sequence[str] | None: ...

    else:
        ids = None

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Episode:
        raise NotImplementedError

    def episode_metadata(self) -> list[Row] | None:
        return None

    def stream_lengths(self, stream: str) -> Lengths | None:
        return None

    def stream_index(self, names: Sequence[str]) -> StreamIndex | None:
        return None

    def flat_reader(self, stream: str, lengths: Lengths) -> FlatRead | None:
        return None

    def episode_fingerprint(self, index: int) -> str | None:
        return None

    def describe(self) -> dict[str, JSON]:
        """Spec fields this reader adds to an opened dataset's."""
        return {}

    def layer_path(self, name: str) -> Path | None:
        """The directory of annotation layer `name` stored with these episodes, or None."""
        return None


class ForwardingReader(Reader):
    """A reader of `self.base`'s episodes (a RobotDataset), one to one and in order, answering every capability as
    the base does; a subclass overrides what it changes."""

    base: RobotDataset

    def __len__(self) -> int:
        return len(self.base)

    @property
    def ids(self) -> Sequence[str] | None:
        return self.base._reader.ids

    def episode_metadata(self) -> list[Row] | None:
        return self.base._reader.episode_metadata()

    def stream_lengths(self, stream: str) -> Lengths | None:
        return self.base._reader.stream_lengths(stream)

    def stream_index(self, names: Sequence[str]) -> StreamIndex | None:
        return self.base._stream_index(names)

    def flat_reader(self, stream: str, lengths: Lengths) -> FlatRead | None:
        return self.base._reader.flat_reader(stream, lengths)

    def episode_fingerprint(
        self, index: int
    ) -> str | None:  # the base's, read from the base episode when the base has no hook
        from .layers import episode_fingerprint

        return episode_fingerprint(self.base, index)


def split_batch(
    reader: BatchReader, added: Mapping[str, Stream], requests: Mapping[str, Int64Array]
) -> dict[str, Samples]:
    """An episode batch reader over a base episode's reader and streams added on top of it: added streams read
    themselves, the rest goes to the base's reader."""
    base = {k: v for k, v in requests.items() if k not in added}
    out = reader(base) if base else {}
    return {**out, **{k: added[k].read_many(v) for k, v in requests.items() if k in added}}


@dataclass(frozen=True)
class Sample:
    episode_id: str
    anchor: int
    values: Mapping[str, Any]
    masks: Mapping[str, np.ndarray]
    source_indices: Mapping[str, tuple[int | None, ...]]
    records: Mapping[str, tuple[Record, ...]] = field(default_factory=dict)
    anchor_time_ns: int | None = None

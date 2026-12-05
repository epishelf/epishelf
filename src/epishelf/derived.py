"""Streams derived from a dataset's own streams at read time, for any reader: `RobotDataset.with_streams`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from .core import DataError, Episode, ForwardingReader, Stream, image_size, index_of, split_batch

if TYPE_CHECKING:
    from ._typing import FlatRead, Lengths, StreamIndex
    from .dataset import RobotDataset


@dataclass(frozen=True)
class Resize:
    """`stream`'s frames resized in the decoder to `size` (height, width); see `resize`."""

    stream: str
    size: tuple[int, int]

    def __call__(self, base: Stream, name: str) -> Stream:
        if not base.resizable:
            raise DataError(f"{name}: {self.stream} is not decoded from a video here; it cannot be resized")
        semantics = dict(base.spec.semantics)
        semantics["normalization"] = (
            f"{semantics.get('normalization', 'RGB HWC uint8')}; resized to {self.size} in the decoder "
            "(bilinear, antialiased)"
        )
        spec = replace(
            base.spec, name=name, shape=(*self.size, 3), semantics={**semantics, "resized_from": self.stream}
        )
        read_many = partial(base.read_many, size=self.size)
        return Stream(spec, len(base), None, read_many, time_index=base._time_index)


def resize(stream: str, size: Sequence[int]) -> Resize:
    """A stream of `stream`'s frames resized in the decoder (TensorCodec `Resize`: bilinear, antialiased): the same
    frames, length, clock and time index, at `size` (height, width)."""
    return Resize(str(stream), image_size(size))


class DerivedReader(ForwardingReader):
    """A dataset's episodes with derived streams added (or replacing the stream each derives from). The stream index,
    lengths and fingerprints are the base's: a derived stream has its base stream's kind, clock and lengths."""

    def __init__(self, base: RobotDataset, streams: Mapping[str, Resize]) -> None:
        self.base, self.streams = base, dict(streams)
        for name, derived in self.streams.items():
            if not isinstance(derived, Resize):
                raise TypeError(f"{name}: derive streams with resize(stream, size)")

    def _origin(self, name: str) -> str:
        return self.streams[name].stream if name in self.streams else name

    def stream_lengths(self, stream: str) -> Lengths | None:
        return super().stream_lengths(self._origin(stream))

    def flat_reader(self, stream: str, lengths: Lengths) -> FlatRead | None:
        return None if stream in self.streams else super().flat_reader(stream, lengths)

    def stream_index(self, names: Sequence[str]) -> StreamIndex | None:
        index = super().stream_index(list(dict.fromkeys(self._origin(n) for n in names)))
        return None if index is None else {n: index[self._origin(n)].copy() for n in names}

    def __getitem__(self, index: int) -> Episode:
        episode = self.base[index_of(index, len(self))]
        added = {}
        for name, derived in self.streams.items():
            if name in episode.streams and name != derived.stream:
                raise DataError(f"{episode.id}: derived stream {name} would replace another stream")
            added[name] = derived(episode[derived.stream], name)
        reader = episode.batch_reader
        if reader is not None:  # the base's batch reader knows its own streams only
            reader = partial(split_batch, reader, added)
        return Episode(episode.id, {**episode.streams, **added}, episode.metadata, batch_reader=reader)

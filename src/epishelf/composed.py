"""Ordered episode spans with the underlying readers' optional indexes and flat reads."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from .core import DataError, Episode, Reader, index_of

if TYPE_CHECKING:
    from typing import Self

    from ._typing import FlatRead, Int64Array, Lengths, Row, Samples, StreamIndex, StreamIndexEntry
    from .dataset import RobotDataset


def _lengths(lengths: Lengths, count: int, stream: str, per: str = "parent episode") -> Int64Array:
    """`lengths` as int64, which must hold one nonnegative length per episode (`count` of them)."""
    lengths = np.asarray(lengths, np.int64)
    if lengths.shape != (count,) or (lengths < 0).any():
        raise DataError(f"{stream}: one nonnegative length per {per} required")
    return lengths


class EpisodeSpan:
    def __init__(self, dataset: RobotDataset, start: int, stop: int) -> None:
        self.dataset, self.start, self.stop = dataset, start, stop

    def __len__(self) -> int:
        return self.stop - self.start

    def __getitem__(self, index: int) -> Episode:
        return self.dataset[self.start + index_of(index, len(self))]

    def lengths(self, stream: str) -> Int64Array | None:
        found = self.dataset._reader.stream_lengths(stream)
        return None if found is None else _lengths(found, len(self.dataset), stream)


class ComposedReader(Reader):
    def __init__(self, spans: Iterable[EpisodeSpan]) -> None:
        self.spans = [span for span in spans if len(span)]
        self.bounds = [0]
        for span in self.spans:
            self.bounds.append(self.bounds[-1] + len(span))

    @classmethod
    def range(cls, dataset: RobotDataset, start: int, stop: int) -> Self:
        if not isinstance(dataset.reader, cls):
            return cls([EpisodeSpan(dataset, start, stop)])
        spans = []
        for span, lo, hi in zip(dataset.reader.spans, dataset.reader.bounds, dataset.reader.bounds[1:]):
            left, right = max(start, lo), min(stop, hi)
            if left < right:
                spans.append(EpisodeSpan(span.dataset, span.start + left - lo, span.start + right - lo))
        return cls(spans)

    def __len__(self) -> int:
        return self.bounds[-1]

    def locate(self, index: int) -> tuple[EpisodeSpan, int]:
        index = index_of(index, len(self))
        part = bisect_right(self.bounds, index) - 1
        return self.spans[part], index - self.bounds[part]

    def __getitem__(self, index: int) -> Episode:
        span, local = self.locate(index)
        return span[local]

    def episode_metadata(self) -> list[Row] | None:
        rows = []
        for span in self.spans:
            found = span.dataset._reader.episode_metadata()
            if found is None:
                return None
            if len(found) != len(span.dataset):
                raise DataError("Episode metadata must cover every parent episode")
            rows.extend(found[span.start : span.stop])
        return rows

    @property
    def ids(self) -> list[str] | None:
        ids = []
        for span in self.spans:
            found = span.dataset._reader.ids
            if found is None:
                rows = span.dataset._reader.episode_metadata()
                if rows is None:
                    return None
                found = [row["id"] for row in rows]
            if len(found) != len(span.dataset):
                raise DataError("Episode IDs must cover every parent episode")
            ids.extend(found[span.start : span.stop])
        return ids

    def stream_lengths(self, stream: str) -> Int64Array | None:
        lengths = []
        for span in self.spans:
            found = span.lengths(stream)
            if found is None:
                return None
            lengths.extend(found[span.start : span.stop])
        return np.asarray(lengths, np.int64)

    def episode_fingerprint(self, index: int) -> str:
        from .layers import episode_fingerprint

        span, local = self.locate(index)
        return episode_fingerprint(span.dataset, span.start + local)

    def stream_index(self, names: Sequence[str]) -> StreamIndex | None:
        indexes = []
        for span in self.spans:
            index = span.dataset._stream_index(names)
            if index is None:
                return None
            for name, entry in index.items():
                if entry["lengths"] is not None:
                    _lengths(entry["lengths"], len(span.dataset), name)
                if "present" in entry and len(entry["present"]) != len(span.dataset):
                    raise DataError(f"{name}: presence index must cover every parent episode")
            indexes.append(index)
        if not indexes:
            return None
        result = {}
        for name in names:
            entries = [index[name] for index in indexes]
            first = entries[0]
            if any(
                (e["record"], e["clock"], e["lengths"] is None)
                != (first["record"], first["clock"], first["lengths"] is None)
                for e in entries
            ):
                return None
            entry: StreamIndexEntry = {"record": first["record"], "clock": first["clock"], "lengths": None}
            if first["lengths"] is not None:
                parts = []
                for e, s in zip(entries, self.spans):
                    lengths = e["lengths"]
                    assert lengths is not None  # as the first's (compared above)
                    parts.append(lengths[s.start : s.stop])
                entry["lengths"] = np.concatenate(parts)
            if any("present" in e for e in entries):
                entry["present"] = np.concatenate(
                    [
                        np.asarray(e["present"])[s.start : s.stop] if "present" in e else np.ones(len(s), bool)
                        for e, s in zip(entries, self.spans)
                    ]
                )
            result[name] = entry
        return result

    def flat_reader(self, stream: str, lengths: Lengths) -> FlatRead | None:
        lengths = _lengths(lengths, len(self), stream, per="episode")
        readers = []
        for span, lo, hi in zip(self.spans, self.bounds, self.bounds[1:]):
            parent = span.dataset._reader
            if type(parent).flat_reader is Reader.flat_reader:  # cannot read flat: no parent index needed
                return None
            selected = lengths[lo:hi]
            full = selected if len(span) == len(span.dataset) else span.lengths(stream)
            if full is None:
                return None
            if not np.array_equal(selected, full[span.start : span.stop]):
                raise DataError(f"{stream}: flat lengths differ from the parent index")
            reader = parent.flat_reader(stream, full)
            if reader is None:
                return None
            if not callable(reader):
                raise DataError(f"{stream}: flat reader must be callable")
            readers.append((reader, int(np.sum(full[: span.start]))))
        return _FlatParts(self, lengths, readers)


def _assemble(reads: Sequence[tuple[Int64Array | slice, Samples]], size: int) -> Samples:
    """Scatter batches without coercing heterogeneous samples or losing scalar array batches."""
    for positions, read in reads:
        count = positions.stop - positions.start if isinstance(positions, slice) else len(positions)
        if len(read) != count:
            raise DataError("Flat reader result cardinality differs from the request")
    first = reads[0][1] if reads else None
    homogeneous = isinstance(first, np.ndarray) and all(
        isinstance(read, np.ndarray) and read.shape[1:] == first.shape[1:] and read.dtype == first.dtype
        for _, read in reads
    )
    values = np.empty((size, *first.shape[1:]), first.dtype) if homogeneous else [None] * size
    for positions, read in reads:
        if homogeneous:
            values[positions] = read
        else:
            positions = range(positions.start, positions.stop) if isinstance(positions, slice) else positions
            for position, value in zip(positions, read):
                values[position] = value
    if homogeneous:
        return values
    arrays = [value for value in values if isinstance(value, np.ndarray)]
    if values and len(arrays) == len(values):
        first = arrays[0]
        if all(value.shape == first.shape and value.dtype == first.dtype for value in arrays):
            return np.stack(arrays)
    return values


class _FlatParts:
    def __init__(self, composed: ComposedReader, lengths: Int64Array, readers: list[tuple[FlatRead, int]]) -> None:
        self.composed, self.readers = composed, readers
        self.bounds = np.r_[0, np.cumsum(lengths)]

    def __call__(self, episodes: Int64Array, steps: Int64Array) -> Samples:
        reads = []
        parts = np.searchsorted(self.composed.bounds, episodes, side="right") - 1
        for part in np.unique(parts):
            positions = np.flatnonzero(parts == part)
            span = self.composed.spans[part]
            local = episodes[positions] - self.composed.bounds[part] + span.start
            reader, _ = self.readers[part]
            reads.append((positions, reader(local, steps[positions])))
        return _assemble(reads, len(steps))

    def run(self, lo: int, hi: int) -> Samples | None:
        reads = []
        for part, (reader, offset) in enumerate(self.readers):
            begin, end = self.bounds[self.composed.bounds[part]], self.bounds[self.composed.bounds[part + 1]]
            left, right = max(lo, begin), min(hi, end)
            if left >= right:
                continue
            run = getattr(reader, "run", None)
            chunk = run(left - begin + offset, right - begin + offset) if run is not None else None
            if chunk is None:
                return None
            if len(chunk) != right - left:
                raise DataError("Flat reader result cardinality differs from the request")
            reads.append((slice(left - lo, right - lo), chunk))
        return _assemble(reads, hi - lo)

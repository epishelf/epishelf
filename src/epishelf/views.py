"""Views: samples of windows over episodes, chosen by step (WindowView) or by time (TimeWindowView). A view
first selects (which steps of which streams, without reading payloads) and then reads selections in batches."""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

from .core import DataError, Record, RecordStream, Sample, index_of
from .time import Alignment, select_times

if TYPE_CHECKING:
    from ._typing import Episodes, FlatRead, Payload, StreamIndex, StreamIndexEntry
    from .core import Episode
    from .time import ClockMap, TimeIndex


@dataclass(frozen=True)
class Selection:
    """Inspect a selection without decoding media; not a persistent cache format."""

    episode_index: int
    episode_id: str
    anchor: int
    source_indices: tuple[tuple[str, tuple[int | None, ...]], ...]
    records: tuple[tuple[str, tuple[Record, ...]], ...] = ()
    anchor_time_ns: int | None = None
    _owner: str = field(default="", repr=False)
    masks: tuple[tuple[str, tuple[bool, ...]], ...] | None = None  # set when an index was clamped, not None


class SelectableView(Sequence):
    dataset: Episodes
    _selection_owner: str

    def _select_sample(self, index: int, episodes: dict[int, Episode]) -> Selection:
        raise NotImplementedError

    def _init_selection(self) -> None:
        self._selection_owner = uuid4().hex

    def select(self, index: int) -> Selection:
        return self.select_many([index])[0]

    def select_many(self, indices: Iterable[int]) -> list[Selection]:
        episodes: dict[int, Episode] = {}
        return [self._select_sample(index, episodes) for index in indices]

    def _episode(self, index: int, episodes: dict[int, Episode]) -> Episode:
        if index not in episodes:
            episodes[index] = self.dataset[index]
        return episodes[index]

    def read(self, selection: Selection) -> Sample:
        return self.read_many([selection])[0]

    def read_many(self, selections: Iterable[Selection]) -> list[Sample]:
        return self._read_many(selections, {})

    def _flat_readers(self) -> dict[str, FlatRead]:
        """{stream: reader(episode positions, steps) -> samples} for streams this view may read across episodes in
        one call, without opening them. None by default; WindowView offers those of any reader with a `flat_reader`."""
        return {}

    def _current_ids(self, positions: Iterable[int]) -> list[str]:
        """The reader's episode IDs now, for selections read without opening their episodes."""
        reader = getattr(self.dataset, "_reader")  # flat readers exist only over a RobotDataset's (_flat_readers)
        ids = reader.ids
        return [str(ids[e]) for e in positions]

    def _read_many(self, selections: Iterable[Selection], episodes: dict[int, Episode]) -> list[Sample]:
        selections = list(selections)
        for selection in selections:
            if not isinstance(selection, Selection) or selection._owner != self._selection_owner:
                raise DataError("Selection belongs to another view; select again on this view")
        keys = {key for selection in selections for key, _ in selection.source_indices}
        flat = {key: reader for key, reader in self._flat_readers().items() if key in keys}
        lookup: dict[tuple[int, str], dict[int, Payload]] = {}  # (episode position, stream) -> {step: sample}
        groups: dict[int, list[int]] = {}
        if keys - flat.keys():  # streams read through their episodes: open them, checking identity first
            for position, selection in enumerate(selections):
                ep = self._episode(selection.episode_index, episodes)
                if ep.id != selection.episode_id:
                    raise DataError("Source episode identity changed since selection")
                groups.setdefault(selection.episode_index, []).append(position)
            for episode_index, positions in groups.items():
                requested: dict[str, set[int]] = {}
                for position in positions:
                    for key, indices in selections[position].source_indices:
                        if key not in flat:
                            requested.setdefault(key, set()).update(i for i in indices if i is not None)
                physical = {key: sorted(indices) for key, indices in requested.items()}
                batches = episodes[episode_index].read_many(physical)
                for key in physical:
                    lookup[episode_index, key] = dict(zip(physical[key], batches[key]))
        if flat and not groups:  # no episode opened: check identity against the reader's IDs instead
            current = self._current_ids([s.episode_index for s in selections])
            if any(now != s.episode_id for now, s in zip(current, selections)):
                raise DataError("Source episode identity changed since selection")
        for key, reader in flat.items():  # one read across episodes; each sample gets its own rows
            pairs = sorted({(s.episode_index, i) for s in selections for k, ix in s.source_indices if k == key
                            for i in ix if i is not None})  # fmt: skip
            if pairs:
                where = np.asarray(pairs, dtype=np.int64)
                read = reader(where[:, 0], where[:, 1])
                for (e, i), value in zip(pairs, read):
                    lookup.setdefault((e, key), {})[i] = value
        result = []
        for selection in selections:
            values: dict[str, list[Payload]] = {}
            masks: dict[str, np.ndarray] = {}
            given = dict(selection.masks) if selection.masks is not None else {}
            for key, indices in selection.source_indices:
                found = lookup.get((selection.episode_index, key), {})
                values[key] = [_own(found[i]) if i is not None else None for i in indices]  # every one the caller's
                mask = given[key] if key in given else [i is not None for i in indices]
                masks[key] = np.asarray(mask, dtype=bool)
            result.append(
                Sample(
                    selection.episode_id,
                    selection.anchor,
                    values,
                    masks,
                    dict(selection.source_indices),
                    dict(selection.records),
                    selection.anchor_time_ns,
                )
            )
        return result

    def __getitem__(self, index: int) -> Sample:  # ty: ignore[incompatible-method-override]  # no slices: a view reads samples by index
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: Iterable[int]) -> list[Sample]:
        episodes: dict[int, Episode] = {}
        selections = [self._select_sample(index, episodes) for index in indices]
        return self._read_many(selections, episodes)


def _own(value: Payload) -> Payload:
    return value.copy() if isinstance(value, np.ndarray) else value


BOUNDARIES = {"drop", "pad", "clamp"}


class WindowView(SelectableView):
    """Ordinal windows on explicitly shared episode clocks; never guess alignment.

    `boundary` says what happens to offsets outside the episode: "drop" keeps only anchors whose whole window lies
    inside; "pad" keeps every anchor and gives such positions no value (None); "clamp" keeps every anchor and reads
    the episode's first or last step instead (an action chunk past the end repeats the last action, history before
    the start the first frame). Masks are False wherever the requested step is not the one read: padded or clamped;
    `source_indices` hold the steps actually read (None where padded)."""

    def __init__(
        self,
        dataset: Episodes,
        anchor: str,
        offsets: Mapping[str, Sequence[int]],
        *,
        boundary: str = "drop",
        records: Mapping[str, bool] | None = None,
    ) -> None:
        if boundary not in BOUNDARIES:
            raise ValueError("boundary must be drop, pad or clamp")
        self.dataset, self.anchor, self.boundary = dataset, anchor, boundary
        self._init_selection()
        self.records = dict(records or {})
        if any(type(causal) is not bool for causal in self.records.values()):
            raise ValueError("Record selection maps stream names to explicit causal booleans")
        self.offsets = {k: tuple(operator.index(i) for i in v) for k, v in offsets.items()}
        if not self.offsets or any(not v for v in self.offsets.values()):
            raise ValueError("Select at least one offset per stream")
        index = _stream_index(dataset, [anchor, *self.records, *self.offsets])
        if index is None:  # no index: every episode is opened and checked now
            self.ranges = [self._episode_range(dataset[i]) for i in range(len(dataset))]
            self._checked: set[int] | None = None
        else:  # from the reader's index; each episode is checked again when it is first read
            self.ranges = self._index_ranges(index)
            self._checked, self._ids = set(), {}  # episodes checked against the index, and their IDs
            self._lengths = {key: _lengths(index[key]) for key in self.offsets}
        counts = np.cumsum([0] + [count for _, count in self.ranges])
        self.counts = np.asarray(counts, dtype=np.int64)

    def _episode_range(self, ep: Episode) -> tuple[int, int]:
        """Check one opened episode's streams -> (first anchor, anchor count)."""
        return self._index_ranges(_EpisodeIndex(ep), lambda e: ep.id)[0]

    def _index_ranges(
        self, index: Mapping[str, StreamIndexEntry], episode_id: Callable[[int], str] | None = None
    ) -> list[tuple[int, int]]:
        """Check the streams of every episode from per-stream kinds, clocks and lengths (a reader's index, or one
        opened episode's) -> [(first anchor, anchor count)] per episode. `episode_id(e)` names episode e in errors."""
        episode_id = episode_id or self._episode_id
        anchor = index[self.anchor]
        if anchor["record"]:
            raise DataError("Ordinal windows require a dense anchor; record-event anchors are not implemented")
        for key in self.records:
            if not index[key]["record"] or index[key]["clock"] != anchor["clock"]:
                raise DataError(f"{episode_id(0)}/{key}: record selection requires a shared anchor clock")
            present = index[key].get("present")  # a layer's streams exist in its annotated episodes only
            if present is not None and not np.all(present):
                e = int(np.flatnonzero(~np.asarray(present))[0])
                raise DataError(f"{episode_id(e)}/{key}: no such stream (not annotated by its layer)")
        anchor_lengths = _lengths(anchor)
        low, high = np.zeros_like(anchor_lengths), anchor_lengths.copy()
        for key, offsets_ in self.offsets.items():
            entry = index[key]
            if entry["record"] or entry["clock"] != anchor["clock"]:
                raise DataError(f"{episode_id(0)}/{key}: explicit alignment required")
            lengths = _lengths(entry)
            empty = (anchor_lengths > 0) & (lengths == 0)
            if self.boundary == "clamp" and empty.any():
                e = int(np.flatnonzero(empty)[0])
                raise DataError(f"{episode_id(e)}/{key}: an empty stream has no step to clamp to")
            if self.boundary == "drop":
                low = np.maximum(low, -min(offsets_))
                high = np.minimum(high, lengths - max(offsets_))
        return list(zip(low.tolist(), np.maximum(0, high - low).tolist()))

    def _episode_id(self, e: int) -> str:
        reader = getattr(self.dataset, "_reader", None)  # a RobotDataset's; a list of episodes has none
        ids = reader.ids if reader is not None else None  # a reader that lists IDs: no episode opened
        if ids is not None:
            return str(ids[e])
        return self.dataset[e].id if len(self.dataset) else "?"

    def __len__(self) -> int:
        return int(self.counts[-1])

    def _select_sample(self, index: int, episodes: dict[int, Episode]) -> Selection:
        index = index_of(index, len(self))
        episode_index = int(np.searchsorted(self.counts, index, side="right") - 1)
        ep: Episode | None = None
        if self._checked is None or episode_index not in self._checked or self.records:
            ep = self._episode(episode_index, episodes)
        if self._checked is not None and episode_index not in self._checked:
            assert ep is not None  # opened above: not yet checked
            lengths = {key: int(self._lengths[key][episode_index]) for key in self.offsets}
            if self._episode_range(ep) != tuple(self.ranges[episode_index]) or any(
                len(ep[key]) != n for key, n in lengths.items()
            ):
                raise DataError(f"{ep.id}: the reader's stream index disagrees with the episode")
            self._checked.add(episode_index)
            self._ids[episode_index] = ep.id
        anchor = self.ranges[episode_index][0] + index - int(self.counts[episode_index])
        refs: list[tuple[str, tuple[int | None, ...]]] = []
        masks: list[tuple[str, tuple[bool, ...]]] = []
        for key, offsets in self.offsets.items():
            n = len(ep[key]) if ep is not None else int(self._lengths[key][episode_index])  # checked: the index
            indices = tuple(anchor + offset for offset in offsets)
            inside = tuple(0 <= i < n for i in indices)
            if self.boundary == "clamp":
                refs.append((key, tuple(min(max(i, 0), n - 1) for i in indices)))
                masks.append((key, inside))
            else:
                refs.append((key, tuple(i if ok else None for i, ok in zip(indices, inside))))
        return Selection(
            episode_index,
            ep.id if ep is not None else self._ids[episode_index],
            anchor,
            tuple(refs),
            tuple(self._records(ep, anchor).items()) if ep is not None and self.records else (),  # opened for records
            _owner=self._selection_owner,
            masks=tuple(masks) if self.boundary == "clamp" else None,
        )

    def _flat_readers(self) -> dict[str, FlatRead]:
        """Step streams the reader reads across episodes in one call (BRCD), once built from the index."""
        if self._checked is None:
            return {}
        if not hasattr(self, "_readers"):
            reader = getattr(self.dataset, "_reader", None)
            self._readers = {}
            if reader is None or reader.ids is None:  # identity is checked against the IDs
                return self._readers
            for key in self.offsets:
                found = reader.flat_reader(key, self._lengths[key])
                if found is not None:
                    self._readers[key] = found
        return self._readers

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state.pop("_readers", None)  # rebuilt in the receiving process
        return state

    def _records(self, episode: Episode, anchor: int) -> dict[str, tuple[Record, ...]]:
        return {
            key: tuple(_record_stream(episode, key).at(anchor, causal=causal)) for key, causal in self.records.items()
        }


def _lengths(entry: StreamIndexEntry) -> np.ndarray:
    """A dense stream's per-episode lengths, as the array `RobotDataset._stream_index` (or one episode) gives."""
    lengths = entry["lengths"]
    assert lengths is not None  # a dense stream: checked not to be a record stream
    return np.asarray(lengths)


def _record_stream(episode: Episode, key: str) -> RecordStream:
    stream = episode[key]
    assert isinstance(stream, RecordStream)  # the index said a record stream
    return stream


class _EpisodeIndex(dict):
    """One opened episode as a stream index (`_stream_index`), each stream's entry built when first asked for: a
    stream the episode lacks raises KeyError then. No `present`: the stream exists or the episode lacks it."""

    def __init__(self, episode: Episode) -> None:
        super().__init__()
        self.episode = episode

    def __missing__(self, name: str) -> StreamIndexEntry:
        stream = self.episode[name]
        record = isinstance(stream, RecordStream)
        lengths = None if record else np.asarray([len(stream)], np.int64)
        entry: StreamIndexEntry = {"record": record, "clock": stream.spec.clock, "lengths": lengths}
        self[name] = entry
        return entry


def _stream_index(dataset: Episodes, names: Iterable[str]) -> StreamIndex | None:
    """{name: {"record", "clock", "lengths"}} for every episode from the dataset's index, or None when the reader
    cannot say without opening episodes (or the dataset is a plain sequence of episodes)."""
    provider = getattr(dataset, "_stream_index", None)
    return provider(list(dict.fromkeys(names))) if provider is not None else None


class TimeWindowView(SelectableView):
    def __init__(
        self,
        dataset: Episodes,
        *,
        anchor: str,
        offsets_ns: Mapping[str, Sequence[int]],
        alignment: Mapping[str, Alignment] | None = None,
        clock_maps: Sequence[ClockMap] = (),
        boundary: str = "drop",
    ) -> None:
        if boundary == "clamp":
            raise ValueError("clamp repeats an episode's edge steps by ordinal; time views select by alignment")
        if boundary not in {"drop", "pad"}:
            raise ValueError("boundary must be drop or pad")
        self.dataset, self.anchor = dataset, anchor
        self._init_selection()
        self.offsets = {key: tuple(operator.index(i) for i in offsets) for key, offsets in offsets_ns.items()}
        if not self.offsets or any(not offsets for offsets in self.offsets.values()):
            raise ValueError("Select at least one time offset per stream")
        self.alignment = {key: (alignment or {}).get(key, Alignment()) for key in self.offsets}
        if set(alignment or {}) - self.offsets.keys():
            raise ValueError("Alignment specified for an unselected stream")
        self.times: list[dict[str, TimeIndex]] = []
        self.anchors: list[np.ndarray] = []
        counts = [0]
        mappings = {(mapping.source, mapping.target): mapping for mapping in clock_maps}
        if len(mappings) != len(clock_maps):
            raise DataError("Duplicate clock mappings")
        for ep in dataset:
            found = {key: ep[key].time_index for key in set(self.offsets) | {anchor}}
            times = {key: t for key, t in found.items() if t is not None}
            if len(times) != len(found):
                raise DataError(f"{ep.id}: physical time index unavailable; use ordinal view or provide an adapter")
            base = times[anchor]
            for key, index in times.items():
                if len(index.ns) != len(ep[key]):
                    raise DataError(f"{ep.id}/{key}: timestamp count differs from stream length")
                if index.clock != base.clock:
                    mapping = mappings.get((index.clock, base.clock))
                    if mapping is None:
                        raise DataError(f"No clock mapping from {index.clock} to {base.clock}")
                    times[key] = mapping.apply(index)
            valid = []
            for i, t in enumerate(base.ns):
                if boundary == "pad" or all(None not in self._select(times, key, int(t)) for key in self.offsets):
                    valid.append(i)
            self.times.append(times)
            self.anchors.append(np.asarray(valid, dtype=np.int64))
            counts.append(counts[-1] + len(valid))
        self.counts = np.asarray(counts, dtype=np.int64)

    def _select(self, times: Mapping[str, TimeIndex], key: str, anchor_ns: int) -> tuple[int | None, ...]:
        return select_times(
            times[key],
            [anchor_ns + offset for offset in self.offsets[key]],
            anchor_ns,
            self.alignment[key],
        )

    def __len__(self) -> int:
        return int(self.counts[-1])

    def _select_sample(self, index: int, episodes: dict[int, Episode]) -> Selection:
        index = index_of(index, len(self))
        ep_index = int(np.searchsorted(self.counts, index, side="right") - 1)
        anchor = int(self.anchors[ep_index][index - self.counts[ep_index]])
        ep, times = self._episode(ep_index, episodes), self.times[ep_index]
        anchor_ns = int(times[self.anchor].ns[anchor])
        refs = tuple((key, self._select(times, key, anchor_ns)) for key in self.offsets)
        return Selection(ep_index, ep.id, anchor, refs, anchor_time_ns=anchor_ns, _owner=self._selection_owner)

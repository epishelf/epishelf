"""FlatView: one stream of every episode laid end to end, read lazily. Index g is step g - bounds[e] of episode e,
the episode whose span holds g; episode boundaries stay available (bounds) and no read crosses one silently."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

from .core import DataError, indices_of

if TYPE_CHECKING:
    import numpy.typing as npt

    from ._typing import Int64Array, Lengths, Payload, Samples
    from .core import Episode, StreamSpec
    from .dataset import RobotDataset


class FlatView:
    def __init__(
        self, dataset: RobotDataset, stream: str, *, lengths: Lengths | None = None, max_episodes: int = 8
    ) -> None:
        """`lengths`: each episode's stream length (default: dataset.stream_lengths). `max_episodes`: episodes kept
        built per process (a training window reads a few streams of one)."""
        self.dataset, self.stream = dataset, stream
        lengths = np.asarray(dataset.stream_lengths(stream) if lengths is None else lengths, np.int64)
        if len(lengths) != len(dataset) or (lengths < 0).any():
            raise DataError(f"{stream}: one nonnegative length per episode required")
        self.lengths, self.bounds = lengths, np.r_[0, np.cumsum(lengths)]
        self.max_episodes = max_episodes
        self._fast = dataset._reader.flat_reader(stream, lengths)
        self._episodes: OrderedDict[int, Episode] = OrderedDict()

    def __getstate__(self) -> dict[str, object]:
        return {**self.__dict__, "_episodes": OrderedDict()}  # built episodes stay in the process that built them

    def __len__(self) -> int:
        return int(self.bounds[-1])

    @property
    def spec(self) -> StreamSpec:
        """The stream's spec, from its first episode."""
        return self.episode(0)[self.stream].spec

    @property
    def shape(self) -> tuple[int, ...]:
        """(len, *the spec's sample shape)."""
        return (len(self), *self.spec.shape)

    def locate(self, indices: npt.ArrayLike) -> tuple[Int64Array, Int64Array]:
        """Global indices -> (episode, local index) arrays."""
        flat = indices_of(np.asarray(indices).reshape(-1), len(self))
        episode = np.searchsorted(self.bounds, flat, side="right") - 1
        return episode, flat - self.bounds[episode]

    def _run(self, lo: int, hi: int) -> tuple[Int64Array, Int64Array]:
        """locate for the run lo..hi-1, without a search per index (a whole-stream read covers millions)."""
        counts = np.clip(np.minimum(self.bounds[1:], hi) - np.maximum(self.bounds[:-1], lo), 0, None)
        episode = np.repeat(np.arange(len(self.lengths)), counts)
        return episode, np.arange(lo, hi, dtype=np.int64) - self.bounds[episode]

    def episode(self, e: int | np.integer) -> Episode:
        e = int(e)
        if e not in self._episodes:
            while len(self._episodes) >= self.max_episodes:
                self._episodes.popitem(last=False)
            self._episodes[e] = self.dataset[e]
            if len(self._episodes[e][self.stream]) != self.lengths[e]:
                raise DataError(f"{self.stream}: episode {e} length differs from the length index")
        self._episodes.move_to_end(e)
        return self._episodes[e]

    def __getitem__(self, index: slice | npt.ArrayLike) -> Payload | Samples:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step != 1:
                return self.read_many(np.arange(start, stop, step))
            stop = max(start, stop)
            run = getattr(self._fast, "run", None)  # a reader that reads a run without index arrays
            values = run(start, stop) if run is not None else None
            return values if values is not None else self._read(*self._run(start, stop), (stop - start,))
        if np.ndim(index) == 0 and not isinstance(index, np.ndarray):
            return self.read_many([index])[0]
        return self.read_many(index)

    def read_many(self, indices: npt.ArrayLike) -> Samples:
        """Samples at the given global indices (an integer array of any shape), in that order: one ndarray shaped
        (*indices.shape, *sample shape) when every sample is an array of one shape and dtype, else a flat list."""
        return self._read(*self.locate(indices), np.shape(indices))

    def _read(self, episode: Int64Array, local: Int64Array, shape: tuple[int, ...]) -> Samples:
        if self._fast is not None:
            values = self._fast(episode, local)
        else:
            values: list[Payload] = [None] * len(local)
            order = np.argsort(episode, kind="stable")
            for group in np.split(order, np.flatnonzero(np.diff(episode[order])) + 1) if len(order) else ():
                read = self.episode(episode[group[0]])[self.stream].read_many(local[group])
                for position, value in zip(group, read):
                    values[position] = value
        if isinstance(values, np.ndarray):
            return values.reshape((*shape, *values.shape[1:]))
        arrays = [v for v in values if isinstance(v, np.ndarray)]
        if values and len(arrays) == len(values):
            first = arrays[0]
            if all(v.shape == first.shape and v.dtype == first.dtype for v in arrays):
                return np.stack(arrays).reshape((*shape, *first.shape))
        return values

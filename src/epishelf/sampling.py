"""Framework-neutral, fixed-topology sampling with acknowledged resume positions."""

from __future__ import annotations

import math
import operator
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Protocol, SupportsIndex

import numpy as np

from .core import DataError

if TYPE_CHECKING:
    from ._typing import JSON, Payload
    from .collections import Collection
    from .flat import FlatView
    from .views import TimeWindowView, WindowView

    class Component(Protocol):
        """What a mixture reads from: a RobotDataset, a view, or any sized indexable (a Collection is drawn from only)."""

        def __len__(self) -> int: ...

        def __getitem__(self, index: int, /) -> Payload: ...


class Mixture:
    """Finite, indexed components; weights select components, then uniform indices, with replacement.

    Overlaps add probability mass. No payload is read to sample an index, and no epoch-sized index is allocated.

    population_ids: {name: identity}; a component not named takes its Collection's `population_id`, also through a
        dataset built by `Collection.dataset()` and epishelf views over it. Any other component needs one here.
    unit: what an index counts; "episode" when every component is a RobotDataset, "step" when every one is a view of
        steps, otherwise required.
    """

    def __init__(
        self,
        components: Mapping[str, Component | Collection],
        *,
        weights: Mapping[str, float],
        population_ids: Mapping[str, str] | None = None,
        unit: str | None = None,
    ) -> None:
        self.components = dict(components)
        population_ids = dict(population_ids or {})
        if not self.components or set(weights) != set(self.components):
            raise ValueError("Components and weights must have identical nonempty keys")
        if set(population_ids) - set(self.components):
            raise ValueError(
                f"population_ids names no component: {sorted(set(population_ids) - set(self.components))}"
            )
        self.names = tuple(self.components)
        self.weights = tuple(float(weights[n]) for n in self.names)
        self.population_ids = tuple(
            population_ids[n] if n in population_ids else _population_id(n, self.components[n]) for n in self.names
        )
        self.lengths = tuple(len(self.components[n]) for n in self.names)
        self.unit = unit if unit is not None else _unit(self.components)
        if not isinstance(self.unit, str) or not self.unit:
            raise ValueError("unit must be a nonempty string")
        if any(not isinstance(p, str) or not p for p in self.population_ids):
            raise ValueError("Population identities must be nonempty strings")
        if any(not math.isfinite(w) or w < 0 for w in self.weights) or not 0 < sum(self.weights) < math.inf:
            raise ValueError("Weights must be finite, nonnegative, with positive finite sum")
        if any(w > 0 and length == 0 for w, length in zip(self.weights, self.lengths, strict=True)):
            raise DataError("Positive-weight components must be nonempty")

    def manifest(self) -> dict[str, JSON]:
        """The mixture as a record: each component's weight, size, population and, when it can tell, the sources and
        revisions its episodes come from and the episodes its loading left out."""
        return {
            "schema": "epishelf/mixture@1",
            "unit": self.unit,
            "replacement": True,
            "components": [
                {"name": n, "population_id": p, "length": size, "weight": w, **_provenance(self.components[n])}
                for n, p, size, w in zip(self.names, self.population_ids, self.lengths, self.weights, strict=True)
            ],
        }

    def indices(
        self,
        count: SupportsIndex,
        *,
        seed: SupportsIndex = 0,
        start: SupportsIndex = 0,
        rank: SupportsIndex = 0,
        world_size: SupportsIndex = 1,
    ) -> Iterator[tuple[str, int]]:
        """Draw (name, index) pairs with replacement, partitioning global draw positions. Resume with a consumed
        global start.

        Randomness is keyed by global position, independent of worker scheduling.
        count is the size of the global [start, start + count) draw interval.
        """
        count, seed, start, rank, world_size = map(operator.index, (count, seed, start, rank, world_size))
        if min(count, seed, start) < 0 or not 0 <= rank < world_size:
            raise ValueError("Invalid draw interval, seed or topology")
        probabilities = np.asarray(self.weights) / sum(self.weights)
        first = start + (rank - start) % world_size
        for position in range(first, start + count, world_size):
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, position])))
            component = int(rng.choice(len(self.names), p=probabilities))
            yield self.names[component], int(rng.integers(self.lengths[component]))

    def read(self, reference: tuple[str, int]) -> Payload:
        from .collections import Collection

        name, index = reference
        component = self.components[name]
        if isinstance(component, Collection):  # sampled and recorded, but read through its dataset
            raise TypeError(f"{name}: a Collection is not indexable; mix collection.dataset() to read samples")
        return component[index]


class EpochSampler:
    def __init__(
        self,
        length: SupportsIndex,
        *,
        population_id: str,
        seed: SupportsIndex = 0,
        epoch: SupportsIndex = 0,
        rank: SupportsIndex = 0,
        world_size: SupportsIndex = 1,
        remainder: str = "uneven",
        max_index_bytes: SupportsIndex = 256 * 1024**2,
    ) -> None:
        self.length = operator.index(length)
        self.seed, self.epoch = operator.index(seed), operator.index(epoch)
        self.rank, self.world_size = operator.index(rank), operator.index(world_size)
        self.population_id, self.remainder = population_id, remainder
        self.max_index_bytes = operator.index(max_index_bytes)
        if self.length < 0 or self.seed < 0 or self.epoch < 0 or not population_id:
            raise ValueError("Nonnegative length/seed/epoch and an explicit population identity are required")
        if not 0 <= self.rank < self.world_size or remainder not in {"uneven", "drop", "repeat"}:
            raise ValueError("Invalid sampler topology or remainder policy")
        self.cursor = 0
        self._build()

    def _build(self) -> None:
        count = (
            ((self.length + self.world_size - 1) // self.world_size) * self.world_size
            if self.remainder == "repeat" and self.length
            else self.length
        )
        if max(self.length, count) * 16 > self.max_index_bytes:
            raise DataError("Sampler index allocation exceeds max_index_bytes; increase it explicitly")
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, self.epoch])))
        indices = rng.permutation(self.length)
        if self.remainder == "drop":
            indices = indices[: self.length - self.length % self.world_size]
        elif self.remainder == "repeat" and self.length:
            indices = np.resize(indices, count)
        self.indices = indices[self.rank :: self.world_size].copy()
        self.indices.flags.writeable = False

    def __iter__(self) -> Iterator[int]:
        # Yielding is not consuming: DataLoader prefetch must not move checkpoints.
        return (int(i) for i in self.indices[self.cursor :])

    def __len__(self) -> int:
        return len(self.indices) - self.cursor

    def advance(self, consumed: SupportsIndex) -> None:
        consumed = operator.index(consumed)
        if consumed < 0 or self.cursor + consumed > len(self.indices):
            raise DataError("Acknowledged sample count exceeds the epoch partition")
        self.cursor += consumed

    def set_epoch(self, epoch: SupportsIndex) -> None:
        epoch = operator.index(epoch)
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch, self.cursor = epoch, 0
        self._build()

    def state_dict(self) -> dict[str, JSON]:
        return {
            "schema": "epishelf/sampler@1",
            "numpy_version": np.__version__,
            "population_id": self.population_id,
            "length": self.length,
            "seed": self.seed,
            "epoch": self.epoch,
            "rank": self.rank,
            "world_size": self.world_size,
            "remainder": self.remainder,
            "cursor": self.cursor,
        }

    def load_state_dict(self, state: Mapping[str, JSON]) -> None:
        current = self.state_dict()
        if any(state.get(k) != v for k, v in current.items() if k not in {"epoch", "cursor"}):
            raise DataError("Sampler population, topology, algorithm version or seed changed")
        epoch, cursor = operator.index(state["epoch"]), operator.index(state["cursor"])
        if epoch < 0 or not 0 <= cursor <= len(self.indices):
            raise DataError("Invalid sampler checkpoint")
        self.set_epoch(epoch)
        self.cursor = cursor


def _population_id(name: str, component: object) -> str:
    """A component's explicit population identity: a Collection's, or that of the collection a dataset (or an
    epishelf view of one) was built from. Never derived from a path, a length or an unknown wrapper."""
    from .collections import Collection, manifest_of, population_id

    if isinstance(component, Collection):
        return component.population_id
    manifest = manifest_of(component.dataset if isinstance(component, _views()) else component)
    if manifest is None:
        raise ValueError(
            f"Mixture component {name!r} has no population identity: pass population_ids={{{name!r}: ...}} "
            "or build it from a Collection (collection.dataset())"
        )
    return population_id(manifest)


def _views() -> tuple[type[WindowView], type[TimeWindowView], type[FlatView]]:
    from .flat import FlatView
    from .views import TimeWindowView, WindowView

    return WindowView, TimeWindowView, FlatView


def _unit(components: Mapping[str, object]) -> str:
    """ "episode" when every component is a RobotDataset, "step" when every one is a view of steps."""
    from .dataset import RobotDataset

    units = {
        "episode" if isinstance(c, RobotDataset) else "step" if isinstance(c, _views()) else None
        for c in components.values()
    }
    if len(units) != 1 or None in units:
        raise ValueError(
            "Cannot derive the sample unit: components are not all datasets or all step views; pass unit="
        )
    unit = units.pop()
    assert unit is not None  # checked above
    return unit


def _provenance(component: object) -> dict[str, JSON]:
    """Sources (and revisions) of a component's episodes, and episodes left out when it was loaded: from a Collection,
    or from the dataset of a view or a dataset. {} when the component cannot tell."""
    from .collections import Collection

    if isinstance(component, Collection):
        keys, specs = component.keys, [getattr(e.dataset, "spec", {}) for e in component._entries]
    else:
        spec = getattr(getattr(component, "dataset", component), "spec", None)
        if not isinstance(spec, dict):
            return {}
        if "episodes" in spec and isinstance(spec["episodes"], list):  # an opened Collection's manifest
            from .collections import EpisodeKey

            keys, specs = [EpisodeKey(*k) for k in spec["episodes"]], [spec]
        elif "source" in spec:
            return {
                "sources": [{"address": spec.get("address"), **spec["source"]}],
                "excluded": spec.get("excluded", []),
            }
        else:
            return {}
    sources = sorted({(k.source, k.revision) for k in keys})
    excluded = [x for s in {id(s): s for s in specs}.values() for x in s.get("excluded", [])]
    return {"sources": [{"source": s, "revision": r} for s, r in sources], "excluded": excluded}

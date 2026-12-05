import inspect

import numpy as np
import pytest

from epishelf import Collection, DataError, Episode, Mixture, RobotDataset, Stream, StreamSpec, resize, write_layer
from epishelf.sampling import EpochSampler


def test_sampler_partitions_and_prefetch_resume():
    samplers = [EpochSampler(17, population_id="fixture@1", seed=7, rank=rank, world_size=3) for rank in range(3)]
    assert sorted(i for sampler in samplers for i in sampler) == list(range(17))
    sampler = samplers[0]
    original = list(sampler)
    prefetched = iter(sampler)
    next(prefetched)
    next(prefetched)
    sampler.advance(1)
    state = sampler.state_dict()
    restored = EpochSampler(17, population_id="fixture@1", seed=7, rank=0, world_size=3)
    restored.load_state_dict(state)
    assert list(restored) == original[1:]
    with pytest.raises(DataError):
        EpochSampler(17, population_id="fixture@1", seed=7, world_size=1).load_state_dict(state)


def test_sampler_drop_repeat_budget():
    assert sum(len(EpochSampler(5, population_id="p", rank=r, world_size=2, remainder="drop")) for r in range(2)) == 4
    assert (
        sum(len(EpochSampler(5, population_id="p", rank=r, world_size=2, remainder="repeat")) for r in range(2)) == 6
    )
    with pytest.raises(DataError, match="allocation"):
        EpochSampler(100, population_id="p", max_index_bytes=1)


def _episode(episode_id, length=3):
    spec = StreamSpec("index", "state", "int64")
    return Episode(episode_id, {"index": Stream(spec, length, lambda i: np.int64(i))}, {})


def _collection(source, ids=("0", "1")):
    dataset = RobotDataset([_episode(i) for i in ids], spec={})
    return Collection.from_dataset(dataset, source=source, revision="r1", metadata=[{"id": i} for i in ids])


def test_mixture_derives_population_ids_from_collections(tmp_path):
    a, b = _collection("a"), _collection("b", ids=("0",))
    join = {"evidence": "synthetic", "method": "episode id"}
    write_layer(tmp_path / "l", base=b.dataset(), stream="index", records={}, name="l", revision="1", join=join)
    datasets = {"a": a.dataset(), "b": b.dataset().with_layer(tmp_path / "l")}
    resized = {"s": b.dataset().with_streams(small=resize("index", (2, 2)))}  # resized only when read
    mixture = Mixture({**datasets, **resized}, weights={"a": 1, "b": 1, "s": 1})
    assert mixture.population_ids == (a.population_id, b.population_id, b.population_id) and mixture.unit == "episode"
    views = {n: d.view(anchor="index", offsets={"index": [0]}) for n, d in datasets.items()}
    views["c"] = datasets["a"].flat("index")
    mixture = Mixture(views, weights={"a": 1, "b": 1, "c": 1})
    assert mixture.population_ids == (a.population_id, b.population_id, a.population_id) and mixture.unit == "step"
    collections = Mixture({"a": a, "b": b}, weights={"a": 1, "b": 1}, unit="episode")
    assert collections.population_ids == (a.population_id, b.population_id)
    explicit = Mixture(datasets, weights={"a": 1, "b": 1}, population_ids={"b": "b@2"}, unit="recording")
    assert explicit.population_ids == (a.population_id, "b@2") and explicit.unit == "recording"
    manifest = explicit.manifest()
    assert manifest["replacement"] is True and manifest["unit"] == "recording"


def test_mixture_needs_identity_and_unit_it_cannot_derive():
    a = _collection("a")
    plain = RobotDataset([_episode("0")], spec={"backend": "lerobot", "path": "/data/x", "episodes": 1})
    with pytest.raises(ValueError, match=r"'p' has no population identity.*population_ids=\{'p'"):
        Mixture({"a": a.dataset(), "p": plain}, weights={"a": 1, "p": 1})
    for derived in (a.dataset().slice(0, 1), RobotDataset.concat([a.dataset()]), [_episode("0")]):
        with pytest.raises(ValueError, match="no population identity"):
            Mixture({"x": derived}, weights={"x": 1})
    assert Mixture({"p": plain}, weights={"p": 1}, population_ids={"p": "p@1"}).unit == "episode"
    with pytest.raises(ValueError, match="names no component"):
        Mixture({"a": a}, weights={"a": 1}, population_ids={"z": "z"})
    view = a.dataset().view(anchor="index", offsets={"index": [0]})
    with pytest.raises(ValueError, match="pass unit="):
        Mixture({"a": a.dataset(), "v": view}, weights={"a": 1, "v": 1})
    with pytest.raises(ValueError, match="pass unit="):
        Mixture({"x": [1, 2]}, weights={"x": 1}, population_ids={"x": "x"})
    with pytest.raises(ValueError, match="pass unit="):
        Mixture({"a": a}, weights={"a": 1})

    class Subset:  # an unknown wrapper: its .dataset is not its population
        def __init__(self, dataset):
            self.dataset = dataset

        def __len__(self):
            return 1

    with pytest.raises(ValueError, match="no population identity"):
        Mixture({"s": Subset(a.dataset())}, weights={"s": 1}, unit="episode")
    assert Mixture({"a": a.dataset(), "v": view}, weights={"a": 1, "v": 1}, unit="step").unit == "step"
    assert "replacement" not in inspect.signature(Mixture.indices).parameters

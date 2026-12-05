import pickle

import pyarrow as pa
import pytest

from epishelf import Collection, Collections, DataError, Episode, Mixture, RobotDataset, families


class Reader:
    def __init__(self, ids):
        self.ids = ids
        self.reads = 0

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        self.reads += 1
        return Episode(self.ids[index], {}, {})


def fixture():
    reader = Reader(["0", "1", "2"])
    ds = RobotDataset(reader, spec={})
    rows = [
        {"id": "0", "task": "a", "tasks": ["a", "b"]},
        {"id": "1", "task": "b", "tasks": ["b"]},
        {"id": "2", "task": None, "tasks": None},
    ]
    return reader, ds.collection(source="fixture", revision="1", metadata=rows)


def test_algebra_metadata_and_lazy_reads():
    reader, all_data = fixture()
    a, b = all_data.where(task="a"), all_data.contains("tasks", "b")
    assert len(a | b) == 2
    assert (a & b).keys == a.keys
    assert len(b - a) == 1
    assert len(all_data) == 3
    assert reader.reads == 0
    assert (b - a).dataset()[0].id == "1"
    assert reader.reads == 1
    assert all_data.metadata().column("task").to_pylist() == ["a", "b", None]
    assert all_data.restore(b.manifest()).keys == b.keys
    assert pickle.loads(pickle.dumps(b)).keys == b.keys


def test_renamed_verbs_have_no_aliases():
    from epishelf.catalog import Release

    assert not hasattr(Release, "open") and hasattr(Release, "select")
    assert not hasattr(Collection, "open") and not hasattr(Collection, "episodes")
    assert not hasattr(RobotDataset, "episodes") and not hasattr(RobotDataset, "episode")


def test_hierarchy_and_detached_tables():
    _, data = fixture()
    registry = Collections({"spatial": data, "spatial/task01": data.where(task="a")})
    assert registry.table().column("episodes").to_pylist() == [3, 1]
    table = data.metadata().to_pylist()
    table[0]["tasks"].append("mutated")
    assert len(data.contains("tasks", "mutated")) == 0


def test_nested_registry_inclusion_overlap_and_traversal():
    reader, data = fixture()
    a = data.where(task="a")
    # Registration order does not impose a construction order. Parents may have
    # unclassified episodes; sibling sets and distinct roots may overlap.
    registry = Collections(
        {
            "a/b/c": a,
            "a/b": a,
            "a": data,
            "a/other": a,
            "ab": data,
            "ab/b": a,
        }
    )
    assert registry.parent("a/b/c") == "a/b"
    assert registry.parent("a") is None
    assert registry.children() == ("a", "ab")
    assert registry.children("a") == ("a/b", "a/other")
    assert registry.descendants("a") == ("a/b/c", "a/b", "a/other")
    assert registry.children("a/b/c") == ()
    assert reader.reads == 0
    assert registry.table().column("depth").to_pylist() == [2, 1, 0, 1, 0, 1]
    assert registry.table().column("parent").to_pylist() == ["a/b", "a", None, "a", None, "ab"]
    for lookup in (registry.parent, registry.children, registry.descendants):
        with pytest.raises(KeyError):
            lookup("missing")


def test_registry_rejects_missing_parents_and_membership_violations():
    _, data = fixture()
    a, b = data.where(task="a"), data.where(task="b")
    with pytest.raises(DataError, match="explicit parent"):
        Collections({"a": data, "a/b/c": a})
    with pytest.raises(DataError, match="not a subset"):
        Collections({"a": a, "a/b": b})
    with pytest.raises(DataError, match="not a subset"):
        Collections({"a": data, "a/b": a, "a/b/c": b})
    other_revision = Collection.from_dataset(Reader(["0"]), source="fixture", revision="2", metadata=[{"id": "0"}])
    with pytest.raises(DataError, match="not a subset"):
        Collections({"a": data, "a/b": other_revision})
    empty = data.where(task="absent")
    assert len(Collections({"a": data, "a/empty": empty})["a/empty"]) == 0
    assert Collections({}).table().column_names == [
        "name",
        "parent",
        "depth",
        "episodes",
        "coverage",
    ]


@pytest.mark.parametrize("name", ["/a", "a/", "a//b", "a/./b", "a/../b", "a\\b", " a"])
def test_registry_rejects_noncanonical_paths(name):
    _, data = fixture()
    with pytest.raises(ValueError, match="Invalid collection path"):
        Collections({name: data})


def test_strict_schema_identity_and_empty():
    _, data = fixture()
    for query in ({"typo": "a"}, {"task": None}, {"tasks": "a"}, {"task": 2}):
        with pytest.raises(DataError):
            data.where(**query)
    with pytest.raises(DataError):
        data.contains("task", "a")
    empty = data.where(task="absent")
    assert len(empty.metadata()) == 0
    assert len(empty.where(task="a")) == 0
    assert (data | empty).keys == data.keys
    changed = data.manifest()
    changed["episodes"][0][1] = "other-revision"
    with pytest.raises(DataError):
        data.restore(changed)
    with pytest.raises(DataError):
        Collection.from_dataset(Reader(["x", "x"]), source="s", revision="r", metadata=[{"id": "x"}, {"id": "x"}])
    assert (
        len(
            Collection.from_dataset(
                Reader([]),
                source="s",
                revision="r",
                metadata=[],
                schema=pa.schema([("id", pa.string())]),
            )
        )
        == 0
    )


def test_unknown_index_requires_opt_in_and_id_drift_fails():
    reader, data = fixture()
    with pytest.raises(DataError, match="scan"):
        RobotDataset(reader, spec={}).collection(source="s", revision="r")
    reader.ids[0] = "changed"
    with pytest.raises(DataError, match="index changed"):
        data.dataset()[0]


def test_conflicts_and_revision_separation():
    _, a = fixture()
    b = Collection.from_dataset(
        Reader(["0"]), source="fixture", revision="1", metadata=[{"id": "0", "task": "different"}]
    )
    with pytest.raises(DataError, match="Conflicting"):
        a | b
    c = Collection.from_dataset(
        Reader(["0"]), source="fixture", revision="2", metadata=[{"id": "0", "task": "different"}]
    )
    assert len(a | c) == 4


def test_mixture_resume_partition_and_weights():
    mixture = Mixture(
        {"a": [1, 2], "b": [3]},
        weights={"a": 1, "b": 3},
        population_ids={"a": "a@1", "b": "b@1"},
        unit="episode",
    )
    refs = list(mixture.indices(2000, seed=3))
    assert 1400 < sum(n == "b" for n, _ in refs) < 1600
    assert list(mixture.indices(1990, seed=3, start=10)) == refs[10:]
    partitions = [list(mixture.indices(2000, seed=3, rank=r, world_size=2)) for r in range(2)]
    assert [item for pair in zip(*partitions) for item in pair] == refs
    assert mixture.read(("b", 0)) == 3
    with pytest.raises(ValueError):
        Mixture({"a": [1]}, weights={"a": float("nan")}, population_ids={"a": "a"}, unit="episode")


def test_sparse_metadata_preservation_and_index_budget():
    ds = RobotDataset(Reader(["0", "1"]), spec={})
    rows = [{"id": "0"}, {"id": "1", "task": "late-column"}]
    collection = ds.collection(source="s", revision="r", metadata=rows)
    assert collection.metadata().column("task").to_pylist() == [None, "late-column"]
    assert len(collection.where(task="late-column")) == 1
    with pytest.raises(DataError, match="omit"):
        ds.collection(source="s", revision="r", metadata=rows, schema=pa.schema([("id", pa.string())]))
    with pytest.raises(DataError, match="max_episodes"):
        ds.collection(source="s", revision="r", metadata=rows, max_episodes=1)


def test_metadata_only_lerobot_release_collection(tmp_path):
    import json

    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "fps": 10,
                "features": {},
                "data_path": "data/{episode_index}.parquet",
            }
        )
    )
    (meta / "episodes.jsonl").write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"episode_index": 0, "length": 10, "tasks": ["a", "b"]},
                {"episode_index": 1, "length": 20, "tasks": ["b"]},
            ]
        )
    )
    resolved = (
        families["libero"].release("nvidia").select(["spatial"], path=tmp_path)["spatial"].contains("tasks", "a")
    )
    assert len(resolved) == 1
    assert resolved.dataset()[0].id == "0"
    assert resolved.metadata().column("tasks").to_pylist() == [["a", "b"]]


def test_task_free_multifile_collection(tmp_path):
    import h5py

    for name in ["one", "two"]:
        with h5py.File(tmp_path / f"{name}.hdf5", "w") as handle:
            handle["observations"] = [[1], [2]]
    ds = RobotDataset.open(tmp_path, backend="hdf5-files")
    collection = ds.collection(source="fixture/multifile", revision="1")
    assert len(collection) == 2
    for i, key in enumerate(collection.keys):
        assert collection.dataset()[i].id == key.episode
    assert "task" not in collection.metadata().column_names


@pytest.mark.slow  # a wall-clock budget
def test_index_operations_budget():
    import time
    import tracemalloc

    count = 10_000
    reader = Reader([str(i) for i in range(count)])
    rows = [{"id": str(i), "task": str(i % 10)} for i in range(count)]
    # Warm Arrow conversion before measuring this declared metadata workload.
    pa.Table.from_pylist(rows[:1])
    tracemalloc.start()
    started = time.perf_counter()
    collection = Collection.from_dataset(reader, source="budget", revision="1", metadata=rows)
    selected = collection.where(task="1") | collection.where(task="2")
    selected.metadata()
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert reader.reads == 0
    assert len(selected) == 2000
    assert elapsed < 5.0
    assert peak < 64 * 1024**2

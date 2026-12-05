import pickle

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from epishelf import DataError, Episode, RobotDataset, Stream, StreamSpec, write_layer
from epishelf.brcd import BRCDReader, _FlatSteps
from epishelf.convert import _metadata_rows
from epishelf.core import Reader as CoreReader
from epishelf.layers import episode_fingerprint


class Reader:
    lengths = [2, 0, 3, 1, 2]

    def __init__(self, kind="vector"):
        self.kind = kind
        self.opened, self.reads = [], []
        self.ids = [f"ep{i}" for i in range(len(self))]

    def __len__(self):
        return len(self.lengths)

    def values(self, values):
        if self.kind == "scalar":
            return values.astype(np.float32)
        if self.kind == "list":
            return values.tolist()
        values = values[:, None].repeat(2 if self.kind == "shape" else 1, axis=1)
        return (
            list(values) if self.kind == "arrays" else values.astype(np.float32 if self.kind == "dtype" else np.int64)
        )

    def __getitem__(self, e):
        self.opened.append(e)
        values = self.values(np.arange(self.lengths[e], dtype=np.int64) + e * 10)
        spec = StreamSpec("state", "state", str(values.dtype), values.shape[1:])
        return Episode(f"ep{e}", {"state": Stream(spec, len(values), lambda i: values[i], lambda i: values[i])})

    def episode_metadata(self):
        return [{"id": id, "task": i} for i, id in enumerate(self.ids)]

    def stream_lengths(self, stream):
        return self.lengths

    def stream_index(self, names):
        return {
            name: {
                "record": name == "records",
                "clock": "episode/frame",
                "lengths": None if name == "records" else self.lengths,
                "present": [True, False, True, False, True],
            }
            for name in names
        }

    def episode_fingerprint(self, e):
        return f"fingerprint-{e}"

    def flat_reader(self, stream, lengths):
        assert_array_equal(lengths, self.lengths)
        return self

    def __call__(self, episodes, steps):
        self.reads.append((episodes.tolist(), steps.tolist()))
        return self.values(episodes * 10 + steps)

    def run(self, lo, hi):
        return self.values(np.concatenate([np.arange(n) + e * 10 for e, n in enumerate(self.lengths)])[lo:hi])


class Bare:
    def __init__(self, reader):
        self.reader = reader

    def __len__(self):
        return len(self.reader)

    def __getitem__(self, e):
        return self.reader[e]


class Declines(Bare):
    ids = None

    def unavailable(self, *args):
        return None

    episode_metadata = stream_lengths = stream_index = flat_reader = episode_fingerprint = unavailable


def wrap(base, kind, path):
    if kind == "layer":
        write_layer(
            path,
            base=base,
            stream="state",
            records={"notes": {"ep0": []}},
            episodes=["ep0"],
            name="notes",
            revision="v1",
            join={"evidence": "fixture IDs"},
        )
        return base.with_layer(path)
    if kind == "repeated":
        return base.slice().with_streams({}).with_streams({})
    return base.with_streams({}) if kind == "derived" else base


@pytest.mark.parametrize("start,stop", [(None, None), (1, 4), (-3, -1), (-99, 99), (4, 2), (99, 100)])
def test_episode_slice_bounds_and_spec(start, stop):
    reader = Reader()
    dataset = RobotDataset(reader, spec={"fixture": True})
    selected = dataset.slice(start, stop)
    assert selected.reader.ids == reader.ids[start:stop]
    assert selected.spec["parent"] == dataset.spec
    lo, hi, _ = slice(start, stop).indices(len(dataset))
    assert selected.spec["range"] == [lo, max(lo, hi)]
    assert selected.spec["episodes"] == len(selected)
    assert not reader.opened
    assert [e.id for e in selected] == reader.ids[start:stop]
    if len(selected):
        assert selected[-1].id == reader.ids[start:stop][-1]
    for index in (len(selected), -len(selected) - 1):
        with pytest.raises(IndexError):
            selected[index]
    with pytest.raises(TypeError):
        dataset.slice(1.5, 3)


def test_range_and_concat_forward_all_capabilities_without_opening():
    reader = Reader()
    dataset = RobotDataset(reader, spec={"fixture": True})
    selected = dataset.slice(2, 4)
    joined = RobotDataset.concat([selected, dataset.slice(0, 1), selected])
    expected = [2, 3, 0, 2, 3]
    assert joined.spec == {"parts": [selected.spec, dataset.slice(0, 1).spec, selected.spec], "episodes": 5}
    assert joined.reader.ids == [reader.ids[e] for e in expected]
    assert joined.reader.episode_metadata() == [reader.episode_metadata()[e] for e in expected]
    assert_array_equal(joined.stream_lengths("state"), [3, 1, 2, 3, 1])
    index = joined._stream_index(["state", "records"])
    assert_array_equal(index["state"]["lengths"], [3, 1, 2, 3, 1])
    assert_array_equal(index["records"]["present"], [True, False, True, True, False])
    assert index["records"]["lengths"] is None
    assert episode_fingerprint(joined, -1) == "fingerprint-3"
    assert len(joined.view(anchor="state", offsets={"state": [0]})) == 10
    assert not reader.opened
    assert pickle.loads(pickle.dumps(joined)).reader.ids == joined.reader.ids


@pytest.mark.parametrize("wrapper", ["none", "derived", "layer", "repeated"])
@pytest.mark.parametrize("parent", [Bare, Declines])
@pytest.mark.parametrize("mixed,ranged", [(False, False), (True, False), (True, True)])
def test_fallback_uses_one_caller_lru(tmp_path, wrapper, parent, mixed, ranged):
    first, second = Reader(), Reader()
    base = RobotDataset(parent(second), spec={}).slice()
    wrapped = wrap(base, wrapper, tmp_path / "layer")
    if wrapper == "layer":
        wrapped[0]  # Validate the layer fingerprint before measuring cache reads.
    prefix = RobotDataset(first if mixed else parent(first), spec={}).slice(3, 4)
    joined = RobotDataset.concat([prefix, wrapped.slice(2, 5) if ranged else wrapped])
    flat = joined.flat("state", lengths=[1] + Reader.lengths[2 if ranged else 0 :], max_episodes=1)
    first.opened.clear()
    second.opened.clear()
    assert flat._fast is None
    episode = 2 if ranged else 0
    for indices, expected, opened in [
        ([1, 2], [[episode * 10], [episode * 10 + 1]], [episode]),
        ([-1], [[41]], [episode, 4]),
        ([1], [[episode * 10]], [episode, 4, episode]),
        ([2, 0, 1], [[episode * 10 + 1], [30], [episode * 10]], [episode, 4, episode, episode]),
    ]:
        assert_array_equal(flat[indices], expected)
        assert second.opened == opened
        assert len(flat._episodes) == 1
    assert first.opened == [3]
    assert_array_equal(flat[2], [episode * 10 + 1])
    assert second.opened == opened
    restored = pickle.loads(pickle.dumps(flat))
    assert not restored._episodes
    assert_array_equal(restored[1], [episode * 10])


@pytest.mark.parametrize("wrapper", ["derived", "layer", "repeated"])
@pytest.mark.parametrize("supplied_lengths", [False, True])
def test_wrapped_range_flat_never_probes_unselected_episodes(tmp_path, wrapper, supplied_lengths):
    reader = Reader()
    base = RobotDataset(Bare(reader), spec={})
    wrapped = wrap(base, wrapper, tmp_path / "layer")
    reader.opened.clear()
    selected = wrapped.slice(3, 4)
    flat = selected.flat("state", lengths=[1] if supplied_lengths else None)
    assert reader.opened == ([] if supplied_lengths else [3])
    assert_array_equal(flat[:], [[30]])
    assert reader.opened == ([3] if supplied_lengths else [3, 3])


@pytest.mark.parametrize("parent", [Reader, Bare, Declines])
@pytest.mark.parametrize("wrapper", ["derived", "repeated", "layer"])
def test_bulk_probes_are_pure_through_wrappers(tmp_path, monkeypatch, parent, wrapper):
    a, b = Reader(), Reader()
    b.ids = [f"other{i}" for i in range(len(b))]
    second = b if parent is Reader else parent(b)
    joined = RobotDataset.concat([RobotDataset(a, spec={}), RobotDataset(second, spec={})])
    wrapped = wrap(joined, wrapper, tmp_path / "layer")
    selected = wrapped.slice(0, 1)
    a.opened.clear()
    b.opened.clear()
    monkeypatch.setattr(Reader, "__getitem__", lambda *args: pytest.fail("bulk probe opened an episode"))
    provider = selected.reader.episode_metadata
    # Merely retrieving the method must not invoke a parent's metadata provider.
    with monkeypatch.context() as patch:
        patch.setattr(Reader, "episode_metadata", lambda *args: pytest.fail("method access probed metadata"))
        assert callable(selected.reader.episode_metadata)
    available = parent is Reader
    assert (provider() is not None) == available
    assert (selected.reader.ids is not None) == available
    assert (selected.reader.stream_lengths("state") is not None) == available
    assert (selected.reader.stream_index(["state"]) is not None) == available
    assert (selected.reader.flat_reader("state", [2]) is not None) == available
    assert a.opened == b.opened == []


@pytest.mark.parametrize("concat", [False, True])
def test_empty_selection_never_probes_parent(monkeypatch, concat):
    reader = Reader()
    dataset = RobotDataset(reader, spec={}).with_streams({}).slice(2, 2)
    if concat:
        empty = RobotDataset.concat([])
        joined = RobotDataset.concat(part for part in [empty, RobotDataset(reader, spec={}), dataset])
        assert joined[-1].id == "ep4"
        dataset = empty
    assert len(dataset) == 0
    with pytest.raises(IndexError):
        dataset[0]
    with pytest.raises(TypeError, match="RobotDatasets"):
        RobotDataset.concat([dataset, []])
    for name in ("__getitem__", "episode_metadata", "stream_lengths", "stream_index", "flat_reader"):
        monkeypatch.setattr(Reader, name, lambda *args: pytest.fail("empty selection probed parent"))
    monkeypatch.setattr(
        Reader, "ids", property(lambda self: pytest.fail("empty selection queried IDs")), raising=False
    )
    assert dataset.reader.ids == []
    assert dataset.reader.episode_metadata() == []
    assert dataset.reader.stream_lengths("state").size == 0
    assert dataset.reader.stream_index(["state"]) is None
    assert dataset.flat("state")[:] == []


@pytest.mark.parametrize("capability", ["episode_metadata", "flat_reader", "no_metadata", "clock"])
def test_capabilities_are_independent(capability):
    reader = Reader()
    parent = Bare(reader)
    if capability == "no_metadata":
        parent = reader
        parent.ids = parent.episode_metadata = None
    elif capability == "clock":
        parent = Reader()
        parent.stream_index = lambda names: {
            n: {"record": False, "clock": "other", "lengths": Reader.lengths} for n in names
        }
    else:
        setattr(parent, capability, getattr(reader, capability))
    dataset = RobotDataset(parent, spec={})
    selected = dataset.slice(2, 4)
    if capability == "episode_metadata":
        assert selected.reader.ids == ["ep2", "ep3"]
        assert selected.reader.stream_lengths("state") is None
    elif capability == "flat_reader":
        full = dataset.slice().flat("state", lengths=Reader.lengths)
        assert full._fast is not None
        assert_array_equal(full[-1], [41])
        assert selected.flat("state", lengths=[3, 1])._fast is None
    elif capability == "clock":
        assert RobotDataset.concat([dataset, RobotDataset(reader, spec={})])._stream_index(["state"]) is None
    else:
        assert selected.reader.episode_metadata() is None and selected.reader.ids is None
        assert_array_equal(selected.reader.stream_lengths("state"), [3, 1])
        assert selected.reader.stream_index(["state"]) is not None
        assert_array_equal(selected.flat("state")[:], [[20], [21], [22], [30]])
    assert reader.opened == []


def test_generic_scalar_representation_remains_a_flat_list():
    reader = Reader("scalar")
    fast = RobotDataset(reader, spec={}).slice().flat("state")
    generic = RobotDataset(Bare(reader), spec={}).slice().flat("state", lengths=reader.lengths)
    indices = [[0, 1], [2, 3]]
    actual = generic[indices]
    assert isinstance(actual, list) and len(actual) == 4
    assert all(isinstance(value, np.float32) for value in actual)
    assert fast[indices].shape == (2, 2)
    assert_array_equal(actual, fast[indices].reshape(-1))


@pytest.mark.parametrize("wrapper", [Bare, Declines, "none", "derived", "layer"])
def test_metadata_consumers_preserve_authority_or_refuse(tmp_path, wrapper):
    reader, other = Reader(), Reader()
    a, b = RobotDataset(reader, spec={}).slice(2, 3), RobotDataset(other, spec={}).slice(0, 1)
    if wrapper in (Bare, Declines):
        plain = RobotDataset(wrapper(reader), spec={})
        assert _metadata_rows(plain) is None
        plain.convert(tmp_path / "plain", streams=["state"])
        selected = plain.slice(2, 4)
        match = "complete indexed metadata"
    else:
        selected = RobotDataset.concat([a, RobotDataset(Bare(other), spec={}).slice(0, 1)])
        selected = wrap(selected, wrapper, tmp_path / "layer")
        match = r"collection\(metadata=.*convert parts separately"
    reader.opened.clear()
    other.opened.clear()
    with pytest.raises(DataError, match="metadata-only index"):
        selected.collection(source="fixture", revision="v1")
    with pytest.raises(DataError, match=match):
        selected.convert(tmp_path / "refused", streams=["state"])
    assert reader.opened == other.opened == []
    assert not (tmp_path / "refused").exists() and not (tmp_path / ".refused.partial").exists()
    if wrapper in (Bare, Declines):
        scanned = selected.collection(source="fixture", revision="v1", scan=True).dataset()
        assert [row["id"] for row in scanned.reader.episode_metadata()] == ["ep2", "ep3"]
        assert reader.opened == [2, 3]
    else:
        rows = [{"id": "ep2", "task": 2}, {"id": "ep0", "task": 0}]
        authoritative = selected.collection(source="fixture", revision="v1", metadata=rows).dataset()
        for name, dataset in [("supplied", authoritative), ("complete", RobotDataset.concat([a, b]))]:
            dataset.convert(tmp_path / name, streams=["state"])
            assert [r["task"] for r in RobotDataset.open(tmp_path / name).reader.episode_metadata()] == [2, 0]
        assert "task" not in reader[2].metadata  # The field exists only in the index.


def test_indexed_window_without_ids_reads_safely():
    reader = Reader()
    reader.ids = None
    view = RobotDataset(reader, spec={}).view(anchor="state", offsets={"state": [0]})
    assert view._flat_readers() == {}
    samples = view.__getitems__([0, 2, 0])
    assert [sample.episode_id for sample in samples] == ["ep0", "ep2", "ep0"]
    assert reader.reads == []
    assert_array_equal(samples[1].values["state"], [[20]])


@pytest.mark.parametrize(
    "capability,count",
    [(capability, count) for capability in ("metadata", "ids", "lengths", "index", "present") for count in (4, 6)]
    + [(capability, -1) for capability in ("lengths", "index", "flat")]
    + [("flat", 2)],
)
def test_invalid_capability_data_raises(capability, count):
    reader = Reader()
    if count == -1:
        reader.lengths = [-1, 0, 3, 1, 2]  # Corruption outside the selection still raises.
    elif capability == "metadata":
        reader.episode_metadata = lambda: [{"id": str(i)} for i in range(count)]
    elif capability == "ids":
        reader.ids = list(range(count))
    elif capability == "lengths":
        reader.stream_lengths = lambda stream: [1] * count
    elif capability in ("index", "present"):
        entry = {"record": False, "clock": "episode/frame", "lengths": [1] * count}
        if capability == "present":
            entry.update(lengths=Reader.lengths, present=[True] * count)
        reader.stream_index = lambda names: {name: entry for name in names}
    selected = RobotDataset(reader, spec={}).slice(2, 4)
    probes = {
        "metadata": selected.reader.episode_metadata,
        "ids": lambda: selected.reader.ids,
        "lengths": lambda: selected.reader.stream_lengths("state"),
        "index": lambda: selected.reader.stream_index(["state"]),
        "present": lambda: selected.reader.stream_index(["state"]),
        "flat": lambda: selected.flat("state", lengths=[3, 1] if count == -1 else [2, 2]),
    }
    match = "negative" if count == -1 else ("flat lengths differ" if capability == "flat" else None)
    with pytest.raises(DataError, match=match):
        probes[capability]()
    assert reader.opened == []


@pytest.mark.parametrize("mode", ["short", "long", "failure"])
@pytest.mark.parametrize("run", [False, True])
def test_reader_cardinality_and_backend_errors_propagate(monkeypatch, mode, run):
    first, second = Reader(), Reader()
    method = Reader.run if run else Reader.__call__

    def corrupt(self, *args):
        if self is second:
            pytest.fail("corrupt first reader was ignored before a later reader could decline")
        if mode == "failure":
            raise RuntimeError("backend failure")
        values = method(self, *args)
        return values[:-1] if mode == "short" else np.concatenate([values, values[:1]])

    monkeypatch.setattr(Reader, "run" if run else "__call__", corrupt)
    flat = RobotDataset.concat([RobotDataset(first, spec={}), RobotDataset(second, spec={})]).flat("state")
    with pytest.raises(
        RuntimeError if mode == "failure" else DataError,
        match="backend failure" if mode == "failure" else "cardinality",
    ):
        flat[:] if run else flat[[0, 1]]
    assert first.opened == second.opened == second.reads == []
    if run:
        assert first.reads == []


@pytest.mark.parametrize("wrapper", ["none", "derived", "layer"])
def test_fingerprints_route_per_episode_without_unrelated_capabilities(tmp_path, wrapper):
    reader, bare = Reader(), Reader()
    base = RobotDataset(reader, spec={})
    wrapped = wrap(base, wrapper, tmp_path / "layer")
    other = RobotDataset(Bare(bare), spec={})
    joined = RobotDataset.concat([wrapped.slice(2, 4), other.slice(0, 1)])
    reader.opened.clear()
    bare.opened.clear()
    for index, parent, episode in [(0, base, 2), (1, base, 3), (2, other, 0)]:
        assert episode_fingerprint(joined, index) == episode_fingerprint(parent, episode)
        assert episode_fingerprint(joined.slice(index, index + 1).with_streams({}), 0) == episode_fingerprint(
            parent, episode
        )
    assert reader.opened == []
    assert set(bare.opened) == {0}


@pytest.mark.parametrize("kind", ["vector", "scalar", "brcd", "brcd_selection"])
def test_all_fast_matches_episode_local_oracle(tmp_path, monkeypatch, kind):
    original = RobotDataset(Reader("scalar" if kind == "scalar" else "vector"), spec={})
    noncontiguous = kind == "brcd_selection"
    paths = [tmp_path / "first", tmp_path / "second"]
    first = second = original
    if kind.startswith("brcd"):
        for path in paths:
            original.convert(path, streams=["state"])
        first = RobotDataset.open(paths[0], layers=())
        second = RobotDataset.open(paths[1], layers=(), episodes=["ep4", "ep0", "ep2"] if noncontiguous else None)
    order = [4, 0, 2] if noncontiguous else list(range(5))
    assert second.reader.ids == [f"ep{i}" for i in order]
    joined = RobotDataset.concat([first.slice(1, 4), first.slice(0, 0), second, first.slice(1, 4)])
    expected_episodes = [1, 2, 3, *order, 1, 2, 3]
    oracle = np.concatenate(
        [original[e]["state"].read_many(range(Reader.lengths[e])) for e in expected_episodes if Reader.lengths[e]]
    )
    monkeypatch.setattr(BRCDReader, "__getitem__", lambda *args: pytest.fail("all-fast opened an episode"))
    monkeypatch.setattr(Reader, "__getitem__", lambda *args: pytest.fail("all-fast opened an episode"))
    calls, runs = [], []
    read, run = _FlatSteps.__call__, _FlatSteps.run

    def tracked_read(self, episodes, steps):
        calls.append(len(steps))
        return read(self, episodes, steps)

    def tracked_run(self, lo, hi):
        result = run(self, lo, hi)
        runs.append(result is None)
        return result

    monkeypatch.setattr(_FlatSteps, "__call__", tracked_read)
    monkeypatch.setattr(_FlatSteps, "run", tracked_run)
    flat = joined.flat("state")
    assert flat._fast is not None
    assert flat.lengths[0] == 0 and flat.bounds[0] == flat.bounds[1]
    assert_array_equal(flat[:], oracle)
    assert flat[:].dtype == oracle.dtype
    assert any(runs) == noncontiguous
    assert bool(calls) == noncontiguous
    for indices in [np.array([[len(oracle) - 1, 0], [3, 0]]), np.arange(len(oracle))[::-2]]:
        actual = flat[indices]
        assert isinstance(actual, np.ndarray) and actual.shape == (*indices.shape, *oracle.shape[1:])
        assert actual.dtype == oracle.dtype
        assert_array_equal(actual, oracle[indices])
    assert_array_equal(flat[-1], oracle[-1])
    assert_array_equal(flat[1:-1], oracle[1:-1])
    assert flat[[]] == flat[2:2] == []
    assert joined.reader.ids == [f"ep{i}" for i in expected_episodes]


@pytest.mark.parametrize("kind", ["shape", "dtype", "list", "arrays"])
@pytest.mark.parametrize("homogeneous", [False, True])
def test_batch_assembly_preserves_types_shapes_and_values(kind, homogeneous):
    first, second = Reader(kind if homogeneous else "vector"), Reader(kind)
    flat = RobotDataset.concat(
        [RobotDataset(first, spec={}).slice(0, 1), RobotDataset(second, spec={}).slice(2, 3)]
    ).flat("state")
    expected = [*first.values(np.array([0, 1])), *second.values(np.array([20, 21, 22]))]
    array = kind == "arrays" or (homogeneous and kind != "list")
    for indices in [slice(None), np.arange(5), np.array([[4, 0], [4, 2]])]:
        actual = flat[indices]
        assert isinstance(actual, np.ndarray if array else list)
        positions = np.arange(5)[indices]
        if array:
            assert actual.shape == (*positions.shape, *expected[0].shape)
            assert actual.dtype == expected[0].dtype
        values = actual.reshape(-1, *expected[0].shape) if array else actual
        assert len(values) == positions.size
        for value, position in zip(values, positions.flat):
            want = expected[position]
            assert type(value) is type(want)
            if isinstance(want, np.ndarray):
                assert value.shape == want.shape and value.dtype == want.dtype
            assert_array_equal(value, want)


class Subclassed(Reader, CoreReader):
    """The same reader, subclassing the library's Reader."""


@pytest.mark.parametrize("wrapper", ["derived", "layer"])
@pytest.mark.parametrize("parent", [Reader, Subclassed])
def test_forwarding_wrappers_answer_every_capability(tmp_path, wrapper, parent):
    reader = parent()
    wrapped = wrap(RobotDataset(reader, spec={}), wrapper, tmp_path / "layer")
    reader.opened.clear()
    forwarded = wrapped.reader
    assert isinstance(forwarded, CoreReader)
    assert forwarded.ids == reader.ids
    assert forwarded.episode_metadata() == reader.episode_metadata()
    assert_array_equal(forwarded.stream_lengths("state"), Reader.lengths)
    assert_array_equal(forwarded.stream_index(["state"])["state"]["lengths"], Reader.lengths)
    assert forwarded.flat_reader("state", Reader.lengths) is reader
    assert forwarded.episode_fingerprint(1) == "fingerprint-1"
    assert not reader.opened


@pytest.mark.parametrize("parent", [Reader, Bare, Declines])
def test_plain_sequences_work_through_views(parent):
    reader = Reader()
    plain = reader if parent is Reader else parent(reader)
    dataset = RobotDataset(plain, spec={})
    assert dataset.reader is plain
    view = dataset.view(anchor="state", offsets={"state": [0, 1]})
    assert len(view) == 4  # two-step windows in episodes of 2, 0, 3, 1 and 2 steps
    assert reader.opened == ([] if parent is Reader else [0, 1, 2, 3, 4])  # the index, else every episode
    assert view[0].episode_id == "ep0" and view[-1].episode_id == "ep4"
    flat = dataset.flat("state")
    assert (flat._fast is reader) == (parent is Reader)
    assert_array_equal(flat[:], [[0], [1], [20], [21], [22], [30], [40], [41]])

import json

import numpy as np
import pyarrow as pa
import pytest

from epishelf import (
    DataError,
    Episode,
    EvidenceRef,
    Layer,
    Record,
    RecordStream,
    RobotDataset,
    Stream,
    StreamSpec,
    write_layer,
)


class _Values:
    lengths = (5, 3, 4)

    def __len__(self):
        return len(self.lengths)

    def episode_metadata(self):
        return [{"id": f"e{e}"} for e in range(len(self))]

    def __getitem__(self, e):
        n = self.lengths[e]
        values = np.arange(n * 2, dtype=np.float32).reshape(n, 2) + 100 * e
        spec = StreamSpec("state", "state", "float32", (2,))
        return Episode(f"e{e}", {"state": Stream(spec, n, lambda i: values[i], lambda idx: values[idx])})


@pytest.fixture
def base(tmp_path):
    RobotDataset(_Values(), spec={"name": "values"}).convert(tmp_path / "base")
    return RobotDataset.open(tmp_path / "base", backend="brcd", mapping=tmp_path / "base" / "mapping.json")


def _subgoals():
    embedding = np.linspace(0, 1, 8, dtype=np.float32)
    return {
        "e0": [
            Record("s0", 0, 2, {"text": "reach", "embedding": embedding}, available_at=4,
                   evidence=(EvidenceRef("camera/4", 4),), provenance={"row": 7}),
            Record("s1", 2, 5, {"text": "grasp", "embedding": embedding * 2}, evidence=("annotator",)),
        ],
        "e1": [],  # annotated: no subgoal in this episode
    }  # fmt: skip


def test_a_layer_persists_typed_records_against_its_base(base, tmp_path):
    spec = write_layer(
        tmp_path / "subgoals",
        base=base,
        stream="state",
        records={"subgoals": _subgoals()},
        name="subgoals",
        revision="v1",
        join={"evidence": "base episode IDs from the annotation rows", "method": "id"},
        episodes=["e0", "e1"],
        provenance={"producer": "fixture"},
    )
    assert spec["streams"]["subgoals"]["payload"] == {
        "encoding": "columns",
        "columns": {"embedding": "fixed_size_list<item: float>[8]", "text": "string"},
    }
    with pa.memory_map(str(tmp_path / "subgoals/records/0000.arrow")) as source:
        table = pa.ipc.open_stream(source).read_all()
    assert table.column("base_episode_id").to_pylist() == ["e0", "e0"] and table.column("start").to_pylist() == [0, 2]
    annotated = base.with_layer(tmp_path / "subgoals")
    first, second = annotated[0]["subgoals"].records
    assert first.payload["text"] == "reach" and first.payload["embedding"].dtype == np.float32
    np.testing.assert_array_equal(second.payload["embedding"], np.linspace(0, 1, 8, dtype=np.float32) * 2)
    assert first.evidence == (EvidenceRef("camera/4", 4),) and second.evidence == ("annotator",)
    assert first.provenance == {"row": 7} and second.available_at is None
    assert annotated[0]["subgoals"].at(1, causal=False)[0].id == "s0"
    with pytest.raises(DataError):
        annotated[0]["subgoals"].at(1, causal=True)  # available at step 4: not yet at step 1
    assert [r.id for r in annotated[0]["subgoals"].at(1, causal=True, available_by=4)] == ["s0"]
    with pytest.raises(DataError):
        annotated[0]["subgoals"].at(3, causal=True, available_by=4)  # s1: availability unknown
    assert annotated[1]["subgoals"].records == ()
    assert "subgoals" not in annotated[2].streams  # not annotated, unlike e1 (annotated, no records)
    assert annotated[0].metadata["layers"]["subgoals"]["revision"] == "v1"


def test_full_coverage_views_build_from_the_layer_index(base, tmp_path):
    from builders import Counting as _Counting

    write_layer(tmp_path / "l", base=base, stream="state", records={"subgoals": _subgoals()}, name="l",
                revision="v1", join={"evidence": "ids"})  # fmt: skip
    annotated = base.with_layer(tmp_path / "l")
    counting = _Counting(annotated.reader)
    view = RobotDataset(counting, spec={}).view(anchor="state", offsets={"state": [0]}, records={"subgoals": False})
    assert counting.opened == 0 and len(view) == 12
    assert [r.id for r in view[1].records["subgoals"]] == ["s0"] and view[11].records["subgoals"] == ()


def test_a_layer_opens_on_a_selection_of_its_brcd_base(base, tmp_path):
    write_layer(tmp_path / "l", base=base, stream="state", records={"subgoals": _subgoals()}, name="l",
                revision="v1", join={"evidence": "ids"})  # fmt: skip
    root = base.reader.root
    selected = RobotDataset.open(root, backend="brcd", mapping=root / "mapping.json", episodes=["e2", "e0"])
    annotated = selected.with_layer(tmp_path / "l")
    assert [r.id for r in annotated[1]["subgoals"].records] == ["s0", "s1"]


def test_layers_refuse_other_bases_collisions_clocks_and_bounds(base, tmp_path):
    join = {"evidence": "ids"}
    write_layer(tmp_path / "l", base=base, stream="state", records={"subgoals": _subgoals()}, name="l",
                revision="v1", join=join)  # fmt: skip

    class Longer(_Values):
        lengths = (5, 3, 6)

    other = RobotDataset(Longer(), spec={})
    with pytest.raises(DataError, match="e2: state has 6 steps, the layer annotates 4"):
        other.with_layer(tmp_path / "l")  # lengths are compared when the layer is opened
    with pytest.raises(DataError, match="outside the episode"):
        write_layer(tmp_path / "far", base=base, stream="state", records={"x": {"e1": [Record("r", 0, 4, {})]}},
                    name="far", revision="v1", join=join)  # fmt: skip
    write_layer(tmp_path / "clash", base=base, stream="state", records={"state": {"e0": []}}, name="clash",
                revision="v1", join=join)  # fmt: skip
    with pytest.raises(DataError, match="overwrite base streams"):
        base.with_layer(tmp_path / "clash")
    timed = RecordStream("t", [Record("r", 0, 1, {})], index_kind="time_ns")
    with pytest.raises(DataError, match="clock mapping"):
        write_layer(tmp_path / "t", base=base, stream="state", records={"t": {"e0": timed}}, name="t",
                    revision="v1", join=join)  # fmt: skip
    elsewhere = RecordStream("c", [Record("r", 0, 1, {})], clock="camera/frame")
    with pytest.raises(DataError, match="records on camera/frame"):
        write_layer(tmp_path / "c", base=base, stream="state", records={"c": {"e0": elsewhere}}, name="c",
                    revision="v1", join=join)  # fmt: skip
    with pytest.raises(DataError, match="join evidence"):
        write_layer(tmp_path / "j", base=base, stream="state", records={}, name="j", revision="v1", join={})
    with pytest.raises(DataError, match="not an annotated base episode"):
        write_layer(tmp_path / "cov", base=base, stream="state", records={"x": {"e2": []}}, name="cov",
                    revision="v1", join=join, episodes=["e0"])  # fmt: skip


def test_untypable_payloads_fall_back_to_declared_json(base, tmp_path):
    mixed = {"e0": [Record("a", 0, 1, {"value": 3}), Record("b", 1, 2, {"value": "three", "note": None})]}
    spec = write_layer(tmp_path / "j", base=base, stream="state", records={"m": mixed}, name="j", revision="v1",
                       join={"evidence": "ids"})  # fmt: skip
    assert spec["streams"]["m"]["payload"] == {
        "encoding": "columns",
        "columns": {"note": "null", "value": "json"},
        "keys_column": "payload_keys",
    }
    a, b = base.with_layer(tmp_path / "j")[0]["m"].records
    assert a.payload == {"value": 3} and b.payload == {"value": "three", "note": None}
    arrays = {"e0": [Record("a", 0, 1, {"v": np.zeros(2)}), Record("b", 1, 2, {"v": "x"})]}
    with pytest.raises(DataError, match="no single Arrow type and ndarray values do not convert"):
        write_layer(tmp_path / "bad", base=base, stream="state", records={"m": arrays}, name="bad", revision="v1",
                    join={"evidence": "ids"})  # fmt: skip
    assert Layer(tmp_path / "j").streams == ("m",)
    assert json.loads((tmp_path / "j/layer.json").read_text())["base"]["stream"] == "state"


def test_payloads_round_trip_exactly_or_fall_back(base, tmp_path):
    records = {
        "e0": [
            Record("a", 0, 1, {"mask": np.array([True, False]), "flag": np.bool_(True), "v": {"a": 1}}),
            Record("b", 1, 2, {"mask": np.array([False, False]), "flag": np.bool_(False), "v": {"b": 2}}),
        ]
    }
    spec = write_layer(tmp_path / "l", base=base, stream="state", records={"r": records}, name="l", revision="v1",
                       join={"evidence": "ids"})  # fmt: skip
    assert spec["streams"]["r"]["payload"]["columns"] == {"flag": "bool", "mask": "fixed_size_list<item: bool>[2]",
                                                         "v": "json"}  # fmt: skip
    a, b = base.with_layer(tmp_path / "l")[0]["r"].records
    assert a.payload["v"] == {"a": 1} and b.payload["v"] == {"b": 2}  # nested keys kept: that key as JSON text
    assert isinstance(a.payload["mask"], np.ndarray) and a.payload["mask"].dtype == bool and a.payload["flag"] is True


def test_layers_stack_on_a_brcd_selection(base, tmp_path):
    join = {"evidence": "ids"}
    write_layer(tmp_path / "one", base=base, stream="state", records={"x": {"e0": []}}, name="one", revision="v1",
                join=join)  # fmt: skip
    write_layer(tmp_path / "two", base=base, stream="state", records={"y": {"e2": []}}, name="two", revision="v1",
                join=join)  # fmt: skip
    root = base.reader.root
    selected = RobotDataset.open(root, backend="brcd", mapping=root / "mapping.json", episodes=["e2"])
    both = selected.with_layer(tmp_path / "one").with_layer(tmp_path / "two")
    assert {"x", "y"} <= set(both[0].streams)


def test_layers_keep_per_episode_semantics_order_by_start_and_check_renames(base, tmp_path):
    a = RecordStream("n", [Record("late", 2, 3, {}), Record("early", 0, 1, {})], semantics={"producer": "p1", "k": 1})
    b = RecordStream("n", [], semantics={"producer": "p2", "k": 1})
    write_layer(tmp_path / "l", base=base, stream="state", records={"n": {"e0": a, "e1": b}}, name="l",
                revision="v1", join={"evidence": "ids"})  # fmt: skip
    annotated = base.with_layer(tmp_path / "l")
    assert (
        annotated[0]["n"].spec.semantics["producer"] == "p1" and annotated[1]["n"].spec.semantics["producer"] == "p2"
    )
    assert annotated[0]["n"].spec.semantics["k"] == 1
    assert [r.id for r in annotated[0]["n"].records] == ["early", "late"]  # stored by start
    camera = RecordStream("c", [Record("r", 0, 1, {})], clock="camera/frame")
    with pytest.raises(DataError, match="records on camera/frame"):
        write_layer(tmp_path / "r", base=base, stream="state", records={"c": {"e0": camera}}, name="r",
                    revision="v1", join={"evidence": "ids"}, clock_renames={"camera/frame": "other/frame"})  # fmt: skip
    RobotDataset(_Unsorted(), spec={}).convert(tmp_path / "out", streams=["state", "n"])  # verifies


class _Unsorted(_Values):
    def __getitem__(self, e):
        episode = super().__getitem__(e)
        notes = RecordStream("n", [Record("late", 2, 3, {"t": "b"}), Record("early", 0, 1, {"t": "a"})])
        return Episode(episode.id, {**episode.streams, "n": notes})


def test_layers_check_the_base_clock_follow_symlinks_and_keep_absent_metadata(base, tmp_path):
    write_layer(tmp_path / "l", base=base, stream="state", records={"n": {"e0": []}}, name="l", revision="v1",
                join={"evidence": "ids"})  # fmt: skip
    (tmp_path / "link").symlink_to(tmp_path / "l")
    assert "n" in base.with_layer(tmp_path / "link")[0].streams

    class OtherClock(_Values):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            state = episode["state"]
            spec = StreamSpec("state", "state", "float32", (2,), clock="robot/tick")
            return Episode(episode.id, {"state": Stream(spec, len(state), state.__getitem__)})

    with pytest.raises(DataError, match="robot/tick"):
        RobotDataset(OtherClock(), spec={}).with_layer(tmp_path / "l")

    class NoMetadata(_Values):
        episode_metadata = None

    plain = RobotDataset(NoMetadata(), spec={})
    write_layer(tmp_path / "m", base=plain, stream="state", records={"n": {"e0": []}}, name="m", revision="v1",
                join={"evidence": "ids"})  # fmt: skip
    annotated = plain.with_layer(tmp_path / "m")
    assert annotated.reader.episode_metadata() is None
    assert annotated.collection(source="s", revision="1", scan=True).metadata().num_rows == 3


class _Shifted(_Values):
    """The same episodes and lengths, episode e1's state shifted by one step."""

    def __getitem__(self, e):
        episode = super().__getitem__(e)
        if e != 1:
            return episode
        state = episode["state"]
        values = np.roll(np.stack(state[:]), 1, axis=0)
        return Episode(episode.id, {"state": Stream(state.spec, len(state), lambda i: values[i])})


def test_a_shifted_episode_fails_its_fingerprint_when_first_read(tmp_path):
    plain = RobotDataset(_Values(), spec={})
    write_layer(tmp_path / "l", base=plain, stream="state", records={"n": {"e1": [Record("r", 0, 1, {})]}},
                name="l", revision="v1", join={"evidence": "ids"})  # fmt: skip
    shifted = RobotDataset(_Shifted(), spec={}).with_layer(tmp_path / "l")  # lengths equal: opens
    assert "n" in shifted[0].streams
    with pytest.raises(DataError, match="e1: the base episode's content differs"):
        shifted[1]


def test_brcd_fingerprints_see_shifted_values(tmp_path):
    RobotDataset(_Values(), spec={"name": "v"}).convert(tmp_path / "a")
    RobotDataset(_Shifted(), spec={"name": "v"}).convert(tmp_path / "b")
    a = RobotDataset.open(tmp_path / "a", backend="brcd", mapping=tmp_path / "a" / "mapping.json")
    b = RobotDataset.open(tmp_path / "b", backend="brcd", mapping=tmp_path / "b" / "mapping.json")
    write_layer(tmp_path / "l", base=a, stream="state", records={"n": {"e1": []}}, name="l", revision="v1",
                join={"evidence": "ids"})  # fmt: skip
    with pytest.raises(DataError, match="content differs"):
        b.with_layer(tmp_path / "l")[1]


def test_a_layer_written_on_one_lerobot_selection_opens_on_another(tmp_path):
    from builders import lerobot_v3 as _lerobot_v3

    root = _lerobot_v3(tmp_path / "lerobot", lengths=(4, 3, 2), rate=10)
    first = RobotDataset.open(root, episodes=[0, 1])
    write_layer(tmp_path / "l", base=first, stream="index", records={"n": {"1": [Record("r", 0, 3, {"t": "x"})]}},
                name="l", revision="v1", join={"evidence": "ids"})  # fmt: skip
    other = RobotDataset.open(root, episodes=[1, 2]).with_layer(tmp_path / "l")
    assert [r.id for r in other[0]["n"].records] == ["r"] and "n" not in other[1].streams
    layer = json.loads((tmp_path / "l/layer.json").read_text())
    assert "coverage" not in layer and "fingerprint" not in layer["base"]


def test_partially_covered_layers_build_views_from_the_index(base, tmp_path):
    from builders import Counting as _Counting

    write_layer(tmp_path / "l", base=base, stream="state", records={"n": {"e0": [Record("r", 0, 2, {})]}},
                name="l", revision="v1", join={"evidence": "ids"}, episodes=["e0", "e2"])  # fmt: skip
    annotated = base.with_layer(tmp_path / "l")
    counting = _Counting(annotated.reader)
    dataset = RobotDataset(counting, spec={})
    view = dataset.view(anchor="state", offsets={"state": [0]})  # the layer's presence comes from its index
    assert counting.opened == 0 and len(view) == 12
    with pytest.raises(DataError, match="e1/n: no such stream"):  # e1 is not annotated: refused, unopened
        dataset.view(anchor="state", offsets={"state": [0]}, records={"n": False})
    assert counting.opened == 0
    root = base.reader.root
    covered = RobotDataset.open(root, backend="brcd", mapping=root / "mapping.json", episodes=["e0", "e2"])
    counting = _Counting(covered.with_layer(tmp_path / "l").reader)
    view = RobotDataset(counting, spec={}).view(anchor="state", offsets={"state": [0]}, records={"n": False})
    assert counting.opened == 0 and [r.id for r in view[1].records["n"]] == ["r"] and view[6].records["n"] == ()


def test_stream_names_stay_out_of_paths_and_empty_arrays_keep_dtype_and_shape(base, tmp_path):
    records = {"../../escape/x": {"e0": [Record("r", 0, 1, {"empty": np.zeros((0, 3), np.int16)})]}}
    spec = write_layer(tmp_path / "l", base=base, stream="state", records=records, name="l", revision="v1",
                       join={"evidence": "ids"})  # fmt: skip
    assert spec["streams"]["../../escape/x"]["table"] == "records/0000.arrow"
    assert not (tmp_path / "escape").exists()
    (record,) = base.with_layer(tmp_path / "l")[0]["../../escape/x"].records
    assert record.payload["empty"].shape == (0, 3) and record.payload["empty"].dtype == np.int16


def test_scalar_dtypes_batch_readers_and_collection_coverage(base, tmp_path):
    records = {"e0": [Record("a", 0, 1, {"x": np.float32(0.5), "big": np.uint64(2**63)})]}
    write_layer(tmp_path / "l", base=base, stream="state", records={"n": records}, name="l", revision="v1",
                join={"evidence": "ids"}, episodes=["e0"])  # fmt: skip
    annotated = base.with_layer(tmp_path / "l")
    (record,) = annotated[0]["n"].records
    assert record.payload["x"].dtype == np.float32 and record.payload["big"] == np.uint64(2**63)

    class Batched(_Values):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            state = episode["state"]
            return Episode(
                episode.id, episode.streams, batch_reader=lambda r: {k: state.read_many(v) for k, v in r.items()}
            )

    plain = RobotDataset(Batched(), spec={})
    write_layer(tmp_path / "b", base=plain, stream="state", records={"n": records}, name="b", revision="v1",
                join={"evidence": "ids"}, episodes=["e0"])  # fmt: skip
    episode = plain.with_layer(tmp_path / "b")[0]
    batch = episode.read_many({"n": [0], "state": [1]})
    assert batch["n"][0].id == "a" and batch["state"].shape == (1, 2)

    collection = annotated.collection(source="s", revision="1").dataset()
    with pytest.raises(DataError, match="no such stream"):  # coverage survives the collection
        collection.view(anchor="state", offsets={"state": [0]}, records={"n": False})


def test_nan_payloads_round_trip(base, tmp_path):
    records = {"e0": [Record("a", 0, 1, {"x": np.float32("nan"), "y": float("nan"), "z": np.array([np.nan, 1.0])})]}
    write_layer(tmp_path / "l", base=base, stream="state", records={"n": records}, name="l", revision="v1",
                join={"evidence": "ids"}, episodes=["e0"])  # fmt: skip
    (record,) = base.with_layer(tmp_path / "l")[0]["n"].records
    assert np.isnan(record.payload["x"]) and record.payload["x"].dtype == np.float32 and np.isnan(record.payload["y"])

    class WithNan(_Values):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            return Episode(episode.id, {**episode.streams, "n": RecordStream("n", records["e0"])})

    assert RobotDataset(WithNan(), spec={}).convert(tmp_path / "c", streams=["state", "n"])["verification"]


def test_brcd_fingerprints_include_dtype(tmp_path):
    from epishelf.brcd import BRCDReader

    class Ints(_Values):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            state = episode["state"]
            values = np.stack(state[:]).view(np.int32)  # the same bytes, other values
            spec = StreamSpec("state", "state", "int32", (2,))
            return Episode(episode.id, {"state": Stream(spec, len(state), lambda i: values[i])})

    RobotDataset(_Values(), spec={}).convert(tmp_path / "f")
    RobotDataset(Ints(), spec={}).convert(tmp_path / "i")
    f = BRCDReader(tmp_path / "f", mapping=tmp_path / "f" / "mapping.json")
    i = BRCDReader(tmp_path / "i", mapping=tmp_path / "i" / "mapping.json")
    assert f.episode_fingerprint(0) != i.episode_fingerprint(0)


def test_a_collection_of_a_plain_reader_takes_a_layer(tmp_path):
    # Collection.from_dataset takes any sequence of episodes; fingerprinting its members must not need a RobotDataset.
    from epishelf import Collection

    rows = [{"id": f"e{e}"} for e in range(3)]
    selected = Collection.from_dataset(_Values(), source="values", revision="1", metadata=rows).dataset()
    write_layer(tmp_path / "l", base=selected, stream="state", records={"x": {"e0": [Record("r", 0, 2, {})]}},
                name="l", revision="v1", join={"evidence": "identity"})  # fmt: skip
    assert [r.id for r in selected.with_layer(tmp_path / "l")[0]["x"].records] == ["r"]


def _rewrite(path, column, values):
    with pa.OSFile(str(path)) as source:  # read into memory: the file is rewritten below
        table = pa.ipc.open_stream(source).read_all()
    table = table.set_column(
        table.column_names.index(column), column, pa.array(values, table.schema.field(column).type)
    )
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)


@pytest.mark.parametrize(
    "table, column, values",
    [
        ("episodes.arrow", "length", [5, 3, None]),
        ("episodes.arrow", "base_episode_id", ["e0", "e1", None]),  # not an episode named "None"
        ("records/0000.arrow", "start", [None, 2]),  # a NaN start passed the bounds check
        ("records/0000.arrow", "base_episode_id", ["e0", None]),
    ],
)
def test_a_damaged_layer_with_null_cells_does_not_open(base, tmp_path, table, column, values):
    write_layer(tmp_path / "l", base=base, stream="state", records={"subgoals": _subgoals()}, name="l",
                revision="v1", join={"evidence": "test"})  # fmt: skip
    _rewrite(tmp_path / "l" / table, column, values)
    with pytest.raises(DataError, match=f"null cells in {column}"):
        Layer(tmp_path / "l")


def test_record_owners_are_string_ids(base, tmp_path):
    write_layer(tmp_path / "l", base=base, stream="state", records={"subgoals": _subgoals()}, name="l",
                revision="v1", join={"evidence": "test"})  # fmt: skip
    path = tmp_path / "l" / "records" / "0000.arrow"
    with pa.OSFile(str(path)) as source:  # read into memory: the file is rewritten below
        table = pa.ipc.open_stream(source).read_all()
    table = table.set_column(0, "base_episode_id", pa.array([0, 0], pa.int64()))  # not the episode "0"
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    with pytest.raises(DataError, match="not a string column"):
        Layer(tmp_path / "l")

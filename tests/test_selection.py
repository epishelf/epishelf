import numpy as np
import pytest

from epishelf import (
    DataError,
    Episode,
    Record,
    RecordStream,
    RobotDataset,
    Stream,
    StreamSpec,
    TimeIndex,
)


def make_dataset():
    reads = []

    def read_many(indices):
        assert indices.dtype == np.int64  # read_many gets checked int64 arrays
        reads.append(indices.tolist())
        return [np.asarray([i]) for i in indices]

    stream = Stream(
        StreamSpec("x", "state", "int64", (1,)),
        3,
        lambda i: pytest.fail("Must batch reads"),
        read_many=read_many,
        time_index=TimeIndex(np.asarray([0, 10, 20]), "c"),
    )
    return RobotDataset([Episode("e", {"x": stream})], spec={}), reads


@pytest.mark.parametrize("timed", [False, True])
def test_select_does_not_read_payload_and_preserves_results(timed):
    ds, reads = make_dataset()
    view = (
        ds.time_view(anchor="x", offsets_ns={"x": [-10, 0, 10]}, boundary="pad")
        if timed
        else ds.view(anchor="x", offsets={"x": [-1, 0, 1]}, boundary="pad")
    )
    selections = view.select_many([2, 0, 2])
    assert not reads
    assert dict(selections[0].source_indices) == {"x": (1, 2, None)}
    batch = view.read_many(selections)
    assert reads == [[0, 1, 2]]
    assert batch[0].values["x"][2] is None
    for sample, i in zip(batch, [2, 0, 2]):
        expected = view[i]
        assert sample.source_indices == expected.source_indices
        assert sample.anchor_time_ns == expected.anchor_time_ns
        np.testing.assert_array_equal(sample.masks["x"], expected.masks["x"])
        for actual, reference in zip(sample.values["x"], expected.values["x"]):
            np.testing.assert_array_equal(actual, reference)
    batch[0].values["x"][0][0] = -9
    assert batch[2].values["x"][0][0] == 1
    assert view.read_many([]) == []


def test_foreign_view_and_changed_episode_rejected_before_decode():
    ds, reads = make_dataset()
    view = ds.view(anchor="x", offsets={"x": [0]})
    other = ds.view(anchor="x", offsets={"x": [0]})
    selection = view.select(0)
    with pytest.raises(DataError, match="another view"):
        view.read_many([selection, other.select(0)])
    assert not reads
    ds.reader[0].id = "replaced"
    with pytest.raises(DataError, match="identity changed"):
        view.read(selection)
    assert not reads


def test_causal_record_failure_precedes_media_reads():
    ds, reads = make_dataset()
    ds.reader[0].streams["labels"] = RecordStream("labels", [Record("r", 0, 3, {"text": "pick"})])
    view = ds.view(anchor="x", offsets={"x": [0]}, records={"labels": True})
    with pytest.raises(DataError, match="unknown"):
        view[0]
    assert not reads
    hindsight = ds.view(anchor="x", offsets={"x": [0]}, records={"labels": False})
    selection = hindsight.select(0)
    assert not reads
    assert hindsight.read(selection).records["labels"][0].id == "r"

import numpy as np
import pytest

from epishelf import (
    Alignment,
    ClockMap,
    DataError,
    Episode,
    RobotDataset,
    Stream,
    StreamSpec,
    TimeIndex,
)


def dataset(camera_clock="robot"):
    actions = Stream(
        StreamSpec("action", "action", "int64"),
        3,
        lambda i: np.asarray(i),
        time_index=TimeIndex(np.asarray([0, 100, 200]), "robot"),
    )
    camera = Stream(
        StreamSpec("camera", "image", "int64"),
        4,
        lambda i: np.asarray(i + 10),
        time_index=TimeIndex(np.asarray([0, 60, 120, 180]), camera_clock),
    )
    return RobotDataset([Episode("one", {"action": actions, "camera": camera})], spec={})


def test_time_nearest_causal_and_padding():
    ds = dataset()
    view = ds.time_view(
        anchor="action",
        offsets_ns={"camera": [0]},
        alignment={"camera": Alignment("nearest", 50, True)},
        boundary="pad",
    )
    assert view[1].source_indices["camera"] == (1,)
    assert view[1].anchor_time_ns == 100
    future = ds.time_view(
        anchor="action",
        offsets_ns={"camera": [0]},
        alignment={"camera": Alignment("nearest", 50)},
        boundary="pad",
    )
    assert future[1].source_indices["camera"] == (2,)
    exact = ds.time_view(anchor="action", offsets_ns={"camera": [0]}, boundary="pad")
    assert exact[1].values["camera"] == [None]
    dropped = ds.time_view(anchor="action", offsets_ns={"camera": [0]})
    assert len(dropped) == 1


def test_clock_mapping_required():
    ds = dataset("camera")
    with pytest.raises(DataError, match="No clock mapping"):
        ds.time_view(anchor="action", offsets_ns={"camera": [0]})
    mapped = ds.time_view(
        anchor="action",
        offsets_ns={"camera": [0]},
        clock_maps=[ClockMap("camera", "robot", offset_ns=100)],
    )
    assert len(mapped) == 1
    assert mapped[0].anchor == 1 and mapped[0].source_indices["camera"] == (0,)


def test_time_precision_and_order():
    with pytest.raises(DataError):
        TimeIndex(np.asarray([0, 0]), "c")
    with pytest.raises(DataError):
        TimeIndex(np.asarray([0.0, 1.0]), "c")
    with pytest.raises(DataError, match="precision"):
        ClockMap("a", "b", denominator=2).apply(TimeIndex(np.asarray([1]), "a"))
    index = TimeIndex(np.asarray([2**60, 2**60 + 1]), "c")
    from epishelf.time import select_times

    assert select_times(index, [2**60 + 1], 2**60 + 1, Alignment()) == (1,)


def test_ordinal_sources_have_no_fabricated_time():
    stream = Stream(StreamSpec("x", "state", "int64"), 2, lambda i: i)
    ds = RobotDataset([Episode("e", {"x": stream})], spec={})
    with pytest.raises(DataError, match="unavailable"):
        ds.time_view(anchor="x", offsets_ns={"x": [0]})


def test_time_batch_preserves_alignment_padding_and_duplicates():
    ds = dataset()
    view = ds.time_view(
        anchor="action",
        offsets_ns={"action": [-100, 0, 100], "camera": [0]},
        alignment={"camera": Alignment("previous", 50)},
        boundary="pad",
    )
    batch = view.__getitems__([2, 0, 1, 2])
    for actual, index in zip(batch, [2, 0, 1, 2]):
        expected = view[index]
        assert actual.anchor_time_ns == expected.anchor_time_ns
        assert actual.source_indices == expected.source_indices
        for key in actual.values:
            np.testing.assert_array_equal(actual.masks[key], expected.masks[key])
            for value, reference in zip(actual.values[key], expected.values[key]):
                np.testing.assert_array_equal(value, reference)
    batch[0].values["action"][1][...] = -1
    assert batch[3].values["action"][1] == 2
    assert view.__getitems__([]) == []

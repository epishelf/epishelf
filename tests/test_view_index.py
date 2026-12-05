import numpy as np
import pytest
from builders import Counting

from epishelf import DataError, Episode, RobotDataset, Stream, StreamSpec


class _Values:
    """Episodes of a 2-D state and action with different lengths (one empty), numbered so windows are checkable."""

    lengths = (5, 1, 0, 7)

    def __len__(self):
        return len(self.lengths)

    def episode_metadata(self):
        return [{"id": f"e{e}"} for e in range(len(self))]

    def __getitem__(self, e):
        n = self.lengths[e]
        values = (100 * e + np.arange(n * 2, dtype=np.float32)).reshape(n, 2)

        def stream(name, kind):
            spec = StreamSpec(name, kind, "float32", (2,))
            return Stream(spec, n, lambda i: values[i], lambda idx: values[idx])

        return Episode(f"e{e}", {"state": stream("state", "state"), "action": stream("action", "action")})


class _NoIndex(Counting):
    stream_index = None  # as a reader without an index: the view opens every episode


@pytest.fixture
def brcd(tmp_path):
    RobotDataset(_Values(), spec={"name": "values"}).convert(tmp_path / "brcd")
    return RobotDataset.open(tmp_path / "brcd", backend="brcd", mapping=tmp_path / "brcd" / "mapping.json")


OFFSETS = {"action": range(-1, 3), "state": [-2, 0]}


@pytest.mark.parametrize("boundary", ["drop", "pad", "clamp"])
def test_views_build_from_the_index_and_equal_opened_episodes(brcd, boundary):
    counting = Counting(brcd.reader)
    indexed = RobotDataset(counting, spec={}).view(anchor="action", offsets=OFFSETS, boundary=boundary)
    assert counting.opened == 0  # construction read the episodes table only
    opened = _NoIndex(brcd.reader)
    eager = RobotDataset(opened, spec={}).view(anchor="action", offsets=OFFSETS, boundary=boundary)
    assert opened.opened == len(brcd)
    assert len(indexed) == len(eager) and indexed.ranges == eager.ranges
    order = list(range(len(eager))) + [len(eager) - 1, 0]
    for a, b in zip(indexed.__getitems__(order), eager.__getitems__(order)):
        assert (a.episode_id, a.anchor, a.source_indices) == (b.episode_id, b.anchor, b.source_indices)
        for key in OFFSETS:
            assert a.masks[key].tolist() == b.masks[key].tolist()
            for x, y in zip(a.values[key], b.values[key]):
                assert (x is None and y is None) or np.array_equal(x, y)


def test_clamped_windows_read_contiguous_step_runs(brcd, monkeypatch):
    from epishelf.brcd import BRCDReader

    view = brcd.view(anchor="action", offsets={"action": range(4)}, boundary="clamp")
    last = int(view.counts[-1]) - 1  # episode e3's last step: the chunk repeats it
    monkeypatch.setattr(BRCDReader, "_take", lambda *a: pytest.fail("a clamped window should be one table slice"))
    sample = view[last]
    assert sample.source_indices["action"] == (6, 6, 6, 6) and sample.masks["action"].tolist() == [True] + [False] * 3
    np.testing.assert_array_equal(np.stack(sample.values["action"]), np.tile([312.0, 313.0], (4, 1)))


def test_an_index_that_disagrees_with_an_episode_fails_on_read(brcd):
    class Lying(Counting):
        def stream_index(self, names):
            index = self.reader.stream_index(names)
            for entry in index.values():
                entry["lengths"] = entry["lengths"] + 1
            return index

    view = RobotDataset(Lying(brcd.reader), spec={}).view(anchor="action", offsets={"action": [0]})
    with pytest.raises(DataError, match="index disagrees"):
        view[0]


def test_clamp_into_an_empty_stream_is_refused_from_the_index(tmp_path):
    class Uneven(_Values):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            empty = Stream(StreamSpec("other", "state", "float32", (2,)), 0, lambda i: None)
            return Episode(episode.id, {**episode.streams, "other": empty}) if e == 0 else episode

    with pytest.raises(DataError, match="no step to clamp to"):
        RobotDataset(Uneven(), spec={}).view(anchor="action", offsets={"other": [0]}, boundary="clamp")


def test_lerobot_and_collection_views_open_no_episode(tmp_path):
    from builders import lerobot_v3 as _lerobot_v3

    root = _lerobot_v3(tmp_path / "lerobot", lengths=(4, 3), rate=10)
    dataset = RobotDataset.open(root)
    counting = Counting(dataset.reader)
    opened = RobotDataset(counting, spec={})
    view = opened.view(
        anchor="cam", offsets={"cam": [0], "index": [0, 1]}, boundary="clamp", records={"annotation.tasks": False}
    )
    assert counting.opened == 0 and len(view) == 7
    sample = view[3]
    assert sample.source_indices["index"] == (3, 3) and sample.records["annotation.tasks"][0].payload == {
        "tasks": ["t"]
    }
    assert counting.opened == 1  # the read opened its episode
    collection = opened.collection(source="fixture", revision="1")
    counting.opened = 0
    view = collection.dataset().view(anchor="index", offsets={"index": range(3)}, boundary="drop")
    assert counting.opened == 0 and len(view) == 2 + 1


def test_checked_brcd_value_windows_read_without_opening_episodes(brcd):
    counting = Counting(brcd.reader)
    view = RobotDataset(counting, spec={}).view(anchor="action", offsets={"action": range(3)}, boundary="clamp")
    first = view.__getitems__(list(range(len(view))))  # opens and checks each episode once
    opened = counting.opened
    again = view.__getitems__(list(range(len(view)))[::-1])
    assert counting.opened == opened  # checked episodes: one flat read, no episode opened
    for a, b in zip(first, again[::-1]):
        assert a.episode_id == b.episode_id and all(
            np.array_equal(x, y) for x, y in zip(a.values["action"], b.values["action"])
        )
    window = again[0].values["action"]
    window[0][0] = -1  # each sample owns its arrays, duplicates included
    assert window[1][0] != -1


def test_flat_reads_keep_identity_and_stream_length_checks(brcd):
    view = brcd.view(anchor="action", offsets={"action": range(3)}, boundary="clamp")
    view.__getitems__(list(range(len(view))))  # every episode checked
    selections = view.select_many([0, len(view) - 1])
    brcd.reader.ids[0] = "renamed"  # the reader's episode order changed after selection
    with pytest.raises(DataError, match="identity changed"):
        view.read_many(selections)

    class ShortIndex(Counting):  # the anchor's lengths are right, another stream's are not
        def stream_index(self, names):
            index = self.reader.stream_index(names)
            index["state"] = {**index["state"], "lengths": index["state"]["lengths"] + 1}
            return index

    reader = RobotDataset.open(brcd.reader.root, backend="brcd", mapping=brcd.reader.mapping).reader
    view = RobotDataset(ShortIndex(reader), spec={}).view(
        anchor="action", offsets={"action": [0], "state": [0, 1]}, boundary="clamp"
    )
    with pytest.raises(DataError, match="index disagrees"):
        view[0]

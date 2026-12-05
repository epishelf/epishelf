import numpy as np
import pytest

from epishelf import DataError, Episode, RobotDataset, Stream, StreamSpec


class _Reader:
    def __init__(self, lengths, opened):
        self.lengths, self.opened = lengths, opened

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, e):
        self.opened.append(e)
        n = self.lengths[e]
        ragged = Stream(StreamSpec("x", "state", "float32"), n, lambda i, e=e: np.zeros(e * 10 + i))
        fixed = Stream(StreamSpec("y", "state", "int64", (1,)), n, lambda i, e=e: np.asarray([e * 10 + i]))
        return Episode(str(e), {"x": ragged, "y": fixed})


def test_flat_view_groups_reads_per_episode_and_keeps_order():
    opened = []
    dataset = RobotDataset(_Reader([2, 0, 3], opened), spec={})
    np.testing.assert_array_equal(dataset.stream_lengths("y"), [2, 0, 3])  # no length index: episodes opened
    y = dataset.flat("y", max_episodes=1)
    opened.clear()
    np.testing.assert_array_equal(y[[4, 0, 2, 1]], [[22], [0], [20], [1]])
    assert opened == [0, 2]  # one episode built per group, not per index
    np.testing.assert_array_equal(y[:], [[0], [1], [20], [21], [22]])  # a run: located without a search per index
    np.testing.assert_array_equal(y[1:4], [[1], [20], [21]])
    np.testing.assert_array_equal(y[::2], [[0], [20], [22]])
    assert len(y[4:1]) == 0
    assert y[np.array(4)].shape == (1,) and y[np.array(4)][0] == 22  # a 0-d index array: one sample
    episode, local = y.locate([0, 2, 4])
    np.testing.assert_array_equal(episode, [0, 2, 2]) and np.testing.assert_array_equal(local, [0, 0, 2])
    x = dataset.flat("x", lengths=[2, 0, 3])
    assert [len(v) for v in x[[3, 1]]] == [21, 1]  # samples of different shapes stay a list


def test_flat_view_checks_the_length_index():
    dataset = RobotDataset(_Reader([2, 3], []), spec={})
    with pytest.raises(DataError, match="one nonnegative length"):
        dataset.flat("y", lengths=[2])
    with pytest.raises(DataError, match="length differs"):
        dataset.flat("y", lengths=[3, 2])[0]

"""Resource invariants of reading, asserted by counting (files, footers, decoders, episodes), never by timing."""

import io
import pickle
import zipfile

import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
from builders import Counting, lerobot_v3

from epishelf import RobotDataset


@pytest.fixture
def opened(monkeypatch):
    """Paths of Parquet files opened (footer or row group) through PyArrow, in order."""
    paths, real, read_table = [], pq.ParquetFile, pq.read_table

    class Spy(real):
        def __init__(self, source, *args, **kwargs):
            paths.append(str(source))
            super().__init__(source, *args, **kwargs)

    def spy_read_table(source, *args, **kwargs):
        paths.append(str(source))
        return read_table(source, *args, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", Spy)
    monkeypatch.setattr(pq, "read_table", spy_read_table)
    return paths


@pytest.fixture
def decoders(monkeypatch):
    """(media, pixel format, size) of every decoder created."""
    from epishelf.media import reader

    created, real = [], reader.Decoder

    def counting(*args, **kwargs):
        created.append(args[:1])
        return real(*args, **kwargs)

    monkeypatch.setattr(reader, "Decoder", counting)
    return created


def test_opening_and_indexing_read_metadata_only(tmp_path, opened, decoders):
    root = lerobot_v3(tmp_path / "d", lengths=(3, 2, 4), rate=10)
    dataset = RobotDataset(Counting(RobotDataset.open(root).reader), spec={})
    view = dataset.view(anchor="index", offsets={"index": [0, 1], "cam": [0]})
    assert len(view) == 6 and dataset.reader.opened == 0
    assert all("/meta/" in path for path in opened) and not decoders


def test_a_batch_reads_each_file_footer_once_and_repeats_from_cache(tmp_path, opened, decoders):
    root = lerobot_v3(tmp_path / "d", lengths=(3, 2, 4), rate=10)
    view = RobotDataset.open(root).view(anchor="index", offsets={"index": [0], "cam": [0]})
    opened.clear()
    first = view.__getitems__(list(range(len(view))))
    data = [p for p in opened if "/data/" in p]
    columns = {"index", "timestamp", "episode_index"}  # values, video times, the episode's row-offset check
    assert len(data) <= 1 + len(columns)  # one footer, then one read per column's row group
    assert len(decoders) == 1  # one shared v3 video, one decoder for the whole batch
    opened.clear()
    again = view.__getitems__(list(range(len(view))))
    assert not opened and len(decoders) == 1
    for a, b in zip(first, again):
        np.testing.assert_array_equal(a.values["cam"], b.values["cam"])


def test_a_batch_opens_each_episode_once(tmp_path):
    root = lerobot_v3(tmp_path / "d", lengths=(3, 2, 4), rate=10)
    counting = Counting(RobotDataset.open(root).reader)
    view = RobotDataset(counting, spec={}).view(anchor="index", offsets={"index": [0, 1]})
    view.__getitems__(list(range(len(view))))
    assert counting.opened == 3


def test_robotwin_buffers_stay_in_their_process(tmp_path):
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file["joint_action/vector"] = np.arange(6.0).reshape(3, 2)
    path = tmp_path / "task/config.zip"
    path.parent.mkdir()
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("config/data/episode0.hdf5", buffer.getvalue())
    reader = RobotDataset.open(path, backend="robotwin").reader
    expected = reader[0]["joint_action/vector"][2]
    assert reader.cached_bytes is not None
    copy = pickle.loads(pickle.dumps(reader))
    assert copy.cached_bytes is None and copy.cached_name is None  # the decompressed episode is not shipped
    np.testing.assert_array_equal(copy[0]["joint_action/vector"][2], expected)


def test_parquet_footers_are_bounded_and_not_pickled(tmp_path):
    import pyarrow as pa

    from epishelf.lerobot import ParquetReader

    reader = ParquetReader(max_footers=2)
    for i in range(3):
        pq.write_table(pa.table({"x": [i, i + 1]}), tmp_path / f"{i}.parquet")
        assert reader.values(tmp_path / f"{i}.parquet", [1], "x") == [i + 1]
    assert list(reader._tables) == [str(tmp_path / "1.parquet"), str(tmp_path / "2.parquet")]
    assert not pickle.loads(pickle.dumps(reader))._tables

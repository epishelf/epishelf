import numpy as np
import pyarrow as pa
import pytest

from epishelf import DataError, RobotDataset
from epishelf.brcd import BRCDReader


def dataset(tmp_path, column, *, batch_rows=64, shape=None):
    def write(name, table):
        with pa.OSFile(str(tmp_path / name), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table, max_chunksize=batch_rows)

    write("episodes.arrow", pa.table({"id": ["a"], "start": [0], "length": [len(column)]}))
    write("steps.arrow", pa.table({"x": column}))
    stream = {"kind": "state", "column": "x"}
    if shape is not None:
        stream["shape"] = shape
    mapping = {
        "schema": "epishelf/brcd-mapping@1",
        "episodes": {"table": "episodes.arrow", "id": "id"},
        "steps": {"table": "steps.arrow", "start": "start", "length": "length"},
        "streams": {"x": stream},
    }
    return RobotDataset.open(tmp_path, backend="brcd", mapping=mapping)


@pytest.mark.parametrize("batch_rows", [3, 64])
def test_strided_numeric_windows_bound_the_covering_slice(tmp_path, monkeypatch, batch_rows):
    expected = np.arange(64 * 6, dtype=np.float32).reshape(64, 2, 3)
    column = pa.FixedSizeListArray.from_arrays(pa.array(expected.ravel()), 6)
    ds = dataset(tmp_path, column, batch_rows=batch_rows, shape=[2, 3])
    runs = []
    original = BRCDReader._step_run

    def run(reader, name, first, n):
        runs.append((first, n))
        return original(reader, name, first, n)

    def forbidden(*args):
        pytest.fail("dense numeric windows must not use Arrow take")

    monkeypatch.setattr(BRCDReader, "_step_run", run)
    monkeypatch.setattr(BRCDReader, "_take", forbidden)
    for rows in ([0, 2, 4, 6, 8], [8, 2, 6, 2], [63], [63, 61, 59]):
        np.testing.assert_array_equal(ds.flat("x")[rows], expected[rows])
        assert runs[-1] == (min(rows), max(rows) - min(rows) + 1)
        assert runs[-1][1] <= 4 * len(rows)


def test_sparse_windows_do_not_materialize_the_gap(tmp_path, monkeypatch):
    ds = dataset(tmp_path, pa.array(np.arange(1024, dtype=np.float32)))

    def forbidden(*args):
        pytest.fail("sparse reads must not slice the entire gap")

    monkeypatch.setattr(BRCDReader, "_step_run", forbidden)
    np.testing.assert_array_equal(ds.flat("x")[[0, 1023]], [0, 1023])


@pytest.mark.parametrize(
    "column,shape",
    [
        (pa.array([1, None, 3, 4]), None),
        (pa.array([[1, 2], [None, 0], [3, 4], [5, 6]], pa.list_(pa.int64(), 2)), [2]),
        (pa.array([[1, 2], [99], [3, 4], [5, 6]]), [2]),
    ],
)
def test_unrequested_null_or_ragged_gap_does_not_change_selection(tmp_path, column, shape):
    ds = dataset(tmp_path, column, shape=shape)
    np.testing.assert_array_equal(ds.flat("x")[[0, 2]], [column[i].as_py() for i in [0, 2]])
    with pytest.raises(DataError):
        ds.flat("x")[[0, 1, 2]]


def test_unrequested_cast_overflow_does_not_fail_a_read(tmp_path):
    ds = dataset(tmp_path, pa.array([1.0, 1e100, 3.0, 4.0]))
    ds.reader.streams["x"]["dtype"] = "float32"
    with np.errstate(over="raise"):
        values = ds.flat("x")[[0, 2]]
    assert values.dtype == np.float32
    np.testing.assert_array_equal(values, [1, 3])


def test_mapped_tables_are_advised_for_random_access(tmp_path, monkeypatch):
    from epishelf import brcd

    advised = []
    monkeypatch.setattr(brcd, "_advise_random", advised.append)
    ds = dataset(tmp_path, pa.array(np.arange(16, dtype=np.float32)))
    assert len(advised) == 2  # episodes and steps tables
    np.testing.assert_array_equal(ds.flat("x")[[3, 5]], [3, 5])


def test_long_runs_ask_for_their_byte_range_and_windows_do_not(tmp_path, monkeypatch):
    from epishelf import brcd

    if brcd._LIBC is None:
        pytest.skip("no madvise on this platform")
    asked = []
    monkeypatch.setattr(brcd, "_willneed", lambda address, size: asked.append((address, size)))
    monkeypatch.setattr(brcd, "_PREFETCH_BYTES", 600)
    expected = np.arange(64 * 6, dtype=np.float32).reshape(64, 6)
    column = pa.FixedSizeListArray.from_arrays(pa.array(expected.ravel()), 6)
    ds = dataset(tmp_path, column, shape=[6])
    run = ds.reader.step_table.column("x").slice(10, 30).chunk(0).flatten()  # the run's mapped values
    start = run.buffers()[1].address + run.offset * 4
    np.testing.assert_array_equal(ds.reader._step_run("x", 10, 30), expected[10:40])  # 720 bytes: asked for
    assert asked == [(start, 30 * 6 * 4)]
    np.testing.assert_array_equal(ds.reader._step_run("x", 10, 5), expected[10:15])  # 120 bytes: not
    assert len(asked) == 1

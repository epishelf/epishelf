import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from epishelf import DataError
from epishelf.lerobot import ParquetReader


def test_parquet_batch_row_groups_duplicates_and_bounds(tmp_path):
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"x": np.arange(11)}), path, row_group_size=3)
    reader = ParquetReader(max_cache_bytes=16)
    assert reader.values(path, [10, 0, 4, 4, 8], "x") == [10, 0, 4, 4, 8]
    assert reader.store.cache_bytes <= 16
    assert reader.values(path, [], "x") == []
    with pytest.raises(IndexError):
        reader.values(path, [11], "x")
    with pytest.raises(DataError):
        reader.values(path, [-1], "x")


@pytest.mark.parametrize("shared", [False, True])
def test_parquet_cache_scope_across_files(tmp_path, monkeypatch, shared):
    from epishelf.columnar import ParquetTable

    paths = [tmp_path / f"{i}.parquet" for i in range(2)]
    for i, path in enumerate(paths):
        pq.write_table(pa.table({"x": np.arange(2) + i * 10, "unused": ["a", "b"]}), path)
    calls = []
    original = pq.ParquetFile.read_row_group

    def read(file, group, columns=None, **kwargs):
        calls.append(columns)
        return original(file, group, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", read)
    reader = ParquetReader(max_cache_bytes=24)
    tables = [ParquetTable(path, max_cache_bytes=24) for path in paths]
    for i in (0, 1, 0):
        values = (
            reader.values(paths[i], [1, 0, 1], "x") if shared else tables[i].column("x").take([1, 0, 1]).to_pylist()
        )
        assert values == [10 * i + 1, 10 * i, 10 * i + 1]
    assert calls == [["x"]] * (3 if shared else 2)


def test_parquet_reader_pickle_discards_payload_cache(tmp_path):
    import pickle

    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"x": [[1, 2], None, [3]]}), path, row_group_size=2)
    reader = ParquetReader()
    assert reader.values(path, [2, 1, 0, 2], "x") == [[3], None, [1, 2], [3]]
    restored = pickle.loads(pickle.dumps(reader))
    assert not restored.store.cache
    assert restored.values(path, [2, 1, 0, 2], "x") == [[3], None, [1, 2], [3]]
    with pytest.raises(DataError, match="absent column"):
        restored.values(path, [0], "missing")

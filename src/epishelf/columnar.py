"""Lazy Parquet columns with the small Arrow-table interface used by BRCD."""

from __future__ import annotations

import os
from collections.abc import Hashable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .resources import manager, owner_for

if TYPE_CHECKING:
    from collections import OrderedDict

    import numpy.typing as npt
    from typing_extensions import TypeIs

    from ._typing import Int64Array, PathLike, Payload


def is_list(arrow_type: pa.DataType) -> TypeIs[pa.ListType | pa.LargeListType | pa.FixedSizeListType]:
    """A list, large list or fixed-size list type."""
    return (
        pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type) or pa.types.is_fixed_size_list(arrow_type)
    )


def leaf(arrow_type: pa.DataType) -> pa.DataType:
    """The value type under every list level."""
    while is_list(arrow_type):
        arrow_type = arrow_type.value_type
    return arrow_type


def numpy_dtype(arrow_type: pa.DataType) -> np.dtype:
    """The NumPy dtype Arrow converts values of this type to."""
    return pa.array([], arrow_type).to_numpy(zero_copy_only=False).dtype


def concatenate(parts: Sequence[pa.Array], arrow_type: pa.DataType) -> pa.Array:
    if not parts:
        return pa.array([], arrow_type)
    return parts[0] if len(parts) == 1 else pa.concat_arrays(parts)


def take_chunks(
    column: pa.ChunkedArray | _Column, bounds: npt.NDArray[np.integer] | Sequence[np.integer], rows: Int64Array
) -> tuple[pa.Array, Int64Array]:
    """Gather only touched chunks, returning their values and original request positions."""
    chunks = np.searchsorted(bounds, rows, side="right") - 1
    order = np.argsort(chunks, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(chunks[order])) + 1) if len(order) else []
    parts = [column.chunk(int(chunks[g[0]])).take(pa.array(rows[g] - bounds[chunks[g[0]]])) for g in groups]
    return concatenate(parts, column.type), order


class ParquetCache:
    """Reader-owned Arrow buffers under local and process-wide retention ceilings."""

    def __init__(self, max_cache_bytes: int = 64 << 20) -> None:
        if max_cache_bytes < 0:
            raise ValueError("Invalid Arrow cache limit")
        self.max_cache_bytes = max_cache_bytes
        self._owner = owner_for(self)

    @property
    def cache(self) -> OrderedDict[Hashable, pa.Array]:
        return manager().pools["arrow_bytes"].values(self._owner)

    @property
    def cache_bytes(self) -> int:
        return sum(array.get_total_buffer_size() for array in self.cache.values())

    def __getstate__(self) -> dict[str, int]:
        return {"max_cache_bytes": self.max_cache_bytes}

    def __setstate__(self, state: dict[str, int]) -> None:
        self.__init__(**state)

    def close(self) -> None:
        manager().retire(self._owner)
        self._owner = owner_for(self)

    def chunk(self, path: PathLike, name: str, group: int) -> pa.Array:
        def load() -> pa.Array:
            with pq.ParquetFile(path) as file:
                values = file.read_row_group(group, columns=[name], use_threads=False).column(name)
            return concatenate(values.chunks, values.type)

        return manager().cached(
            "arrow_bytes",
            self._owner,
            (os.path.abspath(path), name, group),
            load,
            self.max_cache_bytes,
        )


class ParquetTable:
    """Footer and lazy columns; default to a per-table cache, or share an explicit cache.

    One oversized row-group column may be read but is not cached. File handles
    are scoped to footer reads/cache misses and never cross a fork or pickle.
    """

    def __init__(
        self,
        path: PathLike,
        max_cache_bytes: int = 64 << 20,
        *,
        cache: ParquetCache | None = None,
        max_footers: int = 256,
    ) -> None:
        self.path = path
        self.store = cache if cache is not None else ParquetCache(max_cache_bytes)
        self.max_footers = max_footers

        def load() -> tuple[pa.Schema, tuple[np.integer, ...]]:
            with pq.ParquetFile(path) as file:
                bounds = tuple(
                    np.cumsum([0] + [file.metadata.row_group(i).num_rows for i in range(file.num_row_groups)])
                )
                return file.schema_arrow, bounds

        self.schema, self.bounds = manager().cached(
            "parquet_footers", self.store._owner, os.path.abspath(path), load, max_footers
        )
        self.column_names = self.schema.names

    def __getstate__(self) -> dict[str, Any]:
        return {"path": self.path, "cache": self.store, "max_footers": self.max_footers}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(**state)

    def __len__(self) -> int:
        return int(self.bounds[-1])

    def column(self, name: str) -> _Column:
        return _Column(self, name)

    def chunk(self, name: str, group: int) -> pa.Array:
        return self.store.chunk(self.path, name, group)


class _Column:
    def __init__(self, table: ParquetTable, name: str) -> None:
        self.table, self.name = table, name
        self.type = table.schema.field(name).type

    def chunk(self, group: int) -> pa.Array:
        return self.table.chunk(self.name, group)

    def __getitem__(self, row: int) -> pa.Scalar:
        group = int(np.searchsorted(self.table.bounds, row, side="right")) - 1
        return self.chunk(group)[int(row - self.table.bounds[group])]

    def take(self, rows: Sequence[int] | npt.NDArray[np.integer] | pa.Int64Array) -> pa.Array:
        rows = np.asarray(rows, dtype=np.int64)
        values, order = take_chunks(self, self.table.bounds, rows)
        return values if np.array_equal(order, np.arange(len(order))) else values.take(pa.array(np.argsort(order)))

    def slice(self, first: int, n: int) -> pa.ChunkedArray:
        parts = []
        if n:
            group = int(np.searchsorted(self.table.bounds, first, side="right")) - 1
            while group < len(self.table.bounds) - 1 and self.table.bounds[group] < first + n:
                start, stop = self.table.bounds[group : group + 2]
                lo, hi = max(first, start), min(first + n, stop)
                if hi > lo:
                    parts.append(self.chunk(group).slice(int(lo - start), int(hi - lo)))
                group += 1
        return pa.chunked_array(parts, self.type)

    def to_pylist(self) -> list[Payload]:
        return self.slice(0, len(self.table)).to_pylist()

"""Named episode sets; metadata and membership never imply task hierarchies."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pyarrow as pa

from .core import DataError, Episode, Reader, index_of

if TYPE_CHECKING:
    from ._typing import JSON, Episodes, Row, Spec, StreamIndex, StreamIndexEntry
    from .dataset import RobotDataset

MANIFEST_SCHEMA = "epishelf/collection@1"
COVERAGES = ("complete", "partial", "unverified", "explicit")  # how much of a source a collection or dataset holds


def population_id(manifest: Mapping[str, JSON]) -> str:
    """The hash of a collection manifest's ordered membership (schema and episodes), not of file content."""
    membership = {"schema": manifest["schema"], "episodes": manifest["episodes"]}
    return hashlib.sha256(json.dumps(membership, sort_keys=True).encode()).hexdigest()


def manifest_of(dataset: object) -> Spec | None:
    """The collection manifest a dataset was built from by `Collection.dataset()` (its spec, kept through
    `with_layer`/`with_streams`), else None."""
    spec = getattr(dataset, "spec", None)
    if isinstance(spec, dict) and spec.get("schema") == MANIFEST_SCHEMA and isinstance(spec.get("episodes"), list):
        return spec
    return None


def _validate_value(value: JSON, dtype: pa.DataType) -> None:
    supplied = pa.scalar(value)

    def numeric(t: pa.DataType) -> bool:
        return pa.types.is_integer(t) or pa.types.is_floating(t)

    if supplied.type != dtype and not (numeric(supplied.type) and numeric(dtype)):
        raise ValueError(f"Expected {dtype}, got {supplied.type}")
    supplied.cast(dtype, safe=True)


@dataclass(frozen=True, order=True)
class EpisodeKey:
    source: str
    revision: str
    episode: str


class _Entry(NamedTuple):
    """One member of a Collection: its identity, the dataset holding it, its index there, its metadata row."""

    key: EpisodeKey
    dataset: Episodes
    offset: int
    row: Row


class Collection:
    """Immutable membership over indexed datasets, with no payload copies.

    Indices address the supplied dataset exactly. The caller owns source identity
    and metadata correctness; a revision is not a content verification claim.
    """

    def __init__(self, entries: Iterable[_Entry], *, schema: pa.Schema, coverage: str = "explicit") -> None:
        if coverage not in COVERAGES:
            raise ValueError(f"coverage must be one of {COVERAGES}")
        self._entries = tuple(entries)
        self._schema = schema
        self.coverage = coverage
        keys = [entry.key for entry in self._entries]
        if len(set(keys)) != len(keys):
            raise DataError("Duplicate episode identity")

    @classmethod
    def from_dataset(
        cls,
        dataset: Episodes,
        *,
        source: str,
        revision: str,
        metadata: Iterable[Mapping[str, JSON]],
        schema: pa.Schema | None = None,
        coverage: str = "explicit",
    ) -> Collection:
        """Index without reading episodes. Rows contain id and optional metadata.

        Rows must correspond one-to-one, in order, to dataset indices. Use an
        Arrow schema for empty populations or columns whose values are all null.
        """
        if not isinstance(source, str) or not source or not isinstance(revision, str) or not revision:
            raise ValueError("Explicit source and revision are required")
        rows = list(metadata)
        if schema is None:
            names = dict.fromkeys(key for row in rows for key in row)
            rows = [{key: row.get(key) for key in names} for row in rows]
            if not rows:
                schema = pa.schema([("id", pa.string())])
        elif any(set(row) - set(schema.names) for row in rows):
            raise DataError("Explicit schema would omit metadata fields")
        table = pa.Table.from_pylist(rows, schema=schema)
        if "id" not in table.column_names or not pa.types.is_string(table.schema.field("id").type):
            raise DataError("Metadata requires a string id column")
        if {"_source", "_revision"} & set(table.column_names):
            raise DataError("Reserved metadata identity columns")
        if len(table) != len(dataset):
            raise DataError("Metadata must cover the supplied dataset exactly")
        rows = table.to_pylist()
        if any(not row["id"] for row in rows):
            raise DataError("Episode IDs must be nonempty")
        return cls(
            [_Entry(EpisodeKey(source, revision, row["id"]), dataset, i, row) for i, row in enumerate(rows)],
            schema=table.schema,
            coverage=coverage,
        )

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def keys(self) -> tuple[EpisodeKey, ...]:
        return tuple(entry.key for entry in self._entries)

    def metadata(self) -> pa.Table:
        """Return a detached Arrow table; source identity is separate from metadata."""
        table = pa.Table.from_pylist([e.row for e in self._entries], schema=self._schema)
        for name, values in (
            ("_source", [e.key.source for e in self._entries]),
            ("_revision", [e.key.revision for e in self._entries]),
        ):
            if name in table.column_names:
                raise DataError(f"Reserved metadata column: {name}")
            table = table.append_column(name, pa.array(values, type=pa.string()))
        return table

    def where(self, **equals: JSON) -> Collection:
        """Exact scalar equality (AND). Nulls are unknown, not matching values."""
        for name, value in equals.items():
            if name not in self._schema.names:
                raise DataError(f"Unknown metadata column: {name}")
            dtype = self._schema.field(name).type
            if pa.types.is_nested(dtype) or pa.types.is_null(dtype) or value is None:
                raise DataError(f"Equality requires a typed scalar column/value: {name}")
            try:
                _validate_value(value, dtype)
            except (TypeError, ValueError, pa.ArrowException) as exc:
                raise DataError(f"Invalid value for {name}: {value!r}") from exc
        return self._subset(
            e for e in self._entries if all(e.row.get(k) is not None and e.row[k] == v for k, v in equals.items())
        )

    def select(self, keys: Iterable[EpisodeKey]) -> Collection:
        requested = set(keys)
        if not requested.issubset(self.keys):
            raise DataError("Requested episode keys are outside this collection")
        return self._subset(e for e in self._entries if e.key in requested)

    def contains(self, column: str, value: JSON) -> Collection:
        """Explicit membership for list-valued metadata, including native task lists."""
        if column not in self._schema.names:
            raise DataError(f"Unknown metadata column: {column}")
        dtype = self._schema.field(column).type
        if not (pa.types.is_list(dtype) or pa.types.is_large_list(dtype)):
            raise DataError(f"Expected a list column: {column}")
        if value is None or pa.types.is_nested(dtype.value_type):
            raise DataError("contains requires a non-null scalar")
        try:
            _validate_value(value, dtype.value_type)
        except (TypeError, ValueError, pa.ArrowException) as exc:
            raise DataError("Invalid membership value") from exc
        return self._subset(e for e in self._entries if value in (e.row.get(column) or []))

    def restore(self, manifest: Mapping[str, JSON]) -> Collection:
        """Resolve membership against this explicit local population, without I/O."""
        if manifest.get("schema") != MANIFEST_SCHEMA:
            raise DataError("Unsupported collection manifest")
        keys = [EpisodeKey(*values) for values in manifest["episodes"]]
        if len(set(keys)) != len(keys):
            raise DataError("Duplicate manifest membership")
        lookup = {e.key: e for e in self._entries}
        if not set(keys).issubset(lookup):
            raise DataError("Manifest references unavailable source revisions or episodes")
        return self._subset(lookup[k] for k in keys)

    def _subset(self, entries: Iterable[_Entry]) -> Collection:
        return Collection(entries, schema=self._schema, coverage=self.coverage)

    def _combine(self, other: object, operation: str) -> Collection:
        if not isinstance(other, Collection):
            return NotImplemented
        try:
            schema = pa.unify_schemas([self._schema, other._schema])
        except pa.ArrowException as exc:
            raise DataError("Incompatible metadata schemas; project/normalize explicitly") from exc
        left, right = {e.key: e for e in self._entries}, {e.key: e for e in other._entries}
        for key in left.keys() & right.keys():
            if left[key].row != right[key].row:
                raise DataError(f"Conflicting metadata for {key}")
        if operation == "union":
            entries = [*left.values(), *(e for k, e in right.items() if k not in left)]
        elif operation == "intersection":
            entries = [e for k, e in left.items() if k in right]
        else:
            entries = [e for k, e in left.items() if k not in right]
        coverage = self.coverage if self.coverage == other.coverage else "unverified"
        return Collection(entries, schema=schema, coverage=coverage)

    def __or__(self, other: Collection) -> Collection:
        return self._combine(other, "union")

    def __and__(self, other: Collection) -> Collection:
        return self._combine(other, "intersection")

    def __sub__(self, other: Collection) -> Collection:
        return self._combine(other, "difference")

    def manifest(self) -> dict[str, JSON]:
        """Portable membership evidence, not an automatic downloader or reader config."""
        return {
            "schema": MANIFEST_SCHEMA,
            "coverage": self.coverage,
            "episodes": [[k.source, k.revision, k.episode] for k in self.keys],
        }

    @property
    def population_id(self) -> str:
        return population_id(self.manifest())

    def dataset(self) -> RobotDataset:
        from .dataset import RobotDataset

        spec = self.manifest()
        datasets = {
            id(e.dataset): getattr(e.dataset, "spec", {}) for e in self._entries
        }.values()  # what loading left out
        excluded = [x for d in datasets for x in d.get("excluded", [])]
        return RobotDataset(_CollectionReader(self), spec={**spec, "excluded": excluded} if excluded else spec)


class _CollectionReader(Reader):
    def __init__(self, collection: Collection) -> None:
        self.collection = collection

    def __len__(self) -> int:
        return len(self.collection)

    def episode_metadata(self) -> list[Row]:
        """The metadata the collection indexed for each selected episode, with the episode's id."""
        return [{**entry.row, "id": entry.key.episode} for entry in self.collection._entries]

    def episode_fingerprint(self, index: int) -> str:
        from .layers import episode_fingerprint

        entry = self.collection._entries[index_of(index, len(self))]
        dataset, offset = entry.dataset, entry.offset
        return episode_fingerprint(dataset, offset)

    def stream_index(self, names: Sequence[str]) -> StreamIndex | None:
        """Gathered from each underlying dataset's index, in collection order; None if any cannot tell or the datasets
        disagree on a stream's kind, clock or whether its lengths are known (opening the episodes then reports
        where)."""
        indexes: dict[int, StreamIndex] = {}
        for dataset in (e.dataset for e in self.collection._entries):
            if id(dataset) not in indexes:
                provider = getattr(dataset, "_stream_index", None)
                index = provider(names) if provider is not None else None
                if index is None:
                    return None
                indexes[id(dataset)] = index
        first = next(iter(indexes.values()), None)
        if first is None:
            return None
        out: StreamIndex = {}
        for name in names:
            if any(
                (i[name]["record"], i[name]["clock"], i[name]["lengths"] is None)
                != (first[name]["record"], first[name]["clock"], first[name]["lengths"] is None)
                for i in indexes.values()
            ):
                return None
            lengths = None
            if first[name]["lengths"] is not None:
                found = []
                for e in self.collection._entries:
                    own = indexes[id(e.dataset)][name]["lengths"]
                    assert own is not None  # compared with the first above
                    found.append(own[e.offset])
                lengths = np.asarray(found, np.int64)
            entry: StreamIndexEntry = {
                "record": first[name]["record"],
                "clock": first[name]["clock"],
                "lengths": lengths,
            }
            out[name] = entry
            if any("present" in i[name] for i in indexes.values()):  # a layer stream: annotated episodes only
                present = [indexes[id(e.dataset)][name].get("present") for e in self.collection._entries]
                out[name]["present"] = np.asarray(
                    [True if p is None else bool(p[e.offset]) for p, e in zip(present, self.collection._entries)]
                )
        return out

    def __getitem__(self, index: int) -> Episode:
        key, dataset, offset, _ = self.collection._entries[index_of(index, len(self))]
        episode = dataset[offset]
        if episode.id != key.episode:
            raise DataError(f"Episode index changed: expected {key.episode}, got {episode.id}")
        return episode


class Collections(Mapping):
    """Read-only named sets: each slash-delimited child is a subset of its parent.

    Parents are explicit; siblings may overlap. Validation uses episode identity,
    not task labels, and never changes membership or reads payloads.
    """

    def __init__(self, entries: Mapping[str, Collection] | Iterable[tuple[str, Collection]]) -> None:
        self._entries = dict(entries)
        if any(not isinstance(k, str) or not k or not isinstance(v, Collection) for k, v in self._entries.items()):
            raise ValueError("Expected nonempty names mapped to collections")
        for name in self._entries:
            if any(part in {"", ".", ".."} or part != part.strip() for part in name.split("/")) or "\\" in name:
                raise ValueError(f"Invalid collection path: {name!r}")
            parent = self._parent_name(name)
            if parent is not None and parent not in self._entries:
                raise DataError(f"Collection {name!r} requires explicit parent {parent!r}")
        # Cache each parent's identity set once, even when it has many children.
        parents = {parent for parent in map(self._parent_name, self._entries) if parent is not None}
        memberships = {name: set(self._entries[name].keys) for name in parents}
        for name, collection in self._entries.items():
            parent = self._parent_name(name)
            if parent is not None:
                outside = next((key for key in collection.keys if key not in memberships[parent]), None)
                if outside is not None:
                    raise DataError(f"Collection {name!r} is not a subset of {parent!r}: {outside}")

    @staticmethod
    def _parent_name(name: str) -> str | None:
        return name.rpartition("/")[0] if "/" in name else None

    def parent(self, name: str) -> str | None:
        """Return the parent name, or None for a root. Unknown names raise KeyError."""
        self[name]
        return self._parent_name(name)

    def children(self, name: str | None = None) -> tuple[str, ...]:
        """Immediate child names in registry order; None selects roots."""
        if name is not None:
            self[name]
        return tuple(key for key in self if self._parent_name(key) == name)

    def descendants(self, name: str) -> tuple[str, ...]:
        self[name]
        return tuple(key for key in self if key.startswith(name + "/"))

    def __getitem__(self, name: str) -> Collection:
        return self._entries[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def table(self) -> pa.Table:
        return pa.Table.from_pylist(
            [
                {
                    "name": k,
                    "parent": self._parent_name(k),
                    "depth": k.count("/"),
                    "episodes": len(v),
                    "coverage": v.coverage,
                }
                for k, v in self.items()
            ],
            schema=pa.schema(
                [
                    ("name", pa.string()),
                    ("parent", pa.string()),
                    ("depth", pa.int64()),
                    ("episodes", pa.int64()),
                    ("coverage", pa.string()),
                ]
            ),
        )

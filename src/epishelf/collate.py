"""Explicit numeric collation; ragged/custom payloads need a caller policy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, TypedDict

import numpy as np

from .core import DataError

if TYPE_CHECKING:
    from .core import Record, Sample

    class Batch(TypedDict):
        values: dict[str, np.ndarray]
        masks: dict[str, np.ndarray]
        episode_ids: list[str]
        anchors: np.ndarray
        source_indices: list[Mapping[str, tuple[int | None, ...]]]
        records: list[Mapping[str, tuple[Record, ...]]]
        anchor_times_ns: list[int | None]


def collate_samples(samples: Sequence[Sample]) -> Batch:
    """Return NumPy batches suitable for a DataLoader ``collate_fn``."""
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    keys = set(samples[0].values)
    if any(set(sample.values) != keys for sample in samples):
        raise DataError("Batch stream selections differ; choose an explicit mixture schema")
    if any(set(sample.records) != set(samples[0].records) for sample in samples):
        raise DataError("Batch record selections differ")
    values: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for key in sorted(keys):
        present = [value for sample in samples for value in sample.values[key] if value is not None]
        if not present:
            raise DataError(f"{key}: all values are padding; no dtype/shape can be inferred")
        prototype = np.asarray(present[0])
        if prototype.dtype.kind not in "biufc":
            raise DataError(f"{key}: custom payload needs an explicit collator")
        if any(
            np.asarray(value).shape != prototype.shape or np.asarray(value).dtype != prototype.dtype
            for value in present
        ):
            raise DataError(f"{key}: ragged shapes or dtypes require an explicit collator")
        try:
            values[key] = np.stack(
                [
                    np.stack([np.zeros_like(prototype) if value is None else value for value in sample.values[key]])
                    for sample in samples
                ]
            )
            masks[key] = np.stack([sample.masks[key] for sample in samples])
        except ValueError as exc:
            raise DataError(f"{key}: window lengths differ") from exc
    return {
        "values": values,
        "masks": masks,
        "episode_ids": [sample.episode_id for sample in samples],
        "anchors": np.asarray([sample.anchor for sample in samples]),
        "source_indices": [sample.source_indices for sample in samples],
        "records": [sample.records for sample in samples],
        "anchor_times_ns": [sample.anchor_time_ns for sample in samples],
    }

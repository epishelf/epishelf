"""Sampled read evidence: it covers the episodes read, not the rest of the release."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict
from typing import TYPE_CHECKING

import numpy as np

from .core import RecordStream

if TYPE_CHECKING:
    from ._typing import JSON
    from .dataset import RobotDataset


def smoke(dataset: RobotDataset, *, episode_indices: Sequence[int] | None = None) -> dict[str, JSON]:
    """Read each stream of the selected episodes (default: first, middle, last) at its first, middle and last step,
    and say what read, what failed and what was empty. Evidence that these reads work, nothing more."""
    if episode_indices is None:
        episode_indices = sorted({0, len(dataset) // 2, len(dataset) - 1}) if len(dataset) else []
    results, latencies = [], []
    for index in episode_indices:
        begin = time.perf_counter()
        try:
            ep = dataset[index]
        except Exception as exc:
            results.append({"episode_index": index, "error": f"{type(exc).__name__}: {exc}"})
            continue
        result: dict[str, JSON] = {
            "episode_index": index,
            "episode_id": ep.id,
            "issues": ep.metadata.get("validation_issues", []),
            "streams": {},
        }
        for key, stream in ep.streams.items():
            info: dict[str, JSON] = {"spec": asdict(stream.spec), "length": len(stream)}
            try:
                if isinstance(stream, RecordStream):
                    info.update(status="annotation_pass" if len(stream) else "empty", records=len(stream[:]))
                else:
                    checks = []
                    for frame in sorted({0, len(stream) // 2, len(stream) - 1}) if len(stream) else []:
                        start = time.perf_counter()
                        value = stream[frame]
                        latency = time.perf_counter() - start
                        latencies.append(latency)
                        checks.append(
                            {
                                "index": frame,
                                "shape": list(np.shape(value)),
                                "dtype": str(getattr(value, "dtype", type(value).__name__)),
                                "seconds": latency,
                            }
                        )
                        if stream.spec.kind == "image" and (
                            value.ndim != 3 or value.shape[-1] != 3 or value.dtype != np.uint8
                        ):
                            raise ValueError("Decoded RGB must be HWC uint8")
                    info.update(status="read_pass" if checks else "empty", samples=checks)
            except Exception as exc:
                info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            result["streams"][key] = info
        result["seconds"] = time.perf_counter() - begin
        results.append(result)
    return {
        "spec": dataset.spec,
        "episodes": len(dataset),
        "evidence": "sampled" if latencies else "none",
        "selected_episodes": episode_indices,
        "results": results,
        "metrics": {
            "sample_count": len(latencies),
            "sample_read_p95_ms": float(np.percentile(latencies, 95) * 1000) if latencies else None,
            "cache_state": "uncontrolled; not a benchmark (see scripts/bench/performance.py)",
        },
    }

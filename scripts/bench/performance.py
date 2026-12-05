"""Declared-workload performance reports; a missing measurement never passes its budget. A library, imported by
checks."""

import math
import platform
import resource
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Budgets:
    min_samples_per_s: float
    max_batch_wait_p95_ms: float
    max_peak_rss_bytes: int
    max_resident_disk_bytes: int
    max_preparation_disk_bytes: int
    max_read_bytes_per_sample: float

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in asdict(self).values()):
            raise ValueError("Every performance budget must be finite and positive")


def allocated_bytes(paths):
    """Physical allocated bytes, deduplicating hardlinks; not logical file size."""
    seen, total = set(), 0
    for path in paths:
        stat = Path(path).stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity not in seen:
            total += stat.st_blocks * 512
            seen.add(identity)
    return total


def evaluate_budgets(metrics, budgets):
    checks = {}
    for name, limit in asdict(budgets).items():
        metric = name.removeprefix("min_").removeprefix("max_")
        actual = metrics.get(metric)
        if actual is None or not math.isfinite(actual):
            checks[name] = {"status": "not_measured", "limit": limit, "value": actual}
        else:
            passed = actual >= limit if name.startswith("min_") else actual <= limit
            checks[name] = {"status": "pass" if passed else "fail", "limit": limit, "value": actual}
    return checks


def _read_bytes():
    path = Path("/proc/self/io")
    if not path.is_file():
        return None
    return int(next(line.split(":")[1] for line in path.read_text().splitlines() if line.startswith("read_bytes:")))


def benchmark(
    view,
    indices,
    *,
    budgets,
    batch_size,
    repeats=3,
    warmup=0,
    cache_state,
    resident_paths=None,
    preparation_peak_bytes=None,
):
    """Single-process reader benchmark; callers isolate processes for RSS scope. With repeats > 1 the first run
    (decoders and files opening, caches filling) is reported as `cold_run` and the metrics come from the others.

    A sample includes decoding but excludes trainer preprocessing and compute.
    OS-cache control is an environment responsibility, never a hidden global flush.
    """
    indices = list(indices)
    if not indices or batch_size < 1 or repeats < 1 or not cache_state or warmup < 0:
        raise ValueError("Nonempty workload, valid counts and explicit cache state are required")
    start = time.perf_counter()
    view[indices[0]]
    first_sample_seconds = time.perf_counter() - start
    for i in indices[:warmup]:
        view[i]
    runs = []
    for _ in range(repeats):
        before = _read_bytes()
        latencies = []
        for begin in range(0, len(indices), batch_size):
            start = time.perf_counter()
            batch = view.__getitems__(indices[begin : begin + batch_size])
            if len(batch) != min(batch_size, len(indices) - begin):
                raise ValueError("Batch reader silently changed sample count")
            latencies.append(time.perf_counter() - start)
            del batch
        after = _read_bytes()
        runs.append(
            {
                "samples_per_s": len(indices) / sum(latencies),
                "batch_wait_p95_ms": float(np.percentile(latencies, 95) * 1000),
                "read_bytes_per_sample": (after - before) / len(indices)
                if before is not None and after is not None
                else None,
            }
        )
    warm = runs[1:] or runs  # the first run opens decoders and files: reported, not measured against budgets
    metrics = {
        "samples_per_s": min(r["samples_per_s"] for r in warm),
        "batch_wait_p95_ms": max(r["batch_wait_p95_ms"] for r in warm),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if platform.system() == "Darwin" else 1024),
        "resident_disk_bytes": allocated_bytes(resident_paths) if resident_paths is not None else None,
        "preparation_disk_bytes": preparation_peak_bytes,
        "read_bytes_per_sample": max(r["read_bytes_per_sample"] for r in warm)
        if all(r["read_bytes_per_sample"] is not None for r in warm)
        else None,
    }
    return {
        "schema": "epishelf/performance@1",
        "workload": {
            "indices": indices,
            "batch_size": batch_size,
            "repeats": repeats,
            "warmup": warmup,
            "cache_state": cache_state,
            "workers": 1,
            "consumer_compute_seconds": 0,
        },
        "first_sample_seconds": first_sample_seconds,
        "cold_run": runs[0] if len(runs) > 1 else None,
        "runs": runs,
        "metrics": metrics,
        "budgets": evaluate_budgets(metrics, budgets),
        "scope": "one reader process; filesystem read_bytes may not account for all network storage traffic",
    }

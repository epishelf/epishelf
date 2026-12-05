"""The benchmarking tool in scripts/bench/performance.py: budgets, physical disk use and declared workloads."""

import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("performance", ROOT / "scripts/bench/performance.py")
performance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(performance)
Budgets, allocated_bytes, benchmark, evaluate_budgets = (
    performance.Budgets,
    performance.allocated_bytes,
    performance.benchmark,
    performance.evaluate_budgets,
)


def test_missing_measurements_never_pass():
    budgets = Budgets(10, 100, 1000, 1000, 2000, 1000)
    checks = evaluate_budgets({"samples_per_s": 9, "batch_wait_p95_ms": 10}, budgets)
    assert checks["min_samples_per_s"]["status"] == "fail"
    assert checks["max_batch_wait_p95_ms"]["status"] == "pass"
    assert checks["max_resident_disk_bytes"]["status"] == "not_measured"


def test_disk_hardlinks_not_double_counted(tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    first.write_bytes(b"abc")
    os.link(first, second)
    assert allocated_bytes([first, second]) == first.stat().st_blocks * 512


class _View:
    """A view of `n` samples whose first read is slow, as when decoders open."""

    def __init__(self, n):
        self.n, self.reads = n, 0

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        import time

        self.reads += 1
        if self.reads == 2:  # the first timed batch
            time.sleep(0.05)
        return [i for i in indices]


def test_benchmark_reports_the_cold_run_apart():
    budgets = Budgets(1, 1e6, 1 << 40, 1 << 40, 1 << 40, 1e12)
    report = benchmark(_View(8), range(8), budgets=budgets, batch_size=8, repeats=3, cache_state="warm")
    cold, warm = report["cold_run"], report["runs"][1:]
    assert report["metrics"]["samples_per_s"] == min(r["samples_per_s"] for r in warm) > cold["samples_per_s"]
    assert report["budgets"]["max_preparation_disk_bytes"]["status"] == "not_measured"
    assert benchmark(_View(2), range(2), budgets=budgets, batch_size=2, cache_state="x", repeats=1)["cold_run"] is None


def test_benchmark_refuses_undeclared_workloads():
    budgets = Budgets(1, 1, 1, 1, 1, 1)
    for kwargs in ({"cache_state": ""}, {"cache_state": "x", "batch_size": 0}, {"cache_state": "x", "repeats": 0}):
        with pytest.raises(ValueError):
            benchmark(_View(2), range(2), budgets=budgets, **{"batch_size": 1, **kwargs})
    with pytest.raises(ValueError, match="finite and positive"):
        Budgets(0, 1, 1, 1, 1, 1)


def test_benchmark_refuses_a_reader_that_changes_the_sample_count():
    class Short(_View):
        def __getitems__(self, indices):
            return indices[:-1] if len(indices) > 1 else indices

    with pytest.raises(ValueError, match="sample count"):
        benchmark(Short(4), range(4), budgets=Budgets(1, 1, 1, 1, 1, 1), batch_size=2, cache_state="x")

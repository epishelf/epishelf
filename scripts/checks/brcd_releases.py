"""A maintained release as published against its BRCD conversion on the Hub: file count and size, training-sample
throughput (random windows of a 16-step action chunk with the current frame of every camera and the state; 1 and N
worker processes; both readers in random-access mode; only the reads timed, after each process has opened the
dataset), and equality of 100 sampled windows.

    RANDOM_ACCESS=1 SAMPLES=4000 python scripts/checks/brcd_releases.py '{"name": "libero-10",
        "source": "libero/ipec-no-noops|10", "root": ROOT, "source_dirs": [ROOT/hf/IPEC-COMMUNITY/...],
        "brcd": BRCD_DIR, "workers": 16}' OUT.json

`source` is a release address with `|collection`, or a release whose collections are read as one union. Download
times in reports/brcd-releases.json were measured separately with `hf download` / `epishelf download` (16 workers).
"""

import functools
import json
import operator
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import epishelf
from epishelf import RobotDataset

SAMPLES = int(os.environ.get("SAMPLES", 400))


RANDOM = os.environ.get("RANDOM_ACCESS") == "1"  # readers told that training reads random short spans


def open_source(address, root):
    release, _, collection = address.partition("|")
    if collection:
        return epishelf.load(f"{release}/{collection}", root=root, **({"random_access": True} if RANDOM else {}))
    parts = epishelf.release(release).select(root=root, **({"random_access": True} if RANDOM else {}))
    return functools.reduce(operator.or_, parts.values()).dataset()


def open_any(kind, where, root):
    if kind == "brcd":
        return RobotDataset.open(where, **({"random_access": True} if RANDOM else {}))
    return open_source(where, root)


def make_view(dataset):
    episode = dataset[0]
    cameras = [n for n, s in episode.streams.items() if s.spec.kind == "image"]
    state = next(n for n, s in episode.streams.items() if "state" in n and s.spec.kind != "image")
    offsets = {"action": range(16), state: [0], **{c: [0] for c in cameras}}
    return dataset.view(anchor="action", offsets=offsets, boundary="clamp")


def _work(args):
    """Open, then time only the reads: process start and dataset opening are not training throughput."""
    kind, where, root, indices = args
    view = make_view(open_any(kind, where, root))
    view[int(indices[0])]  # the first read opens files
    started = time.perf_counter()
    for i in indices[1:]:
        view[int(i)]
    return len(indices) - 1, time.perf_counter() - started


def throughput(kind, where, root, indices, workers):
    if workers == 1:
        n, seconds = _work((kind, where, root, indices))
        return round(n / seconds, 1)
    with get_context("spawn").Pool(workers) as pool:
        done = pool.map(_work, [(kind, where, root, part) for part in np.array_split(indices, workers)])
    return round(sum(n for n, _ in done) / max(s for _, s in done), 1)


def disk(paths):
    files = [p for path in paths for p in Path(path).rglob("*") if p.is_file() and ".cache" not in p.parts]
    return len(files), sum(p.stat().st_size for p in files)


def main(name, source, root, source_dirs, brcd, workers):
    out = {"dataset": name, "source": source}
    started = time.perf_counter()
    a = open_source(source, root)
    out["source_open_s"] = round(time.perf_counter() - started, 2)
    started = time.perf_counter()
    b = RobotDataset.open(brcd)
    out["brcd_open_s"] = round(time.perf_counter() - started, 2)
    va, vb = make_view(a), make_view(b)
    out["episodes"], out["samples"] = [len(a), len(b)], [len(va), len(vb)]
    rng = np.random.default_rng(0)
    indices = rng.choice(len(va), size=min(SAMPLES, len(va)), replace=False)
    out["samples_read"] = len(indices)
    equal = 0
    for i in indices[:100]:
        x, y = va[int(i)], vb[int(i)]
        equal += x.anchor == y.anchor and all(
            np.array_equal(np.asarray(x.values[k]), np.asarray(y.values[k])) for k in x.values
        )
    out["windows_equal"] = f"{equal}/100"
    out["source_files"], out["source_bytes"] = disk(source_dirs)
    out["brcd_files"], out["brcd_bytes"] = disk([brcd])
    for kind, where in (("source", source), ("brcd", brcd)):
        for w in (1, workers):
            for run in ("first", "second"):
                out[f"{kind}_w{w}_{run}_samples_per_s"] = throughput(kind, where, root, indices, w)
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    spec = json.loads(sys.argv[1])
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    result = main(**spec)
    Path(sys.argv[2]).write_text(json.dumps(result, indent=1) + "\n")

"""Shared parts of the source checks: a report header, LeRobot values against the source Parquet read with PyArrow
(not through Epishelf), stream inventories, decoded frames and state/action relations."""

import json
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq

from epishelf.catalog import resolve
from epishelf.dataset import SELECTION

PROJECT = Path(__file__).resolve().parents[2]


def prepared(address, destination, *, archive=None, **options):
    """`epishelf.download` of episodes into `destination` (`archive`: a file set's one archive): the prepared path."""
    import epishelf

    if archive is not None:
        options["include"] = [archive]
    return Path(epishelf.download(address, local_dir=destination, **options)["collections"][0]["local"])


def header(script):
    """What wrote a report: the script, its arguments, the commit and the library versions."""
    import av
    import pyarrow

    import epishelf

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True, text=True).stdout.strip()
    return {
        "script": str(Path(script).resolve().relative_to(PROJECT)),
        "argv": sys.argv[1:],
        "commit": commit or None,
        "environment": {"epishelf": epishelf.__version__, "pyav": av.__version__, "pyarrow": pyarrow.__version__},
    }


def source_table(root, episode):
    """One episode's source Parquet rows, read with PyArrow (not through Epishelf)."""
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"].startswith("v2."):
        chunk = episode // info.get("chunks_size", 1000)
        return pq.read_table(root / info["data_path"].format(episode_chunk=chunk, episode_index=episode)), info
    for file in sorted((root / "meta/episodes").glob("*/*.parquet")):
        rows = [r for r in pq.read_table(file).to_pylist() if r["episode_index"] == episode]
        if rows:
            path = info["data_path"].format(
                chunk_index=rows[0]["data/chunk_index"], file_index=rows[0]["data/file_index"]
            )
            table = pq.read_table(root / path)
            return table.filter(np.asarray(table["episode_index"].to_numpy() == episode)), info
    raise LookupError(episode)


def equal(read, source):
    a, b = np.asarray(read), np.asarray(source)
    if a.dtype.kind in "fc" and b.dtype.kind in "fc":
        return bool(a.shape == b.shape and np.array_equal(a, b, equal_nan=True))
    return bool(a.shape == b.shape and np.array_equal(a, b))


def stack(episode, key):
    return np.stack([np.asarray(v) for v in episode[key].read_many(range(len(episode[key])))])


def columns(episode, *keys):
    """Several streams side by side, one row per step (scalar streams become one column)."""
    return np.concatenate([stack(episode, key).reshape(len(episode[key]), -1) for key in keys], axis=1)


def frames(episode):
    out = {}
    for key, stream in episode.streams.items():
        if getattr(stream, "spec", None) is not None and stream.spec.kind == "image":
            steps = sorted({0, len(stream) // 2, len(stream) - 1})
            pixels = stream.read_many(steps)
            out[key] = {
                "steps": steps,
                "shape": list(pixels[0].shape),
                "dtype": str(pixels[0].dtype),
                "mean": [round(float(p.mean()), 2) for p in pixels],
            }
    return out


def inventory(episode):
    return {
        key: (
            {"record": len(stream.records)}
            if hasattr(stream, "records")
            else {
                "kind": stream.spec.kind,
                "dtype": stream.spec.dtype,
                "shape": list(stream.spec.shape),
                "length": len(stream),
            }
        )
        for key, stream in sorted(episode.streams.items())
    }


def lerobot_values(episode, root):
    """Every non-media feature against the source rows: (equal features, differing features)."""
    table, info = source_table(root, int(episode.id))
    same, differ = [], []
    for key, feature in info["features"].items():
        if feature["dtype"] in {"video", "image"}:
            continue
        read = episode[key].read_many(range(len(episode[key])))
        source = table[key].to_pylist()
        (same if equal(read, source) else differ).append(key)
    return same, differ


def task_record(episode, root):
    meta = root / "meta"
    if (meta / "tasks.jsonl").exists():
        tasks = {json.loads(line)["task"] for line in (meta / "tasks.jsonl").read_text().splitlines() if line}
    else:
        table = pq.read_table(meta / "tasks.parquet")
        column = "task" if "task" in table.column_names else "__index_level_0__"
        tasks = set(table.column(column).to_pylist())
    (record,) = episode["annotation.tasks"].records
    return {
        "scope": [record.start, record.stop],
        "tasks": record.payload["tasks"],
        "in_meta_tasks": all(t in tasks for t in record.payload["tasks"]),
    }


def next_state(action, state):
    diff = np.abs(action[:-1] - state[1:]).max(axis=1)
    return {
        "equal_steps": f"{int((diff == 0).sum())}/{len(diff)}",
        "max_abs": float(diff.max()) if len(diff) else None,
    }


def native_vector(dataset, number):
    """`joint_action/vector` of native episode `number`, read with h5py from the prepared HDF5 (not through Epishelf)."""
    (member,) = [m for m in dataset.reader.members if m.endswith(f"/episode{number}.hdf5")]
    with h5py.File(Path(dataset.spec["path"]) / member, "r") as f:
        return f["joint_action/vector"][:]


def check(address, episodes, budget, destination, probe=lambda family, collection, episode: {}):
    """Prepare `episodes` of the collection at `address` into `destination`, reopen offline and read back: every
    stream, the source values, the task record and the family `probe`."""
    family, release, collection = resolve(address)
    release = family.release(release)
    started = time.perf_counter()
    path = prepared(f"{release.address}/{collection}", destination, episodes=episodes, max_bytes=budget)
    prepared_s = time.perf_counter() - started
    selection = json.loads((path / SELECTION).read_text())
    dataset = release.load(collection, path=path)
    out = {
        "address": address,
        **release.source(collection).identity,
        "episodes": episodes,
        "max_bytes": budget,
        "download_bytes": selection["download_bytes"],
        "archives": sorted(selection.get("archives", {})),
        "files": len(selection["files"]),
        "prepare_seconds": round(prepared_s, 1),
        "per_episode": [],
    }
    for e in range(len(dataset)):
        episode = dataset[e]
        same, differ = lerobot_values(episode, path)
        out["per_episode"].append(
            {
                "id": episode.id,
                "streams": inventory(episode),
                "values_equal_source_parquet": same,
                "values_differ_from_source_parquet": differ,
                "frames": frames(episode),
                "task_record": task_record(episode, path),
                "probe": probe(family.key, collection, episode),
            }
        )
    return out

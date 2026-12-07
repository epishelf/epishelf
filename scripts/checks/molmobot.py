"""MolmoBot-Data downloaded through `epishelf download` (which unpacks the shard tars) and read through the reader,
against an independent read of the same packages; then conversion of a whole val split, measured.

    uv run python scripts/checks/molmobot.py --destination artifacts/molmobot --report reports/molmobot-sources.json

For each sample, the smallest house packages of a split (of the named parts) are downloaded with `include`, which
also brings their parts' trajectory index and statistics packages. Independently, the same packages are range-read
from the pinned revision, decompressed with the zstd command-line tool and unpacked with tarfile: the unpacked files
must be byte-identical. Then, for every episode, read with h5py, json and PyAV: the episode set (the trajectory
index, every listed trajectory marked valid) and its lengths; every HDF5 dataset's values (JSON rows key by key,
with absence); the task record against obs_scene; every RGB video's frame count and decoded frames at the first,
middle and last step. RB-Y1 cameras come from train parts: the RB-Y1 val splits were not post-processed.

Conversion: FrankaPickOmniCamConfig/val is downloaded whole and converted with `copy` and with `mp4/h264:crf=18`
(the streams MolmoBot-DROID trains on, 8 workers); copied frames are compared with the source's at every step of
every episode, and random training windows are read from the unpacked files and from each conversion.
"""

import argparse
import io
import json
import random
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

import av
import h5py
import numpy as np
import pyarrow.parquet as pq
from common import header
from huggingface_hub import hf_hub_download, hf_hub_url

import epishelf
from epishelf import RobotDataset
from epishelf.catalog.molmobot import REPO, REVISION
from epishelf.core import RecordStream

SAMPLES = (  # (collection, parts, smallest house packages per part)
    ("FrankaPickOmniCamConfig/val", (0,), 4),
    ("FrankaPickAndPlaceOmniCamConfig/val", (0, 1), 2),
    ("FrankaPickAndPlaceNextToOmniCamConfig/val", (1,), 2),
    ("DoorOpeningDataGenConfig/val", (0,), 2),
    ("RBY1PickDataGenConfig/train", (0, 2), 2),
)
CAMERAS = ["obs/sensor_data/randomized_zed2_analogue_1", "obs/sensor_data/wrist_camera_zed_mini"]
TRAINED = [  # what MolmoBot-DROID training reads, with the task record and outcome
    *CAMERAS,
    *(
        f"{key}{suffix}"
        for key in (
            "actions/joint_pos/arm",
            "actions/joint_pos/gripper",
            "obs/agent/qpos/arm",
            "obs/agent/qpos/gripper",
        )
        for suffix in ("", ".present")
    ),
    "success",
    "annotation.tasks",
]
CONVERTED = "FrankaPickOmniCamConfig/val"


def _leaves(value, prefix, out):
    if isinstance(value, dict):
        for key, item in value.items():
            _leaves(item, f"{prefix}/{key}", out)
    else:
        out[prefix] = value
    return out


def _independent(source, row, target):
    """One package range-read, decompressed by the zstd tool and unpacked by tarfile into `target`."""
    url = hf_hub_url(REPO, f"{source.path}/{row['shard_id']:05d}.tar", repo_type="dataset", revision=REVISION)
    request = Request(url, headers={"Range": f"bytes={row['offset']}-{row['offset'] + row['size'] - 1}"})
    data = urlopen(request, timeout=300).read()
    assert len(data) == row["size"]
    raw = subprocess.run(["zstd", "-dc"], input=data, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        archive.extractall(target / f"part{row['part']}" / source.options["split"], filter="data")


def _compare(episode, group, house_dir, counts):
    """Every HDF5 dataset, the task record and the videos of one trajectory against the reader's episode."""
    problems, n = [], len(group["success"])
    names = []
    group.visit(lambda name: names.append(name) if isinstance(group[name], h5py.Dataset) else None)
    for name in names:
        if name == "obs_scene" or name.startswith("obs/sensor_data/"):
            continue
        values = group[name][()]
        try:
            steps = [_leaves(json.loads(bytes(r).rstrip(b"\0")), name, {}) for r in values]
        except (ValueError, TypeError):  # not JSON rows, or rows cut at the dataset's width: the stored values
            counts["streams"] += 1
            read = np.asarray(episode[name].read_many(range(n)))
            if not np.array_equal(read, values, equal_nan=values.dtype.kind == "f"):
                problems.append(f"{name}: values differ")
            continue
        for leaf in sorted({k for s in steps for k in s}):
            counts["streams"] += 1
            stream = episode.streams.get(leaf)
            if isinstance(stream, RecordStream):
                expect = [(t, s[leaf]) for t, s in enumerate(steps) if leaf in s]
                if [(r.start, r.payload["value"]) for r in stream.records] != expect:
                    problems.append(f"{leaf}: records differ")
                continue
            read = stream.read_many(range(n))
            if not np.array_equal(episode[leaf + ".present"].read_many(range(n)), [leaf in s for s in steps]):
                problems.append(f"{leaf}: presence differs")
            for r, s in zip(read, steps):
                if (leaf in s and not np.array_equal(r, np.asarray(s[leaf], read.dtype))) or (
                    leaf not in s and read.dtype.kind == "f" and not np.isnan(r).all()
                ):
                    problems.append(f"{leaf}: values differ")
                    break
    scene = json.loads(group["obs_scene"][()])
    (record,) = episode["annotation.tasks"].records
    expected = {"tasks": [scene["task_description"]], **{k: v for k, v in scene.items() if k != "frozen_config"}}
    if record.payload != expected or (record.start, record.stop) != (0, n):
        problems.append("annotation.tasks differs from obs_scene")
    if episode.metadata["frozen_config"]["base64"] != scene["frozen_config"]:
        problems.append("frozen_config text differs")
    for name in (n for n in names if n.startswith("obs/sensor_data/") and not n.endswith("_depth")):
        with av.open(str(house_dir / bytes(group[name][()]).rstrip(b"\0").decode())) as container:
            frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        counts["videos"] += 1
        if len(frames) != n:
            problems.append(f"{name}: {len(frames)} frames for {n} steps")
        steps = sorted({0, n // 2, n - 1})
        counts["frames"] += len(steps)
        if any(not np.array_equal(r, frames[s]) for r, s in zip(episode[name].read_many(steps), steps)):
            problems.append(f"{name}: frames differ")
    if any(n.endswith("_depth") for n in episode.streams):
        problems.append("a depth video was read")
    return problems, scene["policy_dt_ms"]


def check(collection, parts, count, root):
    release = epishelf.release("molmobot/allenai")
    source = release.source(collection)
    split = source.options["split"]
    (index_name,) = source.companions
    rows = pq.read_table(hf_hub_download(REPO, index_name, repo_type="dataset", revision=REVISION)).to_pylist()
    houses = sorted((r for r in rows if "_house_" in r["path"]), key=lambda r: r["size"])
    chosen = [r for p in parts for r in [h for h in houses if h["part"] == p][:count]]
    include = [f"part{r['part']}/{split}/house_{r['path'].rsplit('_house_')[1][:-8]}" for r in chosen]
    plan = release.download([collection], root=root / "data", include=include)
    dataset = release.load(collection, root=root / "data")
    local = source.local_path(root / "data")
    independent = root / "independent" / collection
    extras = [
        r
        for r in rows
        if r["part"] in parts
        and r["path"].endswith(("_valid_trajectory_index.json.tar.zst", "_aggregated_stats.json.tar.zst"))
    ]
    for r in chosen + extras:
        _independent(source, r, independent)
    problems = []
    for file in (p for p in independent.rglob("*") if p.is_file()):
        relative = file.relative_to(independent)
        if not (local / relative).is_file() or (local / relative).read_bytes() != file.read_bytes():
            problems.append(f"{relative}: unpacked file differs from the independent read")
    expected = {}  # episode ID -> (h5 path, trajectory, length)
    for part_dir in sorted(independent.glob(f"part*/{split}")):
        index = json.loads((part_dir / "valid_trajectory_index.json").read_text())
        for house, files in index.items():
            if not (part_dir / house).is_dir():
                continue
            for h5, trajectories in files.items():
                with h5py.File(part_dir / h5, "r") as f:
                    for key, length in trajectories.items():
                        if not f["valid_traj_mask"][int(key[5:])] or len(f[key]["success"]) != length:
                            problems.append(f"{h5}/{key}: the trajectory index disagrees with the file")
                eid = f"{part_dir.parent.name}/{house}/{h5.split('/')[1][13:-3]}"
                expected.update({f"{eid}/{key}": (part_dir / h5, key) for key in trajectories})
    if sorted(dataset.reader.ids) != sorted(expected):
        problems.append(f"episode set differs: {sorted(set(dataset.reader.ids) ^ set(expected))[:5]}")
    counts = {"episodes": len(dataset), "steps": 0, "streams": 0, "videos": 0, "frames": 0}
    rates = set()
    for i in range(len(dataset)):
        episode = dataset[i]
        path, key = expected[episode.id]
        with h5py.File(path, "r") as f:
            found, dt = _compare(episode, f[key], path.parent, counts)
        problems += [f"{episode.id}: {p}" for p in found]
        counts["steps"] += len(episode["success"])
        rates.add(dt)
    return {
        "collection": collection,
        "packages": sorted(r["path"] for r in chosen + extras),
        "download_requests": plan["download_requests"],
        "download_bytes": plan["download_bytes"],
        "policy_dt_ms": sorted(rates),
        **counts,
        "mismatches": problems,
    }


def _size(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def _windows(dataset, count=300, seed=0):
    """Random training windows (16 actions, the two cameras at the anchor) per second, from one fresh process's
    reader: windows are drawn from all episodes."""
    view = dataset.view(
        anchor="actions/joint_pos/arm", offsets={"actions/joint_pos/arm": range(16), **{c: [0] for c in CAMERAS}}
    )
    picks = random.Random(seed).sample(range(len(view)), count)
    started = time.perf_counter()
    for i in picks:
        view[i]
    return round(count / (time.perf_counter() - started), 1)


def convert(root):
    release = epishelf.release("molmobot/allenai")
    started = time.perf_counter()
    plan = release.download([CONVERTED], root=root / "data")
    download_s = time.perf_counter() - started
    dataset = release.load(CONVERTED, root=root / "data")
    local = release.source(CONVERTED).local_path(root / "data")
    out = {
        "collection": CONVERTED,
        "episodes": len(dataset),
        "steps": int(sum(dataset.stream_lengths("success"))),
        "streams": TRAINED,
        "shard_bytes": plan["bytes"],
        "unpacked_bytes": _size(local / "part0/val"),
        "download_seconds": round(download_s, 1),
        "source_windows_per_second": _windows(dataset),
        "conversions": {},
    }
    for encoding in ("copy", "mp4/h264:crf=18"):
        target = root / ("brcd-copy" if encoding == "copy" else "brcd-h264")
        started = time.perf_counter()
        dataset.convert(target, streams=TRAINED, encoding=encoding, workers=8, threads=1, progress=None)
        seconds = time.perf_counter() - started
        converted = RobotDataset.open(target)
        row = {"seconds": round(seconds, 1), "bytes": _size(target), "windows_per_second": _windows(converted)}
        if encoding == "copy":  # every step of every episode, both cameras
            row["frames_compared"] = 0
            row["frames_identical"] = True
            for i in range(len(dataset)):
                a, b = dataset[i], converted[i]
                for camera in CAMERAS:
                    n = len(a[camera])
                    same = np.array_equal(
                        np.stack(a[camera].read_many(range(n))), np.stack(b[camera].read_many(range(n)))
                    )
                    row["frames_identical"] &= bool(same)
                    row["frames_compared"] += n
        out["conversions"][encoding] = row
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("artifacts/molmobot"))
    parser.add_argument("--report", type=Path, default=Path("reports/molmobot-sources.json"))
    args = parser.parse_args()
    if args.destination.exists():
        raise SystemExit(f"{args.destination} exists; give a new destination (it is deleted when the check ends)")
    results = [check(c, p, n, args.destination) for c, p, n in SAMPLES]
    head = header(__file__)
    report = {
        "script": head["script"],
        "commit": head["commit"],
        "environment": head["environment"],
        "source": {"repo": REPO, "revision": REVISION},
        "independent_read": "HTTP range reads, zstd CLI, tarfile, h5py, json, PyAV (rgb24)",
        "results": results,
        "conversion": convert(args.destination),
        "totals": {k: sum(r[k] for r in results) for k in ("episodes", "steps", "streams", "videos", "frames")},
        "mismatches": sum(len(r["mismatches"]) for r in results),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("totals", "mismatches")}))
    print(json.dumps(report["conversion"], indent=1))
    shutil.rmtree(args.destination)


if __name__ == "__main__":
    main()

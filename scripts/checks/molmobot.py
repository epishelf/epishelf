"""MolmoBot-Data packages read through the reader against an independent read of the same bytes.

    uv run python scripts/checks/molmobot.py --destination artifacts/molmobot --report reports/molmobot-sources.json

For each sample, the smallest house packages of a split (or of the named parts of it) and the trajectory index
packages of their parts are range-read from the pinned revision into compact local shards, beside the split's index
filtered to those packages with their local offsets: a partial mirror the reader opens as
`release.load(collection, path=...)`. RB-Y1 cameras come from train parts, whose files the publisher post-processed;
the RB-Y1 val splits name no videos. Independently, each package is decompressed with the zstd command-line tool,
unpacked with tarfile and read with h5py, json and PyAV. Compared, for every episode: the episode set (the valid
mask, or every trajectory where a file has none) and the trajectory index's lengths; every HDF5 dataset's values
(JSON rows key by key, with absence); the task record against obs_scene; every named RGB video's frame count and
decoded frames at the first, middle and last step, and that a camera without a video name raises. The extracted
layout must give the same episodes, and one split is converted to BRCD and read back.
"""

import argparse
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path
from urllib.request import Request, urlopen

import av
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from common import header
from huggingface_hub import hf_hub_download, hf_hub_url

import epishelf
from epishelf import DataError, RobotDataset
from epishelf.catalog.molmobot import REPO, REVISION
from epishelf.core import RecordStream

SAMPLES = (  # (collection, parts or None for any, smallest house packages per part or in all)
    ("FrankaPickOmniCamConfig/val", None, 4),
    ("FrankaPickAndPlaceOmniCamConfig/val", None, 3),
    ("FrankaPickAndPlaceNextToOmniCamConfig/val", None, 2),
    ("DoorOpeningDataGenConfig/val", None, 2),
    ("RBY1PickDataGenConfig/train", (0, 2), 2),
)
TRAINED = [  # what MolmoBot-DROID training reads, with the task record and outcome
    "obs/sensor_data/randomized_zed2_analogue_1",
    "obs/sensor_data/wrist_camera_zed_mini",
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
INDEX = "_valid_trajectory_index.json.tar.zst"


def _range(path, start, size):
    url = hf_hub_url(REPO, path, repo_type="dataset", revision=REVISION)
    data = urlopen(Request(url, headers={"Range": f"bytes={start}-{start + size - 1}"}), timeout=300).read()
    assert len(data) == size, path
    return data


def _mirror(collection, parts, count, root):
    """Compact local shards of the selected packages and the index filtered to them -> (source, local rows)."""
    source = epishelf.release("molmobot/allenai").source(collection)
    (index_name,) = source.companions
    table = pq.read_table(hf_hub_download(REPO, index_name, repo_type="dataset", revision=REVISION))
    houses = sorted((r for r in table.to_pylist() if "_house_" in r["path"]), key=lambda r: r["size"])
    selected = [r for p in parts for r in [h for h in houses if h["part"] == p][:count]] if parts else houses[:count]
    chosen = {r["part"] for r in selected}
    selected += [r for r in table.to_pylist() if r["path"].endswith(INDEX) and r["part"] in chosen]
    (root / source.path).mkdir(parents=True)
    local = []
    for r in selected:
        shard = f"{source.path}/{r['shard_id']:05d}.tar"
        with (root / shard).open("ab") as handle:
            local.append({**r, "offset": handle.tell()})
            handle.write(_range(shard, r["offset"], r["size"]))
    pq.write_table(pa.Table.from_pylist(local, schema=table.schema), root / index_name)
    return source, local


def _leaves(value, prefix, out):
    if isinstance(value, dict):
        for key, item in value.items():
            _leaves(item, f"{prefix}/{key}", out)
    else:
        out[prefix] = value
    return out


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
            if not np.array_equal(
                np.asarray(episode[name].read_many(range(n))), values, equal_nan=values.dtype.kind == "f"
            ):
                problems.append(f"{name}: values differ")
            continue
        for leaf in sorted({k for s in steps for k in s}):
            counts["streams"] += 1
            stream = episode.streams.get(leaf)
            if isinstance(stream, RecordStream):
                if [(r.start, r.payload["value"]) for r in stream.records] != [
                    (t, s[leaf]) for t, s in enumerate(steps) if leaf in s
                ]:
                    problems.append(f"{leaf}: records differ")
                continue
            read = stream.read_many(range(n))
            present = np.array([leaf in s for s in steps])
            if not np.array_equal(episode[leaf + ".present"].read_many(range(n)), present):
                problems.append(f"{leaf}: presence differs")
            expect = [np.asarray(s[leaf], read.dtype) if leaf in s else None for s in steps]
            if any(
                e is None and read.dtype.kind == "f" and not np.isnan(r).all() for r, e in zip(read, expect)
            ) or any(e is not None and not np.array_equal(r, e) for r, e in zip(read, expect)):
                problems.append(f"{leaf}: values differ")
    scene = json.loads(group["obs_scene"][()])
    (record,) = episode["annotation.tasks"].records
    expected = {"tasks": [scene["task_description"]], **{k: v for k, v in scene.items() if k != "frozen_config"}}
    if record.payload != expected or (record.start, record.stop) != (0, n):
        problems.append("annotation.tasks differs from obs_scene")
    if episode.metadata["frozen_config"]["base64"] != scene["frozen_config"]:
        problems.append("frozen_config text differs")
    videos = {n: bytes(group[n][()]).rstrip(b"\0").decode() for n in names if n.startswith("obs/sensor_data/")}
    for camera in group["obs/sensor_param"]:
        name = f"obs/sensor_data/{camera}"
        if not videos.get(name):  # unnamed: reading must raise
            try:
                episode[name].read_many([0])
                problems.append(f"{name}: read without a video name")
            except DataError:
                counts["unnamed_cameras"] += 1
            continue
        with av.open(str(house_dir / videos[name])) as container:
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
    source, local = _mirror(collection, parts, count, root)
    dataset = epishelf.release("molmobot/allenai").load(collection, path=root / source.path)
    config, split = collection.split("/")
    expected, lengths, listed = {}, {}, {}  # episode ID -> (h5 path, trajectory); its length; the index's lengths
    for r in local:
        with (root / source.path / f"{r['shard_id']:05d}.tar").open("rb") as handle:
            handle.seek(r["offset"])
            raw = subprocess.run(["zstd", "-dc"], input=handle.read(r["size"]), capture_output=True, check=True).stdout
        target = root / "extracted" / config / f"part{r['part']}" / split  # bulk_download.py's layout
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            archive.extractall(target, filter="data")
            names = archive.getnames()
        if r["path"].endswith(INDEX):
            for house, files in json.loads((target / "valid_trajectory_index.json").read_text()).items():
                for h5, trajectories in files.items():
                    listed.update({(r["part"], h5, k): v for k, v in trajectories.items()})
            continue
        for name in sorted(n for n in names if n.endswith(".h5")):
            with h5py.File(target / name, "r") as f:
                mask = f["valid_traj_mask"][()] if "valid_traj_mask" in f else None
                for key in (k for k in f if k.startswith("traj_")):
                    if mask is None or mask[int(key[5:])]:
                        house, file = name.split("/")
                        eid = f"part{r['part']}/{house}/{file[13:-3]}/{key}"
                        expected[eid] = (target / name, key)
                        lengths[eid] = (r["part"], name, key, len(f[key]["success"]))
    problems = []
    if sorted(dataset.reader.ids) != sorted(expected):
        problems.append(f"episode set differs: {sorted(set(dataset.reader.ids) ^ set(expected))[:5]}")
    indexed = [v for v in lengths.values() if any(k[0] == v[0] for k in listed)]
    if any(listed.get(v[:3]) != v[3] for v in indexed):
        problems.append("the trajectory index disagrees with the files")
    counts = {"episodes": len(dataset), "steps": 0, "streams": 0, "videos": 0, "frames": 0, "unnamed_cameras": 0}
    rates = set()
    for i in range(len(dataset)):
        episode = dataset[i]
        path, key = expected[episode.id]
        with h5py.File(path, "r") as f:
            found, dt = _compare(episode, f[key], path.parent, counts)
        problems += [f"{episode.id}: {p}" for p in found]
        counts["steps"] += len(episode["success"])
        rates.add(dt)
    extracted = sorted((root / "extracted" / config).glob(f"part*/{split}"))
    if sorted(i for p in extracted if any(p.glob("house_*")) for i in RobotDataset.open(p).reader.ids) != sorted(
        dataset.reader.ids
    ):
        problems.append("the extracted layout gives other episodes")
    return {
        "collection": collection,
        "packages": [r["path"] for r in local],
        "lengths_from": dataset.spec["lengths_from"],
        "policy_dt_ms": sorted(rates),
        **counts,
        "mismatches": problems,
    }


def convert(root):
    collection = "FrankaPickOmniCamConfig/val"
    dataset = epishelf.release("molmobot/allenai").load(
        collection, path=root / f"{collection.split('/')[0]}/val_shards"
    )
    receipt = dataset.convert(root / "brcd", streams=TRAINED, threads=1)
    converted = RobotDataset.open(root / "brcd")
    same = all(
        np.array_equal(np.stack(a.read_many(range(len(a)))), np.stack(b.read_many(range(len(b)))), equal_nan=True)
        for i in range(len(dataset))
        for a, b in [(dataset[i]["actions/joint_pos/arm"], converted[i]["actions/joint_pos/arm"])]
    )
    return {"collection": collection, "episodes": receipt["episodes"], "steps": receipt["steps"], "values_equal": same}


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
        "independent_read": "zstd CLI, tarfile, h5py, json, PyAV (rgb24)",
        "results": results,
        "conversion": convert(args.destination),
        "totals": {k: sum(r[k] for r in results) for k in ("episodes", "steps", "streams", "videos", "frames")},
        "mismatches": sum(len(r["mismatches"]) for r in results),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("totals", "mismatches")}))
    shutil.rmtree(args.destination)


if __name__ == "__main__":
    main()

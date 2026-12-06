"""MolmoBot-Data val packages read through the reader against an independent read of the same bytes.

    uv run python scripts/checks/molmobot.py --destination artifacts/molmobot --report reports/molmobot-sources.json

For each sampled configuration, the smallest house packages of a val split (and the split's trajectory index package,
when it publishes one) are range-read from the pinned revision into compact local shards, beside the split's index
filtered to those packages with their local offsets: a partial mirror the reader opens as
`release.load(collection, path=...)`. Independently, each package is decompressed with the zstd command-line tool,
unpacked with tarfile and read with h5py, json and PyAV. Compared, for every episode: the episode set (the valid
mask, or every trajectory where a file has none) and the trajectory index's lengths; every HDF5 dataset's values
(JSON rows key by key, with absence); the task record against obs_scene; and every RGB and depth video's frame count
and decoded frames at the first, middle and last step. The extracted layout is opened too and must give the same
episodes, and one configuration is converted to BRCD and read back.
"""

import argparse
import io
import json
import shutil
import subprocess
import tarfile
import time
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
from epishelf import RobotDataset
from epishelf.catalog.molmobot import REPO, REVISION
from epishelf.core import RecordStream

COMMERCIAL = pq.read_table(
    hf_hub_download(REPO, "commercial_episodes.parquet", repo_type="dataset", revision=REVISION)
).to_pylist()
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
SAMPLES = {  # collection -> number of smallest house packages
    "FrankaPickOmniCamConfig/val": 4,
    "FrankaPickAndPlaceOmniCamConfig/val": 3,
    "FrankaPickAndPlaceNextToOmniCamConfig/val": 2,
    "RBY1PickDataGenConfig/val": 3,
    "RBY1OpenDataGenConfig/val": 2,
    "DoorOpeningDataGenConfig/val": 2,
}


def _range(path, start, size):
    url = hf_hub_url(REPO, path, repo_type="dataset", revision=REVISION)
    data = urlopen(Request(url, headers={"Range": f"bytes={start}-{start + size - 1}"}), timeout=300).read()
    assert len(data) == size, path
    return data


def _mirror(collection, count, root):
    """Sparse shard copies holding the selected packages, with the index filtered to them: {path: row}."""
    release = epishelf.release("molmobot/allenai")
    source = release.source(collection)
    (index_name,) = source.companions
    table = pq.read_table(hf_hub_download(REPO, index_name, repo_type="dataset", revision=REVISION))
    rows = table.to_pylist()
    houses = sorted((r for r in rows if "_house_" in r["path"]), key=lambda r: r["size"])[:count]
    extra = [r for r in rows if r["path"].endswith("_valid_trajectory_index.json.tar.zst")]
    selected = houses + extra
    shards = root / source.path
    shards.mkdir(parents=True)
    local = []  # the selected rows, at their offsets in the compact local shards
    for r in selected:
        with (shards / f"{r['shard_id']:05d}.tar").open("ab") as handle:
            offset = handle.tell()
            handle.write(_range(f"{source.path}/{r['shard_id']:05d}.tar", r["offset"], r["size"]))
        local.append({**r, "offset": offset})
    pq.write_table(pa.Table.from_pylist(local, schema=table.schema), root / index_name)
    return source, selected, local, int(sum(r["size"] for r in selected))


def _id(part, h5, key):
    house, file = h5.split("/")
    return f"part{part}/{house}/{file.removeprefix('trajectories_').removesuffix('.h5')}/{key}"


def _unzstd(data):
    return subprocess.run(["zstd", "-dc"], input=data, capture_output=True, check=True).stdout


def _rows(values):
    return [json.loads(bytes(r).rstrip(b"\0")) for r in values]


def _leaves(value, prefix, out):
    if isinstance(value, dict):
        for key, item in value.items():
            _leaves(item, f"{prefix}/{key}", out)
    else:
        out[prefix] = value
    return out


def _frames(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
        return frames, stream.codec_context.pix_fmt


def _episode_differences(episode, group, house_dir):
    """Every HDF5 dataset, the task record and the videos of one trajectory against the reader's episode."""
    problems, compared = (
        [],
        {"datasets": 0, "json_leaves": 0, "videos": 0, "frames": 0, "linked_by_name": 0, "cut_json_datasets": 0},
    )
    n = len(group["success"])
    scene = json.loads(group["obs_scene"][()])
    names = []
    group.visit(lambda name: names.append(name) if isinstance(group[name], h5py.Dataset) else None)
    for name in names:
        node = group[name]
        if name == "obs_scene" or name.startswith("obs/sensor_data/"):
            continue
        values = node[()]
        if node.dtype == np.uint8 and node.ndim == 2:
            try:
                rows = _rows(values)
            except ValueError:  # rows cut at the dataset's width: the stored bytes
                compared["cut_json_datasets"] += 1
                if not np.array_equal(np.asarray(episode[name].read_many(range(n))), values):
                    problems.append(f"{name}: stored bytes differ")
                continue
            steps = [_leaves(r, name, {}) for r in rows]
            for leaf in sorted({k for s in steps for k in s}):
                compared["json_leaves"] += 1
                stream = episode.streams.get(leaf)
                if stream is None:
                    problems.append(f"{leaf}: missing")
                    continue
                if isinstance(stream, RecordStream):
                    expect = [(t, s[leaf]) for t, s in enumerate(steps) if leaf in s]
                    if [(r.start, r.payload["value"]) for r in stream.records] != expect:
                        problems.append(f"{leaf}: records differ")
                    continue
                read = stream.read_many(range(n))
                present = np.array([leaf in s for s in steps])
                if not np.array_equal(episode[leaf + ".present"].read_many(range(n)), present):
                    problems.append(f"{leaf}: presence differs")
                for t, s in enumerate(steps):
                    if leaf in s and not np.array_equal(np.asarray(read[t]), np.asarray(s[leaf], read[t].dtype)):
                        problems.append(f"{leaf}[{t}] differs")
                        break
                    if leaf not in s and read.dtype.kind == "f" and not np.isnan(read[t]).all():
                        problems.append(f"{leaf}[{t}] is not NaN where absent")
                        break
            continue
        compared["datasets"] += 1
        read = episode[name].read_many(range(n))
        if not np.array_equal(np.asarray(read), values, equal_nan=values.dtype.kind == "f"):
            problems.append(f"{name}: values differ")
    (record,) = episode["annotation.tasks"].records
    if record.payload["tasks"] != [scene["task_description"]] or (record.start, record.stop) != (0, n):
        problems.append("annotation.tasks differs from obs_scene")
    if any(record.payload.get(k) != v for k, v in scene.items() if k != "frozen_config"):
        problems.append("annotation.tasks payload differs from obs_scene")
    if episode.metadata["frozen_config"]["base64"] != scene["frozen_config"]:
        problems.append("frozen_config text differs")
    videos = {n: bytes(group[n][()]).rstrip(b"\0").decode() for n in names if n.startswith("obs/sensor_data/")}
    if not videos:  # unprocessed file: the video files as data_format.md names them
        trajectory, batch = int(group.name.split("_")[-1]), Path(group.file.filename).stem.split("_", 1)[1]
        for camera in group["obs/sensor_param"]:
            for name in (camera, f"{camera}_depth"):
                file = f"episode_{trajectory:08d}_{name}_{batch}.mp4"
                if (house_dir / file).is_file():
                    videos[f"obs/sensor_data/{name}"] = file
        compared["linked_by_name"] = len(videos)
    if set(videos) != {k for k in episode.streams if k.startswith("obs/sensor_data/")}:
        problems.append(f"cameras differ: {sorted(videos)}")
    for name, file in sorted(videos.items()):
        frames, pix_fmt = _frames(house_dir / file)
        compared["videos"] += 1
        if len(frames) != n:
            problems.append(f"{name}: {len(frames)} frames for {n} steps")
        steps = sorted({0, n // 2, n - 1})
        read = episode[name].read_many(steps)
        compared["frames"] += len(steps)
        worst = max(int(np.abs(read[i].astype(int) - frames[s].astype(int)).max()) for i, s in enumerate(steps))
        if worst:
            problems.append(f"{name} ({pix_fmt}): frames differ by up to {worst}")
    return problems, compared, scene["policy_dt_ms"], n


def check(collection, count, root):
    started = time.perf_counter()
    source, selected, local, read_bytes = _mirror(collection, count, root)
    fetched = time.perf_counter() - started
    release = epishelf.release("molmobot/allenai")
    started = time.perf_counter()
    dataset = release.load(collection, path=root / source.path, depth=True, repair_video_paths=True)
    opened = time.perf_counter() - started
    config, split = collection.split("/")
    indexes, expected, lengths, mask_absent, counts = {}, {}, {}, [], {}  # expected: ID -> (h5 path, trajectory)
    for r in local:
        raw = _unzstd(_range_local(root, source.path, r))
        assert len(raw) == r["inflated_size"]
        target = root / "extracted" / config / f"part{r['part']}" / split  # bulk_download.py's layout
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            archive.extractall(target, filter="data")
            names = archive.getnames()
        if r["path"].endswith("_valid_trajectory_index.json.tar.zst"):
            indexes[r["part"]] = json.loads((target / "valid_trajectory_index.json").read_text())
            continue
        counts[r["part"], r["path"]] = {"trajectories": 0, "valid": 0}
        for name in sorted(n for n in names if n.endswith(".h5")):
            with h5py.File(target / name, "r") as f:
                mask = f["valid_traj_mask"][()] if "valid_traj_mask" in f else None
                if mask is None:
                    mask_absent.append(name)
                for key in f:
                    if not key.startswith("traj_"):
                        continue
                    counts[r["part"], r["path"]]["trajectories"] += 1
                    if mask is None or mask[int(key[5:])]:
                        counts[r["part"], r["path"]]["valid"] += 1
                        eid = _id(r["part"], name, key)
                        expected[eid] = (target / name, key)
                        lengths[eid] = len(f[key]["success"])
    commercial = [  # what the commercial list says of these packages, beside their trajectory counts
        {
            "path": c["path"],
            "part": c["part"],
            "valid_episodes_string": c["valid_episodes_string"],
            "episodes_total": c["episodes_total"],
            **counts[c["part"], c["path"]],
        }
        for c in COMMERCIAL
        if c["config"] == config and c["split"] == split and (c["part"], c["path"]) in counts
    ]
    listed = {
        _id(r["part"], h5, key): length
        for r in selected
        if r["part"] in indexes and "_house_" in r["path"]
        for h5, trajectories in indexes[r["part"]].get("house_" + r["path"].rsplit("_house_")[1][:-8], {}).items()
        for key, length in trajectories.items()
    }
    covered = {e for e in expected if int(e.split("/")[0][4:]) in indexes}
    agreement = (
        {
            "parts": sorted(indexes),
            "episodes_listed": len(listed),
            "same_episodes_as_valid_traj_mask": set(listed) == covered,
            "same_lengths": all(lengths.get(k) == v for k, v in listed.items()),
        }
        if indexes
        else None
    )
    problems = []
    if sorted(dataset.reader.ids) != sorted(expected):
        problems.append(f"episode set differs: {sorted(set(dataset.reader.ids) ^ set(expected))[:5]}")
    totals = {
        "episodes": 0,
        "steps": 0,
        "datasets": 0,
        "cut_json_datasets": 0,
        "json_leaves": 0,
        "videos": 0,
        "frames": 0,
        "linked_by_name": 0,
    }
    rates = set()
    started = time.perf_counter()
    for i in range(len(dataset)):
        episode = dataset[i]
        path, key = expected[episode.id]
        with h5py.File(path, "r") as f:
            found, compared, dt, n = _episode_differences(episode, f[key], path.parent)
        problems += [f"{episode.id}: {p}" for p in found]
        rates.add(dt)
        totals["episodes"] += 1
        totals["steps"] += n
        for k, v in compared.items():
            totals[k] += v
    read = time.perf_counter() - started
    parts = sorted((root / "extracted" / config).glob(f"part*/{split}"))
    same_layout = sorted(i for p in parts if any(p.glob("house_*")) for i in RobotDataset.open(p).reader.ids)
    if same_layout != sorted(dataset.reader.ids):
        problems.append("extracted layout gives other episodes")
    return {
        "collection": collection,
        "packages": [
            {k: r[k] for k in ("path", "part", "shard_id", "offset", "size", "inflated_size")} for r in selected
        ],
        "range_read_bytes": read_bytes,
        "files_without_valid_traj_mask": mask_absent,
        "commercial_list_rows": commercial,
        "trajectory_index": agreement,
        "lengths_from": dataset.spec["lengths_from"],
        "coverage": dataset.coverage,
        "policy_dt_ms": sorted(rates),
        **totals,
        "seconds": {"range_reads": round(fetched, 1), "open": round(opened, 2), "read_and_compare": round(read, 1)},
        "mismatches": problems,
    }


def _range_local(root, shards, r):
    with (root / shards / f"{r['shard_id']:05d}.tar").open("rb") as handle:
        handle.seek(r["offset"])
        return handle.read(r["size"])


def convert(root):
    release = epishelf.release("molmobot/allenai")
    collection = "FrankaPickOmniCamConfig/val"
    dataset = release.load(collection, path=root / release.source(collection).path)
    receipt = dataset.convert(root / "brcd", streams=TRAINED, threads=1)
    converted = RobotDataset.open(root / "brcd")
    same = all(
        dataset[i].id == converted[i].id
        and np.array_equal(
            np.stack(dataset[i]["actions/joint_pos/arm"].read_many(range(len(dataset[i]["success"])))),
            np.stack(converted[i]["actions/joint_pos/arm"].read_many(range(len(dataset[i]["success"])))),
            equal_nan=True,
        )
        for i in range(len(dataset))
    )
    return {
        "collection": collection,
        "episodes": receipt["episodes"],
        "steps": receipt["steps"],
        "streams": receipt["streams"],
        "encoding": receipt["encoding"],
        "joint_pos_arm_equal_after_read_back": same,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("artifacts/molmobot"))
    parser.add_argument("--report", type=Path, default=Path("reports/molmobot-sources.json"))
    args = parser.parse_args()
    if args.destination.exists():
        raise SystemExit(f"{args.destination} exists; give a new destination (it is deleted when the check ends)")
    results = [check(c, n, args.destination) for c, n in SAMPLES.items()]
    report = {
        **header(__file__),
        "source": {"repo": REPO, "revision": REVISION},
        "independent_read": "zstd CLI, tarfile, h5py, json, PyAV (rgb24)",
        "results": results,
        "conversion": convert(args.destination),
        "totals": {
            k: sum(r[k] for r in results) for k in ("episodes", "steps", "videos", "frames", "range_read_bytes")
        },
        "mismatches": sum(len(r["mismatches"]) for r in results),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("totals", "mismatches")}))
    shutil.rmtree(args.destination)


if __name__ == "__main__":
    main()

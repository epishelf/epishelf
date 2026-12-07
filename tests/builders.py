"""Fixture builders shared by the tests: small LeRobot datasets, a fake Hub, a counting reader."""

import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

H, W = 9, 13  # odd sizes: the lossless RGB encoding needs no chroma subsampling


def lerobot_v2(root, features, columns, *, version="v2.1", episodes=1):
    info = {
        "codebase_version": version,
        "fps": 20,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": features,
    }
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/episodes.jsonl").write_text(
        "".join(json.dumps({"episode_index": e, "tasks": ["t"], "length": 2}) + "\n" for e in range(episodes))
    )
    for e in range(episodes):
        path = root / f"data/chunk-000/episode_{e:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns), path)
    return root


def lerobot_v3(root, *, lengths, rate):
    """A LeRobot v3 dataset: one parquet and one shared H.264 (QP 0) video file for every episode."""
    from fractions import Fraction

    import av
    import pyarrow as pa
    import pyarrow.parquet as pq

    info = {
        "codebase_version": "v3.0",
        "fps": rate,
        "features": {
            "cam": {"dtype": "video", "shape": [H + 1, W + 1, 3], "names": ["height", "width", "channels"]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
        },
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps(info))
    video = root / "videos/cam/chunk-000/file-000.mp4"
    video.parent.mkdir(parents=True)
    total = sum(lengths)
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.width, stream.height, stream.pix_fmt = W + 1, H + 1, "yuv420p"  # even: 4:2:0
        stream.options = {"qp": "0"}
        for i in range(total):
            pixels = np.random.default_rng(i).integers(0, 256, (H + 1, W + 1, 3), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, rate)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    rows, data, start = [], {"timestamp": [], "index": [], "episode_index": []}, 0
    for e, n in enumerate(lengths):
        rows.append(
            {
                "episode_index": e, "length": n, "tasks": ["t"], "data/chunk_index": 0, "data/file_index": 0,
                "dataset_from_index": start, "dataset_to_index": start + n, "videos/cam/chunk_index": 0,
                "videos/cam/file_index": 0, "videos/cam/from_timestamp": start / rate,
                "videos/cam/to_timestamp": (start + n) / rate,
            }
        )  # fmt: skip
        data["timestamp"] += [i / rate for i in range(n)]
        data["index"] += list(range(start, start + n))
        data["episode_index"] += [e] * n
        start += n
    pq.write_table(pa.Table.from_pylist(rows), root / "meta/episodes/chunk-000/file-000.parquet")
    (root / "data/chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.table({**data, "timestamp": pa.array(data["timestamp"], pa.float32())}),
        root / "data/chunk-000/file-000.parquet",
    )
    return root


def fake_hub(monkeypatch, files):
    """A pinned repository holding `files` {path: bytes}, with their Hub content hashes (`.tar` and `.zip` files as
    LFS): path lookups, folder listings and downloads (preparation's and `hf_hub_download`'s; an unpacker's range
    requests as (path, start, stop)) are recorded."""
    import hashlib

    import huggingface_hub

    from epishelf import preparation as module

    asked, listed, fetched = [], [], []

    def entry(name):
        data = files[name]
        lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if name.endswith((".tar", ".zip")) else None
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        return SimpleNamespace(path=name, size=len(data), blob_id=blob, lfs=lfs)

    def paths_info(repo, paths, **kwargs):
        asked.extend(paths)
        return [entry(p) for p in paths if p in files]

    def tree(repo, path_in_repo, recursive, **kwargs):
        listed.append(path_in_repo)
        return [entry(p) for p in files if not path_in_repo or p.startswith(path_in_repo + "/")]

    monkeypatch.setattr(
        huggingface_hub, "HfApi", lambda: SimpleNamespace(get_paths_info=paths_info, list_repo_tree=tree)
    )

    def download(repo, revision, names, destination, **kwargs):
        for name in names:
            fetched.append(name)
            (destination / name).parent.mkdir(parents=True, exist_ok=True)
            (destination / name).write_bytes(files[name])

    monkeypatch.setattr(module, "download_files", download)

    def hub_download(repo, name, *, repo_type, revision, local_dir):
        fetched.append(name)
        (local_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (local_dir / name).write_bytes(files[name])
        return str(local_dir / name)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub_download)

    from contextlib import contextmanager
    from io import BytesIO

    from epishelf import unpackers

    @contextmanager
    def fetch_range(repo, revision, name, start, stop):  # one HTTP range request of an unpacker
        fetched.append((name, start, stop))
        yield BytesIO(files[name][start:stop])

    monkeypatch.setattr(unpackers, "_fetch", fetch_range)
    return asked, listed, fetched


def prepared(address, destination, *, archive=None, **options):
    """The path that `epishelf.download` prepares the episodes of `address` at in `destination` (`archive`: the one
    archive of a file set)."""
    from pathlib import Path

    import epishelf

    if archive is not None:
        options["include"] = [archive]
    plan = epishelf.download(address, local_dir=destination, **options)
    return Path(plan["collections"][0]["local"])


class Counting:
    """A reader that counts the episodes opened through it."""

    def __init__(self, reader):
        self.reader, self.opened = reader, 0

    def __len__(self):
        return len(self.reader)

    def __getitem__(self, index):
        self.opened += 1
        return self.reader[index]

    def __getattr__(self, name):
        return getattr(self.reader, name)


MOLMOBOT_CONFIG = "FrankaPickOmniCamConfig"
MOLMOBOT_HOUSES = {  # part -> house -> {batch: [(length, valid)]}: two batches, one invalid trajectory
    0: {"house_7": {1: [(4, True), (3, False)], 2: [(5, True)]}, "house_12": {1: [(3, True)]}},
    1: {"house_7": {1: [(2, True)]}},  # unprocessed, without an index
}


def _molmobot_video(path, frames):
    """An H.264 video of `frames` (QP 0), stamped at 20/303 s per frame as the source's are."""
    from fractions import Fraction

    import av

    with av.open(str(path), "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=Fraction(303, 20))
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = "yuv444p"
        stream.options = {"qp": "0"}
        for i, pixels in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(20, 303)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _molmobot_rows(rows, width=96):
    """NUL-padded JSON objects, one uint8 row per step, as the publisher stores them."""
    out = np.zeros((len(rows), width), np.uint8)
    for i, row in enumerate(rows):
        data = json.dumps(row).encode()
        out[i, : len(data)] = np.frombuffer(data, np.uint8)
    return out


def _molmobot_house(directory, house, trajectories, *, seed, processed):
    """`house_<N>/`: one HDF5 file per batch ({batch: [(length, valid)]}) with a `.h5.bak` copy and an RGB video per
    trajectory, whose depth video is named but not written (readers never open it); unprocessed files, as some
    published parts are, lack valid_traj_mask, stats/ and the obs/sensor_data video names. Returns the house's valid
    trajectory index entry."""
    import h5py

    rng = np.random.default_rng(seed)
    batches = len(trajectories)
    root = directory / house
    root.mkdir(parents=True)
    for batch, trajs in trajectories.items():
        suffix = f"batch_{batch}_of_{batches}"
        with h5py.File(root / f"trajectories_{suffix}.h5", "w") as f:
            if processed:
                f["valid_traj_mask"] = np.array([valid for _, valid in trajs])
            for i, (n, _) in enumerate(trajs):
                g = f.create_group(f"traj_{i}")
                arm = rng.normal(size=(n, 2)).round(6).tolist()
                g["actions/commanded_action"] = _molmobot_rows(
                    [{}] + [{"arm": a, "gripper": [255.0]} for a in arm[1:]]
                )
                g["actions/joint_pos"] = _molmobot_rows([{"arm": a} for a in arm[:-1]] + [{}])
                g["obs/agent/qpos"] = _molmobot_rows([{"arm": a, "base": []} for a in arm])
                g["obs/extra/grasp_state_obj"] = _molmobot_rows(
                    [{"gripper": {"held": bool(t % 2), "touching": False}} for t in range(n)]
                )
                g["obs/extra/task_info"] = _molmobot_rows([{"step": t, "note": "x" * (t % 2)} for t in range(n)])
                g["obs/extra/tcp_pose"] = rng.normal(size=(n, 7)).astype(np.float32)
                g["success"] = np.arange(n) == n - 1
                scene = {
                    "task_type": "pick",
                    "task_description": f"pick up the {house} object {batch}/{i}",
                    "policy_dt_ms": 66.0,
                    "frozen_config": "gASVAAAAAAAAAAA=",
                    "referral_expressions": {"obj": [["object", 1.0]]},
                }
                g["obs_scene"] = json.dumps(scene)
                g["obs/sensor_param/cam/intrinsic_cv"] = np.tile(np.eye(3), (n, 1, 1))
                g.create_group("obs/sensor_data")
                for camera in ("cam", "cam_depth"):
                    name = f"episode_{i:08d}_{camera}_{suffix}.mp4"
                    if processed:
                        g[f"obs/sensor_data/{camera}"] = np.frombuffer(name.encode().ljust(64, b"\0"), np.uint8)
                _molmobot_video(
                    root / f"episode_{i:08d}_cam_{suffix}.mp4", rng.integers(0, 256, (n, 8, 12, 3), np.uint8)
                )
            if processed:
                f["stats/traj_0/actions/joint_pos"] = json.dumps({"arm": {"mean": [0.0, 0.0]}})
        (root / f"trajectories_{suffix}.h5.bak").write_bytes((root / f"trajectories_{suffix}.h5").read_bytes())
    return {
        f"{house}/trajectories_batch_{batch}_of_{batches}.h5": {
            f"traj_{i}": n for i, (n, valid) in enumerate(trajs) if valid
        }
        for batch, trajs in trajectories.items()
    }


def _tar(members):
    """An uncompressed tar of {name: bytes}, in the given order."""
    import io
    import tarfile

    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return out.getvalue()


def _zstd(data):
    sink = pa.BufferOutputStream()
    with pa.CompressedOutputStream(sink, "zstd") as compressed:
        compressed.write(data)
    return sink.getvalue().to_pybytes()


def molmobot_split(root, *, split="val"):
    """A tiny MolmoBot split as published, `root/hub/<config>/<split>_shards/NNNNN.tar` (zstd packages, one shard per
    part, in the publisher's order: statistics, cache, houses, trajectory index) with
    `<split>_pkgs-00000-of-00001.parquet`, and as bulk_download.py unpacks it, `root/extracted/<config>/part<N>/<split>/`.
    Part 0 is post-processed; part 1 is not (no trajectory index). Returns {repository path: bytes} of the hub layout."""
    import io
    import tarfile

    rows, files = [], {}
    for part, houses in MOLMOBOT_HOUSES.items():
        extracted = root / "extracted" / MOLMOBOT_CONFIG / f"part{part}" / split
        extracted.mkdir(parents=True)
        packages, trajectory_index = {}, {}
        if part == 0:
            stats = json.dumps({"actions/joint_pos/arm": {"count": 1}}).encode()
            (extracted / "aggregated_stats.json").write_bytes(stats)
            packages[f"{MOLMOBOT_CONFIG}_aggregated_stats.json.tar.zst"] = _tar({"aggregated_stats.json": stats})
            packages[f"{MOLMOBOT_CONFIG}_cache.tar.zst"] = _tar({"cache/dataset_cache.pkl": b"not unpacked"})
        for seed, (house, trajectories) in enumerate(houses.items()):
            trajectory_index[house] = _molmobot_house(
                extracted, house, trajectories, seed=part * 10 + seed, processed=part == 0
            )
            members = {
                f"{house}/{p.name}": p.read_bytes() for p in sorted((extracted / house).iterdir(), reverse=True)
            }
            packages[f"{MOLMOBOT_CONFIG}_{house}.tar.zst"] = _tar(members)
        if part == 0:
            data = json.dumps(trajectory_index).encode()
            (extracted / "valid_trajectory_index.json").write_bytes(data)
            packages[f"{MOLMOBOT_CONFIG}_valid_trajectory_index.json.tar.zst"] = _tar(
                {"valid_trajectory_index.json": data}
            )
        compressed = {name: _zstd(raw) for name, raw in packages.items()}
        shard = _tar(compressed)
        with tarfile.open(fileobj=io.BytesIO(shard)) as archive:
            for info in archive:
                rows.append(
                    {"path": info.name, "shard_id": part, "offset": info.offset_data, "size": info.size,
                     "inflated_size": len(packages[info.name]), "part": part}
                )  # fmt: skip
        files[f"{MOLMOBOT_CONFIG}/{split}_shards/{part:05d}.tar"] = shard
    table = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), table)
    files[f"{MOLMOBOT_CONFIG}/{split}_pkgs-00000-of-00001.parquet"] = table.getvalue()
    for name, data in files.items():
        (root / "hub" / name).parent.mkdir(parents=True, exist_ok=True)
        (root / "hub" / name).write_bytes(data)
    return files

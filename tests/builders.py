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
    LFS): path lookups, folder listings and downloads (preparation's and `hf_hub_download`'s) are recorded."""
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

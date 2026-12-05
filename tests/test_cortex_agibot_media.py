"""Cortex media prepared from AgiBot World Beta task tars: the annotated episode is the raw episode at its position in
the official sorted order, copied unchanged and checked against frame count and rate."""

import importlib
import io
import json
import tarfile
from types import SimpleNamespace

import av
import numpy as np
import pytest
from builders import prepared

from epishelf import DataError, RobotDataset


def test_agibot_videos_for_cortex_are_taken_in_official_sorted_order(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
        for _ in range(2):
            frame = av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    video = buffer.getvalue()
    root = tmp_path / "local"
    folder = root / "hf/agibot-world/AgiBotWorld-Beta/observations/327"
    folder.mkdir(parents=True)
    path = folder / "10-20.tar"
    with tarfile.open(path, "w") as archive:
        # Deliberately reversed storage order: official conversion sorts directory IDs.
        for eid in (20, 10):
            for camera in ("head", "hand_left", "hand_right"):
                info = tarfile.TarInfo(f"{eid}/videos/{camera}_color.mp4")
                info.size = len(video)
                archive.addfile(info, io.BytesIO(video))
    entry = SimpleNamespace(rfilename="observations/327/10-20.tar", size=path.stat().st_size)
    monkeypatch.setattr(
        "huggingface_hub.HfApi",
        lambda: SimpleNamespace(dataset_info=lambda *a, **k: SimpleNamespace(siblings=[entry])),
    )
    module = importlib.import_module("epishelf.preparation")
    row = {
        "task_id": "task_327",
        "episode_index": 0,
        "length": 2,
        "action_config": [{"start_frame": 0, "end_frame": 2, "action_text": "pick"}],
        "video_path": "task_327/videos/chunk-000/{video_key}/episode_000000.mp4",
    }

    def download(repo, revision, files, destination, **kwargs):
        (destination / files[0]).write_text(json.dumps(row) + "\n")
        (destination / "epishelf-acquisition.json").write_text(json.dumps({"files": {files[0]: "fixture"}}))

    monkeypatch.setattr(module, "download_files", download)
    target = tmp_path / "prepared"
    prepared(
        "cortex/official/agibot/train",
        target,
        episodes=[0],
        include_media=True,
        root=root,
        max_bytes=1024**2,
    )
    ds = RobotDataset.open(target)
    assert ds[0]["observation.images.head"][1].shape == (16, 16, 3)
    manifest = json.loads((target / "media/epishelf-media.json").read_text())
    assert {m["raw_episode"] for m in manifest["mappings"]} == {"10"}
    entry.size += 1
    with pytest.raises(DataError, match="complete size-verified"):
        prepared(
            "cortex/official/agibot/train",
            tmp_path / "rejected",
            episodes=[0],
            include_media=True,
            root=root,
            max_bytes=1024**2,
        )

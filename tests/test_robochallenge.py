"""UR5 card schemas and sampled label_meta intervals, with independently generated MP4s."""

import json
import pickle
from fractions import Fraction

import av
import numpy as np
import pytest

from epishelf import DataError, RobotDataset, families, load
from epishelf.core import RecordStream
from epishelf.media.reader import VideoReader


def _video(path, frames):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 16, 12, "yuv420p"
        stream.thread_count = 1
        stream.options = {"qp": "0"}
        for i, pts in enumerate(frames):
            pixels = np.random.default_rng(i).integers(0, 256, (12, 16, 3), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = pts, Fraction(1, 30)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _episode(root, release, number=0, *, meta_desc=False, labels=True, wrist_frames=(0, 1, 3, 4)):
    task_name = "stack_color_blocks" if release == "table30" else "arrange_fruits"
    repo = f"task_{release}_{task_name}"
    task = root / repo / "raw" / task_name
    path = task / f"data/episode_{number:06d}"
    for name in ("meta", "states", "videos"):
        (path / name).mkdir(parents=True)
    desc = {
        "task_name": task_name,
        "prompt": "Place the objects in the basket.",
        "task_tag": ["UR5"],
        "scoring": "keep me",
    }
    desc_path = task / ("meta/task_desc.json" if meta_desc else "task_desc.json")
    desc_path.parent.mkdir(exist_ok=True)
    desc_path.write_text(json.dumps(desc))
    meta = {"frames": 4, "start_time": 1750233665.0, "end_time": 1750233665.2, "extra": {"kept": True}}
    if labels:
        meta["label_meta"] = {
            "action_stages": [{"stages": [{"content": "Pick", "color": "red"}, {"content": "Place"}]}],
            "steps": [
                [
                    {
                        "start": 0.0,
                        "end": 1 / 30,
                        "start_frame": 0,
                        "end_frame": 1,
                        "frame_count": 2,
                        "action_index": 0,
                    },
                    {
                        "start": 3 / 30,
                        "end": 4 / 30,
                        "start_frame": 2,
                        "end_frame": 3,
                        "frame_count": 2,
                        "action_index": 1,
                    },
                ]
            ],
            "action": {"native": "retained"},
        }
    (path / "meta/episode_meta.json").write_text(json.dumps(meta))
    gripper = "gripper" if release == "table30" else "gripper_width"
    states = [
        {
            "joint_positions": [i + j / 10 for j in range(6)],
            "ee_positions": [i + 0.1, -0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            gripper: [0, 3, 127, 255][i] if release == "table30" else [0.085, 0.04, 0.01, 0.0][i],
            "timestamp": 1750233665.0 + i / 30,
            "extra": {"raw": i},
        }
        for i in range(4)
    ]
    (path / "states/states.jsonl").write_text("".join(json.dumps(row) + "\n" for row in states))
    names = (
        ("global_realsense_rgb.mp4", "handeye_realsense_rgb.mp4")
        if release == "table30"
        else ("cam_global_rgb.mp4", "cam_arm_rgb.mp4")
    )
    _video(path / "videos" / names[0], (0, 1, 3, 4))
    _video(path / "videos" / names[1], wrist_frames)
    return path, states


@pytest.mark.parametrize("release", ["table30", "table30v2"])
def test_native_values_records_and_copy(tmp_path, release):
    path, rows = _episode(tmp_path, release, meta_desc=release == "table30v2")
    task = path.parent.parent.name
    address = f"robochallenge/{release}/ur5/{task}"
    dataset = load(address, path=path, episodes=[0])
    episode = dataset[0]
    assert episode.id == f"RoboChallenge/task_{release}_{task}/{task}/episode_000000"
    assert episode.metadata["repo"] == f"RoboChallenge/task_{release}_{task}"
    assert episode.metadata["task"] == task
    gripper = "gripper" if release == "table30" else "gripper_width"
    for name, key, selection in (
        ("joint_positions", "joint_positions", slice(None)),
        ("ee_position", "ee_positions", slice(0, 3)),
        ("ee_quaternion", "ee_positions", slice(3, 7)),
    ):
        np.testing.assert_array_equal(episode[name][:], np.asarray([row[key] for row in rows])[:, selection])
    for name in (gripper, "timestamp"):
        np.testing.assert_array_equal(episode[name][:], [row[name] for row in rows])
    assert ("gripper_width" if release == "table30" else "gripper") not in episode.streams
    assert episode[gripper].spec.units == (None if release == "table30" else "m")
    assert episode["ee_quaternion"].spec.semantics["order"] == "xyzw"
    assert episode["timestamp"].time_index is None
    assert episode["annotation.instruction"][0].payload["text"] == "Place the objects in the basket."
    labels = episode["annotation.subtasks"]
    assert [(r.start, r.stop, r.payload["text"]) for r in labels] == [(0, 2, "Pick"), (2, 4, "Place")]
    assert labels.at(1)[0].payload["text"] == "Pick"
    assert labels.at(2)[0].payload["text"] == "Place"
    assert labels.at(4) == []
    with pytest.raises(DataError, match="availability"):
        labels.at(0, causal=True)
    assert episode["annotation.state_fields"][2].payload == {"extra": {"raw": 2}}
    for role in ("global", "wrist"):
        np.testing.assert_allclose(episode[role].encoded[1], np.asarray([0, 1, 3, 4]) / 30)
        assert episode[role][0].shape == (12, 16, 3)
        assert episode[role].read_many([3, 0, 3], size=(6, 8))[0].shape == (6, 8, 3)
    restored = pickle.loads(pickle.dumps(dataset))
    np.testing.assert_array_equal(restored[0]["global"][0], episode["global"][0])
    out = tmp_path / "brcd"
    receipt = dataset.convert(out, encoding="copy", threads=1)
    assert receipt["verification"]["result"] == "equal"
    assert receipt["source"]["address"] == address
    converted = RobotDataset.open(out)
    assert len(converted) == 1 and converted[0].id == episode.id
    again = converted[0]
    assert json.loads(converted.reader.episode_metadata()[0]["episode_meta"]) == episode.metadata["episode_meta"]
    media = VideoReader()
    try:
        for name, stream in episode.streams.items():
            if isinstance(stream, RecordStream):
                assert again[name].records == stream.records
            else:
                np.testing.assert_array_equal(np.asarray(again[name][:]), np.asarray(stream[:]))
                with pytest.raises(IndexError):
                    again[name][4]
            if name in {"global", "wrist"}:
                with media.open_media(again[name].encoded[0]) as handle:
                    assert handle.read() == stream.encoded[0].read_bytes()
                np.testing.assert_array_equal(again[name].encoded[1], stream.encoded[1])
    finally:
        media.close()
        dataset.reader.video.close()
        restored.reader.video.close()


@pytest.mark.parametrize("mismatch", ["wrist", "states", "meta"])
def test_bad_counts_are_recorded_and_never_replaced(tmp_path, mismatch):
    bad, _ = _episode(tmp_path, "table30", wrist_frames=(0, 1, 2) if mismatch == "wrist" else (0, 1, 3, 4))
    _episode(tmp_path, "table30", number=2, labels=False)
    if mismatch == "states":
        path = bad / "states/states.jsonl"
        path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    if mismatch == "meta":
        path = bad / "meta/episode_meta.json"
        meta = json.loads(path.read_text())
        meta["frames"] = 5
        path.write_text(json.dumps(meta))
    with pytest.warns(UserWarning, match="skipped 1"):
        dataset = RobotDataset.open(tmp_path, backend="robochallenge")
    assert len(dataset) == 1 and dataset[0].id.endswith("episode_000002")
    assert len(dataset.reader.skipped) == 1
    assert "Frame count mismatch" in dataset.reader.skipped[0]["reason"]
    assert dataset.spec["skipped"] == dataset.reader.skipped
    assert dataset[0]["annotation.subtasks"].records == ()
    with pytest.warns(UserWarning, match="skipped 1"):
        selected = RobotDataset.open(tmp_path, backend="robochallenge", episodes=[0])
    assert len(selected) == 0  # the next valid episode cannot substitute for the requested one


def test_stable_order_across_roots_and_releases(tmp_path):
    later, _ = _episode(tmp_path, "table30v2", number=5)
    _episode(tmp_path, "table30", number=2)
    earlier, _ = _episode(tmp_path, "table30", number=0)
    reader = RobotDataset.open(tmp_path, backend="robochallenge").reader
    assert [row["episode_id"] for row in reader.episode_metadata()] == [
        "episode_000000",
        "episode_000002",
        "episode_000005",
    ]
    assert reader.ids[0] == RobotDataset.open(earlier, backend="robochallenge")[0].id
    assert reader.ids[-1] == RobotDataset.open(later.parent.parent, backend="robochallenge")[0].id
    selected = RobotDataset.open(tmp_path, backend="robochallenge", episodes=[2, 0])
    assert selected.reader.ids == [reader.ids[0], reader.ids[2]]


def test_catalog_has_only_the_nine_ur5_collections():
    family = families["robochallenge"]
    assert set(family.releases) == {"table30", "table30v2"}
    assert len(family.release("table30").sources) == 6
    assert len(family.release("table30v2").sources) == 3
    for release in family.releases.values():
        for name, source in release.sources.items():
            assert name.startswith("ur5/") and source.backend == "robochallenge"
            assert source.options["release"] == release.name
            assert len(source.revision) == 40

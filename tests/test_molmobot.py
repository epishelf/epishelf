"""MolmoBot-Data: one episode model over shard tars of zstd packages and extracted house directories, the valid
mask, JSON-per-step decoding with presence, the task record, partial mirrors, whole downloads and conversion."""

import json

import numpy as np
import pytest
from builders import MOLMOBOT_CONFIG, Counting, fake_hub, molmobot_split

import epishelf
from epishelf import DataError, RobotDataset
from epishelf.core import RecordStream

ADDRESS = f"molmobot/allenai/{MOLMOBOT_CONFIG}/val"


@pytest.fixture(scope="module")
def split(tmp_path_factory):
    root = tmp_path_factory.mktemp("molmobot")
    return root, molmobot_split(root)


def _shards(root, **options):
    return RobotDataset.open(root / "hub" / MOLMOBOT_CONFIG / "val_shards", **options)


def _extracted(root, **options):
    parts = [root / "extracted" / MOLMOBOT_CONFIG / f"part{p}" / "val" for p in (0, 1)]
    return RobotDataset.concat([RobotDataset.open(p, **options) for p in parts])


def _values(episode):
    return {n: s for n, s in episode.streams.items() if not isinstance(s, RecordStream)}


def test_both_layouts_give_the_same_episodes(split):
    root, _ = split
    shards, extracted = _shards(root, repair_video_paths=True), _extracted(root, repair_video_paths=True)
    assert (
        shards.spec["backend"] == "molmobot"
        and RobotDataset.open(root / "extracted" / MOLMOBOT_CONFIG / "part0/val").spec["backend"] == "molmobot"
    )
    assert shards.reader.ids == [
        "part0/house_7/batch_1_of_2/traj_0",
        "part0/house_7/batch_2_of_2/traj_0",
        "part0/house_12/batch_1_of_1/traj_0",
        "part1/house_7/batch_1_of_1/traj_0",
    ]
    assert [extracted[i].id for i in range(len(extracted))] == shards.reader.ids
    for i in range(len(shards)):
        a, b = shards[i], extracted[i]
        assert a.streams.keys() == b.streams.keys()
        for name, stream in _values(a).items():
            n = len(stream)
            assert n == len(b[name]) == a.metadata["length"]
            np.testing.assert_array_equal(stream.read_many(range(n)), b[name].read_many(range(n)))
        assert a["annotation.tasks"].records == b["annotation.tasks"].records
        assert {k: a.metadata[k] for k in ("part", "house", "batch", "trajectory", "valid")} == {
            k: b.metadata[k] for k in ("part", "house", "batch", "trajectory", "valid")
        }


def test_frames_are_the_videos_frames_and_depth_is_opt_in(split):
    import av

    root, _ = split
    episode = _shards(root, depth=True)[1]
    assert episode["obs/sensor_data/cam"].spec.kind == "image"
    depth = episode["obs/sensor_data/cam_depth"]
    assert depth.spec.kind == "packed_image" and depth.spec.shape == (8, 12, 3)
    video = root / "extracted" / MOLMOBOT_CONFIG / "part0/val/house_7/episode_00000000_cam_depth_batch_2_of_2.mp4"
    with av.open(str(video)) as container:
        stored = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    np.testing.assert_array_equal(np.stack(depth.read_many(range(len(depth)))), np.stack(stored))
    default = _shards(root)[1]
    assert "obs/sensor_data/cam_depth" not in default.streams
    assert default.metadata["field_inventory"]["obs/sensor_data/cam_depth"]["to"] == []
    assert episode["obs/sensor_data/cam"].read_many([0], size=(4, 6))[0].shape == (4, 6, 3)


def test_the_valid_mask_selects_episodes_unless_invalid_ones_are_asked_for(split):
    root, _ = split
    rows = _shards(root).reader.episode_metadata()
    assert [r["valid"] for r in rows] == [True, True, True, None]  # part 1's files have no mask
    everything = _shards(root, include_invalid=True)
    flagged = {r["id"]: r["valid"] for r in everything.reader.episode_metadata()}
    assert flagged["part0/house_7/batch_1_of_2/traj_1"] is False and sum(v is False for v in flagged.values()) == 1
    assert everything.spec["lengths_from"] == {
        "part0": "HDF5 files (every package read)",
        "part1": "HDF5 files (every package read)",
    }
    assert everything[1].metadata["valid"] is False


def test_json_rows_become_leaf_streams_with_presence(split):
    root, _ = split
    episode = _shards(root)[0]
    n = len(episode["success"])
    commanded = episode["actions/commanded_action/arm"].read_many(range(n))
    assert np.isnan(commanded[0]).all() and not np.isnan(commanded[1:]).any()
    np.testing.assert_array_equal(
        episode["actions/commanded_action/arm.present"].read_many(range(n)), [False] + [True] * (n - 1)
    )
    joint = episode["actions/joint_pos/arm"].read_many(range(n))
    assert np.isnan(joint[-1]).all() and episode["actions/joint_pos/arm"].spec.kind == "action"
    assert "i+1-th action" in episode["actions/joint_pos/arm"].spec.semantics["alignment"]
    assert episode["obs/agent/qpos/base"].spec.shape == (0,) and episode["obs/agent/qpos/arm"].spec.kind == "state"
    held = episode["obs/extra/grasp_state_obj/gripper/held"]
    assert held.spec.dtype == "bool" and list(held.read_many(range(n))) == [bool(t % 2) for t in range(n)]
    note = episode["obs/extra/task_info/note"]
    assert isinstance(note, RecordStream) and [r.payload["value"] for r in note.records] == ["", "x", "", "x"]
    assert episode["obs/extra/task_info/step"].spec.dtype == "float64"
    assert episode["actions/commanded_action/gripper"].read_many([1])[0].tolist() == [255.0]


def test_the_task_is_a_record_and_the_pickle_stays_text(split):
    root, _ = split
    episode = _shards(root)[2]
    (record,) = episode["annotation.tasks"].records
    assert record.payload["tasks"] == ["pick up the house_12 object 1/0"] and "frozen_config" not in record.payload
    assert (record.start, record.stop) == (0, len(episode["success"]))
    assert episode.metadata["frozen_config"]["base64"] == "gASVAAAAAAAAAAA="
    assert episode.metadata["policy_dt_ms"] == 66.0
    assert episode["success"].time_index.ns.tolist() == [0, 66_000_000, 132_000_000]
    assert episode.metadata["stats"] == {"actions/joint_pos": {"arm": {"mean": [0.0, 0.0]}}}
    assert "*.h5.bak" in episode.metadata["omitted"]


def test_lengths_and_ids_come_from_the_index_and_the_first_episode(split):
    root, _ = split
    dataset = _shards(root)
    counting = Counting(dataset.reader)
    wrapped = RobotDataset(counting, spec=dataset.spec)
    assert wrapped.stream_lengths("actions/joint_pos/arm").tolist() == [4, 5, 3, 2]
    view = wrapped.view(anchor="success", offsets={"success": [0, 1]})
    assert len(view) == 3 + 4 + 2 + 1 and counting.opened == 0  # the reader opens its first episode itself, once
    index = dataset.reader.stream_index(["obs/extra/task_info/note", "annotation.tasks", "success"])
    assert index["obs/extra/task_info/note"]["record"] and index["annotation.tasks"]["lengths"] is None
    assert dataset.reader.stream_index(["no/such/stream"]) is None
    assert dataset.reader.stream_lengths("obs/extra/task_info/note") is None
    assert dataset.reader.stream_lengths("no/such/stream") is None
    ids = iter(["part0/house_12/batch_1_of_1/traj_0"])
    assert len(_shards(root, episodes=ids)) == 1  # a generator of IDs is read once
    assert dataset.spec["lengths_from"] == {
        "part0": "valid_trajectory_index.json",
        "part1": "HDF5 files (every package read)",
    }


def test_a_partial_mirror_reads_the_packages_of_its_shards(split, tmp_path):
    root, files = split
    shards = tmp_path / MOLMOBOT_CONFIG / "val_shards"
    shards.mkdir(parents=True)
    for name, data in files.items():
        if not name.endswith("00001.tar"):
            (tmp_path / name).write_bytes(data)
    dataset = RobotDataset.open(shards)
    assert len(dataset) == 3 and dataset.coverage == "partial"
    assert dataset.spec["shards"]["absent_shards"] == [1]
    assert dataset.collection(source="x", revision="r").coverage == "partial"
    (shards / "00000.tar").write_bytes(files[f"{MOLMOBOT_CONFIG}/val_shards/00000.tar"][:20000])
    with pytest.raises(DataError, match="shorter than its indexed package"):
        RobotDataset.open(shards)


def test_large_packages_and_missing_video_names_fail_loudly(split, tmp_path):
    import shutil

    import h5py

    root, _ = split
    with pytest.raises(DataError, match="max_package_bytes"):
        _shards(root, max_package_bytes=1024)[0]
    copy = tmp_path / "part0" / "val"
    shutil.copytree(root / "extracted" / MOLMOBOT_CONFIG / "part0" / "val", copy)
    with h5py.File(copy / "house_12/trajectories_batch_1_of_1.h5", "a") as f:
        f["traj_0/obs/sensor_data/cam"][...] = 0
    episode = RobotDataset.open(copy)[2]
    with pytest.raises(DataError, match="names no video for cam"):
        episode["obs/sensor_data/cam"].read_many([0])
    unprocessed = _shards(root)[3]  # part 1: obs/sensor_data is empty
    with pytest.raises(DataError, match="repair_video_paths=True"):
        unprocessed["obs/sensor_data/cam"].read_many([0])
    assert "obs/sensor_data/cam_depth" not in _shards(root, depth=True)[3].streams
    repaired = _shards(root, repair_video_paths=True, depth=True)[3]
    cam = repaired["obs/sensor_data/cam"]
    assert cam.spec.semantics["linked_by"] == "repair_video_paths.py rule" and len(cam.read_many([0, 1])) == 2
    assert repaired["obs/sensor_data/cam_depth"].spec.kind == "packed_image"


def test_a_whole_download_with_include_loads(tmp_path, monkeypatch, split):
    _, files = split
    release = epishelf.release("molmobot/allenai")
    source = release.source(f"{MOLMOBOT_CONFIG}/val")
    _, listed, fetched = fake_hub(monkeypatch, files)
    plan = epishelf.download(ADDRESS, root=tmp_path, include=["00000.tar"])
    assert sorted(fetched) == sorted([f"{source.path}/00000.tar", *source.companions])
    assert listed == [source.path] and plan["mode"] == "whole"
    dataset = epishelf.load(ADDRESS, root=tmp_path)
    assert len(dataset) == 3 and dataset.coverage == "partial" and dataset.address == ADDRESS
    collection = release.select([f"{MOLMOBOT_CONFIG}/val"], root=tmp_path)[f"{MOLMOBOT_CONFIG}/val"]
    assert len(collection.where(house="house_7")) == 2


def test_selected_episodes_are_refused_with_the_reason(tmp_path):
    with pytest.raises(ValueError, match="numbers no episodes globally"):
        epishelf.download(ADDRESS, episodes=[0], local_dir=tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_conversion_to_brcd_keeps_values_frames_and_records(split, tmp_path):
    root, _ = split
    dataset = _shards(root, repair_video_paths=True)
    receipt = dataset.convert(tmp_path / "brcd", encoding="frames/png")
    converted = RobotDataset.open(tmp_path / "brcd")
    assert receipt["episodes"] == len(converted) == len(dataset)
    for i in range(len(dataset)):
        a, b = dataset[i], converted[i]
        assert a.id == b.id
        for name in ("actions/commanded_action/arm", "actions/commanded_action/arm.present", "obs/extra/tcp_pose"):
            n = len(a[name])
            np.testing.assert_array_equal(np.stack(a[name].read_many(range(n))), np.stack(b[name].read_many(range(n))))
        np.testing.assert_array_equal(
            np.stack(a["obs/sensor_data/cam"].read_many(range(2))),
            np.stack(b["obs/sensor_data/cam"].read_many(range(2))),
        )
        assert b["annotation.tasks"].records[0].payload["tasks"] == a["annotation.tasks"].records[0].payload["tasks"]
    assert (
        json.loads((tmp_path / "brcd" / "mapping.json").read_text())["streams"]["obs/sensor_data/cam"]["kind"]
        == "image"
    )

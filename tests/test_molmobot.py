"""MolmoBot-Data: one episode model over shard tars of zstd packages and extracted house directories, the valid
mask, JSON-per-step decoding with presence, the task record, partial mirrors, whole downloads and conversion."""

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


def _shards(root):
    return RobotDataset.open(root / "hub" / MOLMOBOT_CONFIG / "val_shards")


def test_both_layouts_give_the_same_episodes(split):
    root, _ = split
    shards = _shards(root)
    parts = [RobotDataset.open(root / "extracted" / MOLMOBOT_CONFIG / f"part{p}" / "val") for p in (0, 1)]
    extracted = RobotDataset.concat(parts)
    assert shards.spec["backend"] == parts[0].spec["backend"] == "molmobot"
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
        for name, stream in a.streams.items():
            if isinstance(stream, RecordStream):
                assert stream.records == b[name].records
            elif "error" not in stream.spec.semantics:  # part 1's unnamed cameras
                n = a.metadata["length"]
                np.testing.assert_array_equal(stream.read_many(range(n)), b[name].read_many(range(n)))
        keys = ("part", "house", "batch", "trajectory", "valid")
        assert {k: a.metadata[k] for k in keys} == {k: b.metadata[k] for k in keys}


def test_frames_and_omitted_depth(split):
    root, _ = split
    episode = _shards(root)[1]
    assert episode["obs/sensor_data/cam"].spec.kind == "image"
    assert episode["obs/sensor_data/cam"].read_many([0], size=(4, 6))[0].shape == (4, 6, 3)
    # the depth video is named but absent from the package: it is never opened
    assert "obs/sensor_data/cam_depth" not in episode.streams
    assert "not read" in episode.metadata["field_inventory"]["obs/sensor_data/cam_depth"]["omitted"]


def test_invalid_trajectories_are_not_episodes_and_files_without_a_mask_are_read_whole(split):
    root, _ = split
    rows = _shards(root).reader.episode_metadata()
    assert "part0/house_7/batch_1_of_2/traj_1" not in [r["id"] for r in rows]  # marked invalid
    assert [r["valid"] for r in rows] == [True, True, True, None]  # part 1's file has no mask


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
    assert len(RobotDataset.open(root / "hub" / MOLMOBOT_CONFIG / "val_shards", episodes=ids)) == 1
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
    (shards / "00000.tar").write_bytes(files[f"{MOLMOBOT_CONFIG}/val_shards/00000.tar"][:2000])
    with pytest.raises(DataError, match="truncated"):
        RobotDataset.open(shards)[0]


def test_large_packages_and_unprocessed_cameras_fail_loudly(split, monkeypatch):
    from epishelf import molmobot

    root, _ = split
    unprocessed = _shards(root)[3]  # part 1: obs/sensor_data is empty
    with pytest.raises(DataError, match="part1/house_7/.*not post-processed by the publisher"):
        unprocessed["obs/sensor_data/cam"].read_many([0])
    monkeypatch.setattr(molmobot, "MAX_PACKAGE_BYTES", 1024)
    with pytest.raises(DataError, match="open the extracted split"):
        _shards(root)[0]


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
    dataset = _shards(root).slice(0, 3)  # part 0: its cameras are named
    receipt = dataset.convert(tmp_path / "brcd", encoding="frames/png")
    converted = RobotDataset.open(tmp_path / "brcd")
    assert receipt["episodes"] == len(converted) == 3
    for i in range(3):
        a, b = dataset[i], converted[i]
        assert a.id == b.id
        for name in ("actions/commanded_action/arm", "actions/commanded_action/arm.present", "obs/sensor_data/cam"):
            n = len(a[name])
            np.testing.assert_array_equal(np.stack(a[name].read_many(range(n))), np.stack(b[name].read_many(range(n))))
        assert b["annotation.tasks"].records[0].payload["tasks"] == a["annotation.tasks"].records[0].payload["tasks"]

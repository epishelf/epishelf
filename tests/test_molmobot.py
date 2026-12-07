"""MolmoBot-Data: download unpacks the publisher's shard tars of zstd packages into its own layout (selection, runs,
integrity, budget, resume, skipped parts), and the reader reads that layout: the valid trajectories, JSON-per-step
decoding with presence, the task record, partial downloads and conversion."""

import json

import numpy as np
import pytest
from builders import MOLMOBOT_CONFIG, Counting, fake_hub, molmobot_split

import epishelf
from epishelf import DataError, RobotDataset
from epishelf.core import RecordStream

ADDRESS = f"molmobot/allenai/{MOLMOBOT_CONFIG}/val"
SHARDS = f"{MOLMOBOT_CONFIG}/val_shards"


@pytest.fixture(scope="module")
def split(tmp_path_factory):
    root = tmp_path_factory.mktemp("molmobot")
    files = molmobot_split(root)
    with pytest.MonkeyPatch.context() as patch:
        fake_hub(patch, files)
        plan = epishelf.download(ADDRESS, root=root / "data")
    return root, files, plan


def _local(root):
    return root / "data/hf/allenai/molmobot-data" / MOLMOBOT_CONFIG


def _ranges(fetched):
    return [f for f in fetched if isinstance(f, tuple)]


def test_download_unpacks_the_publishers_layout_and_skips_unprocessed_parts(split):
    root, _, plan = split
    local, extracted = _local(root), root / "extracted" / MOLMOBOT_CONFIG
    (collection,) = plan["collections"]
    assert collection["local"] == str(local) and plan["mode"] == "whole"
    assert collection["skipped"] == [{"part": 1, "packages": 1, "reason": collection["skipped"][0]["reason"]}]
    assert "did not post-process" in collection["skipped"][0]["reason"]
    assert plan["download_requests"] == 1  # every package of shard 0: the whole shard, its hash checked
    unpacked = {p.relative_to(local / "part0/val") for p in (local / "part0/val").rglob("*") if p.is_file()}
    expected = {p.relative_to(extracted / "part0/val") for p in (extracted / "part0/val").rglob("*") if p.is_file()}
    assert unpacked == expected and not (local / "part1").exists() and not (local / "part0/val/cache").exists()
    for name in expected:
        assert (local / "part0/val" / name).read_bytes() == (extracted / "part0/val" / name).read_bytes()
    identity, *lines = map(json.loads, (local / ".epishelf-unpack/val.jsonl").read_text().splitlines())
    assert identity["revision"] == epishelf.release("molmobot/allenai").source(f"{MOLMOBOT_CONFIG}/val").revision
    (entry,) = [e for e in lines if e["key"] == f"part0/{MOLMOBOT_CONFIG}_house_12.tar.zst"]
    assert (
        entry["shard"] == f"{SHARDS}/00000.tar" and "part0/val/house_12/trajectories_batch_1_of_1.h5" in entry["files"]
    )


def test_the_reader_reads_the_unpacked_valid_trajectories(split):
    root, _, _ = split
    dataset = epishelf.load(ADDRESS, root=root / "data")
    assert dataset.spec["backend"] == "molmobot" and dataset.coverage == "unverified"
    assert dataset.reader.ids == [
        "part0/house_7/batch_1_of_2/traj_0",  # traj_1 is marked invalid
        "part0/house_7/batch_2_of_2/traj_0",
        "part0/house_12/batch_1_of_1/traj_0",
    ]
    same = RobotDataset.open(root / "extracted" / MOLMOBOT_CONFIG / "part0/val")  # bulk_download.py's directory
    assert same.reader.ids == dataset.reader.ids
    with pytest.raises(DataError, match="did not post-process"):  # part 1 of the bulk_download.py layout
        RobotDataset.open(root / "extracted" / MOLMOBOT_CONFIG, split="val")
    with pytest.raises(DataError, match="split 'val', not 'train'"):
        RobotDataset.open(root / "extracted" / MOLMOBOT_CONFIG / "part0/val", split="train")
    episode = dataset[1]
    assert episode["obs/sensor_data/cam"].read_many([0], size=(4, 6))[0].shape == (4, 6, 3)
    assert episode["obs/sensor_data/cam"].encoded is not None  # a video file: conversion can copy it
    assert "obs/sensor_data/cam_depth" not in episode.streams  # named, never opened (the builder writes no file)
    assert "not read" in episode.metadata["field_inventory"]["obs/sensor_data/cam_depth"]["omitted"]


def test_json_rows_become_leaf_streams_with_presence(split):
    root, _, _ = split
    episode = epishelf.load(ADDRESS, root=root / "data")[0]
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
    root, _, _ = split
    episode = epishelf.load(ADDRESS, root=root / "data")[2]
    (record,) = episode["annotation.tasks"].records
    assert record.payload["tasks"] == ["pick up the house_12 object 1/0"] and "frozen_config" not in record.payload
    assert (record.start, record.stop) == (0, len(episode["success"]))
    assert episode.metadata["frozen_config"]["base64"] == "gASVAAAAAAAAAAA="
    assert episode.metadata["policy_dt_ms"] == 66.0
    assert episode["success"].time_index.ns.tolist() == [0, 66_000_000, 132_000_000]
    assert episode.metadata["stats"] == {"actions/joint_pos": {"arm": {"mean": [0.0, 0.0]}}}
    assert "*.h5.bak" in episode.metadata["omitted"]


def test_lengths_and_ids_come_from_the_index_and_the_first_episode(split):
    root, _, _ = split
    dataset = epishelf.load(ADDRESS, root=root / "data")
    counting = Counting(dataset.reader)
    wrapped = RobotDataset(counting, spec=dataset.spec)
    assert wrapped.stream_lengths("actions/joint_pos/arm").tolist() == [4, 5, 3]
    view = wrapped.view(anchor="success", offsets={"success": [0, 1]})
    assert len(view) == 3 + 4 + 2 and counting.opened == 0  # the reader opens its first episode itself, once
    index = dataset.reader.stream_index(["obs/extra/task_info/note", "annotation.tasks", "success"])
    assert index["obs/extra/task_info/note"]["record"] and index["annotation.tasks"]["lengths"] is None
    assert dataset.reader.stream_index(["no/such/stream"]) is None
    assert dataset.reader.stream_lengths("obs/extra/task_info/note") is None
    ids = iter(["part0/house_12/batch_1_of_1/traj_0"])
    assert len(epishelf.load(ADDRESS, root=root / "data", episodes=ids)) == 1  # a generator of IDs is read once


def test_include_narrows_to_houses_with_their_parts_index_in_merged_runs(split, tmp_path, monkeypatch):
    _, files, _ = split
    _, _, fetched = fake_hub(monkeypatch, files)
    plan = epishelf.download(ADDRESS, root=tmp_path, include=["part0/val/house_7"])
    (collection,) = plan["collections"]
    assert collection["packages"] == 3 and collection["skipped"] == []  # house_7, statistics, trajectory index
    # statistics | cache (not fetched) | house_7 | house_12 (not selected) | index: three runs
    assert plan["download_requests"] == len(_ranges(fetched)) == 3
    dataset = epishelf.load(ADDRESS, root=tmp_path)
    assert {e.split("/")[1] for e in dataset.reader.ids} == {"house_7"} and dataset.coverage == "partial"
    fetched.clear()
    plan = epishelf.download(ADDRESS, root=tmp_path, include=["part0/val/house_*"])  # the rest, house_12
    assert plan["present_packages"] == 3 and plan["download_requests"] == 1 and len(_ranges(fetched)) == 1
    assert (
        len(epishelf.load(ADDRESS, root=tmp_path)) == 3 and epishelf.load(ADDRESS, root=tmp_path).coverage != "partial"
    )
    import pyarrow as pa
    import pyarrow.parquet as pq

    index = tmp_path / "hf/allenai/molmobot-data" / MOLMOBOT_CONFIG / "val_pkgs-00000-of-00001.parquet"
    rows = pq.read_table(index).to_pylist()
    (indexed,) = [r for r in rows if r["path"].endswith("_valid_trajectory_index.json.tar.zst")]
    pq.write_table(pa.Table.from_pylist([*rows, {**indexed, "part": 5}]), index)  # a processed part not downloaded
    assert epishelf.load(ADDRESS, root=tmp_path).spec["absent_parts"] == [5]
    with pytest.raises(ValueError, match="No package matches"):
        epishelf.download(ADDRESS, root=tmp_path, include=["part0/val/house_99"])
    with pytest.raises(DataError, match="only parts \\[1\\]"):
        epishelf.download(ADDRESS, root=tmp_path, include=["part1/val/*"])


def test_budget_and_dry_run_fetch_nothing(split, tmp_path, monkeypatch):
    _, files, _ = split
    _, _, fetched = fake_hub(monkeypatch, files)
    plan = epishelf.download(ADDRESS, root=tmp_path, dry_run=True)
    assert plan["download_bytes"] == len(files[f"{SHARDS}/00000.tar"]) and plan["dry_run"]
    with pytest.raises(DataError, match="exceeding max_bytes"):
        epishelf.download(ADDRESS, root=tmp_path, max_bytes=100)
    assert not _ranges(fetched) and not (tmp_path / "hf").exists()  # a dry run leaves no file


def _serve(files, change):
    """An unpacker fetch serving `change(name, start, bytes)` instead of the published bytes."""
    from contextlib import contextmanager
    from io import BytesIO

    @contextmanager
    def fetch(repo, revision, name, start, stop):
        yield BytesIO(change(name, start, files[name][start:stop]))

    return fetch


def test_an_interrupted_download_resumes(split, tmp_path, monkeypatch):
    from epishelf import unpackers

    _, files, _ = split
    fake_hub(monkeypatch, files)
    # the run of house_12 and the trajectory index ends inside house_12
    cut = _serve(files, lambda name, start, data: data[: len(data) // 3] if b"house_12" in data[:512] else data)
    monkeypatch.setattr(unpackers, "_fetch", cut)
    with pytest.raises(DataError, match="ended"):
        epishelf.download(ADDRESS, root=tmp_path, include=["part0/val/house_12"], max_workers=1)
    local = tmp_path / "hf/allenai/molmobot-data" / MOLMOBOT_CONFIG
    assert not (local / "part0/val/house_12").exists()  # staged, never published
    receipt = local / ".epishelf-unpack/val.jsonl"
    assert f"{MOLMOBOT_CONFIG}_house_12" not in receipt.read_text()
    fake_hub(monkeypatch, files)
    plan = epishelf.download(ADDRESS, root=tmp_path, include=["part0/val/house_12"])
    assert plan["present_packages"] + plan["download_packages"] == 3 and plan["download_packages"] >= 1
    assert len(epishelf.load(ADDRESS, root=tmp_path)) == 1
    assert not list((local / ".epishelf-unpack/partial").rglob("*.*"))
    identity, *lines = receipt.read_text().splitlines()
    receipt.write_text("\n".join([json.dumps({**json.loads(identity), "revision": "b" * 40}), *lines]) + "\n")
    with pytest.raises(DataError, match="unpacked from " + "b" * 40):
        epishelf.download(ADDRESS, root=tmp_path)


def test_damaged_bytes_are_refused_and_nothing_is_published(split, tmp_path, monkeypatch):
    from epishelf import unpackers

    _, files, _ = split
    fake_hub(monkeypatch, files)  # the Hub's hashes are the published shard's

    def flip_last(name, start, data):  # a byte in the shard's trailing blocks: every package still unpacks
        return data[:-1] + bytes([data[-1] ^ 1])

    monkeypatch.setattr(unpackers, "_fetch", _serve(files, flip_last))
    with pytest.raises(DataError, match="SHA-256"):
        epishelf.download(ADDRESS, root=tmp_path)  # one whole-shard run
    local = tmp_path / "hf/allenai/molmobot-data" / MOLMOBOT_CONFIG
    assert not (local / "part0").exists() and not (local / ".epishelf-unpack/val.jsonl").exists()

    def other_header(name, start, data):  # a partial run whose tar header names another package
        return data.replace(b"house_7", b"house_8", 1)

    monkeypatch.setattr(unpackers, "_fetch", _serve(files, other_header))
    with pytest.raises(DataError, match="tar header of .*house_7.* is damaged"):
        epishelf.download(ADDRESS, root=tmp_path, include=["part0/val/house_7"])


def test_selected_episodes_are_refused_with_the_reason(tmp_path):
    with pytest.raises(ValueError, match="numbers no episodes globally"):
        epishelf.download(ADDRESS, episodes=[0], local_dir=tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_conversion_copies_the_videos_and_keeps_values_and_records(split, tmp_path):
    root, _, _ = split
    dataset = epishelf.load(ADDRESS, root=root / "data")
    receipt = dataset.convert(tmp_path / "brcd", encoding="copy")
    converted = RobotDataset.open(tmp_path / "brcd")
    assert receipt["episodes"] == len(converted) == 3
    for i in range(3):
        a, b = dataset[i], converted[i]
        assert a.id == b.id
        for name in ("actions/commanded_action/arm", "actions/commanded_action/arm.present", "obs/sensor_data/cam"):
            n = len(a[name])
            np.testing.assert_array_equal(np.stack(a[name].read_many(range(n))), np.stack(b[name].read_many(range(n))))
        assert b["annotation.tasks"].records[0].payload["tasks"] == a["annotation.tasks"].records[0].payload["tasks"]

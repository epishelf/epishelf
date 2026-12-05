import importlib
import json

import h5py
import numpy as np
import pytest
from builders import prepared

from epishelf import DataError, RobotDataset, load


def fake_prepare(source, *, destination, episodes, max_bytes, **kwargs):
    root = destination / "demos"
    root.mkdir(exist_ok=True)
    path = root / "trajectory.h5"
    with h5py.File(path, "w") as out:
        for i in (0, 2, 10):
            out.create_dataset(f"traj_{i}/actions", data=np.full((3, 8), i))
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "commit_info": {"commit_id": "652ad9353c0223507a938f0e8d990dd6f1c771ad"},
                "env_info": {
                    "env_id": "PickCube-v1",
                    "env_kwargs": {"control_mode": "pd_joint_pos"},
                },
            }
        )
    )
    (destination / "epishelf-acquisition.json").write_text(
        json.dumps({"files": {"demos/trajectory.h5": "test", "demos/trajectory.json": "test"}})
    )
    return path


def test_prepare_reuse_offline_and_immutable(tmp_path, monkeypatch):
    module = importlib.import_module("epishelf.preparation")
    monkeypatch.setattr(module, "_prepare", fake_prepare)
    name = "maniskill/official/pickcube-motionplanning"
    path = prepared(name, tmp_path, episodes=[10])
    assert RobotDataset.open(tmp_path)[0].id == "traj_10"
    assert RobotDataset.open(path)[0].id == "traj_10"
    assert RobotDataset.open(tmp_path).spec["coverage"] == "partial"
    monkeypatch.setattr(module, "_prepare", lambda *a, **kw: pytest.fail("Must reuse offline"))
    assert prepared(name, tmp_path, episodes=[10]) == path
    with pytest.raises(DataError, match="different selection"):
        prepared(name, tmp_path, episodes=[2])
    with pytest.raises(DataError, match="exceed"):
        RobotDataset.open(tmp_path, episodes=[2])
    path.write_bytes(b"broken")
    with pytest.raises(DataError, match="resized"):
        prepared(name, tmp_path, episodes=[10])


def test_interrupted_prepare_resume(tmp_path, monkeypatch):
    module = importlib.import_module("epishelf.preparation")

    def fail(*a, **kw):
        raise OSError("interrupted")

    monkeypatch.setattr(module, "_prepare", fail)
    name = "maniskill/official/pickcube-motionplanning"
    with pytest.raises(OSError):
        prepared(name, tmp_path, episodes=[0])
    with pytest.raises(DataError, match="Incomplete"):
        RobotDataset.open(tmp_path)
    monkeypatch.setattr(module, "_prepare", fake_prepare)
    prepared(name, tmp_path, episodes=[0])
    ds = load(name, path=tmp_path)
    assert ds[0].id == "traj_0"
    assert not (tmp_path / "epishelf-pending.json").exists()


def test_prepare_rejects_same_size_corruption(tmp_path, monkeypatch):
    module = importlib.import_module("epishelf.preparation")
    monkeypatch.setattr(module, "_prepare", fake_prepare)
    name = "maniskill/official/pickcube-motionplanning"
    path = prepared(name, tmp_path, episodes=[0])
    original_size = path.stat().st_size
    with path.open("r+b") as source:
        source.seek(-1, 2)
        original = source.read(1)
        source.seek(-1, 2)
        source.write(bytes([original[0] ^ 1]))
    assert path.stat().st_size == original_size
    with pytest.raises(DataError, match="content changed"):
        prepared(name, tmp_path, episodes=[0])


def test_prepare_lock(tmp_path):
    import fcntl

    with (tmp_path / ".epishelf-prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(DataError, match="already running"):
            prepared("libero/nvidia/spatial", tmp_path, episodes=[0])


def test_manifest_path_escape(tmp_path):
    (tmp_path / "epishelf-prepared.json").write_text(json.dumps({"entrypoint": "../escape"}))
    with pytest.raises(DataError, match="Unsafe"):
        RobotDataset.open(tmp_path)


def test_collection_ids_and_selection(tmp_path):
    import pickle

    for task in ("a", "b"):
        folder = tmp_path / task
        folder.mkdir()
        with h5py.File(folder / "demo.hdf5", "w") as out:
            out.create_dataset("actions", data=np.ones((3, 2)))
    ds = RobotDataset.open(tmp_path, backend="hdf5-files")
    assert len(ds) == 2
    assert ds[0].id != ds[1].id
    assert pickle.loads(pickle.dumps(ds))[1]["actions"][0].shape == (2,)
    subset = RobotDataset.open(tmp_path, backend="hdf5-files", include=["b/demo.hdf5"])
    assert len(subset) == 1
    assert subset[0].metadata["file"] == "b/demo.hdf5"
    with pytest.raises(DataError):
        RobotDataset.open(tmp_path, backend="hdf5-files", include=["../escape.hdf5"])


def test_batch_order_padding_and_deduplication():
    from epishelf import Episode, Stream, StreamSpec

    reads = []

    def batch(indices):
        assert indices.dtype == np.int64  # read_many gets checked int64 arrays
        reads.append(indices.tolist())
        return [np.asarray([i]) for i in indices]

    stream = Stream(StreamSpec("x", "state", "int64", (1,)), 4, lambda i: np.asarray([i]), read_many=batch)
    ds = RobotDataset([Episode("e", {"x": stream})], spec={})
    view = ds.view(anchor="x", offsets={"x": [-1, 0, 1]}, boundary="pad")
    actual = view.__getitems__([3, 0, 3, 1])
    assert reads == [[0, 1, 2, 3]]
    for item, index in zip(actual, [3, 0, 3, 1]):
        expected = view[index]
        assert item.source_indices == expected.source_indices
        np.testing.assert_array_equal(item.masks["x"], expected.masks["x"])
        for value, target in zip(item.values["x"], expected.values["x"]):
            np.testing.assert_array_equal(value, target)
    actual[0].values["x"][0][0] = -99
    assert actual[2].values["x"][0][0] == 2


def test_sparse_labels_in_training_windows():
    from epishelf import Episode, Record, RecordStream, Stream, StreamSpec, collate_samples

    labels = RecordStream("subgoal", [Record("a", 0, 3, {"text": "pick"}), Record("b", 1, 2, {"text": "grasp"})])
    ds = RobotDataset(
        [
            Episode(
                "e",
                {
                    "x": Stream(StreamSpec("x", "action", "int64"), 3, lambda i: np.asarray(i)),
                    "subgoal": labels,
                },
            )
        ],
        spec={},
    )
    view = ds.view(anchor="x", offsets={"x": [0]}, records={"subgoal": False})
    batch = collate_samples(view.__getitems__([1, 2]))
    assert [r.id for r in batch["records"][0]["subgoal"]] == ["a", "b"]
    assert [r.id for r in view[2].records["subgoal"]] == ["a"]
    causal = ds.view(anchor="x", offsets={"x": [0]}, records={"subgoal": True})
    with pytest.raises(DataError, match="unknown"):
        causal[0]


def test_cortex_preparation_annotation_selection(tmp_path, monkeypatch):
    module = importlib.import_module("epishelf.preparation")

    def fake_download(repo, revision, files, destination, **kw):
        row = {
            "episode_index": 17,
            "task_id": "task",
            "length": 1,
            "action_config": [],
            "video_path": "missing.mp4",
        }
        (destination / files[0]).write_text(json.dumps(row) + "\n")
        (destination / "epishelf-acquisition.json").write_text(json.dumps({"files": {files[0]: "test"}}))

    monkeypatch.setattr(module, "download_files", fake_download)
    prepared("cortex/official/agibot/train", tmp_path, episodes=[0])
    ds = RobotDataset.open(tmp_path)
    assert len(ds) == 1
    assert ds[0].id == "task:17"
    with pytest.raises(DataError):
        RobotDataset.open(tmp_path, episodes=[1])

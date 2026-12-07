"""examples/convert/robomme_h5.py on a small file in RoboMME's layout: one HDF5 group per step."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pytest

from epishelf import DataError, RobotDataset

sys.path.insert(0, str(Path(__file__).parents[1] / "examples/convert"))  # spawned scan workers import it by name
import robomme_h5 as script  # noqa: E402

SUBGOALS = ["reach", "reach", "press", "press", "press"]


def _write(path, episodes=(5, 3)):
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        for e, steps in enumerate(episodes):
            setup = f.create_group(f"episode_{e}/setup")
            setup["seed"], setup["difficulty"] = 2000 + e, b"easy"
            setup["task_goal"] = np.array([b"press the button", b"push the button"], dtype=object)
            setup["front_camera_intrinsic"] = np.eye(3, dtype=np.float32)
            for i in range(steps):
                step = f.create_group(f"episode_{e}/timestep_{i}")
                step["obs/front_rgb"] = rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)
                step["obs/front_depth"] = rng.integers(0, 3000, (16, 16, 1), dtype=np.int16)
                step["obs/joint_state"] = rng.normal(size=7).astype(np.float32)
                step["action/joint_action"] = rng.normal(size=8)
                step["action/raw/quat"] = rng.normal(size=4).astype(np.float32 if i < 2 else np.float64)
                step["info/is_video_demo"] = i < 2
                step["info/simple_subgoal"] = SUBGOALS[i].encode()


def _convert(tmp_path, *arguments):
    source = tmp_path / "h5"
    source.mkdir(exist_ok=True)
    if not any(source.iterdir()):
        _write(source / "record_dataset_PressButton.h5")
    out = tmp_path / f"out{len(list(tmp_path.iterdir()))}"
    script.main([str(source), str(out), "--encoding", "mkv/ffv1:gop=1", *arguments])
    return source / "record_dataset_PressButton.h5", RobotDataset.open(out)


def test_every_field_is_converted_under_its_path(tmp_path):
    path, converted = _convert(tmp_path)
    assert [converted[e].id for e in range(len(converted))] == ["PressButton/episode_0", "PressButton/episode_1"]
    episode = converted[0]
    with h5py.File(path) as f:
        for key in (
            "obs/front_rgb",
            "obs/joint_state",
            "action/joint_action",
            "action/raw/quat",
            "info/is_video_demo",
        ):
            source = np.stack([f[f"episode_0/timestep_{i}/{key}"][()] for i in range(5)])
            read = np.stack(episode[key].read_many(range(5)))
            assert read.dtype == source.dtype  # raw/quat: float32 on the first steps, float64 as a stream
            np.testing.assert_array_equal(read, source)
    assert {name: episode[name].spec.kind for name in ("obs/front_rgb", "obs/joint_state", "action/raw/quat")} == {
        "obs/front_rgb": "image",
        "obs/joint_state": "state",
        "action/raw/quat": "action",
    }
    assert episode["action/raw/quat"].spec.semantics["source_dtypes"] == ["float32", "float64"]
    runs = [(r.start, r.stop, r.payload["text"]) for r in episode["info/simple_subgoal"].records]
    assert runs == [(0, 2, "reach"), (2, 5, "press")]
    assert episode["annotation.tasks"].records[0].payload["tasks"] == ["press the button", "push the button"]
    assert "obs/front_depth" not in episode.streams
    receipt = json.loads((Path(converted.spec["path"]) / "epishelf-conversion.json").read_text())
    assert receipt["source"]["not_converted"] == ["obs/front_depth"]
    row = pa.ipc.open_stream(Path(converted.spec["path"]) / "episodes.arrow").read_all().to_pylist()[1]
    assert (row["seed"], row["difficulty"], row["env_id"]) == (2001, "easy", "PressButton")


def test_depth_and_an_episode_selection(tmp_path):
    path, converted = _convert(tmp_path, "--depth", "--episodes", "PressButton/episode_1")
    assert len(converted) == 1 and converted[0].id == "PressButton/episode_1"
    depth = converted[0]["obs/front_depth"]
    assert (depth.spec.units, depth.spec.dtype, depth.spec.shape) == ("mm", "int16", (16, 16, 1))
    with h5py.File(path) as f:
        np.testing.assert_array_equal(depth[2], f["episode_1/timestep_2/obs/front_depth"][()])


def test_a_field_whose_float_width_differs_between_tasks_takes_the_widest(tmp_path):
    source = tmp_path / "h5"
    source.mkdir()
    _write(source / "record_dataset_PressButton.h5")
    _write(source / "record_dataset_RouteStick.h5", episodes=(4,))
    with h5py.File(source / "record_dataset_RouteStick.h5", "a") as f:  # float64 in this task only, as RoboMME's
        for i in range(4):
            value = f[f"episode_0/timestep_{i}/obs/joint_state"][()]
            del f[f"episode_0/timestep_{i}/obs/joint_state"]
            f[f"episode_0/timestep_{i}/obs/joint_state"] = value.astype(np.float64) + 1e-12
    out = tmp_path / "out"
    assert script.RoboMME(source, scan_workers=2).dtypes == script.RoboMME(source).dtypes  # the scan, in processes
    script.main([str(source), str(out), "--encoding", "mkv/ffv1:gop=1"])
    converted = RobotDataset.open(out)
    stream = converted[2]["obs/joint_state"]
    assert stream.spec.dtype == "float64" and stream.spec.semantics["source_dtypes"] == ["float32", "float64"]
    with h5py.File(source / "record_dataset_RouteStick.h5") as f:
        np.testing.assert_array_equal(stream[1], f["episode_0/timestep_1/obs/joint_state"][()])
    with h5py.File(source / "record_dataset_PressButton.h5") as f:
        np.testing.assert_array_equal(
            converted[0]["obs/joint_state"][1], f["episode_0/timestep_1/obs/joint_state"][()]
        )


def test_a_step_with_other_fields_is_an_error(tmp_path):
    source = tmp_path / "h5"
    source.mkdir()
    _write(source / "record_dataset_PressButton.h5")
    with h5py.File(source / "record_dataset_PressButton.h5", "a") as f:
        f["episode_0/timestep_3/obs/extra"] = 1.0
    with pytest.raises(DataError, match="timestep_3 does not hold the fields of timestep_0"):
        script.RoboMME(source)
    with h5py.File(source / "record_dataset_PressButton.h5", "a") as f:
        del f["episode_0/timestep_3/obs/extra"]
        del f["episode_1/timestep_1/obs/joint_state"]
        f["episode_1/timestep_1/obs/joint_state"] = np.arange(7)  # integers among floats: no dtype holds both
    with pytest.raises(DataError, match=r"obs/joint_state is \['float32', 'int64'\] in different steps"):
        script.RoboMME(source)


def test_the_scan_keeps_dtypes_and_names_a_malformed_episode(tmp_path):
    source = tmp_path / "h5"
    source.mkdir()
    _write(source / "record_dataset_PressButton.h5")
    with h5py.File(source / "record_dataset_PressButton.h5", "a") as f:
        for e, steps in enumerate((5, 3)):  # a fixed-length byte field, whose dtype has no parseable name
            for i in range(steps):
                f[f"episode_{e}/timestep_{i}/info/code"] = np.bytes_("ABCDEFGH")
    assert script.RoboMME(source).dtypes["info/code"] == (np.dtype("S8"), ["|S8"])
    with h5py.File(source / "record_dataset_PressButton.h5", "a") as f:
        del f["episode_1/timestep_1"]  # a gap in the step numbering
    with pytest.raises(DataError, match=r"PressButton/episode_1: expected setup and timestep_0\.\.1"):
        script.RoboMME(source)

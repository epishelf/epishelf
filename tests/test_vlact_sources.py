import io
import json
import tarfile
import zipfile

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from builders import fake_hub, lerobot_v2, prepared

from epishelf import DataError, RobotDataset, families, release
from epishelf.catalog.robotwin2 import TASKS as ROBOTWIN_TASKS


def test_lerobot_v20_object_features_read_with_their_parquet_element_type(tmp_path):
    """LeRobot v2.0 declares list features `object`: values keep the Parquet element type, the declaration is
    recorded, a published meta/modality.json reaches episode metadata and `actions.*` keys are actions."""
    root = lerobot_v2(
        tmp_path / "gr1",
        {
            "observation.state": {"dtype": "object", "shape": [3]},
            "actions.left_joint.position": {"dtype": "float32", "shape": [2]},
            "timestamp": {"dtype": "float64", "shape": [1]},
        },
        {
            "observation.state": pa.array([[0.5, 1.0, 2.0], [0.25, 3.0, 4.0]], pa.list_(pa.float64())),
            "actions.left_joint.position": pa.array([[1, 2], [3, 4]], pa.list_(pa.float32())),
            "timestamp": pa.array([0.0, 0.05]),
        },
        version="v2.0",
    )
    layout = {"state": {"left_arm": {"original_key": "observation.state", "start": 0, "end": 3}}}
    (root / "meta/modality.json").write_text(json.dumps(layout))
    episode = RobotDataset.open(root)[0]
    state = episode["observation.state"]
    assert state.spec.dtype == "float64" and state.spec.semantics["declared_dtype"] == "object"
    assert state[1].dtype == np.float64
    np.testing.assert_array_equal(state[1], [0.25, 3.0, 4.0])
    assert episode["actions.left_joint.position"].spec.kind == "action"
    assert episode.metadata["source_modality"] == layout


def test_preparation_extracts_selected_files_from_published_chunk_tars(tmp_path, monkeypatch):
    """RoboInter publishes `data/chunk-000.tar` instead of the files it holds: the tar is fetched, only the selected
    episodes are extracted to their declared paths, the tar is removed and its pinned hash recorded."""
    prefix = families["droid"].release("robointer").source("all").prefix
    upstream = lerobot_v2(
        tmp_path / "upstream",
        {"action": {"dtype": "float64", "shape": [2]}, "timestamp": {"dtype": "float32", "shape": [1]}},
        {"action": [[1.0, 2.0], [3.0, 4.0]], "timestamp": pa.array([0.0, 0.1], pa.float32())},
        episodes=3,
    )
    files = {prefix + n: (upstream / n).read_bytes() for n in ("meta/info.json", "meta/episodes.jsonl")}
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for e in range(3):
            archive.add(upstream / f"data/chunk-000/episode_{e:06d}.parquet", f"chunk-000/episode_{e:06d}.parquet")
    files[prefix + "data/chunk-000.tar"] = buffer.getvalue()
    asked, _, fetched = fake_hub(monkeypatch, files)
    path = prepared("droid/robointer/all", tmp_path / "prepared", episodes=[1], max_bytes=1 << 20)
    assert prefix + "data/chunk-000.tar" in fetched and prefix + "data/chunk-000/episode_000001.parquet" in asked
    assert sorted(p.name for p in (path / "data/chunk-000").iterdir()) == ["episode_000001.parquet"]
    assert not (path / "data/chunk-000.tar").exists()
    selection = json.loads((path / "epishelf-selection.json").read_text())
    assert selection["archives"][prefix + "data/chunk-000.tar"]["members"] == [
        prefix + "data/chunk-000/episode_000001.parquet"
    ]
    assert selection["download_bytes"] == sum(len(files[n]) for n in fetched)
    dataset = RobotDataset.open(tmp_path / "prepared")
    assert dataset[0].id == "1" and dataset[0]["action"][1].tolist() == [3.0, 4.0]


def test_preparation_without_file_or_tar_names_the_absent_file(tmp_path, monkeypatch):
    prefix = families["droid"].release("robointer").source("all").prefix
    upstream = lerobot_v2(
        tmp_path / "upstream", {"action": {"dtype": "float64", "shape": [1]}}, {"action": [1.0, 2.0]}
    )
    fake_hub(monkeypatch, {prefix + n: (upstream / n).read_bytes() for n in ("meta/info.json", "meta/episodes.jsonl")})
    with pytest.raises(DataError, match="absent"):
        prepared("droid/robointer/all", tmp_path / "prepared", episodes=[0], max_bytes=1 << 20)


def test_v3_preparation_lists_only_the_episode_metadata_folder(tmp_path, monkeypatch):
    """Large repositories exceed a 100,000-file listing: preparation asks for named paths and lists only
    meta/episodes, never the whole repository."""
    info = {
        "codebase_version": "v3.0",
        "fps": 10,
        "features": {"action": {"dtype": "float32", "shape": [1]}, "index": {"dtype": "int64", "shape": [1]}},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
    }
    rows = [
        {"episode_index": e, "length": 2, "tasks": ["t"], "data/chunk_index": 0, "data/file_index": 0,
         "dataset_from_index": 2 * e, "dataset_to_index": 2 * e + 2}
        for e in range(2)
    ]  # fmt: skip
    meta, data = io.BytesIO(), io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), meta)
    pq.write_table(
        pa.table(
            {
                "action": pa.array([[0.0], [1.0], [2.0], [3.0]], pa.list_(pa.float32())),
                "index": [0, 1, 2, 3],
                "episode_index": [0, 0, 1, 1],
            }
        ),
        data,
    )
    files = {
        "meta/info.json": json.dumps(info).encode(),
        "meta/episodes/chunk-000/file-000.parquet": meta.getvalue(),
        "data/chunk-000/file-000.parquet": data.getvalue(),
    }
    _, listed, fetched = fake_hub(monkeypatch, files)
    path = prepared("droid/lerobot-1.0.1/all", tmp_path / "out", episodes=[1], max_bytes=1 << 20)
    assert listed == ["meta/episodes"] and sorted(set(fetched)) == sorted(files)
    assert RobotDataset.open(path)[0]["action"][0].tolist() == [2.0]


def test_domino_task_configs_name_their_dynamic_level(tmp_path):
    from epishelf.robotwin import layout_metadata

    source = families["domino"].release("official").source("all")
    assert source.backend == "robotwin-files" and source.repo == "H-EmbodVis/DOMINO"
    assert source.location == "hf/H-EmbodVis/DOMINO/dataset"
    assert layout_metadata("stamp_seal/ARX-X5_randomized_level3_200.zip") == {
        "robotwin_task": "stamp_seal",
        "robotwin_config": "ARX-X5_randomized_level3_200",
        "robotwin_embodiment": "ARX-X5",
        "robotwin_split": "randomized",
        "robotwin_level": 3,
    }
    assert "robotwin_level" not in layout_metadata("adjust_bottle/aloha-agilex_clean_50.zip")
    root = tmp_path / "dataset"
    for config in ("aloha-agilex_clean_level1_50", "aloha-agilex_clean_level2_50"):
        path = root / "adjust_bottle" / f"{config}.zip"
        path.parent.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        with h5py.File(buffer, "w") as file:
            file["joint_action/vector"] = np.zeros((3, 14))
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(f"{config}/data/episode0.hdf5", buffer.getvalue())
    opened = families["domino"].release("official").select(path=root)
    assert opened.table().column("name").to_pylist() == ["all"]
    collection = opened["all"]
    assert [collection.dataset()[i].metadata["robotwin_level"] for i in range(2)] == [1, 2]
    assert len(collection.where(robotwin_level=2)) == 1


def test_vlact_releases_without_a_reader_say_so():
    starvla = families["robotwin2"].release("starvla-all")
    assert starvla.collections[:2] == ("clean/adjust_bottle", "clean/beat_block_hammer") and len(ROBOTWIN_TASKS) == 50
    for address in ("realomin/official", "interndata-a1/official-v21-archives"):
        with pytest.raises(DataError, match="no implemented reader"):
            release(address).select()

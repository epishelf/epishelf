import io
import json
import zipfile

import h5py
import numpy as np
import pytest
from builders import prepared

import epishelf
from epishelf import RobotDataset


@pytest.mark.parametrize("task", ["adjust_bottle", "dump_bin_bigbin", "custom_future_task"])
def test_task_config_load_and_prepare(tmp_path, task):
    release = epishelf.release("robotwin2/official")
    file = f"{task}/aloha-agilex_clean_50.zip"
    archive_path = release.source("all").local_path(tmp_path / "sources") / file
    archive_path.parent.mkdir(parents=True)
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as handle:
        handle["joint_action/vector"] = np.arange(12).reshape(3, 4)
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(f"{task}/data/episode0.hdf5", buffer.getvalue())
    native = release.load("all", root=tmp_path / "sources", files=[file])
    assert native[0]["joint_action/vector"][0].shape == (4,)
    path = prepared(
        release.address + "/all",
        tmp_path / "prepared",
        episodes=[0],
        archive=file,
        root=tmp_path / "sources",
        max_bytes=1024**2,
    )
    opened = release.load("all", path=path)
    np.testing.assert_array_equal(opened[0]["joint_action/vector"][:], native[0]["joint_action/vector"][:])
    whole = prepared(release.address + "/all", tmp_path / "whole", archive=file, root=tmp_path / "sources")
    assert len(release.load("all", path=whole)) == 1 and json.loads((whole / "epishelf-selection.json").read_text())[
        "episodes"
    ] == [0]
    marker = json.loads((tmp_path / "prepared/epishelf-prepared.json").read_text())
    assert marker["address"] == "robotwin2/official/all"
    assert marker["source"]["path"] == f"dataset/{file}"


@pytest.mark.parametrize("file", ["../x.zip", "x/../../y.zip", "/abs.zip"])
def test_prepared_file_path_safety(tmp_path, file):
    with pytest.raises(ValueError, match="Unsafe"):
        prepared("robotwin2/official/all", tmp_path, episodes=[0], archive=file)


def test_a_collection_of_files_needs_one_file_to_prepare(tmp_path):
    with pytest.raises(ValueError, match="one archive with include"):
        prepared("robotwin2/official/all", tmp_path, episodes=[0])


def _upstream_tree(root, tasks=("adjust_bottle", "beat_block_hammer"), configs=("aloha-agilex_clean_50",)):
    """The upstream layout: dataset/<task>/<config>.zip holding <config>/data/episodeN.hdf5 and instructions."""
    for task in tasks:
        for config in configs:
            path = root / task / f"{config}.zip"
            path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(path, "w") as archive:
                for episode in range(2):
                    buffer = io.BytesIO()
                    with h5py.File(buffer, "w") as file:
                        file["joint_action/vector"] = np.full((3, 14), episode, np.float64)
                    archive.writestr(f"{config}/data/episode{episode}.hdf5", buffer.getvalue())
                    archive.writestr(f"{config}/instructions/episode{episode}.json", json.dumps({"seen": [task]}))
    return root


def test_directory_spanning_tasks_gets_unique_ids(tmp_path):
    root = _upstream_tree(tmp_path / "dataset")
    extracted = tmp_path / "extracted"
    for task in ("adjust_bottle", "beat_block_hammer"):
        with zipfile.ZipFile(root / task / "aloha-agilex_clean_50.zip") as archive:
            archive.extractall(extracted / task)
    dataset = RobotDataset.open(extracted, backend="robotwin")
    ids = [dataset[i].id for i in range(len(dataset))]
    assert ids == [f"{t}/aloha-agilex_clean_50/{e}" for t in ("adjust_bottle", "beat_block_hammer") for e in (0, 1)]
    assert [row["id"] for row in dataset.reader.episode_metadata()] == ids
    assert dataset[2].metadata["instructions"]["seen"] == ["beat_block_hammer"]
    single = RobotDataset.open(extracted / "adjust_bottle", backend="robotwin")  # one directory: IDs as before
    assert [single[i].id for i in range(len(single))] == ["adjust_bottle/0", "adjust_bottle/1"]


def test_cli_converts_selected_upstream_archives(tmp_path, capsys, monkeypatch):
    import sys

    import pyarrow as pa

    from epishelf.cli import main

    root = _upstream_tree(tmp_path / "dataset", configs=("aloha-agilex_clean_50", "aloha-agilex_randomized_500"))
    out = tmp_path / "out"
    argv = ["epishelf", "convert", str(root), str(out), "--backend", "robotwin-files", "--quiet"]
    monkeypatch.setattr(sys, "argv", [*argv, "--file", "*/aloha-agilex_clean_50.zip"])
    main()
    capsys.readouterr()
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    assert [converted[i].id for i in range(len(converted))] == [
        f"{t}/aloha-agilex_clean_50.zip::aloha-agilex_clean_50/{e}"
        for t in ("adjust_bottle", "beat_block_hammer")
        for e in (0, 1)
    ]
    table = pa.ipc.open_stream(str(out / "episodes.arrow")).read_all()
    assert table.column("robotwin_task").to_pylist() == ["adjust_bottle"] * 2 + ["beat_block_hammer"] * 2
    assert set(table.column("robotwin_split").to_pylist()) == {"clean"}
    assert set(table.column("robotwin_embodiment").to_pylist()) == {"aloha-agilex"}
    native = RobotDataset.open(root, backend="robotwin-files", files=["beat_block_hammer/*.zip"])
    assert [native[i].metadata["robotwin_split"] for i in range(len(native))] == ["clean"] * 2 + ["randomized"] * 2
    monkeypatch.setattr(sys, "argv", [*argv[:3], str(tmp_path / "none"), *argv[4:], "--file", "*/piper_clean_50.zip"])
    with pytest.raises(SystemExit):
        main()  # a pattern matching nothing is an error, not an empty selection
    assert "no file matches" in capsys.readouterr().err


def test_layout_metadata_reads_upstream_config_names():
    from epishelf.robotwin import layout_metadata

    assert layout_metadata("adjust_bottle/arx-x5_randomized_500.zip") == {
        "robotwin_task": "adjust_bottle",
        "robotwin_config": "arx-x5_randomized_500",
        "robotwin_embodiment": "arx-x5",
        "robotwin_split": "randomized",
    }
    assert layout_metadata("adjust_bottle/demo_clean.zip")["robotwin_split"] == "clean"
    assert layout_metadata("adjust_bottle/demo_clean.zip")["robotwin_embodiment"] is None
    assert layout_metadata("loose/archive.zip") == {} and layout_metadata("a/b/c_clean_50.zip") == {}


def test_separately_prepared_archives_keep_the_mirror_identities(tmp_path):
    release = epishelf.release("robotwin2/official")
    mirror = release.source("all").local_path(tmp_path / "sources")
    _upstream_tree(mirror, configs=("aloha-agilex_clean_50", "aloha-agilex_randomized_500"))
    files = ["adjust_bottle/aloha-agilex_clean_50.zip", "adjust_bottle/aloha-agilex_randomized_500.zip"]
    whole = release.select(root=tmp_path / "sources", files=files)["all"]
    parts = [
        release.select(
            path=prepared(
                release.address + "/all", tmp_path / f"p{i}", episodes=[0], archive=f, root=tmp_path / "sources"
            )
        )["all"]
        for i, f in enumerate(files)
    ]
    union = parts[0] | parts[1]
    assert len(union) == 2 and set(union.keys) <= set(whole.keys)
    assert [e.metadata["robotwin_split"] for e in (union.dataset()[0], union.dataset()[1])] == ["clean", "randomized"]
    prepared_path = prepared(
        release.address + "/all", tmp_path / "p0", episodes=[0], archive=files[0], root=tmp_path / "sources"
    )
    assert epishelf.load("robotwin2/official/all", path=prepared_path).collection().keys == parts[0].keys
    with pytest.raises(epishelf.DataError, match="through the catalog"):
        epishelf.RobotDataset.open(prepared_path).collection()  # unqualified IDs: not the mirror's identities

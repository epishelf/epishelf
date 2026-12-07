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
    file = f"{task}/aloha-agilex_clean_50"  # the directory `<task>/aloha-agilex_clean_50.zip` unpacks to
    episode = release.source("all").local_path(tmp_path / "sources") / file / "data/episode0.hdf5"
    episode.parent.mkdir(parents=True)
    with h5py.File(episode, "w") as handle:
        handle["joint_action/vector"] = np.arange(12).reshape(3, 4)
    native = release.load("all", root=tmp_path / "sources", include=[file])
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
    marker = json.loads((tmp_path / "prepared/epishelf-prepared.json").read_text())
    assert marker["address"] == "robotwin2/official/all"
    assert marker["source"]["path"] == f"dataset/{file}"


@pytest.mark.parametrize("file", ["../x", "x/../../y", "/abs"])
def test_prepared_file_path_safety(tmp_path, file):
    with pytest.raises(ValueError, match="Unsafe"):
        prepared("robotwin2/official/all", tmp_path, episodes=[0], archive=file)


def test_a_collection_of_files_needs_one_file_to_prepare(tmp_path):
    with pytest.raises(ValueError, match="give the one archive as include"):
        prepared("robotwin2/official/all", tmp_path, episodes=[0])


def _upstream_tree(root, tasks=("adjust_bottle", "beat_block_hammer"), configs=("aloha-agilex_clean_50",)):
    """The unpacked upstream layout: dataset/<task>/<config>/ holding data/episodeN.hdf5 and instructions."""
    for task in tasks:
        for config in configs:
            for episode in range(2):
                path = root / task / config / f"data/episode{episode}.hdf5"
                path.parent.mkdir(parents=True, exist_ok=True)
                with h5py.File(path, "w") as file:
                    file["joint_action/vector"] = np.full((3, 14), episode, np.float64)
                instruction = root / task / config / f"instructions/episode{episode}.json"
                instruction.parent.mkdir(exist_ok=True)
                instruction.write_text(json.dumps({"seen": [task]}))
    return root


def test_directory_spanning_tasks_gets_unique_ids(tmp_path):
    extracted = _upstream_tree(tmp_path / "dataset")
    dataset = RobotDataset.open(extracted, backend="robotwin")
    ids = [dataset[i].id for i in range(len(dataset))]
    assert ids == [f"{t}/aloha-agilex_clean_50/{e}" for t in ("adjust_bottle", "beat_block_hammer") for e in (0, 1)]
    assert [row["id"] for row in dataset.reader.episode_metadata()] == ids
    assert dataset[2].metadata["instructions"]["seen"] == ["beat_block_hammer"]
    single = RobotDataset.open(extracted / "adjust_bottle", backend="robotwin")  # one directory: IDs as before
    assert [single[i].id for i in range(len(single))] == ["adjust_bottle/0", "adjust_bottle/1"]


def test_cli_converts_selected_task_configs(tmp_path, capsys, monkeypatch):
    import sys

    import pyarrow as pa

    from epishelf.cli import main

    root = _upstream_tree(tmp_path / "dataset", configs=("aloha-agilex_clean_50", "aloha-agilex_randomized_500"))
    out = tmp_path / "out"
    argv = ["epishelf", "convert", str(root), str(out), "--backend", "robotwin-files", "--quiet"]
    monkeypatch.setattr(sys, "argv", [*argv, "--include", "*/aloha-agilex_clean_50"])
    main()
    capsys.readouterr()
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    assert [converted[i].id for i in range(len(converted))] == [
        f"{t}/aloha-agilex_clean_50::aloha-agilex_clean_50/{e}"
        for t in ("adjust_bottle", "beat_block_hammer")
        for e in (0, 1)
    ]
    table = pa.ipc.open_stream(str(out / "episodes.arrow")).read_all()
    assert table.column("robotwin_task").to_pylist() == ["adjust_bottle"] * 2 + ["beat_block_hammer"] * 2
    assert set(table.column("robotwin_split").to_pylist()) == {"clean"}
    assert set(table.column("robotwin_embodiment").to_pylist()) == {"aloha-agilex"}
    native = RobotDataset.open(root, backend="robotwin-files", include=["beat_block_hammer/*"])
    assert [native[i].metadata["robotwin_split"] for i in range(len(native))] == ["clean"] * 2 + ["randomized"] * 2
    monkeypatch.setattr(sys, "argv", [*argv[:3], str(tmp_path / "none"), *argv[4:], "--include", "*/piper_clean_50"])
    with pytest.raises(SystemExit):
        main()  # a pattern matching nothing is an error, not an empty selection
    assert "no file matches" in capsys.readouterr().err


def test_layout_metadata_reads_upstream_config_names():
    from epishelf.robotwin import layout_metadata

    assert layout_metadata("adjust_bottle/arx-x5_randomized_500") == {
        "robotwin_task": "adjust_bottle",
        "robotwin_config": "arx-x5_randomized_500",
        "robotwin_embodiment": "arx-x5",
        "robotwin_split": "randomized",
    }
    assert layout_metadata("adjust_bottle/demo_clean")["robotwin_split"] == "clean"
    assert layout_metadata("adjust_bottle/demo_clean")["robotwin_embodiment"] is None
    assert layout_metadata("loose/archive") == {} and layout_metadata("a/b/c_clean_50") == {}


def test_separately_prepared_archives_keep_the_mirror_identities(tmp_path):
    release = epishelf.release("robotwin2/official")
    mirror = release.source("all").local_path(tmp_path / "sources")
    _upstream_tree(mirror, configs=("aloha-agilex_clean_50", "aloha-agilex_randomized_500"))
    files = ["adjust_bottle/aloha-agilex_clean_50", "adjust_bottle/aloha-agilex_randomized_500"]
    whole = release.select(root=tmp_path / "sources", include=files)["all"]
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


def _archive(top, episodes=1):
    """A ZIP as upstream publishes it: `<top>/data/episodeN.hdf5` and instructions (`top` "" for a flat archive)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for episode in range(episodes):
            data = io.BytesIO()
            with h5py.File(data, "w") as file:
                file["joint_action/vector"] = np.full((3, 14), episode, np.float64)
            archive.writestr(f"{top}data/episode{episode}.hdf5", data.getvalue())
            archive.writestr(f"{top}instructions/episode{episode}.json", json.dumps({"seen": ["do it"]}))
    return buffer.getvalue()


def test_download_unpacks_each_archive_into_its_directory(tmp_path, monkeypatch):
    from builders import fake_hub

    files = {
        "dataset/t1/aloha-agilex_clean_50.zip": _archive("aloha-agilex_clean_50/", episodes=2),
        "dataset/t1/aloha-agilex_randomized_500.zip": _archive("aloha-agilex_randomized_500/"),
        "dataset/t2/aloha-agilex_clean_50.zip": _archive("some_other_name/"),  # DOMINO names the folder otherwise
        "dataset/t3/aloha-agilex_clean_50.zip": _archive(""),
        "dataset/README.md": b"not an archive",
    }
    _, _, fetched = fake_hub(monkeypatch, files)
    release = epishelf.release("robotwin2/official")
    plan = release.download(root=tmp_path, include=["*/aloha-agilex_clean_50"], dry_run=True)
    assert (plan["files"], plan["download_files"]) == (3, 3) and not fetched
    with pytest.raises(epishelf.DataError, match="exceeding max_bytes"):
        release.download(root=tmp_path, include=["*/aloha-agilex_clean_50"], max_bytes=10)
    release.download(root=tmp_path, include=["*/aloha-agilex_clean_50"])
    mirror = release.source("all").local_path(tmp_path)
    assert sorted(str(p.relative_to(mirror)) for p in mirror.glob("*/*/data/*.hdf5")) == [
        "t1/aloha-agilex_clean_50/data/episode0.hdf5",
        "t1/aloha-agilex_clean_50/data/episode1.hdf5",
        "t2/aloha-agilex_clean_50/data/episode0.hdf5",
        "t3/aloha-agilex_clean_50/data/episode0.hdf5",
    ]
    assert not list(mirror.rglob("*.zip")) and not list((mirror / ".epishelf-unpack/partial").iterdir())
    dataset = release.load("all", root=tmp_path)
    assert [dataset[i].id for i in range(len(dataset))] == [
        "t1/aloha-agilex_clean_50::aloha-agilex_clean_50/0",
        "t1/aloha-agilex_clean_50::aloha-agilex_clean_50/1",
        "t2/aloha-agilex_clean_50::aloha-agilex_clean_50/0",
        "t3/aloha-agilex_clean_50::aloha-agilex_clean_50/0",
    ]
    assert dataset[1].metadata["robotwin_task"] == "t1" and dataset[1].metadata["instructions"]["seen"] == ["do it"]
    count = len(fetched)
    again = release.download(root=tmp_path, include=["*/aloha-agilex_clean_50"])
    assert (again["present_files"], again["download_files"]) == (3, 0) and len(fetched) == count
    rest = release.download(root=tmp_path)  # the randomized archive is the only one missing
    assert (rest["files"], rest["download_files"]) == (4, 1)
    assert len(release.load("all", root=tmp_path, include=["t1/*"])) == 3
    with pytest.raises(ValueError, match="No archive matches"):
        release.download(root=tmp_path, include=["*/piper_clean_50"])


def test_an_unpacked_mirror_of_another_revision_is_refused(tmp_path, monkeypatch):
    from builders import fake_hub

    from epishelf.catalog import Release, Source
    from epishelf.catalog.model import Unpack

    fake_hub(monkeypatch, {"dataset/t1/c_clean_50.zip": _archive("c_clean_50/")})

    def release(revision):
        source = Source("robotwin-files", "org/repo", revision, "dataset", unpack=Unpack("zip-files", "dataset"))
        return Release("test", "robotwin-native", "A synthetic release.", "https://example.org", {"all": source})

    release("a" * 40).download(root=tmp_path)
    with pytest.raises(epishelf.DataError, match="unpacked from"):
        release("b" * 40).download(root=tmp_path, dry_run=True)


def test_download_does_not_replace_or_trust_what_it_cannot_account_for(tmp_path, monkeypatch):
    from builders import fake_hub

    _, _, fetched = fake_hub(monkeypatch, {"dataset/t1/aloha-agilex_clean_50.zip": _archive("x/", episodes=2)})
    release = epishelf.release("robotwin2/official")
    config = release.source("all").local_path(tmp_path) / "t1/aloha-agilex_clean_50"
    config.mkdir(parents=True)
    (config / "mine.txt").write_text("unpacked by hand")
    with pytest.raises(epishelf.DataError, match="download did not unpack it"):
        release.download(root=tmp_path, dry_run=True)
    assert (config / "mine.txt").exists() and not fetched
    (config / "mine.txt").unlink()
    config.rmdir()
    release.download(root=tmp_path)
    (config / "data/episode1.hdf5").unlink()  # a recorded directory that lost a file is fetched again
    assert release.download(root=tmp_path, dry_run=True)["download_files"] == 1
    release.download(root=tmp_path)
    assert (config / "data/episode1.hdf5").is_file() and len(release.load("all", root=tmp_path)) == 2

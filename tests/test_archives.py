import io
import json
import tarfile
import zipfile

import numpy as np
import pytest
from builders import prepared

import epishelf
from epishelf import DataError, RobotDataset, release
from epishelf.archive import materialize_tar, materialize_zip

DUMP_BIN = "dump_bin_bigbin/aloha-agilex_clean_50.zip"


def test_robotwin_preparation_honors_local_root(tmp_path, monkeypatch):
    from epishelf import preparers

    local_root = tmp_path / "custom-source"
    path = release("robotwin2/official").source("all").local_path(local_root) / DUMP_BIN
    path.parent.mkdir(parents=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("task/data/episode0.hdf5", b"source-bytes")
    monkeypatch.setattr(preparers, "HTTPRangeFile", lambda *a, **k: pytest.fail("Must use local override"))
    destination = tmp_path / "prepared"
    result = prepared(
        "robotwin2/official/all", destination, episodes=[0], archive=DUMP_BIN, root=local_root, max_bytes=1024
    )
    assert (result / "task/data/episode0.hdf5").read_bytes() == b"source-bytes"


def test_zip_resume_and_corruption(tmp_path):
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("a", b"abc")
        z.writestr("b", b"def")
    target = tmp_path / "out"
    first = materialize_zip(archive, target, ["b", "a"], max_output_bytes=6)
    assert materialize_zip(archive, target, ["a", "b"], max_output_bytes=6) == first
    (target / "a").write_bytes(b"xyz")
    with pytest.raises(DataError, match="receipt"):
        materialize_zip(archive, target, ["a"], max_output_bytes=6)


def test_tar_resume_budget(tmp_path):
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("a")
        info.size = 3
        tar.addfile(info, io.BytesIO(b"abc"))
    target = tmp_path / "out"
    first = materialize_tar(archive, target, ["a"], max_output_bytes=3, max_read_bytes=1024**2)
    assert materialize_tar(archive, target, ["a"], max_output_bytes=3, max_read_bytes=1024**2) == first
    with pytest.raises(DataError, match="budget"):
        materialize_tar(archive, target, ["a"], max_output_bytes=2, max_read_bytes=1024**2)


def test_calvin_preparation_complete_recording(tmp_path, monkeypatch):
    from epishelf import preparers

    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w") as z:
        bounds = io.BytesIO()
        np.save(bounds, np.asarray([[5, 6], [7, 7]]))
        z.writestr("calvin_debug_dataset/training/ep_start_end_ids.npy", bounds.getvalue())
        for i in (5, 6, 7):
            frame = io.BytesIO()
            np.savez(frame, actions=np.full(7, i))
            z.writestr(f"calvin_debug_dataset/training/episode_{i:07d}.npz", frame.getvalue())

    class Remote(io.BytesIO):
        etag = "test"
        bytes_read = 0

        def __init__(self, *args, **kwargs):
            super().__init__(blob.getvalue())
            self.size = len(blob.getvalue())

    monkeypatch.setattr(preparers, "HTTPRangeFile", Remote)
    path = prepared("calvin/official/debug/training", tmp_path / "out", episodes=[1])
    ds = RobotDataset.open(path)
    indexed = ds.collection(source="fixture/calvin", revision="1")
    assert indexed.dataset()[0].id == ds[0].id
    assert len(ds) == 1 and len(ds[0]["actions"]) == 1
    assert ds[0]["actions"][0][0] == 7
    assert ds[0].metadata["source_recording_id"] == 1
    assert not (path / "episode_0000005.npz").exists()
    assert json.loads((path / "epishelf-selection.json").read_text())["episodes"] == [1]
    whole = prepared("calvin/official/debug/training", tmp_path / "whole")  # every recording the index lists
    assert [e.metadata["source_recording_id"] for e in RobotDataset.open(whole)] == [0, 1]
    assert json.loads((whole / "epishelf-selection.json").read_text())["episodes"] == [0, 1]
    plan = epishelf.download("calvin/official/debug/training", local_dir=tmp_path / "plan", dry_run=True)
    assert plan["files"] == 4 and not (tmp_path / "plan").exists()  # the index and 3 frames


@pytest.mark.parametrize("opened", ["task", "task/aloha-agilex_clean_50"])
def test_robotwin_directory_instructions_at_any_depth(tmp_path, opened):
    import h5py

    config = tmp_path / "task/aloha-agilex_clean_50"
    (config / "data").mkdir(parents=True)
    (config / "instructions").mkdir()
    with h5py.File(config / "data/episode0.hdf5", "w") as f:
        f["joint_action/vector"] = np.zeros((3, 14))
    (config / "instructions/episode0.json").write_text(json.dumps({"seen": ["lift it"], "unseen": []}))
    episode = RobotDataset.open(tmp_path / opened, backend="robotwin")[0]
    assert episode.metadata["instructions"]["seen"] == ["lift it"]
    (record,) = episode["annotation.instructions"].records  # the same file, as an episode-scoped record
    assert (record.start, record.stop, record.payload["seen"], record.available_at) == (0, 3, ["lift it"], None)


def test_robotwin_prepared_samples_do_not_read_zip(tmp_path, monkeypatch):
    import h5py

    local_root = tmp_path / "source"
    archive_path = release("robotwin2/official").source("all").local_path(local_root) / DUMP_BIN
    archive_path.parent.mkdir(parents=True)
    payload = io.BytesIO()
    with h5py.File(payload, "w") as file:
        file["joint_action/vector"] = np.arange(42).reshape(3, 14)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("config/data/episode0.hdf5", payload.getvalue())
        archive.writestr("config/instructions/episode0.json", json.dumps({"seen": ["lift it"]}))
    prepared_path = prepared(
        "robotwin2/official/all", tmp_path / "prepared", episodes=[0], archive=DUMP_BIN, root=local_root
    )
    monkeypatch.setattr(zipfile, "ZipFile", lambda *a, **kw: pytest.fail("Prepared reads must not open ZIPs"))
    dataset = RobotDataset.open(prepared_path, backend="robotwin")
    episode = dataset[0]
    assert episode.metadata["instructions"]["seen"] == ["lift it"]
    np.testing.assert_array_equal(episode["joint_action/vector"][2], np.arange(28, 42))

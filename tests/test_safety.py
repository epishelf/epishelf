import json

import numpy as np
import pytest

from epishelf import DataError, MissingSourceError, Record, RecordStream, RobotDataset, load
from epishelf.rangeio import HTTPRangeFile


def test_missing_source_does_not_download(tmp_path):
    with pytest.raises(MissingSourceError, match="download"):
        load("libero/nvidia/spatial", root=tmp_path)


def test_causal_requires_evidence():
    unknown = RecordStream("belief", [Record("r", 0, 2, {}, available_at=0)])
    with pytest.raises(DataError):
        unknown.at(0, causal=True)
    known = RecordStream("belief", [Record("r", 0, 2, {}, available_at=0, evidence=())])
    assert len(known.at(0, causal=True)) == 1


def test_calvin_pickle_not_implicitly_loaded(tmp_path):
    np.save(tmp_path / "ep_start_end_ids.npy", np.asarray([[5, 5]]))
    np.savez(
        tmp_path / "episode_0000005.npz",
        actions=np.ones(7),
        rgb_tactile=np.zeros((2, 3, 6), dtype=np.uint8),
    )
    folder = tmp_path / "lang_annotations"
    folder.mkdir()
    (folder / "auto_lang_ann.npy").write_bytes(b"not safe numpy")
    ds = RobotDataset.open(tmp_path)
    assert ds[0]["rgb_tactile"].spec.kind == "packed_image"
    assert ds[0]["actions"][0].shape == (7,)
    with pytest.raises(IndexError):
        ds[0]["actions"][1]


def test_partial_selection_reopens(tmp_path):
    from builders import lerobot_v3

    lerobot_v3(tmp_path, lengths=(2, 1), rate=10)
    (tmp_path / "epishelf-selection.json").write_text(json.dumps({"episodes": [0], "coverage": "partial"}))
    assert len(RobotDataset.open(tmp_path)) == 1


def test_range_budget_prevents_request(monkeypatch):
    remote = HTTPRangeFile.__new__(HTTPRangeFile)
    remote.size = 100
    remote.position = 0
    remote.bytes_read = 0
    remote.max_read_bytes = 10
    remote.url = "https://example.invalid/archive"
    remote.etag = None
    with pytest.raises(DataError):
        remote.read(11)
    remote.seek(-1, 2)
    assert remote.tell() == 99
    with pytest.raises(ValueError):
        remote.seek(-101, 2)


def test_lerobot_path_escape_rejected(tmp_path):
    from builders import lerobot_v3

    lerobot_v3(tmp_path, lengths=(2,), rate=10)
    info = json.loads((tmp_path / "meta/info.json").read_text())
    info["video_path"] = "../" + info["video_path"]
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    with pytest.raises(DataError, match="escapes"):
        RobotDataset.open(tmp_path)[0]["cam"][0]

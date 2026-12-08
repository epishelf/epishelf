"""Selected episodes of a BRCD release on the Hub: tables whole, the selected videos range-read from the packs."""

import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from builders import fake_hub, prepared

from epishelf import DataError, RobotDataset

ROOT = Path(__file__).parents[1]


class _Local(io.FileIO):
    """A local file standing for a range-read URL."""

    def __init__(self, path, url):
        super().__init__(path, "rb")
        self.url, self.bytes_read = url, 0

    def read(self, size=-1):
        data = super().read(size)
        self.bytes_read += len(data)
        return data


def _brcd(tmp_path):
    spec = importlib.util.spec_from_file_location("minimal", ROOT / "examples/convert/minimal.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main(tmp_path / "upstream")  # three episodes, a camera video each, in one pack


def _hub(tmp_path, monkeypatch):
    from epishelf import preparation, preparers

    upstream = tmp_path / "upstream"
    _brcd(tmp_path)
    files = {f"goal/{p.relative_to(upstream)}": p.read_bytes() for p in upstream.rglob("*") if p.is_file()}
    fake_hub(monkeypatch, files)
    monkeypatch.setattr(preparers, "download_files", preparation.download_files)
    asked = []

    def remote(url, **kwargs):
        asked.append(url)
        return _Local(upstream / url.split("/goal/", 1)[1], url)

    monkeypatch.setattr(preparers, "HTTPRangeFile", remote)
    return upstream, asked


def test_selected_episodes_read_as_in_the_whole_dataset(tmp_path, monkeypatch):
    upstream, asked = _hub(tmp_path, monkeypatch)
    path = prepared("libero/epishelf/goal", tmp_path / "local", episodes=[2, 0], max_bytes=1 << 30)
    whole, part = RobotDataset.open(upstream), RobotDataset.open(path)
    assert [part[i].id for i in range(len(part))] == [whole[0].id, whole[2].id]  # in table order
    for mine, theirs in ((part[0], whole[0]), (part[1], whole[2])):
        assert len(mine["camera"]) == len(theirs["camera"])
        np.testing.assert_array_equal(mine["camera"][3], theirs["camera"][3])
        np.testing.assert_array_equal(mine["joints"][3], theirs["joints"][3])
        assert mine["annotation.tasks"].records[0].payload == theirs["annotation.tasks"].records[0].payload
    assert [u.rsplit("/", 2)[-2:] for u in asked] == [["media", "pack-0000.zip"]]
    with zipfile.ZipFile(path / "media/pack-0000.zip") as pack:  # only the selected episodes' videos
        assert len(pack.namelist()) == 2
    selection = json.loads((path / "epishelf-selection.json").read_text())
    assert selection["positions"] == [0, 2] and selection["coverage"] == "partial"


def test_positions_outside_the_table_are_refused(tmp_path, monkeypatch):
    _hub(tmp_path, monkeypatch)
    with pytest.raises(DataError, match="outside 0..2"):
        prepared("libero/epishelf/goal", tmp_path / "local", episodes=[3], max_bytes=1 << 30)


def test_the_receipt_covers_mapping_tables_and_packs(tmp_path, monkeypatch):
    _hub(tmp_path, monkeypatch)
    path = prepared("libero/epishelf/goal", tmp_path / "local", episodes=[1], max_bytes=1 << 30)
    files = json.loads((path / "epishelf-selection.json").read_text())["files"]
    assert {"goal/mapping.json", "goal/episodes.arrow", "goal/steps.arrow", "goal/media/pack-0000.zip"} <= set(files)
    with (path / "media/pack-0000.zip").open("r+b") as pack:  # damage the local pack
        pack.seek(40)
        pack.write(b"\\0" * 8)
    with pytest.raises(DataError):
        prepared("libero/epishelf/goal", tmp_path / "local", episodes=[1], max_bytes=1 << 30)


def test_both_byte_limits_hold(tmp_path, monkeypatch):
    upstream, _ = _hub(tmp_path, monkeypatch)
    tables = sum((upstream / n).stat().st_size for n in ("mapping.json", "episodes.arrow", "steps.arrow"))
    with pytest.raises(DataError, match="byte budget"):
        prepared("libero/epishelf/goal", tmp_path / "a", episodes=[0], max_bytes=tables // 2)
    with pytest.raises(DataError):
        prepared("libero/epishelf/goal", tmp_path / "b", episodes=[0], max_bytes=1 << 30, max_source_read_bytes=64)


def test_a_selection_with_an_excluded_episode_loads_the_others(tmp_path, monkeypatch):
    import dataclasses

    import epishelf

    _hub(tmp_path, monkeypatch)
    release = epishelf.release("libero/epishelf")
    goal = release.source("goal")
    monkeypatch.setitem(
        release.sources, "goal", dataclasses.replace(goal, exclusions=(("recording-1", "undecodable: test"),))
    )
    path = prepared("libero/epishelf/goal", tmp_path / "local", episodes=[0, 1], max_bytes=1 << 30)
    dataset = release.load("goal", path=path)
    assert [dataset[i].id for i in range(len(dataset))] == [RobotDataset.open(tmp_path / "upstream")[0].id]
    assert dataset.spec["excluded"][0]["episode"] == "recording-1"

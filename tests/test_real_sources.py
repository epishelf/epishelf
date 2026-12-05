"""Regressions from pinned ABC-130K and AgiBot 2026 source schemas."""

import hashlib
import json
import tarfile
from io import BytesIO

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from builders import prepared

import epishelf
from epishelf import DataError, RobotDataset, families
from epishelf.catalog.agibot import MANIFEST as AGIBOT2026

AGIBOT_SAMPLE = "RichInteraction/CommercialSpaces/task_4439/458713_458713"
ADDRESS = "agibot/official-2026/" + AGIBOT_SAMPLE


def test_real_and_plus_sources_remain_distinct():
    assert families["abc130k"].release("lerobot").collections == ("train", "smoke", "validation")
    assert not families["abc130k"].release("official").readable
    assert epishelf.release("droid/cadene-1.0.0").source("all").repo == "cadene/droid"
    assert epishelf.release("libero-plus/official").source("all").repo == "Sylvest/libero_plus_lerobot"
    assert epishelf.release("libero-plus/lerobot").source("all").repo == "lerobot/libero_plus"
    release = families["agibot"].release("official-2026")
    assert len(release.collections) == 323
    assert {key.split("/")[0] for key in release.collections} == {
        "ImitationLearning",
        "ReinforcementLearning",
        "RichInteraction",
    }
    assert len({part for key in release.collections for part in key.split("/") if part.startswith("task_")}) == 37


def write_source(root, extra_features=None, extra_columns=None):
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "fps": 30,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "action": {"dtype": "float32", "shape": [2]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            **(extra_features or {}),
        },
        # Field names and half-open scopes follow the publisher's pinned README.
        "instruction_segments": {
            "0": [
                {
                    "track": "default",
                    "skill": "Pick",
                    "instruction": "Pick the drink.",
                    "start_frame_index": 0,
                    "success_frame_index": 2,
                    "end_frame_index": 2,
                    "instruction_augmentation": {"alternate": "Lift the drink."},
                }
            ]
        },
        "key_frame": {
            "0": {
                "single": [{"frame": 1, "frame_type_name": "Success Frame"}],
                "dual": [
                    {
                        "track": "Right arm",
                        "frame_type_name": "2D Bounding Box",
                        "start": 0,
                        "end": 2,
                        "frame_detail": {
                            "box": {"h": 0.239, "w": 0.083, "x": 0.490, "y": 0.574},
                            "camera": "head_color",
                            "type": "box",
                        },
                    }
                ],
            }
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/episodes.jsonl").write_text(
        "\n".join(json.dumps({"episode_index": i, "length": 3}) for i in range(2))
    )
    for i in range(2):
        pq.write_table(
            pa.table(
                {
                    "action": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                    "timestamp": [0.0, 1 / 30, 2 / 30],
                    **(extra_columns or {}),
                }
            ),
            root / f"data/chunk-000/episode_{i:06d}.parquet",
        )
    return info


def test_abc_language_payload_is_not_coerced_to_numpy(tmp_path):
    values = [[], [{"text": "reach", "priority": 1, "extra": {"ids": [2, 4]}}], []]
    write_source(
        tmp_path,
        {"language_events": {"dtype": "language", "shape": [1]}},
        {"language_events": values},
    )
    stream = RobotDataset.open(tmp_path)[0]["language_events"]
    expected = pq.read_table(tmp_path / "data/chunk-000/episode_000000.parquet")["language_events"].to_pylist()
    assert stream[:] == expected
    assert stream.read_many([1, 0, 1]) == [expected[1], expected[0], expected[1]]
    assert stream.spec.semantics["source_feature"]["dtype"] == "language"


def test_agibot_structured_annotations_and_native_depth(tmp_path):
    info = write_source(
        tmp_path,
        {
            "observation.images.head_depth": {
                "dtype": "video",
                "shape": [2, 3, 3],
                "names": ["height", "width", "channel"],
                "video_info": {"video.is_depth_map": True, "video.pix_fmt": "gray16be"},
            },
        },
    )
    ds = RobotDataset.open(tmp_path, backend="agibot2026")
    ep = ds[0]
    assert ep["annotation.instructions"][0].payload == info["instruction_segments"]["0"][0]
    assert ep["annotation.keyframes"][0].payload == info["key_frame"]["0"]["dual"][0]
    assert ep.metadata["source_info"]["key_frame"]["0"]["single"]
    with pytest.raises(DataError, match="availability"):
        ep["annotation.instructions"].at(0, causal=True)
    assert ds.view(anchor="action", offsets={"action": [0]}, records={"annotation.keyframes": False})[0].records
    native = np.asarray([[0, 1000, 65535], [2, 4, 6]], dtype=">u2")

    class DepthReader:
        def frames_played_at(self, path, times, *, pixel_format):
            assert pixel_format == "gray16be"
            return [native.copy() for _ in times]

    ds.reader.video = DepthReader()
    stream = ep["observation.images.head_depth"]
    assert stream.spec.kind == "depth" and stream.spec.units is None
    assert stream.spec.shape == (2, 3, 1)
    np.testing.assert_array_equal(stream[0], native[..., None])
    assert stream[0].dtype == np.uint16
    np.testing.assert_array_equal(stream.read_many([2, 0])[1], stream[0])


def archive_fixture(tmp_path, monkeypatch, *, extra=None):
    source = tmp_path / "source"
    write_source(source)
    archive_path = epishelf.release("agibot/official-2026").source(AGIBOT_SAMPLE).local_path(tmp_path / "mirror")
    archive_path.parent.mkdir(parents=True)
    with tarfile.open(archive_path, "w:gz") as archive:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                archive.add(path, arcname="data/" + str(path.relative_to(source)))
        if extra:
            name, data = extra
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, BytesIO(data))
    entry = {
        "size": archive_path.stat().st_size,
        "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
    }
    monkeypatch.setitem(AGIBOT2026["archives"], AGIBOT_SAMPLE + ".tar.gz", entry)
    return archive_path, entry


def test_agibot_bounded_preparation_and_offline_reopen(tmp_path, monkeypatch):
    archive, _ = archive_fixture(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    kwargs = dict(
        destination="prepared",
        episodes=[0],
        root=tmp_path / "mirror",
        max_bytes=1024**2,
        max_source_read_bytes=1024**2,
    )
    path = prepared(ADDRESS, **kwargs)
    assert not (path / "data/chunk-000/episode_000001.parquet").exists()
    assert RobotDataset.open(path)[0]["annotation.instructions"][0].payload["skill"] == "Pick"
    archive.rename(archive.with_suffix(".saved"))
    assert prepared(ADDRESS, **kwargs) == path
    assert len(RobotDataset.open(path)) == 1
    with pytest.raises(DataError, match="exceed"):
        RobotDataset.open(path, episodes=[1])
    archive.with_suffix(".saved").rename(archive)
    whole = prepared(ADDRESS, **{**kwargs, "destination": "whole", "episodes": None})  # every episode, same pass
    assert len(RobotDataset.open(whole)) == 2
    plan = epishelf.download(ADDRESS, local_dir="planned", root=tmp_path / "mirror", dry_run=True)
    assert (plan["files"], plan["bytes"], plan["read_bytes"]) == (None, None, archive.stat().st_size)


@pytest.mark.parametrize("failure", ["input_budget", "output_budget", "hash", "missing"])
def test_agibot_preparation_fails_explicitly(tmp_path, monkeypatch, failure):
    _, entry = archive_fixture(tmp_path, monkeypatch)
    if failure == "hash":
        entry["sha256"] = "0" * 64
    with pytest.raises(DataError):
        prepared(
            ADDRESS,
            tmp_path / "prepared",
            episodes=[4] if failure == "missing" else [0],
            root=tmp_path / "mirror",
            max_bytes=1 if failure == "output_budget" else 1024**2,
            max_source_read_bytes=1 if failure == "input_budget" else 1024**2,
        )
    assert not (tmp_path / "prepared/epishelf-prepared.json").exists()

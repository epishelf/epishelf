"""Convert and independently check episode 0 of each cataloged RoboChallenge UR5 repository."""

import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np

from epishelf import RobotDataset, families
from epishelf.core import RecordStream
from epishelf.media.reader import VideoReader


def _sha256(handle):
    digest = hashlib.sha256()
    while block := handle.read(1 << 20):
        digest.update(block)
    return digest.hexdigest()


def check(root, destination):
    results = []
    for release in families["robochallenge"].releases.values():
        for collection, source in release.sources.items():
            repo = source.repo.split("/")[-1]
            task = root / repo / "raw" / collection.split("/")[-1]
            path = task / "data/episode_000000"
            dataset = release.load(collection, path=path)
            if len(dataset) != 1:
                raise AssertionError(f"{repo}: requested episode 0 was skipped: {dataset.reader.skipped}")
            episode = dataset[0]
            out = destination / repo
            receipt = dataset.convert(out, encoding="copy", threads=1)
            converted = RobotDataset.open(out)
            assert len(converted) == 1
            again = converted[0]
            assert again.id == episode.id
            rows = [json.loads(line) for line in (path / "states/states.jsonl").read_text().splitlines()]
            meta = json.loads((path / "meta/episode_meta.json").read_text())
            length = len(rows)
            assert meta["frames"] == length
            gripper = "gripper" if release.name == "table30" else "gripper_width"
            expected = {
                "joint_positions": [r["joint_positions"] for r in rows],
                "ee_position": [r["ee_positions"][:3] for r in rows],
                "ee_quaternion": [r["ee_positions"][3:] for r in rows],
                gripper: [r[gripper] for r in rows],
                "timestamp": [r["timestamp"] for r in rows],
            }
            for name, values in expected.items():
                np.testing.assert_array_equal(again[name][:], values)
                np.testing.assert_array_equal(episode[name][:], values)
                assert len(again[name]) == length
                try:
                    again[name][length]
                except IndexError:
                    pass
                else:
                    raise AssertionError(f"{name}: read beyond episode boundary")
            assert again.metadata["steps"] == {"start": 0, "length": length}
            for name, stream in episode.streams.items():
                if isinstance(stream, RecordStream):
                    assert again[name].records == stream.records
            source_labels = [segment for track in meta.get("label_meta", {}).get("steps", []) for segment in track]
            assert sorted((r.start, r.stop) for r in again["annotation.subtasks"]) == sorted(
                (segment["start_frame"], segment["end_frame"] + 1) for segment in source_labels
            )
            metadata = converted.reader.episode_metadata()[0]
            assert json.loads(metadata["episode_meta"]) == meta
            assert metadata["repo"] == source.repo and metadata["task"] == task.name
            videos = {}
            reader = VideoReader()
            try:
                for role in ("global", "wrist"):
                    original = episode[role].encoded[0]
                    with original.open("rb") as handle:
                        source_hash = _sha256(handle)
                    with reader.open_media(again[role].encoded[0]) as handle:
                        assert _sha256(handle) == source_hash
                    with av.open(str(original)) as container:
                        video = container.streams.video[0]
                        assert video.frames == length
                        pts = sorted(packet.pts for packet in container.demux(video) if packet.size)
                        assert len(pts) == length
                        np.testing.assert_allclose(
                            again[role].encoded[1], np.asarray(pts) * float(video.time_base), rtol=0, atol=1e-12
                        )
                        rate = str(video.average_rate)
                    with av.open(str(original)) as container:
                        container.streams.video[0].thread_count = 1
                        first = next(container.decode(video=0)).to_ndarray(format="rgb24")
                    np.testing.assert_array_equal(again[role][0], first)
                    for index in (length // 2, length - 1):
                        np.testing.assert_array_equal(again[role][index], episode[role][index])
                    videos[role] = {
                        "file": original.name,
                        "frames": length,
                        "shape": list(first.shape),
                        "rate": rate,
                        "sha256": source_hash,
                        "copied_bytes_equal": True,
                        "pts_equal": True,
                        "first_frame_equal_pyav": True,
                        "checked_frames": [0, length // 2, length - 1],
                    }
            finally:
                reader.close()
                dataset.reader.video.close()
            results.append(
                {
                    "address": f"{release.address}/{collection}",
                    "source": source.identity,
                    "episode_id": episode.id,
                    "frames": length,
                    "numeric_streams_equal": list(expected),
                    "metadata_equal": True,
                    "annotation_records_equal": True,
                    "subtasks": len(source_labels),
                    "episode_boundaries_checked": True,
                    "videos": videos,
                    "verification": receipt["verification"],
                    "skipped": dataset.reader.skipped,
                }
            )
            print(f"{repo}: {length} frames, values/labels/bounds/MP4 bytes/decoded frames equal", flush=True)
    return {
        "script": "scripts/checks/robochallenge.py",
        "scope": "episode_000000 of nine UR5 repositories",
        "encoding": "copy",
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--report", type=Path, default=Path("reports/robochallenge-sources.json"))
    args = parser.parse_args()
    report = check(args.root, args.destination)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

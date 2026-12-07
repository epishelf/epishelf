"""examples/convert/egosuite.py: the tick rule imported from the script, and the script run with `uv run` on synthetic
MCAP episodes (tests/egosuite_fixture.py). Both scripts state their own dependencies, so the runs are skipped where uv
cannot provide them; the suite itself imports no MCAP package."""

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from epishelf import DataError, RobotDataset

ROOT = Path(__file__).parents[1]
SCRIPT, FIXTURE = ROOT / "examples/convert/egosuite.py", ROOT / "tests/egosuite_fixture.py"
UUIDS = [f"{i}{i}{i}{i}{i}{i}{i}{i}-0000-4000-8000-000000000000" for i in (1, 2, 3)]
LEFT, HAND = "sensor.camera.head_left.video", "pose.left_hand"

_spec = importlib.util.spec_from_file_location("convert_egosuite", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)  # its MCAP imports wait for a file to be opened


def _latest_at_or_before(times, candidates, rate):
    """The profile, written the slow way: for each tick, walk the candidate frames."""
    period = int(1e9 / rate)
    ticks, frames, t = [], [], times[candidates[0]]
    while t <= times[candidates[-1]]:
        ticks.append(t)
        frames.append(max(c for c in candidates if times[c] <= t))
        t += period
    return np.array(ticks), np.array(frames)


@pytest.mark.parametrize(
    "source_hz, rate, missing",
    [(30, 20, ()), (25, 20, ()), (16, 20, ()), (30, 20, (0, 5, 6, 12)), (30, 30, ()), (30, 7.5, (11, 12))],
)
def test_ticks_take_the_latest_complete_frame(source_hz, rate, missing):
    times = 1_700_000_000_000_000_000 + np.rint(np.arange(13) * (1e9 / source_hz)).astype(np.int64)
    complete = np.array([i not in missing for i in range(13)])
    ticks, frames = script.select_ticks(times, complete, rate)
    want_ticks, want_frames = _latest_at_or_before(times, np.flatnonzero(complete).tolist(), rate)
    np.testing.assert_array_equal(ticks, want_ticks)
    np.testing.assert_array_equal(frames, want_frames)
    assert complete[frames].all() and np.all(times[frames] <= ticks) and np.all(np.diff(ticks) == int(1e9 / rate))


def test_ticks_of_one_frame_or_none():
    times = np.array([5_000_000_000], np.int64)
    ticks, frames = script.select_ticks(times, np.array([True]), 20)  # shorter than a tick: its one frame
    assert ticks.tolist() == [5_000_000_000] and frames.tolist() == [0]
    with pytest.raises(DataError, match="No frame"):
        script.select_ticks(times, np.array([False]), 20)


def _uv(*arguments):
    return subprocess.run(["uv", *arguments], capture_output=True, text=True, cwd=ROOT, check=False)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """Two hand episodes (30 Hz, 13 frames; 25 Hz, 9 frames, no segments, frame 2 without a head pose) and a body one."""
    if shutil.which("uv") is None:
        pytest.skip("uv is not installed")
    for file in (FIXTURE, SCRIPT):
        prepared = _uv("sync", "--script", str(file))
        if prepared.returncode:
            pytest.skip(f"uv could not provide {file.name}'s dependencies: {prepared.stderr[-300:]}")
    root = tmp_path_factory.mktemp("egosuite")
    built = _uv("run", str(FIXTURE), str(root))
    assert built.returncode == 0, built.stderr
    return root


def _convert(*arguments):
    return _uv("run", str(SCRIPT), *map(str, arguments))


def test_the_script_writes_the_resampled_episodes_and_their_provenance(recorded, tmp_path):
    done = _convert(recorded / "hands", tmp_path / "out", "--rate", 20, "--encoding", "mkv/ffv1", "--workers", 2)
    assert done.returncode == 0, done.stderr
    converted = RobotDataset.open(tmp_path / "out")  # the BRCD reader: nothing of EgoSuite is needed to read it
    stored, picked = [], []
    for e, (uuid, absent) in enumerate(zip(UUIDS[:2], ((), (2,)), strict=True)):
        episode, written = converted[e], np.load(recorded / f"{uuid}.npz")
        candidates = [i for i in range(len(written["times"])) if i not in absent]  # a frame needs every topic
        ticks, frames = _latest_at_or_before(written["times"], candidates, 20)
        stored.append(ticks)
        picked.append(frames)
        n = len(ticks)
        assert episode.id == uuid and len(episode[HAND]) == n
        np.testing.assert_array_equal(episode[LEFT].read_many(range(n)), written["head_left"][frames])
        np.testing.assert_array_equal(episode[HAND].read_many(range(n)), written["pose.pose.left_hand"][frames])
        np.testing.assert_array_equal(
            episode["pose.headcam"].read_many(range(n)), written["pose.pose.headcam"][frames, 0]
        )
        np.testing.assert_array_equal(episode["resampling.source_frame"].read_many(range(n)), frames)
        np.testing.assert_array_equal(
            episode["resampling.source_time_ns"].read_many(range(n)), written["times"][frames]
        )
        assert not any(s.spec.kind == "action" for s in episode.streams.values())  # a recording of a person
        assert "sensor.camera.head_right.video" not in episode.streams
    flags = converted[0]["annotation.bad_frame.pose.hand"].read_many(range(len(stored[0])))
    assert flags.tolist() == [f in (3, 4) for f in picked[0]]
    assert [len(converted[e]["annotation.semantic_segments"].records) for e in range(2)] == [2, 0]
    with pa.memory_map(str(tmp_path / "out" / "steps.arrow")) as steps:  # the ticks' own times stay a column
        np.testing.assert_array_equal(
            pa.ipc.open_stream(steps).read_all().column("time_ns").to_numpy(), np.concatenate(stored)
        )
    mapping = json.loads((tmp_path / "out" / "mapping.json").read_text())
    assert mapping["rate"] == 20.0
    assert mapping["streams"][HAND]["semantics"]["resampling"] == {
        "profile": "egosuite/latest-frame@1",
        "rate_hz": 20.0,
        "period_ns": 50_000_000,
        "fidelity": "lossy",
        "resize": {"size": "as recorded"},
    }
    with pa.memory_map(str(tmp_path / "out" / "episodes.arrow")) as table:
        rows = pa.ipc.open_stream(table).read_all().to_pylist()
    assert [(r["source_frames"], r["complete_frames"], r["ticks"]) for r in rows] == [(13, 13, 9), (9, 8, 7)]
    assert [r["frames_skipped"] for r in rows] == [13 - len(set(picked[0])), 9 - len(set(picked[1]))]
    assert json.loads(rows[0]["session_json"])["task_info"]["episode_uuid"] == UUIDS[0]
    assert set(json.loads(rows[1]["messages_off_the_frames_json"]).values()) == {0}
    converter = json.loads((tmp_path / "out" / "epishelf-conversion.json").read_text())["source"]["converter"]
    assert converter["script"] == "examples/convert/egosuite.py" and converter["version"] == script.VERSION
    assert converter["arguments"]["rate"] == 20.0 and converter["resampling"]["profile"] == script.PROFILE
    assert "commit" in converter


def test_size_cameras_and_a_selection(recorded, tmp_path):
    (tmp_path / "uuids").write_text(UUIDS[2] + "\n")
    done = _convert(
        *(recorded / "body", tmp_path / "out", "--size", 16, 24, "--encoding", "mkv/ffv1"),
        *("--cameras", "head_left", "head_right", "--uuids", tmp_path / "uuids"),
    )
    assert done.returncode == 0, done.stderr
    converted = RobotDataset.open(tmp_path / "out")
    written = np.load(recorded / f"{UUIDS[2]}.npz")
    episode = converted[0]
    assert len(converted) == 1 and len(episode[HAND]) == 7  # no rate: every frame, at its own time
    assert np.asarray(episode[LEFT].read_many([0, 6])).shape == (2, 16, 24, 3)
    assert episode["sensor.camera.head_right.video"].spec.shape == (16, 24, 3)
    assert "resampling.source_frame" not in episode.streams and episode["pose.body"].spec.shape == (22, 7)
    np.testing.assert_array_equal(episode["pose.body"].read_many(range(7)), written["pose.pose.body"])
    mapping = json.loads((tmp_path / "out" / "mapping.json").read_text())
    assert mapping["streams"][HAND]["semantics"]["resampling"]["resize"] == {
        "size": [16, 24],
        "filter": "swscale area",
    }
    with pa.memory_map(str(tmp_path / "out" / "steps.arrow")) as steps:
        np.testing.assert_array_equal(
            pa.ipc.open_stream(steps).read_all().column("time_ns").to_numpy(), written["times"]
        )


def test_what_the_script_refuses(recorded, tmp_path):
    late = _convert(recorded / "hands", tmp_path / "a", "--encoding", "mkv/ffv1")  # frame 2 of an episode lacks a pose
    assert late.returncode != 0 and "--rate" in late.stderr and not (tmp_path / "a" / "mapping.json").exists()
    big = _convert(recorded / "hands", tmp_path / "b", "--rate", 20, "--max-episode-bytes", 1000)
    assert big.returncode != 0 and "max_episode_bytes" in big.stderr
    copy = _convert(recorded / "hands", tmp_path / "c", "--rate", 20, "--encoding", "copy")
    assert copy.returncode != 0  # packets inside an MCAP are no video file to copy


def test_a_copy_of_an_episode_is_skipped_only_when_it_is_the_same_bytes(recorded, tmp_path):
    shutil.copytree(recorded / "body", tmp_path / "mirror")
    (tmp_path / "mirror" / "Renamed task").mkdir()
    (first,) = (tmp_path / "mirror").rglob("*.mcap")
    copy = shutil.copy(first, tmp_path / "mirror" / "Renamed task" / first.name)
    same = _convert(tmp_path / "mirror", tmp_path / "a", "--encoding", "mkv/ffv1")
    assert same.returncode == 0, same.stderr
    receipt = json.loads((tmp_path / "a" / "epishelf-conversion.json").read_text())
    assert receipt["source"]["copies_skipped"] == 1 and receipt["episodes"] == 1
    content = bytearray(Path(copy).read_bytes())
    content[len(content) // 2] ^= 1  # the same size, other bytes
    Path(copy).write_bytes(content)
    other = _convert(tmp_path / "mirror", tmp_path / "b", "--encoding", "mkv/ffv1")
    assert other.returncode != 0 and "different content" in other.stderr


def test_the_minimal_conversion_example_runs(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("minimal", ROOT / "examples/convert/minimal.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    converted = module.main(tmp_path / "out")
    assert [len(converted[i]["camera"]) for i in range(len(converted))] == [20, 21, 22]
    source = module.read_recording(1)
    latest = np.searchsorted(source["joint_ns"], source["camera_ns"], side="right") - 1
    np.testing.assert_array_equal(converted[1]["joints"][5], source["joints"][latest[5]])
    np.testing.assert_array_equal(converted[1]["camera"][5], source["images"][5])
    assert converted[1]["annotation.tasks"].records[0].payload["tasks"] == ["wipe the table"]

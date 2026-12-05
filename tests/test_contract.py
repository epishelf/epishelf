import json
import pickle
from fractions import Fraction

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from epishelf import (
    DataError,
    Episode,
    Record,
    RecordStream,
    RobotDataset,
    Stream,
    StreamSpec,
    resize,
)
from epishelf.fsio import safe_target
from epishelf.views import WindowView


def test_windows_no_boundary_crossing():
    stream = Stream(StreamSpec("action", "action", "int64"), 3, lambda i: i)
    data = [Episode("a", {"action": stream}), Episode("b", {"action": stream})]
    view = WindowView(data, "action", {"action": [-1, 0, 1]})
    assert len(view) == 2
    assert view[0].values["action"] == [0, 1, 2]
    assert view[-1].episode_id == "b"
    with pytest.raises(IndexError):
        view[2]
    padded = WindowView(data, "action", {"action": [-1, 0]}, boundary="pad")
    assert padded[0].values["action"] == [None, 0]
    assert padded[0].source_indices["action"] == (None, 0)
    assert padded[0].masks["action"].tolist() == [False, True]


def test_clamped_windows_repeat_the_episode_edges():
    actions = Stream(StreamSpec("action", "action", "int64"), 3, lambda i: 10 + i)
    frames = Stream(StreamSpec("frame", "image", "int64"), 3, lambda i: 20 + i)
    notes = RecordStream("notes", [Record("all", 0, 3, {"text": "x"})])
    data = [Episode("a", {"action": actions, "frame": frames, "notes": notes})]
    view = WindowView(
        data, "action", {"action": [0, 1, 2, 3], "frame": [-2, -1, 0]}, boundary="clamp", records={"notes": False}
    )
    assert len(view) == 3  # every anchor, as with pad
    last = view[2]
    assert last.values["action"] == [12, 12, 12, 12]  # the chunk repeats the last action past the end
    assert last.masks["action"].tolist() == [True, False, False, False]
    assert last.source_indices["action"] == (2, 2, 2, 2)  # the steps actually read
    first = view[0]
    assert first.values["frame"] == [20, 20, 20] and first.masks["frame"].tolist() == [False, False, True]
    assert first.records["notes"][0].id == "all"
    batch = view.read_many(view.select_many([2, 0, 2]))
    assert [s.values["action"] for s in batch] == [[12, 12, 12, 12], [10, 11, 12, 12], [12, 12, 12, 12]]
    assert [s.masks["action"].tolist() for s in batch][1] == [True, True, True, False]
    empty = Stream(StreamSpec("empty", "state", "int64"), 0, lambda i: i)
    with pytest.raises(DataError, match="no step to clamp to"):
        WindowView([Episode("b", {"action": actions, "empty": empty})], "action", {"empty": [0]}, boundary="clamp")
    with pytest.raises(ValueError, match="drop, pad or clamp"):
        WindowView(data, "action", {"action": [0]}, boundary="repeat")
    with pytest.raises(ValueError, match="ordinal"):
        RobotDataset(data, spec={}).time_view(anchor="action", offsets_ns={"action": [0]}, boundary="clamp")


def test_sparse_availability():
    stream = RecordStream("subgoal", [Record("a", 0, 10, {"text": "future"})])
    assert stream.at(5)[0].payload["text"] == "future"
    assert stream.at(10) == []
    with pytest.raises(DataError):
        stream.at(5, causal=True)


def test_independent_clocks_rejected():
    a = Stream(StreamSpec("a", "source", "int64", clock="camera"), 2, lambda i: i)
    b = Stream(StreamSpec("b", "source", "int64", clock="robot"), 2, lambda i: i)
    with pytest.raises(DataError):
        WindowView([Episode("a", {"a": a, "b": b})], "a", {"b": [0]})


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
def test_lerobot_native_and_pickling(tmp_path, version):
    (tmp_path / "meta").mkdir()
    data_path = (
        "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        if version == "v3.0"
        else "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    )
    info = {
        "codebase_version": version,
        "fps": 10,
        "chunks_size": 1000,
        "features": {
            "action": {"dtype": "float32", "shape": [2]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
        },
        "data_path": data_path,
    }
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    row = {"episode_index": 0, "length": 2, "tasks": ["test"]}
    if version == "v3.0":
        row.update(
            {
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": 100,
                "dataset_to_index": 102,
                "stats/action/mean": [2, 3],
            }
        )
        meta = tmp_path / "meta/episodes/chunk-000"
        meta.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist([row]), meta / "file-000.parquet")
        file = tmp_path / "data/chunk-000/file-000.parquet"
    else:
        (tmp_path / "meta/episodes.jsonl").write_text(json.dumps(row) + "\n")
        file = tmp_path / "data/chunk-000/episode_000000.parquet"
    file.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "action": [[1.0, 2.0], [3.0, 4.0]],
                "timestamp": [0.0, 0.1],
                "index": [100, 101],
                "episode_index": [0, 0],
            }
        ),
        file,
        row_group_size=1,
    )
    dataset = RobotDataset.open(tmp_path)
    collection = dataset.collection(source="fixture/lerobot", revision="1")
    assert collection.dataset()[0].id == dataset[0].id
    np.testing.assert_array_equal(dataset[0]["action"][1], [3, 4])
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(dataset))[0]["action"][0], [1, 2])
    if version == "v3.0":
        assert dataset.reader.native_episode_metadata(0)["stats/action/mean"] == [2, 3]
    assert len(dataset.view(anchor="action", offsets={"action": [0, 1]})) == 1
    assert dataset.stream_lengths("action").tolist() == [2]  # from the episode index
    tasks = dataset[0]["annotation.tasks"]  # generated, not a feature: its length comes from the episode
    assert dataset.stream_lengths("annotation.tasks").tolist() == [len(tasks)]


def test_cortex_preserves_bad_coverage_and_memory(tmp_path):
    path = tmp_path / "labels.jsonl"
    row = {
        "episode_index": 0,
        "length": 3,
        "video_path": "x.mp4",
        "tasks": ["task"],
        "action_config": [
            {
                "start_frame": 0,
                "end_frame": 4,
                "action_text": "act",
                "skill": "Pick",
                "language_memory": "belief",
                "extra": 123,
            }
        ],
    }
    path.write_text(json.dumps(row) + "\n")
    ds = RobotDataset.open(path, backend="cortex")
    collection = ds.collection(source="fixture/cortex", revision="1")
    assert collection.dataset()[0].id == ds[0].id
    ep = ds[0]
    assert ep.metadata["source_row"] == row
    assert ep.metadata["validation_issues"]
    assert ep["annotation.subgoals"][0].stop == 4
    assert ep["annotation.memory"][0].payload["language_memory"] == "belief"
    with pytest.raises(FileNotFoundError):
        ep["video"][0]


def test_empty_release(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.touch()
    ds = RobotDataset.open(path, backend="cortex")
    assert len(ds) == 0
    with pytest.raises(IndexError):
        ds[0]


def test_safe_target_rejects_escape(tmp_path):
    with pytest.raises(DataError):
        safe_target(tmp_path, "../escape")
    assert safe_target(tmp_path, "keep/a") == (tmp_path / "keep/a").resolve()


def test_hdf5_preserves_t_plus_one(tmp_path):
    import h5py

    path = tmp_path / "demos.hdf5"
    with h5py.File(path, "w") as f:
        g = f.create_group("data/demo_0")
        g.create_dataset("actions", data=np.zeros((2, 7)))
        g.create_dataset("obs/state", data=np.ones((3, 4)))
        g.attrs["controller"] = "source-native"
    ep = RobotDataset.open(path)[0]
    assert len(ep["actions"]) == 2
    assert len(ep["obs/state"]) == 3
    assert ep.metadata["attributes"]["data/demo_0"]["controller"] == "source-native"


def test_lerobot_v3_video_frame_at_float_offset(tmp_path):
    """As LeRobot selects: the frame whose PTS is nearest each timestamp, within its tolerance. An episode offset that
    is not exact in binary (420.8) plus float32 timestamps must still select each frame's own PTS, not the previous
    frame (at frame 0 that is the previous episode's last frame); a timestamp with no frame near it is an error."""
    info = {
        "codebase_version": "v3.0",
        "fps": 20,
        "chunks_size": 1000,
        "features": {
            "cam": {"dtype": "video", "shape": [16, 16, 3]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
        },
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }
    (tmp_path / "meta/episodes/chunk-000").mkdir(parents=True)
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    n, first, gap = 6, 8416, 3  # the episode's first frame is PTS 8416 / 20 = 420.8 s; 8415 ends the previous one
    video = tmp_path / "videos/cam/chunk-000/file-000.mp4"
    video.parent.mkdir(parents=True)
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width = stream.height = 16
        stream.pix_fmt = "yuv420p"
        stream.options = {"qp": "0"}
        for i in range(-1, n):
            if i == gap:
                continue
            frame = av.VideoFrame.from_ndarray(np.full((16, 16, 3), 40 * (i + 1), np.uint8), format="rgb24")
            frame.pts, frame.time_base = first + i, Fraction(1, 20)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    row = {
        "episode_index": 0,
        "length": n,
        "tasks": ["test"],
        "data/chunk_index": 0,
        "data/file_index": 0,
        "dataset_from_index": 0,
        "dataset_to_index": n,
        "videos/cam/chunk_index": 0,
        "videos/cam/file_index": 0,
        "videos/cam/from_timestamp": 420.79999999999995,
        "videos/cam/to_timestamp": 420.79999999999995 + n / 20,
    }
    pq.write_table(pa.Table.from_pylist([row]), tmp_path / "meta/episodes/chunk-000/file-000.parquet")
    file = tmp_path / "data/chunk-000/file-000.parquet"
    file.parent.mkdir(parents=True)
    timestamps = pa.array(np.arange(n, dtype=np.float32) * np.float32(0.05), pa.float32())
    pq.write_table(pa.table({"timestamp": timestamps, "index": list(range(n)), "episode_index": [0] * n}), file)
    stream = RobotDataset.open(tmp_path)[0].streams["cam"]
    present = [i for i in range(n) if i != gap]
    expected = [40 * (i + 1) for i in present]
    np.testing.assert_allclose([float(stream[i].mean()) for i in present], expected, atol=3)
    np.testing.assert_allclose([float(f.mean()) for f in stream.read_many(present)], expected, atol=3)
    with pytest.raises(DataError, match="no frame within"):
        stream[gap]  # playback alone would repeat the previous frame here
    # resized in the decoder, read directly or as a derived stream; the view builds from LeRobot's metadata index
    small = stream.read_many(present, size=(8, 8))
    assert small[0].shape == (8, 8, 3)
    np.testing.assert_allclose([float(f.mean()) for f in small], expected, atol=3)
    derived = RobotDataset.open(tmp_path).with_streams({"cam_small": resize("cam", (8, 8))})
    view = derived.view(anchor="cam", offsets={"cam": [0], "cam_small": [-1, 0]}, boundary="clamp")
    assert view._checked is not None  # built from the stream index, no episode opened
    sample = view[1]
    assert sample.values["cam_small"][0].shape == (8, 8, 3) and sample.values["cam"][0].shape == (16, 16, 3)


def test_an_option_the_reader_does_not_take_is_named(tmp_path):
    with pytest.raises(TypeError, match=r"lerobot reader does not take mapping; .*episodes, random_access, repair"):
        RobotDataset.open(tmp_path, backend="lerobot", mapping={})
    with pytest.raises(TypeError, match=r"agibot2026 reader does not take profile; .*random_access"):  # **options
        RobotDataset.open(tmp_path, backend="agibot2026", profile="x")
    with pytest.raises(TypeError, match=r"hdf5-files reader does not take reader_backend; .*include, max_open"):
        RobotDataset.open(tmp_path, backend="hdf5-files", reader_backend="robotwin")


@pytest.mark.parametrize("backend", ["parquet", "lerobot-files", "-files"])
def test_an_unknown_backend_lists_the_known_ones(tmp_path, backend):
    with pytest.raises(ValueError, match=r"known backends: agibot2026, brcd, .*hdf5-files, .*robotwin-files"):
        RobotDataset.open(tmp_path, backend=backend)


def test_every_catalog_backend_has_a_reader():
    from epishelf import Reader, catalog
    from epishelf.dataset import _reader_class

    for backend in {source.backend for _, source in catalog.sources()}:
        assert issubclass(_reader_class(backend)[0], Reader), backend


def test_wrong_arguments_raise_value_errors_not_data_errors(tmp_path):
    from epishelf.calvin import CalvinReader
    from epishelf.core import image_size
    from epishelf.hdf5 import HDF5Reader
    from epishelf.multifile import FileSetReader
    from epishelf.robochallenge import RoboChallengeReader

    for call in (
        lambda: CalvinReader(tmp_path, profile="unknown"),
        lambda: HDF5Reader(tmp_path / "x.hdf5", profile="unknown"),
        lambda: RoboChallengeReader(tmp_path, release="unknown"),
        lambda: FileSetReader(tmp_path, reader_backend="unknown"),
        lambda: image_size((0, 4)),
    ):
        with pytest.raises(ValueError) as raised:
            call()
        assert not isinstance(raised.value, DataError), raised.value

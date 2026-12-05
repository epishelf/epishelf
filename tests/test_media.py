from fractions import Fraction

import av
import numpy as np
import pytest

from epishelf import DataError
from epishelf.media import VideoReader


def test_video_pts_and_cache(tmp_path):
    path = tmp_path / "video.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height = 32, 32
        stream.pix_fmt = "yuv420p"
        for i in range(5):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 40, dtype=np.uint8), format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    reader = VideoReader()
    assert reader.frames_played_at(path, [0.4])[0].mean() > 150
    first = reader.frames_played_at(path, [0])[0]
    # At 0.09 the first frame is still displayed; nearest PTS would select frame 1.
    np.testing.assert_array_equal(reader.frames_played_at(path, [0.09])[0], first)
    np.testing.assert_array_equal(reader.frames_played_at(path, [0.499])[0], reader.frames_played_at(path, [0.4])[0])
    with pytest.raises(DataError):
        reader.frames_played_at(path, [0.5])[0]  # End-exclusive playback interval.
    first[:] = 255
    assert reader.frames_played_at(path, [0])[0].mean() < 3  # a returned frame is the caller's
    times = [0.4, 0.1, 0.1, 0.0, 0.3]
    batched = VideoReader().frames_played_at(path, times)
    for value, t in zip(batched, times):
        np.testing.assert_array_equal(value, VideoReader().frames_played_at(path, [t])[0])
    batched[1][:] = 255
    assert batched[2].mean() < 60
    with pytest.raises(DataError):
        reader.frames_played_at(path, [2])[0]


def test_variable_rate_playback_and_decoder_lifecycle(tmp_path):
    import pickle

    path = tmp_path / "vfr.mp4"
    pts = [0, 1, 4, 6]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height = 32, 32
        stream.pix_fmt = "yuv420p"
        for i, timestamp in enumerate(pts):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 60, dtype=np.uint8), format="rgb24")
            frame.pts, frame.time_base = timestamp, Fraction(1, 10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    reader = VideoReader(max_decoders=1)
    times = [0.59, 0.39, 0.0, 0.4, 0.39]
    values = reader.frames_played_at(path, times)
    assert [round(float(v.mean()) / 60) for v in values] == [2, 1, 0, 2, 1]
    decoder = next(iter(reader._decoders.values()))
    reader.frames_played_at(path, [0.5])[0]
    assert next(iter(reader._decoders.values())) is decoder
    # This VFR fixture has header end=0.6 despite a frame at PTS=0.6: timestamp seeking finds that frame.
    assert round(float(reader.frames_played_at(path, [0.6])[0].mean()) / 60) == 3
    other = tmp_path / "other.mp4"
    other.write_bytes(path.read_bytes())
    reader.frames_played_at(other, [0])[0]
    assert len(reader._decoders) == 1
    assert (str(path.resolve()), None, None, 1, False) not in reader._decoders
    assert decoder[0].decoder._closed
    restored = pickle.loads(pickle.dumps(reader))
    assert not restored._decoders
    np.testing.assert_array_equal(restored.frames_played_at(path, [0.39])[0], values[1])
    reader.frames_played_at(path, [0])[0]
    assert list(reader._decoders) == [(str(path.resolve()), None, None, 1, False)]
    reader.close()
    assert not reader._decoders


def test_missing_video_is_data_error(tmp_path):
    with pytest.raises(DataError, match="No such file"):
        VideoReader().frames_played_at(tmp_path / "missing.mp4", [0])[0]


@pytest.mark.parametrize("timestamp", [-1, float("nan"), float("inf")])
def test_invalid_playback_timestamp(tmp_path, timestamp):
    with pytest.raises(DataError):
        VideoReader().frames_played_at(tmp_path / "missing.mp4", [timestamp])[0]


def test_native_depth_preserves_values_and_separates_cache(tmp_path):
    path = tmp_path / "depth.mkv"
    expected = np.arange(1024, dtype=np.uint16).reshape(32, 32) * 63
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=10)
        stream.width, stream.height = 32, 32
        stream.pix_fmt = "gray16le"
        for i in range(3):
            frame = av.VideoFrame.from_ndarray(expected + i, format="gray16le")
            frame.pts, frame.time_base = i, Fraction(1, 10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    reader = VideoReader()
    native = reader.frames_played_at(path, [0], pixel_format="gray16le")[0]
    np.testing.assert_array_equal(native, expected)
    assert native.dtype == np.uint16
    np.testing.assert_array_equal(reader.frames_played_at(path, [0.09], pixel_format="gray16le")[0], expected)
    np.testing.assert_array_equal(reader.frames_played_at(path, [0.1], pixel_format="gray16le")[0], expected + 1)
    with pytest.raises(DataError):
        reader.frames_played_at(path, [0.3], pixel_format="gray16le")[0]
    assert reader.frames_played_at(path, [0])[0].shape == (32, 32, 3)
    with pytest.raises(DataError):
        reader.frames_played_at(path, [0], pixel_format="gray12le")[0]


def test_robotwin_zip_rgb(tmp_path):
    import zipfile
    from io import BytesIO

    import h5py
    from PIL import Image

    from epishelf import RobotDataset

    rgb = np.zeros((12, 16, 3), dtype=np.uint8)
    rgb[..., 0] = 200
    legacy, marked = BytesIO(), BytesIO()
    Image.fromarray(rgb[..., ::-1]).save(legacy, format="JPEG")  # what cv2.imencode(rgb) writes
    Image.fromarray(rgb).save(marked, format="JPEG", comment=b"XPL-RGB1")
    payload = BytesIO()
    with h5py.File(payload, "w") as f:
        f.create_dataset("observation/head_camera/rgb", data=np.asarray([legacy.getvalue(), marked.getvalue()]))
        f.create_dataset("joint_action/vector", data=np.ones((2, 14)))
    archive = tmp_path / "task.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("config/data/episode0.hdf5", payload.getvalue())
    ds = RobotDataset.open(archive, backend="robotwin")
    frames = ds[0]["observation/head_camera/rgb"]
    assert frames[1].shape == (12, 16, 3)
    for frame in frames:
        assert frame[..., 0].mean() > 150 and frame[..., 2].mean() < 50
    assert ds[0]["joint_action/vector"][0].shape == (14,)
    too_small = RobotDataset.open(archive, backend="robotwin", max_episode_bytes=1)
    indexed = too_small.collection(source="fixture/robotwin", revision="1")
    assert len(indexed) == 1  # Index does not decompress the episode container.
    with pytest.raises(DataError):
        too_small[0]


def _read_in_child(reader, path, queue):
    queue.put(reader.frames_played_at(path, [0.2])[0])


def test_a_forked_child_reads_without_touching_inherited_decoders(tmp_path):
    """A DataLoader worker forks after the parent opened a decoder; the child must not close it (FFmpeg's threads did
    not survive the fork, so closing hangs) and must decode on its own."""
    import multiprocessing

    path = tmp_path / "video.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height = 32, 32
        stream.pix_fmt = "yuv420p"
        stream.thread_type = "AUTO"
        for i in range(5):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 40, dtype=np.uint8), format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    reader = VideoReader()
    want = reader.frames_played_at(path, [0.2])[0]  # the parent opens and keeps a decoder
    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    child = ctx.Process(target=_read_in_child, args=(reader, path, queue))
    child.start()
    np.testing.assert_array_equal(queue.get(timeout=60), want)
    child.join(timeout=60)
    assert child.exitcode == 0


def _cfr(path, n=8, rate=10, pts=None):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=rate, options={"g": "4"})
        stream.width, stream.height = 32, 32
        stream.pix_fmt = "yuv420p"
        for i, p in enumerate(pts if pts is not None else range(n)):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), 10 + i * 30, dtype=np.uint8), format="rgb24")
            frame.pts, frame.time_base = p, Fraction(1, rate)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def test_read_indices_selects_the_frames_playback_selects(tmp_path):
    path = _cfr(tmp_path / "cfr.mp4")
    reader = VideoReader()
    order = [6, 1, 5, 1, 7]  # across GOPs (a keyframe every 4), out of order, repeated
    frames = reader.read_indices(path, order, 10)
    playback = VideoReader().frames_played_at(path, [i / 10 + 0.0001 for i in order])
    for got, want in zip(frames, playback):
        assert got.shape == want.shape == (32, 32, 3) and np.abs(got.astype(int) - want.astype(int)).max() <= 3
    assert [round(f.mean()) for f in frames] == pytest.approx([10 + i * 30 for i in order], abs=4)
    frames[1][:] = 0
    assert frames[3].mean() > 30  # a repeated index owns its array
    with pytest.raises(DataError, match="exceeds final frame"):
        reader.read_indices(path, [8], 10)  # past the last frame
    with pytest.raises(DataError, match="nonnegative"):
        reader.read_indices(path, [-1], 10)


def test_read_indices_needs_a_frame_at_each_index_time(tmp_path):
    path = _cfr(tmp_path / "vfr.mp4", rate=20, pts=[0, 2, 5, 6])  # frames at 0, 0.1, 0.25 and 0.3 s
    frames = VideoReader().read_indices(path, [0, 1, 3], 10)  # 0, 0.1 and 0.3 s each have a frame
    assert [round(f.mean()) for f in frames] == pytest.approx([10, 40, 100], abs=4)
    with pytest.raises(DataError, match="no frame within"):
        VideoReader().read_indices(path, [2], 10)  # 0.2 s: the frame shown there is the one at 0.1 s


def _indices_in_child(reader, path, queue):
    queue.put(reader.read_indices(path, [3], 10)[0])


def test_read_indices_after_fork(tmp_path):
    import multiprocessing

    path = _cfr(tmp_path / "cfr.mp4")
    reader = VideoReader()
    want = reader.read_indices(path, [3], 10)[0]
    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    child = ctx.Process(target=_indices_in_child, args=(reader, path, queue))
    child.start()
    np.testing.assert_array_equal(queue.get(timeout=60), want)
    child.join(timeout=60)
    assert child.exitcode == 0


def _count_in_child(reader, path, rate, queue):
    from epishelf.resources import _INHERITED

    assert not reader._decoders
    inherited = next(
        entry.value for m in _INHERITED for key, entry in m.pools["decoders"].idle.items() if key[0] is reader._owner
    )
    count = reader.frame_count(path, rate)
    queue.put(
        (count, any(inherited is entry.value for m in _INHERITED for entry in m.pools["decoders"].idle.values()))
    )


def test_frame_count_after_fork_leaves_inherited_decoders(tmp_path):
    """frame_count in a forked child must not evict (close) the parent's decoder from a full cache."""
    import multiprocessing

    first, second = _cfr(tmp_path / "a.mp4", n=6), _cfr(tmp_path / "b.mp4", n=5)
    reader = VideoReader(max_decoders=1)
    assert reader.frame_count(first, 10) == 6  # the parent's only decoder slot is taken
    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    child = ctx.Process(target=_count_in_child, args=(reader, second, 10, queue))
    child.start()
    assert queue.get(timeout=60) == (5, True)  # counted with its own decoder; the parent's kept, not closed
    child.join(timeout=60)
    assert child.exitcode == 0


def test_decoders_use_one_ffmpeg_thread_unless_asked(tmp_path):
    import pickle

    path = _cfr(tmp_path / "v.mp4")
    for threads, want in ((1, 1), (2, 2)):
        reader = VideoReader(threads=threads)
        reader.read_indices(path, [0], 10)
        decoder = next(iter(reader._decoders.values()))[0]
        assert decoder.decoder._options["num_ffmpeg_threads"] == want
    assert pickle.loads(pickle.dumps(VideoReader(threads=3))).threads == 3


def test_frames_resize_in_the_decoder(tmp_path):
    from tensorcodec.decoders import VideoDecoder
    from tensorcodec.transforms import Resize

    path = tmp_path / "v.mkv"
    _cfr(path, n=6)
    reader = VideoReader()
    small = reader.read_indices(path, [4, 0], 10, size=(6, 8))
    assert [f.shape for f in small] == [(6, 8, 3)] * 2
    with VideoDecoder(path, dimension_order="NHWC", transforms=[Resize((6, 8))]) as decoder:
        np.testing.assert_array_equal(np.stack(small), decoder.get_frames_at([4, 0]).data)
    full = reader.read_indices(path, [4], 10)[0]
    assert full.shape[:2] != (6, 8)  # sizes are separate decoders
    with pytest.raises(ValueError, match="height, width"):
        reader.frames_at(path, [0.0], pixel_format="gray", size=(6, 8))

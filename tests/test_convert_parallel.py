import json
import os

import numpy as np
import pytest

from epishelf import DataError, Episode, RobotDataset, Stream, StreamSpec
from epishelf.convert.run import _closed_units
from epishelf.time import TimeIndex

pytestmark = pytest.mark.slow  # spawned workers and encoding: most of the suite's time


class Reader:
    """Episodes of RGB frames (even sizes: 4:2:0 encodes them) and float32 actions; picklable, so spawned workers
    can read it. With `fail_at` set and its marker file present, reading that episode raises OSError (an interrupted
    run); a contract violation there raises DataError."""

    def __init__(
        self,
        lengths=(5, 3, 6, 2, 4),
        fail_at=None,
        marker=None,
        contract=False,
        offset=0.0,
        step_ns=50_000_000,
        extra=(),
    ):
        self.lengths, self.fail_at, self.marker, self.contract = lengths, fail_at, marker, contract
        self.offset, self.step_ns = offset, step_ns  # another reading of the same source (other reader options, say)
        self.extra = extra  # episodes holding one more stream

    def __len__(self):
        return len(self.lengths)

    def episode_metadata(self):
        return [{"id": f"ep{e}", "task": f"task {e % 2}"} for e in range(len(self))]

    def __getitem__(self, e):
        if e == self.fail_at and os.path.exists(self.marker):
            raise (DataError if self.contract else OSError)(f"episode {e} unreadable")
        n = self.lengths[e]
        rng = np.random.default_rng(e)
        frames = rng.integers(0, 256, (n, 16, 24, 3), dtype=np.uint8)
        action = (rng.normal(size=(n, 7)) + self.offset).astype(np.float32)
        times = TimeIndex(np.arange(n, dtype=np.int64) * self.step_ns, "episode/time")

        def stream(name, kind, values):
            spec = StreamSpec(name, kind, str(values.dtype), values.shape[1:])
            return Stream(spec, n, lambda i: values[i], lambda idx: values[idx], time_index=times)

        streams = {"head": stream("head", "image", frames), "action": stream("action", "action", action)}
        if e in self.extra:
            streams["more"] = stream("more", "state", action)
        return Episode(f"ep{e}", streams)


def _dataset(reader=None):
    return RobotDataset(reader or Reader(), spec={"backend": "fixture", "name": "parallel"})


def _files(root):
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "epishelf-conversion.json"
    }


@pytest.mark.parametrize("encoding", ["mkv/ffv1", "mp4/h264:crf=20", "frames/png"])
def test_any_worker_count_writes_the_same_bytes(tmp_path, encoding):
    serial = _dataset().convert(tmp_path / "one", encoding=encoding, rate=20, unit_episodes=2, threads=1)
    parallel = _dataset().convert(  # CI runners have 2 CPUs
        tmp_path / "two", encoding=encoding, rate=20, unit_episodes=2, workers=2, threads=1
    )
    assert _files(tmp_path / "one") == _files(tmp_path / "two")
    assert serial["units"] == parallel["units"] == 3 and parallel["workers"] == 2
    assert serial["verification"] == parallel["verification"]
    assert serial["verification"]["episodes"] == 5
    converted = RobotDataset.open(tmp_path / "two", backend="brcd", mapping=tmp_path / "two" / "mapping.json")
    source = _dataset()
    assert [converted[e].id for e in range(5)] == [f"ep{e}" for e in range(5)]
    np.testing.assert_array_equal(
        converted.flat("action")[:], np.concatenate([source[e]["action"][:] for e in range(5)])
    )
    if encoding != "mp4/h264:crf=20":
        np.testing.assert_array_equal(np.stack(converted[4]["head"][:]), source[4]["head"][:])
    rows = converted.collection(source="c", revision="1").metadata()
    assert rows.column("task").to_pylist() == ["task 0", "task 1", "task 0", "task 1", "task 0"]
    assert not (tmp_path / ".one.partial").exists() and not (tmp_path / ".two.partial").exists()


def test_an_interrupted_conversion_resumes_its_finished_units(tmp_path):
    marker = tmp_path / "fail"
    marker.touch()
    out = tmp_path / "out"
    with pytest.raises(OSError, match="episode 3"):
        _dataset(Reader(fail_at=3, marker=marker)).convert(out, unit_episodes=1)
    partial = tmp_path / ".out.partial"
    assert not out.exists() and sorted(p.name for p in (partial / "units").glob("*.json")) == [
        "00000.json",
        "00001.json",
        "00002.json",
    ]
    marker.unlink()
    events = []
    receipt = _dataset(Reader(fail_at=3, marker=marker)).convert(out, unit_episodes=1, progress=events.append)
    assert receipt["resumed_units"] == 3 and receipt["verification"]["episodes"] == 5
    assert [e["units"] for e in events] == [1, 2, 3, 4, 5] and events[-1]["steps"] == sum(Reader().lengths)
    assert not partial.exists()
    _dataset().convert(tmp_path / "fresh", unit_episodes=1)
    assert _files(out) == _files(tmp_path / "fresh")


def test_resumed_units_must_still_read_the_same(tmp_path):
    marker = tmp_path / "fail"
    marker.touch()
    with pytest.raises(OSError):
        _dataset(Reader(fail_at=3, marker=marker)).convert(tmp_path / "out", unit_episodes=1)
    marker.unlink()
    with pytest.raises(DataError, match="read differently"):  # same spec, other values: never mixed
        _dataset(Reader(offset=1.0)).convert(tmp_path / "out", unit_episodes=1, workers=2)
    with pytest.raises(DataError, match="read differently"):  # or other timestamps
        _dataset(Reader(step_ns=40_000_000)).convert(tmp_path / "out", unit_episodes=1)
    with pytest.raises(DataError, match="read differently"):  # or, converting every stream, another stream
        _dataset(Reader(extra=(1,))).convert(tmp_path / "out", unit_episodes=1)
    assert (tmp_path / ".out.partial" / "units" / "00000.json").exists()  # kept: the user decides
    assert _dataset().convert(tmp_path / "out", unit_episodes=1)["resumed_units"] == 3


def test_another_conversions_partial_work_is_not_replaced(tmp_path):
    marker = tmp_path / "fail"
    marker.touch()
    with pytest.raises(OSError):
        _dataset(Reader(fail_at=1, marker=marker)).convert(tmp_path / "out", unit_episodes=1)
    with pytest.raises(DataError, match="another conversion's partial work"):
        _dataset().convert(tmp_path / "out", unit_episodes=1, encoding="frames/png")
    assert (tmp_path / ".out.partial" / "units" / "00000.json").exists()


def test_a_contract_violation_discards_the_partial_work(tmp_path):
    marker = tmp_path / "fail"
    marker.touch()
    with pytest.raises(DataError, match="episode 2"):
        _dataset(Reader(fail_at=2, marker=marker, contract=True)).convert(tmp_path / "out", unit_episodes=1, workers=2)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fail"]


def test_duplicate_ids_in_different_units_are_refused(tmp_path):
    class Repeating(Reader):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            return Episode("ep0", episode.streams) if e == 3 else episode

        episode_metadata = None  # no metadata provider: the IDs come from the episodes

    with pytest.raises(DataError, match="'ep0' repeats"):
        _dataset(Repeating()).convert(tmp_path / "out", unit_episodes=2)


def test_workers_need_a_picklable_dataset_and_bounded_threads(tmp_path):
    class Local(Reader):  # defined in a function: spawned processes cannot import it
        pass

    with pytest.raises(DataError, match="does not pickle"):
        _dataset(Local()).convert(tmp_path / "out", workers=2)
    cpus = len(os.sched_getaffinity(0))
    with pytest.raises(ValueError, match="exceed"):
        _dataset().convert(tmp_path / "out", workers=cpus, threads=2)
    with pytest.raises(ValueError, match="SVT-AV1"):
        _dataset().convert(tmp_path / "out", encoding="mp4/av1", threads=2)
    assert list(tmp_path.iterdir()) == []
    receipt = _dataset().convert(tmp_path / "threads", encoding="mp4/h264:crf=20", threads=2)
    assert receipt["threads"] == 2 and receipt["verification"]["episodes"] == 5


def test_units_never_split_a_shared_source_video():
    assert _closed_units([["a"], ["a"], ["b"], ["b"], ["c"]], 1) == [(0, 2), (2, 4), (4, 5)]
    assert _closed_units([["a"], ["b"], ["a"], ["c"]], 1) == [(0, 3), (3, 4)]
    assert _closed_units([["a", "x"], ["b", "x"], ["c"], ["d"]], 1) == [(0, 2), (2, 3), (3, 4)]
    assert _closed_units([["a"], ["b"], ["c"], ["d"], ["e"]], 2) == [(0, 2), (2, 4), (4, 5)]


def test_copy_with_workers_keeps_each_source_video_once(tmp_path):
    from builders import lerobot_v3 as _lerobot_v3

    source = _lerobot_v3(tmp_path / "lerobot", lengths=(4, 3, 2), rate=10)
    out = tmp_path / "copied"
    receipt = RobotDataset.open(source).convert(out, streams=["cam"], encoding="copy", workers=2, unit_episodes=1)
    assert receipt["units"] == 1  # one v3 file holds every episode: one unit
    assert receipt["verification"]["result"] == "equal"
    assert len(list((out / "media").iterdir())) == 1
    plan = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    assert [len(plan[e]["cam"]) for e in range(3)] == [4, 3, 2]
    assert json.loads((out / "mapping.json").read_text())["steps"]["table"] == "steps.arrow"


class Empty:
    """Value episodes of lengths 2 and 0: the empty one starts its own unit."""

    def __len__(self):
        return 2

    def __getitem__(self, e):
        values = np.arange(2 * (1 - e) * 3, dtype=np.float32).reshape(-1, 3)
        spec = StreamSpec("x", "state", "float32", (3,))
        return Episode(f"e{e}", {"x": Stream(spec, len(values), lambda i: values[i], lambda idx: values[idx])})


def test_an_empty_episode_may_start_a_unit(tmp_path):
    receipt = RobotDataset(Empty(), spec={"name": "empty"}).convert(tmp_path / "out", unit_episodes=1, workers=2)
    assert receipt["units"] == 2 and receipt["steps"] == 2
    converted = RobotDataset.open(tmp_path / "out", backend="brcd", mapping=tmp_path / "out" / "mapping.json")
    assert len(converted[1]["x"]) == 0 and converted[1]["x"].read_many([]).shape == (0, 3)


def test_an_empty_png_episode_may_fill_a_unit(tmp_path):
    receipt = _dataset(Reader(lengths=(3, 0, 2))).convert(
        tmp_path / "out", encoding="frames/png", unit_episodes=1, workers=2
    )
    assert receipt["steps"] == 5 and receipt["verification"]["episodes"] == 3
    mapping = json.loads((tmp_path / "out" / "mapping.json").read_text())
    assert mapping["streams"]["head"]["shape"] == [16, 24, 3]  # the empty episode has no frame size to disagree


def _layout(root):
    """Every pack's members (name, size) in order, and the steps table's record batch sizes."""
    import zipfile

    import pyarrow as pa

    packs = {
        p.name: [(m.filename, m.file_size) for m in zipfile.ZipFile(p).infolist()]
        for p in sorted((root / "media").glob("*.zip"))
    }
    with pa.memory_map(str(root / "steps.arrow")) as source:
        batches = [b.num_rows for b in pa.ipc.open_stream(source)]
    return packs, batches


@pytest.mark.parametrize("encoding", ["mkv/ffv1", "frames/png"])
def test_media_layout_is_one_writers_whatever_the_units_and_workers(tmp_path, monkeypatch, encoding):
    import blobpack

    from epishelf.convert import unit

    original = blobpack.PackWriter.__init__

    def small(self, pack_dir, **kwargs):  # small shards: several, rolled by size and by placement group
        original(self, pack_dir, **{"max_pack_bytes": 8_000, **kwargs})

    monkeypatch.setattr(blobpack.PackWriter, "__init__", small)
    monkeypatch.setattr(unit, "_BATCH_BYTES", 2_000)  # several batches per episode, coalesced across episodes
    single = _dataset().convert(tmp_path / "single", encoding=encoding, unit_episodes=100, verify=False)
    assert single["units"] == 1  # one unit: exactly one writer over every episode in order
    reference = _layout(tmp_path / "single")
    assert len(reference[0]) > 2  # the shard policy rolled several shards
    for workers, units in ((1, 1), (1, 2), (2, 1), (2, 3)):
        out = tmp_path / f"w{workers}u{units}"
        _dataset().convert(out, encoding=encoding, unit_episodes=units, workers=workers, verify=False)
        assert _layout(out) == reference
        assert _files(out) == _files(tmp_path / "single")


def test_a_value_stream_named_like_a_frames_column_stays_values(tmp_path):
    class Named(Reader):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            action = episode["action"]
            spec = StreamSpec("frames.position", "state", "float32", (7,))
            renamed = Stream(spec, len(action), action.__getitem__, action.read_many, time_index=action.time_index)
            return Episode(episode.id, {"head": episode["head"], "frames.position": renamed})

    out = tmp_path / "out"
    _dataset(Named()).convert(out, streams=["frames.position"], unit_episodes=2)
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    np.testing.assert_array_equal(converted[4]["frames.position"][:], Reader()[4]["action"][:])


def test_default_threads_share_the_cpus_and_bind_only_h264(tmp_path):
    cpus = len(os.sched_getaffinity(0))
    assert _dataset().convert(tmp_path / "one", streams=["action"])["threads"] == cpus  # one worker: every CPU
    two = _dataset().convert(tmp_path / "two", streams=["action"], workers=2)
    assert two["threads"] == max(1, cpus // 2)
    assert _dataset().convert(tmp_path / "av1", encoding="mp4/av1", streams=["action"])["threads"] == 1
    marker = tmp_path / "fail"
    marker.touch()
    with pytest.raises(OSError):  # interrupted with one worker (ffv1: threads do not change its bytes)
        _dataset(Reader(fail_at=3, marker=marker)).convert(tmp_path / "out", unit_episodes=1)
    marker.unlink()
    resumed = _dataset(Reader(fail_at=3, marker=marker)).convert(tmp_path / "out", unit_episodes=1, workers=2)
    assert resumed["resumed_units"] == 3  # another worker count, other default threads: still the same conversion


def test_stream_names_cannot_place_staged_blobs_outside_the_unit(tmp_path):
    class Escaping(Reader):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            head = episode["head"]
            spec = StreamSpec("../../../escape", "image", "uint8", head.spec.shape)
            moved = Stream(spec, len(head), head.__getitem__, head.read_many, time_index=head.time_index)
            return Episode(episode.id, {"../../../escape": moved, "action": episode["action"]})

    with pytest.raises(DataError, match="path segments"):
        _dataset(Escaping()).convert(tmp_path / "out", encoding="frames/png")
    assert sorted(p.name for p in tmp_path.rglob("*")) == []  # nothing written, nothing left

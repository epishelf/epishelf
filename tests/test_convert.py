import json
import sys
from fractions import Fraction

import numpy as np
import pyarrow as pa
import pytest
from builders import H, W, lerobot_v3

from epishelf import DataError, Episode, EvidenceRef, Record, RecordStream, RobotDataset, Stream, StreamSpec
from epishelf.time import TimeIndex


class _Reader:
    """Two episodes: RGB frames, a (2, 3) float state, a scalar bool and a uint16 depth map, on one clock."""

    lengths = (5, 3)
    size = (H, W)

    def __len__(self):
        return len(self.lengths)

    def episode_metadata(self):
        return [{"id": f"ep{e}", "task": f"task {e}", "tags": ["a", str(e)]} for e in range(len(self))]

    def __getitem__(self, e):
        n = self.lengths[e]
        rng = np.random.default_rng(e)
        frames = rng.integers(0, 256, (n, *self.size, 3), dtype=np.uint8)  # noise: no codec could keep it by luck
        state = rng.normal(size=(n, 2, 3)).astype(np.float32)
        depth = rng.integers(0, 65535, (n, H, W, 1), dtype=np.uint16)
        times = TimeIndex(np.arange(n, dtype=np.int64) * 50_000_000, "episode/time")

        def stream(name, kind, values, **extra):
            spec = StreamSpec(name, kind, str(values.dtype), values.shape[1:], **extra)
            return Stream(spec, n, lambda i: values[i], time_index=times)

        return Episode(
            f"ep{e}",
            {
                "head": stream("head", "image", frames),
                "state": stream(
                    "state", "state", state, units="m", semantics={"frame": "base", "source_path": f"/data/{e}/state"}
                ),
                "valid": stream("valid", "source", np.arange(n) % 2 == 0),
                "depth": stream("depth", "depth", depth),
                "points": stream("points", "source", np.zeros((n, 0))),  # RoboTwin's empty point clouds
            },
        )


def _dataset(tmp_path):
    return RobotDataset(_Reader(), spec={"backend": "fixture", "path": str(tmp_path / "source")})


def test_conversion_reads_back_equal_by_episode_and_flat(tmp_path):
    dataset, out = _dataset(tmp_path), tmp_path / "converted"
    receipt = dataset.convert(out, rate=20)
    assert receipt["verification"] == {"episodes": 2, "samples_compared": 30, "result": "equal"}
    assert receipt["steps"] == 8 and receipt["images"] == ["head"]
    assert json.loads((out / "epishelf-conversion.json").read_text())["completed_at"]

    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    for e in range(2):
        source, target = dataset[e], converted[e]
        assert target.id == source.id
        for name in ("head", "state", "valid", "depth", "points"):
            want = np.stack(source[name].read_many(range(len(source[name]))))
            np.testing.assert_array_equal(np.stack(target[name].read_many(range(len(target[name])))), want)
    assert converted[0]["state"].spec.units == "m"
    assert converted[0]["state"].spec.semantics["frame"] == "base"
    assert converted[0]["depth"].spec.semantics["converted_from"]["kind"] == "depth"
    np.testing.assert_array_equal(converted[1]["head"].time_index.ns, [0, 50_000_000, 100_000_000])

    assert converted.flat("head").shape == (8, H, W, 3)  # the frame size, as the source declared it
    flat = converted.flat("state")
    np.testing.assert_array_equal(flat[5], dataset[1]["state"][0])
    assert flat._fast.offset == 0  # episodes in table order: a slice is one table slice
    rows = converted.collection(source="converted", revision="1").metadata()
    assert rows.column("task").to_pylist() == ["task 0", "task 1"]
    assert json.loads(rows.column("tags")[1].as_py()) == ["a", "1"]  # nested metadata kept as JSON text


def test_without_a_rate_the_time_stays_in_the_table(tmp_path):
    out = tmp_path / "converted"
    _dataset(tmp_path).convert(out, streams=["state"])
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    assert converted[0]["state"].time_index is None  # no rate stated: no time index claimed
    assert "time_ns" in json.dumps(converted[0].metadata["field_inventory"])


def test_streams_must_share_a_clock_and_length(tmp_path):
    class Mixed(_Reader):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            short = Stream(StreamSpec("short", "state", "int64"), 2, lambda i: np.int64(i))
            return Episode(episode.id, {**episode.streams, "short": short})

    dataset = RobotDataset(Mixed(), spec={})
    with pytest.raises(DataError, match="one clock and length"):
        dataset.convert(tmp_path / "out")
    assert list(tmp_path.iterdir()) == []  # nothing left behind, not even the work directory
    dataset.convert(tmp_path / "out", streams=["state", "valid"])


class _WithRecords(_Reader):
    """_Reader plus a record stream on the step clock: scoped notes with structured payloads and evidence."""

    def __getitem__(self, e):
        episode = super().__getitem__(e)
        n = len(episode["state"])
        notes = RecordStream(
            "notes",
            [
                Record(f"{e}/task", 0, n, {"tasks": [f"task {e}"]}, provenance={"source": "fixture"}),
                Record(
                    f"{e}/plan",
                    1,
                    n,
                    {"goal": "grasp", "xyz": (0.5, 0.25, 0.0), "weights": np.arange(3, dtype=np.float32)},
                    available_at=1,
                    evidence=(EvidenceRef("state/1", 1), "operator note"),
                ),
            ],
        )
        return Episode(episode.id, {**episode.streams, "notes": notes})


def test_records_convert_with_their_scope_and_availability(tmp_path):
    out = tmp_path / "out"
    receipt = RobotDataset(_WithRecords(), spec={}).convert(out, streams=["state", "notes"])
    assert receipt["records"] == ["notes"] and receipt["verification"]["records_compared"] == 4
    assert "notes" not in json.loads((out / "mapping.json").read_text())["streams"]  # records live in the layer
    layer = json.loads((out / "layers/source/layer.json").read_text())
    assert layer["schema"] == "epishelf/annotation-layer@1" and "coverage" not in layer
    with pa.memory_map(str(out / "layers/source/episodes.arrow")) as source:
        annotated = pa.ipc.open_stream(source).read_all()
    assert annotated.column("base_episode_id").to_pylist() == ["ep0", "ep1"]  # every episode annotated
    assert annotated.column("length").to_pylist() == [5, 3] and all(annotated.column("fingerprint").to_pylist())
    assert layer["base"]["clock"] == "episode/frame" and layer["join"]["method"] == "convert"
    payload = layer["streams"]["notes"]["payload"]
    assert payload["columns"]["weights"] == "fixed_size_list<item: float>[3]" and payload["keys_column"]
    plain = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json", layers=())
    assert "notes" not in plain[0].streams
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    notes = converted[1]["notes"]
    assert isinstance(notes, RecordStream) and notes.spec.clock == "episode/frame" and len(notes) == 2
    task, plan = notes.records
    assert (task.start, task.stop, task.payload, task.available_at) == (0, 3, {"tasks": ["task 1"]}, None)
    assert task.provenance == {"source": "fixture"} and task.evidence is None
    assert plan.payload["xyz"] == [0.5, 0.25, 0.0]  # a tuple comes back as a list
    assert set(task.payload) == {"tasks"}  # each record keeps its own keys
    np.testing.assert_array_equal(plan.payload["weights"], np.arange(3, dtype=np.float32))
    assert plan.payload["weights"].dtype == np.float32
    assert plan.evidence == (EvidenceRef("state/1", 1), "operator note")
    assert [r.id for r in notes.at(2)] == ["1/task", "1/plan"]
    with pytest.raises(DataError):
        notes.at(2, causal=True)  # the task record's availability is unknown: never causal
    from builders import Counting as _Counting

    counting = _Counting(converted.reader)
    view = RobotDataset(counting, spec={}).view(anchor="state", offsets={"state": [0]}, records={"notes": False})
    assert counting.opened == 0  # built from the BRCD and layer indexes
    assert [r.id for r in view[1].records["notes"]] == ["0/task", "0/plan"]
    assert "notes" not in converted.collection(source="c", revision="1").metadata().column_names
    again = converted.convert(tmp_path / "again", streams=["state", "notes"])  # records read from the layer
    assert again["verification"]["records_compared"] == 4


def test_records_off_the_step_clock_or_alone_are_refused(tmp_path):
    class OtherClock(_Reader):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            notes = RecordStream("notes", [Record("r", 0, 1, {"text": "x"})], clock="camera/frame")
            return Episode(episode.id, {**episode.streams, "notes": notes})

    with pytest.raises(DataError, match="only records counting the converted steps"):
        RobotDataset(OtherClock(), spec={}).convert(tmp_path / "a", streams=["state", "notes"])

    class Colliding(_Reader):  # steps on robot/frame; evidence on a separate episode/frame clock
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            state = episode["state"]
            spec = StreamSpec("state", "state", state.spec.dtype, state.spec.shape, clock="robot/frame")
            moved = Stream(spec, len(state), state.__getitem__, time_index=state.time_index)
            evidence = (EvidenceRef("camera/0", 0, clock="episode/frame"),)
            notes = RecordStream("notes", [Record("r", 0, 1, {}, 0, evidence)], clock="robot/frame")
            return Episode(episode.id, {"state": moved, "notes": notes})

    with pytest.raises(DataError, match="would merge"):
        RobotDataset(Colliding(), spec={}).convert(tmp_path / "d", streams=["state", "notes"])
    with pytest.raises(DataError, match="at least one step stream"):
        RobotDataset(_WithRecords(), spec={}).convert(tmp_path / "b", streams=["notes"])

    class Unconvertible(_Reader):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            notes = RecordStream("notes", [Record("r", 0, 1, {"blob": object()})])
            return Episode(episode.id, {**episode.streams, "notes": notes})

    with pytest.raises(DataError, match="object values do not convert"):
        RobotDataset(Unconvertible(), spec={}).convert(tmp_path / "c", streams=["state", "notes"])
    assert list(tmp_path.iterdir()) == []


def test_existing_destinations_are_refused(tmp_path):
    (tmp_path / "exists").mkdir()
    with pytest.raises(DataError, match="exists"):
        _dataset(tmp_path).convert(tmp_path / "exists")


def test_cli_converts_an_hdf5_file(tmp_path, monkeypatch, capsys):
    import h5py

    from epishelf.cli import main

    source = tmp_path / "demos.hdf5"
    with h5py.File(source, "w") as f:
        for d, n in (("demo_0", 4), ("demo_1", 2)):
            g = f.create_group(f"data/{d}")
            g.create_dataset("actions", data=np.arange(n * 7, dtype=np.float64).reshape(n, 7))
            g.create_dataset("obs/state", data=np.ones((n + 1, 4)))  # T+1 states: another length
    out = tmp_path / "converted"
    monkeypatch.setattr(sys, "argv", ["epishelf", "convert", "--json", str(source), str(out), "--stream", "actions"])
    main()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["steps"] == 6 and receipt["verification"]["result"] == "equal"
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    np.testing.assert_array_equal(converted.flat("actions")[:], np.r_[np.arange(28.0), np.arange(14.0)].reshape(6, 7))


def test_streams_with_other_times_or_the_time_column_name_are_refused(tmp_path):
    class Shifted(_Reader):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            n = len(episode["state"])
            late = TimeIndex(np.arange(n, dtype=np.int64) * 50_000_000 + 1, "episode/time")
            values = np.arange(n, dtype=np.float32)
            shifted = Stream(StreamSpec("late", "state", "float32"), n, lambda i: values[i], time_index=late)
            named = Stream(StreamSpec("time_ns", "state", "float32"), n, lambda i: values[i], time_index=late)
            return Episode(episode.id, {**episode.streams, "late": shifted, "time_ns": named})

    dataset = RobotDataset(Shifted(), spec={})
    with pytest.raises(DataError, match="other timestamps"):
        dataset.convert(tmp_path / "a", streams=["state", "late"])
    with pytest.raises(DataError, match="time column"):
        dataset.convert(tmp_path / "b", streams=["time_ns"])
    dataset.convert(tmp_path / "c", streams=["late"])  # alone, its own times are the steps' times


def test_unchanged_nans_verify_equal(tmp_path):
    class WithNaN(_Reader):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            n = len(episode["state"])
            values = np.full((n, 2), np.nan, np.float32)
            gaps = Stream(
                StreamSpec("gaps", "state", "float32", (2,)),
                n,
                lambda i: values[i],
                time_index=episode["state"].time_index,
            )
            return Episode(episode.id, {**episode.streams, "gaps": gaps})

    receipt = RobotDataset(WithNaN(), spec={}).convert(tmp_path / "out", streams=["gaps"])
    assert receipt["verification"]["result"] == "equal"


def test_episode_specific_semantics_stay_per_episode(tmp_path):
    out = tmp_path / "out"
    _dataset(tmp_path).convert(out, streams=["state"])
    mapping = json.loads((out / "mapping.json").read_text())["streams"]["state"]["semantics"]
    assert mapping["frame"] == "base" and "source_path" not in mapping  # shared fields only
    assert mapping["per_episode"] == "episodes.semantics.state"
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    rows = converted.collection(source="c", revision="1").metadata().column("semantics.state").to_pylist()
    assert [json.loads(r)["source_path"] for r in rows] == ["/data/0/state", "/data/1/state"]


def test_streams_in_some_episodes_only_or_on_other_clocks_are_refused(tmp_path):
    class Uneven(_Reader):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            if e == 0:
                return episode
            n = len(episode["state"])
            other = TimeIndex(episode["state"].time_index.ns, "other/time")  # same numbers, another clock
            values = np.zeros(n, np.float32)
            extra = Stream(StreamSpec("extra", "state", "float32"), n, lambda i: values[i], time_index=other)
            return Episode(episode.id, {**episode.streams, "extra": extra})

    dataset = RobotDataset(Uneven(), spec={})
    with pytest.raises(DataError, match="in some episodes only"):
        dataset.convert(tmp_path / "a")
    dataset.convert(tmp_path / "b", streams=["state", "valid"])  # an explicit selection present in every episode

    class OtherClock(Uneven):
        def __len__(self):
            return 1

        def episode_metadata(self):
            return [{"id": "ep1"}]

        def __getitem__(self, e):
            return super().__getitem__(1)

    with pytest.raises(DataError, match="other timestamps"):
        RobotDataset(OtherClock(), spec={}).convert(tmp_path / "c", streams=["state", "extra"])


def test_a_collection_keeps_its_metadata(tmp_path):
    dataset = _dataset(tmp_path)
    collection = dataset.collection(source="fixture", revision="1")
    out = tmp_path / "out"
    collection.dataset().convert(out, streams=["state"])
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    assert converted.collection(source="c", revision="1").metadata().column("task").to_pylist() == ["task 0", "task 1"]


def test_frame_sizes_may_differ_between_episodes(tmp_path):
    class Sizes(_Reader):
        def __getitem__(self, e):
            n, h = self.lengths[e], H + 2 * e
            frames = np.random.default_rng(e).integers(0, 256, (n, h, W, 3), dtype=np.uint8)
            spec = StreamSpec("head", "image", "uint8", (h, W, 3))  # each episode declares its own size
            return Episode(f"ep{e}", {"head": Stream(spec, n, lambda i: frames[i])})

    out = tmp_path / "out"
    assert RobotDataset(Sizes(), spec={}).convert(out)["verification"]["result"] == "equal"
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    assert converted[1]["head"][0].shape == (H + 2, W, 3) and converted[1]["head"].spec.shape == ()


def test_a_union_of_sources_with_shared_ids_gets_qualified_ids(tmp_path):
    a = _dataset(tmp_path).collection(source="a", revision="1")
    b = _dataset(tmp_path).collection(source="b", revision="1")
    out = tmp_path / "out"
    receipt = (a | b).dataset().convert(out, streams=["state"], verify=False)
    assert "_ids" not in receipt
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    assert [converted[e].id for e in range(4)] == ["a@1/ep0", "a@1/ep1", "b@1/ep0", "b@1/ep1"]
    rows = converted.collection(source="c", revision="1").metadata()
    assert rows.column("source_episode_id").to_pylist() == ["ep0", "ep1", "ep0", "ep1"]
    out2 = tmp_path / "verified"
    assert (a | b).dataset().convert(out2, streams=["state"])["verification"]["result"] == "equal"
    again = converted.convert(tmp_path / "again", streams=["state"])  # its source_episode_id is metadata now
    assert again["episodes"] == 4


# --- encodings ---


@pytest.mark.parametrize(
    "spec, resolved",
    [
        ("mkv/ffv1", "mkv/ffv1:gop=1"),
        ("mp4/h264", "mp4/h264:crf=23:gop=2"),
        ("mkv/h264:lossless:gop=1", "mkv/h264:gop=1:lossless"),
        ("mp4/av1:crf=35", "mp4/av1:crf=35:gop=2"),
        ("frames/png", "frames/png:level=3"),
        (" copy ", "copy"),
    ],
)
def test_encodings_resolve_with_their_defaults(spec, resolved):
    from epishelf.media import encode

    assert str(encode.parse(spec)) == resolved
    assert str(encode.parse(resolved)) == resolved


@pytest.mark.parametrize(
    "spec",
    ["mp4/ffv1", "frames/h264", "mkv/vp9", "mkv/ffv1:crf=3", "mp4/h264:lossless:crf=0", "mkv/ffv1:gop=0",
     "mkv/ffv1:gop=x", "mp4/h264:lossless=1", "mkv/ffv1:gop=1:gop=2", "frames/png:level=10", "ffv1"],
)  # fmt: skip
def test_invalid_encodings_are_refused(spec):
    from epishelf.media import encode

    with pytest.raises(ValueError) as raised:
        encode.parse(spec)
    assert not isinstance(raised.value, DataError)  # an argument, not the data


@pytest.mark.parametrize("spec", ["mkv/ffv1", "mp4/h264:lossless:gop=3", "frames/png:level=1"])
def test_lossless_encodings_read_back_equal(tmp_path, spec):
    dataset, out = _dataset(tmp_path), tmp_path / "converted"
    receipt = dataset.convert(out, rate=30, streams=["head", "state"], encoding=spec)  # 1/30 s: Matroska rounds it
    assert receipt["verification"]["result"] == "equal" and receipt["encoding"].startswith(spec.split(":")[0])
    mapping = json.loads((out / "mapping.json").read_text())
    assert mapping["provenance"]["encoding"] == receipt["encoding"]
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    for e in range(2):
        want = dataset[e]["head"]
        np.testing.assert_array_equal(
            np.stack(converted[e]["head"].read_many([2, 0, 2])), np.stack(want.read_many([2, 0, 2]))
        )
    if spec.startswith("frames"):
        assert mapping["streams"]["head"]["frames"] == "frames.head" and "ref" not in mapping["streams"]["head"]
    else:
        pts = converted.reader.step_table.column("pts.head").to_pylist()
        assert pts[:5] == pytest.approx([i / 30 for i in range(5)], abs=1e-3)  # as stored: mkv in milliseconds


def test_lossy_encodings_record_their_difference(tmp_path):
    with pytest.raises(DataError, match="even"):  # 4:2:0
        _dataset(tmp_path).convert(tmp_path / "odd", streams=["head"], encoding="mp4/h264")
    reader = _Reader()
    reader.size = (H + 1, W + 1)
    dataset, out = RobotDataset(reader, spec={"backend": "fixture"}), tmp_path / "converted"
    dataset.convert(out, rate=20, streams=["head"], encoding="mp4/h264:crf=30")
    receipt = json.loads((out / "epishelf-conversion.json").read_text())
    lossy = receipt["verification"]["lossy"]["head"]
    assert lossy["max_abs_diff"] > 0 and 0 < lossy["psnr_db_min"] < 60  # noise frames: far from lossless
    assert receipt["encoding"] == "mp4/h264:crf=30:gop=2"


@pytest.mark.parametrize("spec", ["mp4/h264:crf=18", "mkv/h264:crf=18", "mp4/av1", "mkv/ffv1"])
def test_video_bytes_ignore_the_step_rate_and_h264_has_no_reorder_delay(tmp_path, spec):
    import av

    from epishelf.media import encode

    rng = np.random.default_rng(0)
    frames = list(np.repeat(rng.integers(0, 256, (6, 1, 16, 16, 3), dtype=np.uint8), 2, axis=1).reshape(-1, 16, 16, 3))
    packets = {}
    for rate in (1, 20, 25):
        path = tmp_path / f"{rate}.{spec[:3]}"
        encode.encode_video(encode.parse(spec), frames, path, rate)
        with av.open(str(path)) as container:
            assert not container.streams.video[0].codec_context.has_b_frames  # no reorder delay on random reads
            assert container.duration / 1e6 == pytest.approx(len(frames) / rate, abs=1e-3)  # the last frame lasts too
            assert container.streams.video[0].average_rate == rate  # the header states the step rate
            packets[rate] = [bytes(p) for p in container.demux(container.streams.video[0]) if p.size]
        assert encode.stored_pts(path) == pytest.approx([i / rate for i in range(len(frames))], abs=1e-3)
    assert packets[1] == packets[20] == packets[25]  # x264's rate control would spend more bits at 1 Hz


def test_copy_keeps_the_source_video_once(tmp_path):
    import pyarrow as pa

    source = lerobot_v3(tmp_path / "lerobot", lengths=(4, 3), rate=10)
    dataset = RobotDataset.open(source)
    out = tmp_path / "copied"
    receipt = dataset.convert(out, streams=["cam"], encoding="copy")
    assert receipt["verification"]["result"] == "equal" and receipt["encoding"] == "copy"
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    refs = pa.ipc.open_stream(str(out / "episodes.arrow")).read_all().column("video.cam").to_pylist()
    assert refs[0] == refs[1]  # one shared v3 file: added once
    assert converted.reader.step_table.column("pts.cam").to_pylist() == pytest.approx(
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    )
    for e in range(2):
        np.testing.assert_array_equal(np.stack(converted[e]["cam"][:]), np.stack(dataset[e]["cam"][:]))
    # a copy of the copy reads the converted blobs, unchanged
    receipt = converted.convert(tmp_path / "again", encoding="copy")
    assert receipt["verification"]["result"] == "equal"


def test_lerobot_task_records_convert(tmp_path):
    source = RobotDataset.open(lerobot_v3(tmp_path / "lerobot", lengths=(4, 3), rate=10))
    out = tmp_path / "copied"
    receipt = source.convert(out, encoding="copy")  # every stream, the episode task records included
    assert "annotation.tasks" in receipt["records"]
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    (task,) = converted[1]["annotation.tasks"].records
    assert (task.start, task.stop, task.payload) == (0, 3, {"tasks": ["t"]})
    assert task.provenance == source[1]["annotation.tasks"].records[0].provenance


def test_copy_without_a_source_video_is_refused(tmp_path):
    with pytest.raises(DataError, match="no RGB video to copy"):
        _dataset(tmp_path).convert(tmp_path / "out", streams=["head"], encoding="copy")
    assert not (tmp_path / "out").exists()


def test_image_fields_of_a_mapping_are_checked(tmp_path):
    from epishelf.brcd import BRCDReader

    out = tmp_path / "converted"
    _dataset(tmp_path).convert(out, rate=20, streams=["head", "state"], encoding="frames/png")
    mapping = json.loads((out / "mapping.json").read_text())
    for change in ({"ref": "video.head"}, {"pts": "pts.head"}, {"frames": "absent"}):
        bad = json.loads(json.dumps(mapping))
        bad["streams"]["head"].update(change)
        with pytest.raises(DataError):
            BRCDReader(out, mapping=bad)
    per_episode = {**mapping, "steps": None}
    with pytest.raises(DataError):
        BRCDReader(out, mapping={k: v for k, v in per_episode.items() if k != "steps"})


def test_still_images_must_be_rgb(tmp_path):
    from PIL import Image

    from epishelf.media import VideoReader

    path = tmp_path / "gray.png"
    Image.fromarray(np.zeros((4, 4), np.uint8)).save(path)
    with pytest.raises(DataError, match="not RGB"):
        VideoReader().images([path])


def test_frames_stored_at_one_time_are_refused(tmp_path):
    with pytest.raises(DataError, match="choose mp4"):  # Matroska keeps milliseconds
        _dataset(tmp_path).convert(tmp_path / "out", rate=2000, streams=["head"])
    receipt = _dataset(tmp_path).convert(tmp_path / "mp4", rate=2000, streams=["head"], encoding="mp4/h264:lossless")
    assert receipt["verification"]["result"] == "equal"


def test_videos_read_resized_and_frames_refuse_a_size(tmp_path):
    from epishelf import resize

    out = tmp_path / "converted"
    _dataset(tmp_path).convert(out, rate=20, streams=["head", "state"])
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    resized = converted.with_streams(head=resize("head", (4, 6)))  # replaces head
    head = resized[0]["head"]
    assert head.spec.shape == (4, 6, 3) and np.stack(head.read_many([0, 3])).shape == (2, 4, 6, 3)
    assert "resized to (4, 6)" in head.spec.semantics["normalization"] and head.encoded is None
    assert resized.flat("head").shape == (8, 4, 6, 3)
    np.testing.assert_array_equal(np.stack(head.read_many([1])), converted[0]["head"].read_many([1], size=(4, 6)))
    png = tmp_path / "png"
    _dataset(tmp_path).convert(png, rate=20, streams=["head"], encoding="frames/png")
    opened = RobotDataset.open(png, backend="brcd", mapping=png / "mapping.json")
    with pytest.raises(DataError, match="cannot be resized"):
        opened.with_streams(head=resize("head", (4, 6)))[0]
    with pytest.raises(DataError, match="cannot be resized"):
        opened[0]["head"].read_many([0], size=(4, 6))
    with pytest.raises(ValueError, match="height, width"):
        resize("head", (0, 6))


def test_conversion_bounds_value_reads_and_coalesces_small_episodes(tmp_path, monkeypatch):
    import importlib

    import pyarrow as pa

    conversion = importlib.import_module("epishelf.convert.unit")
    monkeypatch.setattr(conversion, "_BATCH_BYTES", 4096)
    requests = []

    class Reader:
        def __len__(self):
            return 10

        def __getitem__(self, e):
            def read(indices):
                requests.append(len(indices))
                return np.broadcast_to(np.asarray(indices)[:, None, None], (len(indices), 16, 16)).astype(np.uint16)

            depth = Stream(StreamSpec("depth", "depth", "uint16", (16, 16)), 20, lambda i: read([i])[0], read)
            return Episode(str(e), {"depth": depth})

    out = tmp_path / "out"
    RobotDataset(Reader(), spec={}).convert(out, verify=False)
    assert max(requests) <= 7  # 512 depth bytes + 8 timestamp bytes per row
    with pa.memory_map(str(out / "steps.arrow")) as source:
        batches = list(pa.ipc.open_stream(source))
    assert all(batch.nbytes <= 4096 for batch in batches)
    values = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json").flat("depth")[:]
    np.testing.assert_array_equal(values[:, 0, 0], np.tile(np.arange(20), 10))

    monkeypatch.setattr(conversion, "_BATCH_BYTES", 1 << 20)
    second = tmp_path / "coalesced"
    RobotDataset(Reader(), spec={}).convert(second, verify=False)
    with pa.memory_map(str(second / "steps.arrow")) as source:
        assert len(list(pa.ipc.open_stream(source))) == 1


def test_conversion_supplies_episode_media_groups(tmp_path, monkeypatch):
    from blobpack import PackWriter

    groups = []
    original = PackWriter.add_file

    def add_file(self, key, source, **kwargs):
        groups.append(kwargs.get("group"))
        return original(self, key, source, **kwargs)

    monkeypatch.setattr(PackWriter, "add_file", add_file)
    receipt = _dataset(tmp_path).convert(tmp_path / "out", streams=["head"])
    assert groups == ["00000000", "00000001"]
    assert receipt["media_groups_split"] == 0


@pytest.mark.parametrize("count", [0, 1, 3])
def test_conversion_rejects_incomplete_episode_metadata(tmp_path, count):
    class BadMetadata(_Reader):
        def episode_metadata(self):
            return [{"task": str(i)} for i in range(count)]

    with pytest.raises(DataError, match=f"metadata has {count} rows for 2 episodes"):
        RobotDataset(BadMetadata(), spec={}).convert(tmp_path / "out", streams=["state"], verify=False)
    assert list(tmp_path.iterdir()) == []


def test_conversion_without_metadata_provider(tmp_path):
    class NoMetadata(_Reader):
        episode_metadata = None

    out = tmp_path / "out"
    RobotDataset(NoMetadata(), spec={}).convert(out, streams=["state"])
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    np.testing.assert_array_equal(
        converted.flat("state")[:],
        np.concatenate(
            [np.stack(NoMetadata()[i]["state"].read_many(range(n))) for i, n in enumerate(_Reader.lengths)]
        ),
    )


def test_conversion_rejects_metadata_overwriting_stream_semantics(tmp_path):
    class ConflictingMetadata(_Reader):
        def episode_metadata(self):
            return [{"semantics.state": "unrelated source metadata"} for _ in range(len(self))]

    with pytest.raises(DataError, match="metadata conflicts.*semantics.state"):
        RobotDataset(ConflictingMetadata(), spec={}).convert(tmp_path / "out", streams=["state"])
    assert list(tmp_path.iterdir()) == []


def test_duplicate_episode_rejected_before_reading_its_payload(tmp_path):
    class Duplicate(_Reader):
        def __getitem__(self, e):
            episode = super().__getitem__(e)
            if e == 0:
                return episode

            def unreadable(i):
                raise AssertionError("duplicate episode payload must not be read")

            stream = episode["state"]
            return Episode(
                "ep0", {"state": Stream(stream.spec, len(stream), unreadable, time_index=stream.time_index)}
            )

    with pytest.raises(DataError, match="Episode ID 'ep0' repeats"):
        RobotDataset(Duplicate(), spec={}).convert(tmp_path / "out", streams=["state"])
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("encoding", ["copy", "frames/png"])
def test_cli_converts_lerobot_through_common_writer(tmp_path, monkeypatch, capsys, version, encoding):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from blobpack import PackSet

    from epishelf.cli import main

    source = lerobot_v3(tmp_path / "source", lengths=(4, 3), rate=10)
    if version == 2:
        # v2 files are episode-local; retain episode 0's first four source frames.
        info = json.loads((source / "meta/info.json").read_text())
        info.update(codebase_version="v2.1", data_path="data/episode_{episode_index:06d}.parquet")
        info["video_path"] = "videos/{video_key}/episode_{episode_index:06d}.mp4"
        (source / "meta/info.json").write_text(json.dumps(info))
        (source / "meta/episodes.jsonl").write_text(
            json.dumps({"episode_index": 0, "length": 4, "tasks": ["t"]}) + "\n"
        )
        pq.write_table(
            pq.read_table(source / "data/chunk-000/file-000.parquet").slice(0, 4),
            source / "data/episode_000000.parquet",
        )
        (source / "videos/cam/episode_000000.mp4").write_bytes(
            (source / "videos/cam/chunk-000/file-000.mp4").read_bytes()
        )
    original = RobotDataset.open(source)
    out = tmp_path / "converted"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "epishelf",
            "convert",
            "--json",
            str(source),
            str(out),
            "--stream",
            "cam",
            "--stream",
            "index",
            "--encoding",
            encoding,
        ],
    )
    main()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["verification"]["result"] == "equal"
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    assert len(converted) == len(original)
    for before, after in zip(original, converted):
        assert before.id == after.id
        for name in ("cam", "index"):
            np.testing.assert_array_equal(np.stack(before[name][:]), np.stack(after[name][:]))
    if encoding == "copy":
        refs = pa.ipc.open_stream(str(out / "episodes.arrow")).read_all()["video.cam"].to_pylist()
        assert len(set(refs)) == 1
        with PackSet(out / "media") as packs:
            assert packs.read(refs[0]) == (source / "videos/cam/chunk-000/file-000.mp4").read_bytes()


@pytest.mark.parametrize("version", [2, 3])
def test_cli_converts_embedded_lerobot_images(tmp_path, monkeypatch, capsys, version):
    from io import BytesIO

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    from epishelf.cli import main

    source = lerobot_v3(tmp_path / "source", lengths=(3,), rate=10)
    info = json.loads((source / "meta/info.json").read_text())
    info["features"]["cam"]["dtype"] = "image"
    path = source / "data/chunk-000/file-000.parquet"
    if version == 2:
        info.update(codebase_version="v2.1", data_path="data/episode_{episode_index:06d}.parquet")
        (source / "meta/episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": 3}) + "\n")
    (source / "meta/info.json").write_text(json.dumps(info))
    pixels = np.random.default_rng(73).integers(0, 256, (3, H + 1, W + 1, 3), dtype=np.uint8)
    cells = []
    for frame in pixels:
        encoded = BytesIO()
        Image.fromarray(frame).save(encoded, format="PNG")
        cells.append({"bytes": encoded.getvalue(), "path": None})
    table = pq.read_table(path).append_column(
        "cam", pa.array(cells, pa.struct([("bytes", pa.binary()), ("path", pa.string())]))
    )
    pq.write_table(table, source / "data/episode_000000.parquet" if version == 2 else path)
    out = tmp_path / "converted"
    monkeypatch.setattr(
        sys,
        "argv",
        ["epishelf", "convert", "--json", str(source), str(out), "--stream", "cam", "--encoding", "frames/png"],
    )
    main()
    assert json.loads(capsys.readouterr().out)["verification"]["result"] == "equal"
    converted = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    np.testing.assert_array_equal(np.stack(converted[0]["cam"][:]), pixels)


def test_source_exclusions_are_dropped_on_load_and_recorded(tmp_path, monkeypatch):
    import dataclasses

    import epishelf

    release = epishelf.release("libero/nvidia")
    goal = release.source("goal")
    assert [e for e, _ in goal.exclusions] == [82] and "huggingface.co" in goal.exclusions[0][1]
    for other in ("libero/ipec-no-noops", "libero/epishelf"):  # the same episode, undecodable in IPEC's export too
        assert [e for e, _ in epishelf.release(other).source("goal").exclusions] == [82]
        assert not any(epishelf.release(other).source(s).exclusions for s in ("spatial", "object", "10"))
    reason = "undecodable packet: https://example.org/evidence@rev"
    monkeypatch.setitem(release.sources, "goal", dataclasses.replace(goal, exclusions=((1, reason),)))
    source = lerobot_v3(tmp_path / "source", lengths=(3, 2, 4), rate=10)
    loaded = release.load("goal", path=source)
    assert [loaded[i].id for i in range(len(loaded))] == ["0", "2"]
    record = {"address": "libero/nvidia/goal", "episode": 1, "reason": reason}
    assert loaded.spec["excluded"] == [record]
    kept = release.load("goal", path=source, keep_excluded=True)
    assert len(kept) == 3 and "excluded" not in kept.spec
    receipt = loaded.convert(tmp_path / "out", streams=["cam"], encoding="frames/png")
    assert receipt["source"]["excluded"] == [record]
    # Releases resolve their collections through load: the same rule, and a union's receipt names it too.
    selected = release.select(["goal"], path=source)["goal"]
    assert [k.episode for k in selected.keys] == ["0", "2"]
    receipt = selected.dataset().convert(tmp_path / "union", streams=["cam"], encoding="frames/png")
    assert receipt["source"]["excluded"] == [record]
    again = selected.dataset().collection(source="again", revision="1")  # a collection over a collection keeps it
    assert again.dataset().spec["excluded"] == [record]


def test_episode_ranges_convert_to_shards_and_concat_round_trip(tmp_path):
    class Reader(_Reader):
        lengths = (5, 3, 4, 2, 3)

        def __init__(self):
            self.opened = []

        def __getitem__(self, e):
            self.opened.append(e)
            return super().__getitem__(e)

    reader = Reader()
    original = RobotDataset(reader, spec={"backend": "fixture"})
    parts = []
    for start, stop in [(0, 2), (2, 4), (4, 5)]:
        reader.opened.clear()
        path = tmp_path / f"shard-{start}"
        original.slice(start, stop).convert(path, rate=20)
        assert set(reader.opened) == set(range(start, stop))
        parts.append(RobotDataset.open(path))
    joined = RobotDataset.concat(parts)
    assert joined.reader.ids == [f"ep{e}" for e in range(len(original))]
    np.testing.assert_array_equal(joined.stream_lengths("head"), reader.lengths)
    assert [r["task"] for r in joined.reader.episode_metadata()] == [f"task {e}" for e in range(len(original))]
    for e in range(len(original)):
        expected, actual = original[e], joined[e]
        assert actual.id == expected.id
        for name in expected.streams:
            np.testing.assert_array_equal(actual[name].read_many([0, -1]), expected[name].read_many([0, -1]))
    np.testing.assert_array_equal(joined.flat("state")[:], original.flat("state")[:])


def test_resized_lerobot_range_conversion_preserves_content_and_identity(tmp_path, monkeypatch):
    from epishelf import resize
    from epishelf.layers import episode_fingerprint
    from epishelf.lerobot import LeRobotReader

    root = lerobot_v3(tmp_path / "lerobot", lengths=(3, 2, 4, 3), rate=10)
    dataset = RobotDataset.open(root)
    resized = dataset.with_streams(cam=resize("cam", (4, 6)))
    expected = [np.stack(dataset[e]["cam"].read_many(range(n), size=(4, 6))) for e, n in [(1, 2), (2, 4)]]
    metadata = dataset.reader.episode_metadata()[1:3]
    opened = []
    original_getitem = LeRobotReader.__getitem__

    def guarded(self, e):
        assert e in (1, 2), f"opened excluded LeRobot episode {e}"
        opened.append(e)
        return original_getitem(self, e)

    monkeypatch.setattr(LeRobotReader, "__getitem__", guarded)
    selected = resized.slice(1, 3)
    joined = RobotDataset.concat([selected, RobotDataset([Episode("unrelated", {})], spec={})])
    # Fingerprints may read the addressed episode, and resize must retain the base digest.
    for local, parent in enumerate((1, 2)):
        assert episode_fingerprint(selected, local) == episode_fingerprint(dataset, parent)
        assert episode_fingerprint(joined, local) == episode_fingerprint(dataset, parent)
    output = tmp_path / "resized"
    receipt = selected.convert(output, streams=["cam", "index"], encoding="mkv/ffv1:gop=1")
    assert receipt["verification"]["result"] == "equal" and set(opened) == {1, 2}
    converted = RobotDataset.open(output, layers=())
    assert converted.reader.ids == ["1", "2"]
    rows = converted.reader.episode_metadata()
    for local, parent in enumerate((1, 2)):
        episode = converted[local]
        assert episode["cam"].spec.shape == (4, 6, 3)
        np.testing.assert_array_equal(np.stack(episode["cam"][:]), expected[local])
        np.testing.assert_array_equal(episode["index"][:], dataset[parent]["index"][:])
        for key, value in metadata[local].items():
            actual = rows[local][key]
            assert (json.loads(actual) if isinstance(value, list) else actual) == value


@pytest.mark.parametrize("spec", ["mp4/h264:crf=18:gop=2", "mkv/ffv1", "copy"])
def test_videos_carry_a_frame_map_that_reads_the_same_frames(tmp_path, spec):
    import pyarrow as pa

    if spec == "copy":
        dataset = RobotDataset.open(lerobot_v3(tmp_path / "lerobot", lengths=(4, 3), rate=10))
        name, out = "cam", tmp_path / "copied"
        dataset.convert(out, streams=[name], encoding="copy")
    else:
        reader = _Reader()
        reader.size = (H + 1, W + 1)  # even, for 4:2:0
        dataset = RobotDataset(reader, spec={"backend": "fixture", "path": str(tmp_path / "source")})
        name, out = "head", tmp_path / "converted"
        dataset.convert(out, rate=20, streams=[name], encoding=spec)
    mapping = json.loads((out / "mapping.json").read_text())
    assert mapping["streams"][name]["frame_map"] == f"framemap.{name}"
    maps = pa.ipc.open_stream(str(out / "episodes.arrow")).read_all().column(f"framemap.{name}").to_pylist()
    from epishelf.media import encode

    _, _, durations, keys = encode.unpack_frame_map(maps[0])
    assert keys[0] and (durations > 0).all() and len(maps[0]) < 300  # compressed differences, not one entry per frame
    mapped = RobotDataset.open(out, backend="brcd", mapping=out / "mapping.json")
    del mapping["streams"][name]["frame_map"]  # the same dataset read by timestamp seeking
    (out / "unmapped.json").write_text(json.dumps(mapping))
    timed = RobotDataset.open(out, backend="brcd", mapping=out / "unmapped.json")
    for e in range(len(mapped)):
        n = len(mapped[e][name])
        for order in (range(n), [n - 1, 0, n // 2, n - 1]):  # in order, and out of order with a repeat
            np.testing.assert_array_equal(
                np.stack(mapped[e][name].read_many(list(order))), np.stack(timed[e][name].read_many(list(order)))
            )


def test_frame_maps_follow_presentation_order(tmp_path):
    import av

    from epishelf.media import encode

    path = tmp_path / "b.mp4"
    with av.open(str(path), "w") as container:  # B-frames: decode order differs from presentation order
        stream = container.add_stream("libx264", rate=10, options={"x264-params": "bframes=2:b-adapt=0:scenecut=0"})
        stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
        for i in range(8):
            pixels = np.random.default_rng(i).integers(0, 256, (16, 16, 3), dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(path)) as container:
        decode_order = [p.pts for p in container.demux(container.streams.video[0]) if p.size]
    assert decode_order != sorted(decode_order)  # the fixture really reorders
    _, pts, _, keys = encode.unpack_frame_map(encode.frame_map(path))
    assert pts.tolist() == sorted(pts.tolist()) and len(set(pts.tolist())) == 8 and keys[0]


def _write(path, rates_pts, *, bf=0, codec="libx264", tracks=1, default=0):
    import av

    with av.open(str(path), "w") as container:
        streams = []
        for t in range(tracks):
            options = {"x264-params": f"bframes={bf}:b-adapt=0:scenecut=0:keyint=8"} if codec == "libx264" else {}
            stream = container.add_stream(codec, rate=10, options=options)
            stream.width, stream.height = 16 + 16 * t, 16
            stream.pix_fmt = "yuv420p" if codec == "libx264" else "yuv444p"
            stream.time_base = Fraction(1, 1000)
            streams.append(stream)
        if tracks > 1:
            streams[default].disposition = av.stream.Disposition.default
        for i, pts in enumerate(rates_pts):
            for t, stream in enumerate(streams):
                pixels = np.random.default_rng(i).integers(0, 256, (16, 16 + 16 * t, 3), dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")  # noise: x264 then uses its B-frames
                frame.pts, frame.time_base = pts * (t + 1), Fraction(1, 1000)  # each track its own times
                for packet in stream.encode(frame):
                    container.mux(packet)
        for stream in streams:
            for packet in stream.encode():
                container.mux(packet)


def test_frame_maps_use_presentation_gaps_and_the_selected_stream(tmp_path):
    import av

    from epishelf.media import VideoReader, encode

    vfr = tmp_path / "vfr.mp4"
    _write(vfr, [0, 100, 400, 600, 700, 800, 900, 1000], bf=2)  # reordered and irregular
    with av.open(str(vfr)) as container:
        decode_order = [p.pts for p in container.demux(container.streams.video[0]) if p.size]
    assert decode_order != sorted(decode_order)  # the fixture really reorders
    (num, den), pts, durations, _ = encode.unpack_frame_map(encode.frame_map(vfr))  # the muxer's own time base
    ms = [round(1000 * int(p) * num / den) for p in pts]
    gaps = [round(1000 * int(d) * num / den) for d in durations[:-1]]
    assert ms == [0, 100, 400, 600, 700, 800, 900, 1000] and gaps == [100, 300, 200, 100, 100, 100, 100]
    reader = VideoReader()
    times = [0.0, 0.1, 0.4, 0.6, 0.7, 0.35, 0.65]
    plain, plain_pts = reader.frames_played_at(vfr, times, with_pts=True)
    mapped, mapped_pts = reader.frames_played_at(vfr, times, with_pts=True, frame_map=encode.frame_map(vfr))
    assert plain_pts == mapped_pts
    np.testing.assert_array_equal(np.stack(plain), np.stack(mapped))
    two = tmp_path / "two.mp4"
    _write(two, [0, 100, 200], tracks=2, default=1)
    with av.open(str(two)) as container:
        best = container.streams.best("video")
        num, den = best.time_base.numerator, best.time_base.denominator
        want = sorted(p.pts for p in container.demux(best) if p.pts is not None and p.size)
        chosen = best.index
    assert chosen == 1  # not the first track: the map must follow the decoder's choice
    base, pts, _, _ = encode.unpack_frame_map(encode.frame_map(two))
    assert base == [num, den] and pts.tolist() == want
    np.testing.assert_array_equal(
        np.stack(reader.frames_played_at(two, [0.1], frame_map=encode.frame_map(two))),
        np.stack(reader.frames_played_at(two, [0.1])),
    )
    reader.close()


def test_videos_without_a_trustworthy_map_get_none(tmp_path):
    from epishelf.media import VideoReader, encode

    ts = tmp_path / "v.ts"  # MPEG-TS: no per-frame index; reads seek by timestamp
    _write(ts, [0, 100, 200, 300])
    assert encode.frame_map(ts) is None
    np.testing.assert_array_equal(VideoReader().frames_played_at(ts, [0.15])[0].shape, (16, 16, 3))


def test_episodes_sharing_a_video_store_only_their_span():
    from epishelf.media import encode

    full = encode._pack([1, 10], np.arange(20), 1, np.arange(0, 20, 4))
    _, pts, durations, keys = encode.unpack_frame_map(encode.episode_map(full, [0.6, 0.9, 1.1]))
    assert pts.tolist() == list(range(4, 12))  # from the key frame before 0.6 s through 1.1 s
    assert durations.tolist() == [1] * 8 and np.flatnonzero(keys).tolist() == [0, 4]
    assert encode.episode_map(full, []) is None  # an empty episode reads nothing


def test_frame_maps_round_trip_and_feed_both_decoder_forms():
    from epishelf.media import encode

    pts = np.array([0, 10, 20, 30, 45, 60, 75, 200])
    keys = np.array([0, 3, 7])
    stored = encode._pack([1, 30], pts, 25, keys)
    base, got, durations, flags = encode.unpack_frame_map(stored)
    assert base == [1, 30] and got.tolist() == pts.tolist() and np.flatnonzero(flags).tolist() == keys.tolist()
    assert durations.tolist() == [10, 10, 10, 15, 15, 15, 125, 25]
    arrays = encode.decoder_mappings(stored, arrays=True)
    frames = json.loads(encode.decoder_mappings(stored, arrays=False))["frames"]
    assert [f["pts"] for f in frames] == arrays["pts"].tolist() and [
        f["duration"] for f in frames
    ] == durations.tolist()


def test_matroska_millisecond_rounding_stays_compact():
    from epishelf.media import encode

    n = 108_000  # one hour at 30 fps, PTS rounded to milliseconds: 33/33/34 ms gaps
    pts = np.round(np.arange(n) * 1000 / 30).astype(np.int64)
    stored = encode._pack([1, 1000], pts, 33, np.arange(0, n, 2))
    assert len(stored) < 8000  # about 3.7 KB for the hour (one entry per frame would be about 5 MB)
    _, got, durations, keys = encode.unpack_frame_map(stored)
    assert got.tolist() == pts.tolist() and int(durations[-1]) == 33 and keys[::2].all() and not keys[1::2].any()


@pytest.mark.parametrize(
    "bad",
    [
        {"time_base": [1, 30], "last_duration": 10**30},
        {"time_base": [], "last_duration": 1},
        {"time_base": [1, 30], "last_duration": 1, "keys": [-1]},
        {"time_base": [10**350, 30], "last_duration": 1},
        {"time_base": [1, 30], "last_duration": 1, "keys": []},
        {"time_base": [1, 30], "last_duration": 1, "pts": [0, 1, 1, 2]},
    ],
)
def test_malformed_frame_maps_raise_data_errors(bad):
    from epishelf.media import encode

    good = json.loads(encode._pack([1, 30], np.arange(4), 1, np.array([0, 2])))
    data = good | {k: v for k, v in bad.items() if k not in ("keys", "pts")}
    if "keys" in bad:
        data["keys"] = encode._deltas(np.array(bad["keys"], np.int64))
    if "pts" in bad:
        data["pts"] = encode._deltas(np.array(bad["pts"]))
    data.pop("pts_raw", None)
    with pytest.raises(DataError, match="malformed frame map"):
        encode.unpack_frame_map(json.dumps(data))

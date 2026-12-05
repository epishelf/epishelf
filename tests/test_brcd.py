import json
import pickle
from fractions import Fraction
from io import BytesIO

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from blobpack import PackWriter
from builders import lerobot_v3

from epishelf import DataError, RobotDataset
from epishelf.brcd import BRCDReader
from epishelf.lerobot import LeRobotReader


def _video(frames, rate):
    buffer = BytesIO()
    with av.open(buffer, "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
        for i in range(frames):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), 20 + i * 40, np.uint8), format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, rate)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


def _arrow(path, table):
    """An Arrow IPC stream, as Hugging Face Datasets writes `.arrow` files."""
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table, max_chunksize=3)  # several record batches


STEP_MAPPING = {
    "schema": "epishelf/brcd-mapping@1",
    "episodes": {"table": "episodes.arrow", "id": "uuid"},
    "steps": {"table": "ticks.arrow", "start": "start", "length": "frames"},
    "rate": 10.0,
    "streams": {
        "head": {"kind": "image", "ref": "video"},
        "hand": {"kind": "state", "column": "hand", "dtype": "float32", "shape": [2, 3], "units": "m"},
        "valid": {"kind": "source", "column": "valid", "dtype": "bool"},
    },
    "provenance": {"source": "synthetic"},
}


@pytest.fixture
def per_step(tmp_path):
    lengths = {"a": 4, "b": 3}
    with PackWriter(tmp_path / "media") as writer:
        refs = {e: writer.add(f"{e}.mp4", _video(n, 10)) for e, n in lengths.items()}
    starts = np.cumsum([0, *lengths.values()])[:-1]
    _arrow(
        tmp_path / "episodes.arrow",
        pa.table(
            {
                "uuid": list(lengths),
                "start": pa.array(starts, pa.int64()),
                "frames": pa.array(list(lengths.values()), pa.int64()),
                "video": [refs[e] for e in lengths],
                "task": ["pick", "place"],
            }
        ),
    )
    total = sum(lengths.values())
    hand = np.arange(total * 6, dtype=np.float32)
    _arrow(
        tmp_path / "ticks.arrow",
        pa.table(
            {
                "episode": pa.array(np.repeat([0, 1], list(lengths.values())), pa.int32()),
                "hand": pa.FixedSizeListArray.from_arrays(pa.array(hand), 6),
                "valid": pa.array(np.arange(total) % 2 == 0),
            }
        ),
    )
    (tmp_path / "mapping.json").write_text(json.dumps(STEP_MAPPING))  # any location; here beside the data
    return tmp_path


def test_per_step_streams_video_and_views(per_step):
    dataset = RobotDataset.open(per_step)  # a BRCD directory with its mapping.json beside the data
    assert dataset.spec["backend"] == "brcd" and len(dataset) == 2
    assert dataset.spec["derived_from"] is None  # no conversion receipt
    b = dataset[1]
    assert b.id == "b" and len(b["hand"]) == 3 and len(b["head"]) == 3
    np.testing.assert_array_equal(b["hand"][0], np.arange(24, 30, dtype=np.float32).reshape(2, 3))
    assert b["hand"][0].dtype == np.float32 and b["hand"].spec.units == "m"
    assert [bool(v) for v in b["valid"].read_many([0, 1, 2])] == [True, False, True]  # steps 4-6
    brightness = [frame.mean() for frame in b["head"].read_many([2, 0, 1])]
    assert brightness == pytest.approx([100, 20, 60], abs=4)
    assert b["head"][1].shape == (32, 32, 3) and b["head"][1].dtype == np.uint8
    np.testing.assert_array_equal(b["hand"].time_index.ns, [0, 100_000_000, 200_000_000])
    assert b["head"].spec.clock == b["hand"].spec.clock == "episode/frame"
    assert b.metadata["field_inventory"]["steps.episode"]["stream"] is None
    assert b.metadata["provenance"] == {"source": "synthetic"}

    view = dataset.view(anchor="hand", offsets={"hand": [0, 1], "head": [1]})
    assert len(view) == 3 + 2
    sample = view[4]
    assert sample.episode_id == "b" and sample.values["head"][0].mean() == pytest.approx(100, abs=4)

    metadata = dataset.collection(source="synthetic", revision="1").metadata()
    assert metadata.column("task").to_pylist() == ["pick", "place"]
    assert metadata.column("length").to_pylist() == [4, 3]
    assert isinstance(b["hand"].read_many([0, 2]), np.ndarray)  # fixed shape: one array, no object per row
    assert "start" not in metadata.column_names


def test_selection_pickling_and_directory_tables(per_step):
    reader = BRCDReader(per_step, mapping=STEP_MAPPING, episodes=["b"])
    assert len(reader) == 1 and reader[0].id == "b"
    clone = pickle.loads(pickle.dumps(reader))
    assert clone[0]["head"][2].mean() == pytest.approx(100, abs=4)
    with pytest.raises(DataError, match="Unknown episode"):
        BRCDReader(per_step, mapping=STEP_MAPPING, episodes=["z"])

    shards = per_step / "ticks"
    shards.mkdir()
    (per_step / "ticks.arrow").rename(shards / "data-00000-of-00001.arrow")  # a save_to_disk directory
    mapping = {**STEP_MAPPING, "steps": {**STEP_MAPPING["steps"], "table": "ticks"}}
    assert BRCDReader(per_step, mapping=mapping)[0]["hand"][3][1, 2] == 23


@pytest.mark.parametrize(
    "change, message",
    [
        ({"schema": "other"}, "schema"),
        ({"surprise": 1}, "Unknown mapping"),
        ({"streams": {"x": {"kind": "state"}}}, "needs column"),
        ({"streams": {"x": {"kind": "pose", "column": "hand"}}}, "kind"),
        ({"streams": {"x": {"kind": "state", "column": "absent"}}}, "absent column"),
        ({"streams": {"x": {"kind": "state", "column": "hand", "rate": 5}}}, "per-episode"),
        ({"streams": {"x": {"kind": "image", "ref": "video", "length": 5}}}, "per-episode"),
        ({"streams": {"x": {"kind": "state", "column": "hand", "table": "episodes"}}}, "unknown fields"),
        ({"rate": None}, "rate"),
        ({"episodes": {"table": "../outside.arrow", "id": "uuid"}}, "escapes"),
    ],
)
def test_mapping_errors(per_step, change, message):
    with pytest.raises(DataError, match=message):
        BRCDReader(per_step, mapping={**STEP_MAPPING, **change})


def test_references_stay_inside_the_dataset(per_step):
    table = pa.ipc.open_stream(pa.OSFile(str(per_step / "episodes.arrow"))).read_all()  # a copy: rewritten below
    table = table.set_column(3, "video", pa.array(["zip://a.mp4::../media/pack-0000.zip", "../b.mp4"]))
    _arrow(per_step / "episodes.arrow", table)
    reader = BRCDReader(per_step, mapping=STEP_MAPPING)
    for i in range(2):
        with pytest.raises(DataError, match="escapes"):
            reader[i]


def test_per_episode_layout(tmp_path):
    """Streams nested in the recording row, video listed per camera."""
    with PackWriter(tmp_path / "media") as writer:
        ref = writer.add("r0/cam_head.mp4", _video(5, 10))
    proprio = pa.struct([("rate", pa.float64()), ("values", pa.list_(pa.list_(pa.float32())))])
    cameras = pa.list_(pa.struct([("id", pa.string()), ("fps", pa.float64()), ("ref", pa.string())]))
    pq.write_table(
        pa.table(
            {
                "id": ["r0"],
                "embodiment": ["arm"],
                "proprio": pa.array([{"rate": 20.0, "values": [[i, -i] for i in range(10)]}], proprio),
                "cameras": pa.array([[{"id": "head", "fps": 10.0, "ref": ref}]], cameras),
            }
        ),
        tmp_path / "recordings.parquet",
    )
    mapping = {
        "schema": "epishelf/brcd-mapping@1",
        "episodes": {"table": "recordings.parquet", "id": "id"},
        "streams": {
            "proprio": {"kind": "state", "column": "proprio", "values": "values", "rate": "rate", "dtype": "float32"},
            "head": {"kind": "image", "column": "cameras", "item": {"id": "head"}, "ref": "ref", "rate": "fps"},
        },
    }
    dataset = RobotDataset.open(tmp_path, backend="brcd", mapping=mapping)
    episode = dataset[0]
    np.testing.assert_array_equal(episode["proprio"][3], [3, -3])
    assert len(episode["proprio"]) == 10 and len(episode["head"]) == 5  # the camera's length from its header
    assert episode["proprio"].spec.clock == "episode/20.0hz" and episode["head"].spec.clock == "episode/10.0hz"
    assert episode["proprio"].time_index.ns[3] == 150_000_000 and episode["head"].time_index.ns[1] == 100_000_000
    assert episode["head"][4].mean() == pytest.approx(180, abs=4)
    assert dataset.collection(source="spec", revision="1").metadata().column("embodiment").to_pylist() == ["arm"]
    with pytest.raises(DataError, match="0 items"):
        BRCDReader(
            tmp_path,
            mapping={**mapping, "streams": {"x": {**mapping["streams"]["head"], "item": {"id": "no"}}}},
        )[0]


def test_rows_keep_their_own_values(tmp_path):
    """A variable-length row that does not match the declared shape fails; values never move between rows."""
    _arrow(tmp_path / "episodes.arrow", pa.table({"uuid": ["a"], "start": [0], "frames": [2]}))
    _arrow(tmp_path / "ticks.arrow", pa.table({"x": pa.array([[1.0], [2.0, 3.0, 4.0]], pa.list_(pa.float32()))}))
    mapping = {
        "schema": "epishelf/brcd-mapping@1",
        "episodes": {"table": "episodes.arrow", "id": "uuid"},
        "steps": {"table": "ticks.arrow", "start": "start", "length": "frames"},
        "streams": {"x": {"kind": "state", "column": "x", "shape": [2]}},
    }
    episode = BRCDReader(tmp_path, mapping=mapping)[0]
    with pytest.raises(DataError, match="holds 1 values"):
        episode["x"].read_many([0, 1])
    with pytest.raises(DataError, match="holds 3 values"):
        episode["x"][1]
    assert episode["x"].read_many([]).shape == (0, 2)  # an empty request, as padded views make, keeps its shape
    assert RobotDataset.open(tmp_path, backend="brcd", mapping=mapping).collection(
        source="s", revision="1"
    ).metadata().column("id").to_pylist() == ["a"]  # no undeclared columns: IDs only


@pytest.mark.parametrize("pack_dir", ["", "blobs/media"])
def test_shards_at_the_root_or_nested(tmp_path, pack_dir):
    with PackWriter(tmp_path / pack_dir if pack_dir else tmp_path, ref_base=pack_dir) as writer:
        ref = writer.add("a.mp4", _video(3, 10))
    assert ref == f"zip://a.mp4::{pack_dir or '.'}/pack-0000.zip"  # blobpack writes ./ for a root-level shard
    _arrow(tmp_path / "episodes.arrow", pa.table({"uuid": ["a"], "start": [0], "frames": [3], "video": [ref]}))
    _arrow(tmp_path / "ticks.arrow", pa.table({"x": [1, 2, 3]}))
    mapping = {**STEP_MAPPING, "streams": {"head": {"kind": "image", "ref": "video"}}}
    assert BRCDReader(tmp_path, mapping=mapping)[0]["head"][2].mean() == pytest.approx(100, abs=4)


def test_idle_packs_stay_bounded(tmp_path):
    from epishelf.media import BlobMedia, VideoReader

    with PackWriter(tmp_path / "media", max_blob_count=1) as writer:  # one blob per shard
        refs = [writer.add(f"{i}.mp4", _video(2, 10)) for i in range(4)]
    assert len({ref.split("::")[1] for ref in refs}) == 4
    reader = VideoReader(max_decoders=2, max_shards=2)
    for ref in refs:
        reader.frames_played_at(BlobMedia(str(tmp_path / "media"), ref), [0.05])[0]
    pinned = {shard for _, _, shard in reader._decoders.values()}
    assert len(reader._decoders) == 2
    assert len(set(reader._shards.shards) - pinned) <= 2
    assert pinned <= set(reader._shards.shards)
    reader.close()


def test_undeclared_columns_are_tracked_per_table(per_step):
    table = pa.ipc.open_stream(pa.OSFile(str(per_step / "episodes.arrow"))).read_all()
    _arrow(per_step / "episodes.arrow", table.append_column("hand", pa.array(["left", "right"])))
    dataset = RobotDataset.open(per_step, backend="brcd", mapping=STEP_MAPPING)
    assert dataset.collection(source="s", revision="1").metadata().column("hand").to_pylist() == ["left", "right"]
    assert dataset[0].metadata["field_inventory"]["episodes.hand"]["stream"] is None  # a step stream is also "hand"


def test_close_rates_get_distinct_clocks(tmp_path):
    rows = {"id": ["r"], "a": [{"rate": 29.97, "values": [1.0, 2.0]}], "b": [{"rate": 30000 / 1001, "values": [1.0]}]}
    pq.write_table(pa.table(rows), tmp_path / "recordings.parquet")
    stream = {"kind": "state", "values": "values", "rate": "rate"}
    mapping = {
        "schema": "epishelf/brcd-mapping@1",
        "episodes": {"table": "recordings.parquet", "id": "id"},
        "streams": {"a": {**stream, "column": "a"}, "b": {**stream, "column": "b"}},
    }
    episode = BRCDReader(tmp_path, mapping=mapping)[0]
    assert episode["a"].spec.clock != episode["b"].spec.clock


def test_per_episode_fingerprint_ignores_resized_reads(tmp_path):
    """Annotation layers match the episode as stored however its videos are read."""
    from epishelf import resize
    from epishelf.layers import episode_fingerprint

    with PackWriter(tmp_path / "media") as writer:
        ref = writer.add("r0/head.mp4", _video(5, 10))
    cameras = pa.list_(pa.struct([("id", pa.string()), ("ref", pa.string())]))
    pq.write_table(
        pa.table({"id": ["r0"], "cameras": pa.array([[{"id": "head", "ref": ref}]], cameras)}), tmp_path / "r.parquet"
    )
    mapping = {
        "schema": "epishelf/brcd-mapping@1",
        "episodes": {"table": "r.parquet", "id": "id"},
        "rate": 10.0,
        "streams": {"head": {"kind": "image", "column": "cameras", "item": {"id": "head"}, "ref": "ref"}},
    }
    plain = RobotDataset.open(tmp_path, backend="brcd", mapping=mapping)
    for streams in ({"small": resize("head", (16, 16))}, {"head": resize("head", (16, 16))}):
        derived = plain.with_streams(streams)
        assert episode_fingerprint(derived, 0) == episode_fingerprint(plain, 0)
        assert derived[0][next(iter(streams))][0].shape == (16, 16, 3)


def test_per_episode_values_keep_arrow_types_and_rateless_clocks(tmp_path):
    big = 2**63 + 5
    table = pa.table(
        {
            "id": ["r"],
            "f": pa.array([[1.5, 2.5]], pa.list_(pa.float32())),
            "u": pa.array([[big, 1]], pa.list_(pa.uint64())),
        }
    )
    pq.write_table(table, tmp_path / "recordings.parquet")
    mapping = {
        "schema": "epishelf/brcd-mapping@1",
        "episodes": {"table": "recordings.parquet", "id": "id"},
        "streams": {"f": {"kind": "state", "column": "f"}, "u": {"kind": "source", "column": "u", "dtype": "uint64"}},
    }
    episode = BRCDReader(tmp_path, mapping=mapping)[0]
    assert episode["f"][0].dtype == np.float32 and int(episode["u"][0]) == big
    assert episode["f"].spec.clock != episode["u"].spec.clock  # no rate declared: no shared clock


def test_a_symlinked_shard_cannot_leave_the_root(tmp_path):
    outside = tmp_path / "outside"
    with PackWriter(outside / "media") as writer:
        ref = writer.add("a.mp4", _video(2, 10))
    root = tmp_path / "root"
    (root / "media").mkdir(parents=True)
    (root / "media" / "pack-0000.zip").symlink_to(outside / "media" / "pack-0000.zip")
    _arrow(root / "episodes.arrow", pa.table({"uuid": ["a"], "start": [0], "frames": [2], "video": [ref]}))
    _arrow(root / "ticks.arrow", pa.table({"x": [1, 2]}))
    mapping = {**STEP_MAPPING, "streams": {"head": {"kind": "image", "ref": "video"}}}
    with pytest.raises(DataError, match="escapes"):
        BRCDReader(root, mapping=mapping)[0]


@pytest.mark.parametrize("column", [pa.array([True, None]), pa.array([[1.0], None]), pa.array([[1.0], [None]])])
def test_nulls_are_rejected(tmp_path, column):
    _arrow(tmp_path / "episodes.arrow", pa.table({"uuid": ["a"], "start": [0], "frames": [2]}))
    _arrow(tmp_path / "ticks.arrow", pa.table({"x": column}))
    mapping = {
        "schema": "epishelf/brcd-mapping@1",
        "episodes": {"table": "episodes.arrow", "id": "uuid"},
        "steps": {"table": "ticks.arrow", "start": "start", "length": "frames"},
        "streams": {"x": {"kind": "source", "column": "x"}},
    }
    with pytest.raises(DataError, match="null"):
        BRCDReader(tmp_path, mapping=mapping)[0]["x"].read_many([0, 1])


def test_directory_table_shards_stay_inside(per_step, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "data-00000-of-00001.arrow"
    (per_step / "ticks.arrow").rename(outside)
    (per_step / "ticks").mkdir()
    (per_step / "ticks" / outside.name).symlink_to(outside)
    mapping = {**STEP_MAPPING, "steps": {**STEP_MAPPING["steps"], "table": "ticks"}}
    with pytest.raises(DataError, match="escapes"):
        BRCDReader(per_step, mapping=mapping)


def test_null_sample_list_and_symlinked_shard_inside(tmp_path):
    with PackWriter(tmp_path / "storage") as writer:
        stored = writer.add("a.mp4", _video(2, 10))
    (tmp_path / "media").mkdir()
    (tmp_path / "media" / "pack-0000.zip").symlink_to(tmp_path / "storage" / "pack-0000.zip")
    ref = stored.replace("storage/", "media/")
    cameras = pa.list_(pa.struct([("id", pa.string()), ("ref", pa.string())]))
    pq.write_table(
        pa.table(
            {
                "id": ["r", "s"],
                "x": pa.array([[1.0], None], pa.list_(pa.float64())),
                "cameras": pa.array([[{"id": "head", "ref": ref}]] * 2, cameras),
            }
        ),
        tmp_path / "recordings.parquet",
    )
    mapping = {
        "schema": "epishelf/brcd-mapping@1",
        "episodes": {"table": "recordings.parquet", "id": "id"},
        "streams": {"x": {"kind": "state", "column": "x"}},
    }
    reader = BRCDReader(tmp_path, mapping=mapping)
    assert len(reader[0]["x"]) == 1
    with pytest.raises(DataError, match="null sample list"):
        reader[1]
    head = {"kind": "image", "column": "cameras", "item": {"id": "head"}, "ref": "ref", "rate": 10.0}
    episode = BRCDReader(tmp_path, mapping={**mapping, "streams": {"head": head}})[0]
    assert episode["head"][1].mean() == pytest.approx(60, abs=4)  # read through the in-root symlink


def test_dtype_and_shape_default_to_the_arrow_type(per_step):
    """Unmapped dtype and shape come from the column: a fixed-size list fixes the shape, its values the dtype."""
    mapping = {**STEP_MAPPING, "streams": {"hand": {"kind": "state", "column": "hand"}}}
    hand = BRCDReader(per_step, mapping=mapping)[0]["hand"]
    assert (hand.spec.dtype, hand.spec.shape) == ("float32", (6,))
    assert hand[1].dtype == np.float32 and hand[1].shape == (6,)


def test_ragged_samples_read_alike_alone_and_batched(tmp_path):
    column = pa.array([[1.0], [2.0, 3.0], [4.0, 5.0, 6.0]], pa.list_(pa.float32()))
    _arrow(tmp_path / "episodes.arrow", pa.table({"uuid": ["a"], "start": [0], "frames": [3]}))
    _arrow(tmp_path / "ticks.arrow", pa.table({"x": column}))
    mapping = {
        "schema": "epishelf/brcd-mapping@1",
        "episodes": {"table": "episodes.arrow", "id": "uuid"},
        "steps": {"table": "ticks.arrow", "start": "start", "length": "frames"},
        "streams": {"x": {"kind": "source", "column": "x"}},
    }
    x = BRCDReader(tmp_path, mapping=mapping)[0]["x"]
    batched = x.read_many([2, 0, 1])
    for i, value in zip([2, 0, 1], batched):
        np.testing.assert_array_equal(value, x[i])
    assert [len(v) for v in batched] == [3, 1, 2] and batched[0].dtype == np.float32


def test_step_reads_across_record_batches_keep_order(per_step):
    """ticks.arrow is written in batches of three rows: a request spanning them returns rows in request order."""
    hand = BRCDReader(per_step, mapping=STEP_MAPPING)[0]["hand"]
    order = [3, 0, 2, 0, 1]
    for i, value in zip(order, hand.read_many(order)):
        np.testing.assert_array_equal(value, np.arange(i * 6, i * 6 + 6, dtype=np.float32).reshape(2, 3))


def test_index_checks_hold_for_arrays_and_ranges(per_step):
    hand = BRCDReader(per_step, mapping=STEP_MAPPING)[0]["hand"]
    np.testing.assert_array_equal(hand.read_many(np.array([-1, 0])), hand.read_many([3, 0]))
    assert len(hand.read_many(range(4))) == 4
    for bad in (np.array([0, 4]), range(5), [0, 4], np.array([2**64 - 1], np.uint64)):
        with pytest.raises(IndexError):
            hand.read_many(bad)
    with pytest.raises(TypeError):
        hand.read_many([0.5])


def test_flat_views_read_across_episodes(per_step):
    dataset = RobotDataset.open(per_step, backend="brcd", mapping=STEP_MAPPING, episodes=["b", "a"])
    np.testing.assert_array_equal(dataset.stream_lengths("hand"), [3, 4])
    assert dataset.reader.stream_lengths("absent") is None  # not in the mapping: the reader cannot tell
    hand = dataset.flat("hand")
    assert hand._fast.offset is None and len(hand) == 7  # b's rows follow a's in the table: no single run
    np.testing.assert_array_equal(hand.bounds, [0, 3, 7])
    rows = [4, 5, 6, 0, 1, 2, 3]  # table rows of b's then a's steps
    np.testing.assert_array_equal(hand[:], np.arange(42, dtype=np.float32).reshape(7, 2, 3)[rows])
    window = hand[np.array([[2, 3], [6, -1]])]  # crossing a boundary is the caller's choice: bounds say where
    assert window.shape == (2, 2, 2, 3) and window[1, 0, 0, 0] == 18
    assert hand[np.array([], np.int64)].shape == (0, 2, 3)
    assert isinstance(hand[0], np.ndarray) and hand[0].shape == (2, 3)
    with pytest.raises(IndexError):
        hand[7]

    head = dataset.flat("head")
    assert head._fast is None
    frames = head[np.array([3, 0, 6])]  # a[0], b[0], a[3]
    assert frames.shape == (3, 32, 32, 3)
    assert [f.mean() for f in frames] == pytest.approx([20, 20, 140], abs=4)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(hand))[[1, 4]], hand[[1, 4]])
    assert hand.shape == (7, 2, 3)
    whole = RobotDataset.open(per_step, backend="brcd", mapping=STEP_MAPPING).flat("hand")
    assert whole._fast.offset == 0  # episodes in table order: a slice is one table slice
    np.testing.assert_array_equal(whole[:], np.arange(42, dtype=np.float32).reshape(7, 2, 3))
    np.testing.assert_array_equal(whole[2:5], whole[[2, 3, 4]])
    assert whole[5:5].shape == (0, 2, 3)
    valid = RobotDataset.open(per_step, backend="brcd", mapping=STEP_MAPPING).flat("valid")
    assert valid[np.array(2)].shape == () and bool(valid[np.array(2)])  # scalar stream, 0-d index


def test_shards_stay_open_beyond_the_decoder_bound(tmp_path):
    """Reopening a shard parses its member index again: shards have their own, wider bound than decoders."""
    from epishelf.media import BlobMedia, VideoReader

    with PackWriter(tmp_path / "media", max_blob_count=1) as writer:
        refs = [writer.add(f"{i}.mp4", _video(2, 10)) for i in range(4)]
    reader = VideoReader(max_decoders=1)
    for ref in refs:
        reader.frames_played_at(BlobMedia(str(tmp_path / "media"), ref), [0.05])[0]
    assert len(reader._decoders) == 1 and len(reader._shards.shards) == 4


def test_parquet_steps_read_only_requested_row_groups_and_columns(per_step, monkeypatch):
    with pa.memory_map(str(per_step / "ticks.arrow")) as handle:
        table = pa.ipc.open_stream(handle).read_all()
    pq.write_table(table, per_step / "ticks.parquet", row_group_size=3)
    calls = []
    original = pq.ParquetFile.read_row_group

    def read(file, group, columns=None, **kwargs):
        calls.append((group, columns))
        return original(file, group, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", read)
    mapping = {**STEP_MAPPING, "steps": {**STEP_MAPPING["steps"], "table": "ticks.parquet"}}
    dataset = RobotDataset.open(per_step, backend="brcd", mapping=mapping)
    assert calls == []
    rows = [6, 0, 4, 4]
    expected = np.arange(42, dtype=np.float32).reshape(7, 2, 3)
    np.testing.assert_array_equal(dataset.flat("hand")[rows], expected[rows])
    assert calls == [(0, ["hand"]), (1, ["hand"]), (2, ["hand"])]
    calls.clear()
    np.testing.assert_array_equal(dataset.flat("hand")[1:5], expected[1:5])
    assert calls == []  # row-group columns remain cached
    restored = pickle.loads(pickle.dumps(dataset))
    np.testing.assert_array_equal(restored.flat("hand")[rows], expected[rows])
    assert calls == [(0, ["hand"]), (1, ["hand"]), (2, ["hand"])]


def test_parquet_episode_payloads_stay_lazy_and_cache_is_byte_bounded(tmp_path, monkeypatch):
    from epishelf.columnar import ParquetTable

    path = tmp_path / "episodes.parquet"
    pq.write_table(pa.table({"id": ["a", "b"], "x": [[1, 2, 3], [4, 5, 6]]}), path, row_group_size=1)
    calls = []
    original = pq.ParquetFile.read_row_group

    def read(file, group, columns=None, **kwargs):
        calls.append(columns)
        return original(file, group, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", read)
    reader = BRCDReader(
        tmp_path,
        mapping={
            "schema": "epishelf/brcd-mapping@1",
            "episodes": {"table": path.name, "id": "id"},
            "streams": {"x": {"kind": "state", "column": "x"}},
        },
    )
    assert calls == [["id"], ["id"]]
    np.testing.assert_array_equal(reader[1]["x"].read_many([2, 0]), [6, 4])
    assert calls[-1] == ["x"]
    table = ParquetTable(path, max_cache_bytes=1)
    assert table.column("x")[0].as_py() == [1, 2, 3]
    assert table.store.cache_bytes == 0 and not table.store.cache


def test_single_chunk_numeric_slice_keeps_arrow_buffer(per_step):
    reader = BRCDReader(per_step, mapping=STEP_MAPPING)
    native = reader.step_table.column("hand").chunk(0).values.to_numpy()
    values = reader._step_run("hand", 0, 2)
    np.testing.assert_array_equal(values, np.arange(12, dtype=np.float32).reshape(2, 2, 3))
    assert np.shares_memory(native, values)


@pytest.mark.parametrize("random_access", [False, True])
def test_random_access_reaches_the_video_reader_through_the_opener(per_step, monkeypatch, random_access):
    """RobotDataset.open(..., random_access=True): the BRCD reader's VideoReader advises the shard it reads
    POSIX_FADV_RANDOM once per descriptor; it keeps the flag when pickled and reads alike; the default advises
    nothing."""
    import os

    if not hasattr(os, "posix_fadvise"):
        pytest.skip("no posix_fadvise")
    advised = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, offset, n, advice: advised.append(advice))
    dataset = RobotDataset.open(per_step, **({"random_access": True} if random_access else {}))
    assert dataset.reader.video.random_access is random_access
    first = dataset[1]["head"].read_many([0, 2])
    assert dataset[0]["head"][3].mean() == pytest.approx(140, abs=4)  # Another decoder needs its own shard handle.
    dataset[1]["head"].read_many([0, 2])  # Reuses the first decoder and its descriptor.
    assert advised == ([os.POSIX_FADV_RANDOM] * 2 if random_access else [])
    copy = pickle.loads(pickle.dumps(dataset))
    assert copy.reader.video.random_access is random_access
    np.testing.assert_array_equal(np.stack(copy[1]["head"].read_many([0, 2])), np.stack(first))
    assert advised == ([os.POSIX_FADV_RANDOM] * 3 if random_access else [])


def test_capabilities_take_the_reader_contract_keywords(per_step, tmp_path):
    # Reader names the arguments `stream` and `index`; a keyword call works on every reader that overrides them.
    reader = RobotDataset.open(per_step).reader
    assert reader.stream_lengths(stream="hand").tolist() == [4, 3]
    assert reader.flat_reader(stream="hand", lengths=np.asarray([4, 3])) is not None
    assert reader.episode_fingerprint(index=1) == reader.episode_fingerprint(1)
    lerobot = LeRobotReader(lerobot_v3(tmp_path / "lerobot", lengths=(3,), rate=10))
    assert lerobot.episode_fingerprint(index=0) == lerobot.episode_fingerprint(0)


def test_a_null_per_episode_video_rate_is_a_data_error(tmp_path):
    with PackWriter(tmp_path / "media") as writer:
        ref = writer.add("r0/cam.mp4", _video(3, 10))
    cameras = pa.list_(pa.struct([("id", pa.string()), ("fps", pa.float64()), ("ref", pa.string())]))
    rows = {"id": ["r0"], "cameras": pa.array([[{"id": "head", "fps": None, "ref": ref}]], cameras)}
    pq.write_table(pa.table(rows), tmp_path / "recordings.parquet")
    head = {"kind": "image", "column": "cameras", "item": {"id": "head"}, "ref": "ref", "rate": "fps"}
    mapping = {
        "schema": "epishelf/brcd-mapping@1",
        "episodes": {"table": "recordings.parquet", "id": "id"},
        "streams": {"head": head},
    }
    with pytest.raises(DataError, match="rate is null"):
        BRCDReader(tmp_path, mapping=mapping)[0]


@pytest.mark.parametrize("column, values", [("frames", [4, None]), ("start", [0, None]), ("uuid", ["a", None])])
def test_null_episode_ids_and_step_counts_are_rejected(per_step, column, values):
    table = pa.ipc.open_stream(pa.OSFile(str(per_step / "episodes.arrow"))).read_all()  # a copy: rewritten below
    index = table.column_names.index(column)
    _arrow(
        per_step / "episodes.arrow", table.set_column(index, column, pa.array(values, table.schema.field(column).type))
    )
    if column == "uuid":
        with pytest.raises(DataError, match="null cells in uuid"):  # not an episode named "None"
            BRCDReader(per_step, mapping=STEP_MAPPING)
        return
    reader = BRCDReader(per_step, mapping=STEP_MAPPING)
    with pytest.raises(DataError, match="null step"):
        reader[1]
    with pytest.raises(DataError, match=f"null cells in {column}"):  # a null step count read as -2**63 steps
        reader.flat_reader("hand", [4, 3])
    if column == "frames":
        with pytest.raises(DataError, match="null cells in frames"):
            RobotDataset(reader, spec={}).stream_lengths("hand")


def test_maps_are_samples_not_sample_lists(tmp_path):
    maps = pa.array([[("a", 1)], [("b", 2), ("c", 3)]], pa.map_(pa.string(), pa.int32()))
    _arrow(tmp_path / "episodes.arrow", pa.table({"uuid": ["a"], "start": [0], "frames": [2]}))
    _arrow(tmp_path / "ticks.arrow", pa.table({"m": maps}))
    steps = {
        "schema": "epishelf/brcd-mapping@1",
        "episodes": {"table": "episodes.arrow", "id": "uuid"},
        "steps": {"table": "ticks.arrow", "start": "start", "length": "frames"},
        "streams": {"m": {"kind": "source", "column": "m"}},
    }
    assert BRCDReader(tmp_path, mapping=steps)[0]["m"].read_many([1])[0] == [("b", 2), ("c", 3)]  # one map per step
    _arrow(tmp_path / "per_episode.arrow", pa.table({"uuid": ["a"], "m": maps.slice(1, 1)}))
    per_episode = {
        "schema": "epishelf/brcd-mapping@1",
        "episodes": {"table": "per_episode.arrow", "id": "uuid"},
        "streams": {"m": {"kind": "source", "column": "m"}},
    }
    with pytest.raises(DataError, match="list of samples"):  # a map's entries are not a sample axis
        BRCDReader(tmp_path, mapping=per_episode)[0]


def test_item_and_struct_fields_need_their_column_types(tmp_path):
    _arrow(tmp_path / "episodes.arrow", pa.table({"uuid": ["a"], "flat": pa.array([[1.0, 2.0]])}))
    base = {"schema": "epishelf/brcd-mapping@1", "episodes": {"table": "episodes.arrow", "id": "uuid"}}
    for stream, message in [
        ({"kind": "state", "column": "flat", "item": {"k": 1}}, "item picks a struct"),
        ({"kind": "state", "column": "flat", "values": "v"}, "names a field of a struct"),
    ]:
        with pytest.raises(DataError, match=message):
            BRCDReader(tmp_path, mapping={**base, "streams": {"x": stream}})[0]

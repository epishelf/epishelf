"""Decoder-side resizing: `Stream.read_many(..., size=)` and derived `resize` streams, one video at two sizes."""

import pickle

import numpy as np
import pytest

from epishelf import DataError, Episode, RobotDataset, Stream, StreamSpec, resize
from epishelf.layers import episode_fingerprint
from epishelf.media import VideoReader

H, W = 48, 64
SMALL = (24, 32)


class _Reader:
    """Two episodes of two smooth RGB cameras (resizers agree on smooth content) and an action, on one clock."""

    lengths = (9, 6)

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, e):
        n = self.lengths[e]
        yy, xx = np.mgrid[0:H, 0:W]
        frames = np.stack(
            [np.stack([xx * 3 + 8 * i, yy * 4 + 20 * e, (xx + yy) * 2 + 4 * i], -1) for i in range(n)]
        ).astype(np.uint8)
        action = np.arange(n * 2, dtype=np.float32).reshape(n, 2)

        def stream(name, kind, values):
            spec = StreamSpec(name, kind, str(values.dtype), values.shape[1:])
            return Stream(spec, n, lambda i: values[i])

        return Episode(
            f"ep{e}",
            {
                "head": stream("head", "image", frames),
                "wrist": stream("wrist", "image", frames[:, ::-1].copy()),
                "action": stream("action", "action", action),
            },
        )


class _Counting:
    """A reader whose episode opens are counted."""

    def __init__(self, reader):
        self._reader, self.opened = reader, 0

    def __len__(self):
        return len(self._reader)

    def __getitem__(self, index):
        self.opened += 1
        return self._reader[index]

    def __getattr__(self, name):
        if name.startswith("__") or name == "_reader":  # unpickling looks these up before _reader is set
            raise AttributeError(name)
        return getattr(self._reader, name)


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    out = tmp_path_factory.mktemp("sizes") / "brcd"
    RobotDataset(_Reader(), spec={"backend": "fixture"}).convert(out, rate=20)
    return out


def _open(path):
    return RobotDataset.open(path, backend="brcd", mapping=path / "mapping.json")


def _all(stream, **kwargs):
    return np.stack(stream.read_many(range(len(stream)), **kwargs))


def test_read_many_resizes_in_the_decoder(converted):
    head = _open(converted)[0]["head"]
    full, small = _all(head), _all(head, size=SMALL)
    assert head.resizable and small.shape == (9, *SMALL, 3)
    # an exact 2x downscale: antialiased bilinear is the 2x2 box mean, up to rounding
    box = full.reshape(9, SMALL[0], 2, SMALL[1], 2, 3).astype(np.float64).mean(axis=(2, 4))
    diff = np.abs(small - box)
    assert diff.mean() < 1.0 and diff.max() <= 3
    np.testing.assert_array_equal(_all(head, size=(H, W)), full)  # the stored size is the stored frames


def test_derived_stream_keeps_frames_clock_and_index(converted):
    base = _open(converted)
    dataset = base.with_streams(head_small=resize("head", SMALL))
    episode, plain = dataset[0], base[0]
    np.testing.assert_array_equal(_all(episode["head_small"]), _all(plain["head"], size=SMALL))
    np.testing.assert_array_equal(_all(episode["head"]), _all(plain["head"]))  # the base stream is unchanged
    spec = episode["head_small"].spec
    assert spec.name == "head_small" and spec.shape == (*SMALL, 3) and spec.clock == plain["head"].spec.clock
    assert spec.semantics["resized_from"] == "head" and "resized to (24, 32)" in spec.semantics["normalization"]
    assert episode["head_small"].encoded is None and not episode["head_small"].resizable
    np.testing.assert_array_equal(episode["head_small"].time_index.ns, plain["head"].time_index.ns)
    np.testing.assert_array_equal(dataset.stream_lengths("head_small"), base.stream_lengths("head"))
    assert dataset.spec["derived_streams"] == {"head_small": {"resize": "head", "size": list(SMALL)}}
    # replacing a stream with itself resized
    replaced = base.with_streams(head=resize("head", SMALL))[1]["head"]
    assert replaced.spec.shape == (*SMALL, 3) and len(replaced) == 6


def test_fingerprints_are_the_base_datasets(converted):
    base = _open(converted)
    derived = base.with_streams(head_small=resize("head", SMALL), wrist=resize("wrist", SMALL))
    for e in range(len(base)):
        assert episode_fingerprint(derived, e) == episode_fingerprint(base, e)
    plain = RobotDataset(_Reader(), spec={"backend": "fixture"})  # no reader hook: the default fingerprint
    assert episode_fingerprint(plain, 0) is not None


def test_view_reads_current_and_history_at_two_sizes_batched(converted, monkeypatch):
    base = _open(converted)
    counting = _Counting(base.reader)
    dataset = RobotDataset(counting, spec={}).with_streams(head_small=resize("head", SMALL))
    view = dataset.view(
        anchor="action",
        offsets={"head": [0], "head_small": range(-6, 0, 2), "action": range(3)},
        boundary="clamp",
    )
    assert len(view) == 15 and counting.opened == 0  # built from the stream index

    calls = []
    original = VideoReader.frames_at

    def spy(self, media, seconds, **kwargs):
        calls.append((str(media), kwargs.get("size"), tuple(seconds)))
        return original(self, media, seconds, **kwargs)

    monkeypatch.setattr(VideoReader, "frames_at", spy)
    indices = [1, 7, 4, 1, 12, 14]
    batch = view.__getitems__(indices)
    # one decode call per (episode, video, size), each with the frames it needs, deduplicated and sorted
    keys = [(media, size) for media, size, _ in calls]
    assert len(keys) == len(set(keys)) == 2 * 2  # two episodes x (head native, head 24x32)
    for _, _, seconds in calls:
        assert list(seconds) == sorted(set(seconds))
    for index, sample in zip(indices, batch):  # equal to reading each sample alone, and to the stream read directly
        alone = view[index]
        for key in ("head", "head_small", "action"):
            np.testing.assert_array_equal(np.stack(sample.values[key]), np.stack(alone.values[key]))
            np.testing.assert_array_equal(sample.masks[key], alone.masks[key])
        episode = base[base.reader.ids.index(sample.episode_id)]
        steps = list(sample.source_indices["head_small"])
        np.testing.assert_array_equal(np.stack(sample.values["head_small"]), _all(episode["head"], size=SMALL)[steps])
        assert sample.values["head"][0].shape == (H, W, 3) and sample.values["head_small"][0].shape == (*SMALL, 3)

    mixed = batch[2]  # anchor 4 of episode 0: history at -2, 0, 2 clamps the first to step 0
    assert mixed.anchor == 4 and mixed.source_indices["head_small"] == (0, 0, 2)
    np.testing.assert_array_equal(mixed.masks["head_small"], [False, True, True])
    np.testing.assert_array_equal(mixed.masks["head"], [True])
    np.testing.assert_array_equal(mixed.values["head_small"][0], mixed.values["head_small"][1])
    assert batch[0].source_indices["head_small"] == (0, 0, 0) and not batch[0].masks["head_small"].any()
    worker = pickle.loads(pickle.dumps(view))  # a DataLoader worker's copy keeps the derived stream
    np.testing.assert_array_equal(np.stack(worker[4].values["head_small"]), np.stack(mixed.values["head_small"]))


def test_derived_streams_compose_with_layers(converted, tmp_path):
    from epishelf import Record, write_layer

    base = _open(converted)
    records = {"ep0": [Record("r0", 0, 3, {"label": "reach"})], "ep1": []}
    write_layer(tmp_path / "layer", base=base, stream="action", records={"labels": records}, name="labels",
                revision="1", join={"evidence": "test"})  # fmt: skip
    dataset = base.with_layer(tmp_path / "layer").with_streams(head_small=resize("head", SMALL))
    view = dataset.view(anchor="action", offsets={"head_small": [0]}, records={"labels": False})
    sample = view[0]
    assert sample.values["head_small"][0].shape == (*SMALL, 3) and sample.records["labels"][0].id == "r0"


def test_decoders_are_kept_per_size(converted):
    dataset = _open(converted).with_streams(head_small=resize("head", SMALL))
    episode = dataset[0]
    for _ in range(2):
        episode["head"].read_many([0, 1])
        episode["head_small"].read_many([0, 1])
    sizes = sorted((key[2] or (0, 0)) for key in dataset.reader.base.reader.video._decoders)
    assert sizes == [(0, 0), SMALL]  # one decoder per (video, size), reused


def test_resizing_is_refused_where_it_does_not_apply(converted, tmp_path):
    base = _open(converted)
    with pytest.raises(DataError, match="cannot be resized"):
        base[0]["action"].read_many([0], size=SMALL)
    with pytest.raises(DataError, match="cannot be resized"):
        base.with_streams(small=resize("action", SMALL))[0]
    with pytest.raises(DataError, match="would replace another stream"):
        base.with_streams(wrist=resize("head", SMALL))[0]
    with pytest.raises(DataError, match="cannot be resized"):  # a derived stream is not resized again
        base.with_streams(small=resize("head", SMALL)).with_streams(smaller=resize("small", (12, 16)))[0]
    with pytest.raises(ValueError, match="height, width"):
        resize("head", (0, 4))
    with pytest.raises(ValueError, match="height, width"):
        base[0]["head"].read_many([0], size=(4,))
    with pytest.raises(TypeError, match="resize"):
        base.with_streams(small=("head", SMALL))
    in_memory = RobotDataset(_Reader(), spec={})  # frames held in memory, not decoded from a video
    with pytest.raises(DataError, match="cannot be resized"):
        in_memory[0]["head"].read_many([0], size=SMALL)

import numpy as np
import pytest

from epishelf import (
    DataError,
    Episode,
    Reader,
    Record,
    RecordStream,
    RobotDataset,
    Stream,
    StreamSpec,
)
from epishelf.overlays import OverlayJoin


def test_join_preserves_media_and_labels():
    media = Stream(StreamSpec("action", "action", "float32"), 4, lambda i: np.asarray(i))
    base = RobotDataset([Episode("native/17", {"action": media})], spec={"revision": "base@1"})
    labels = RecordStream("subgoal", [Record("label", 1, 3, {"text": "pick"})])
    overlay = RobotDataset([Episode("labels/9", {"subgoal": labels})], spec={"revision": "labels@1"})
    join = OverlayJoin(0, 0, "native/17", "labels/9", "action", "fixture-authoritative-map@1")
    merged = base.with_overlay(overlay, joins=[join], streams=["subgoal"], revision="join@1")
    assert merged.coverage == "explicit" and "status" not in merged.spec and merged.address is None
    assert merged[0]["action"] is media and merged[0]["subgoal"] is labels
    assert (
        merged.view(anchor="action", offsets={"action": [0]}, records={"subgoal": False})[1].records["subgoal"][0].id
        == "label"
    )
    with pytest.raises(DataError, match="identity"):
        base.with_overlay(
            overlay,
            joins=[OverlayJoin(0, 0, "wrong", "labels/9", "action", "fixture")],
            streams=["subgoal"],
            revision="join@1",
        )


def test_join_rejects_out_of_range_labels():
    base = RobotDataset(
        [Episode("b", {"action": Stream(StreamSpec("action", "action", "float32"), 1, lambda i: i)})],
        spec={},
    )
    overlay = RobotDataset([Episode("o", {"label": RecordStream("label", [Record("r", 0, 2, {})])})], spec={})
    with pytest.raises(DataError, match="exceed"):
        base.with_overlay(
            overlay,
            joins=[OverlayJoin(0, 0, "b", "o", "action", "fixture")],
            streams=["label"],
            revision="r",
        )


def test_join_answers_no_capability_of_its_base():
    class Indexed(Reader):  # every capability, for all of its episodes; the join holds a subset
        ids = ["b0", "b1"]

        def __len__(self):
            return 2

        def __getitem__(self, e):
            return Episode(f"b{e}", {"action": Stream(StreamSpec("action", "action", "float32"), 2, lambda i: i)})

        def episode_metadata(self):
            return [{"id": i} for i in self.ids]

        def stream_lengths(self, stream):
            return [2, 2]

        def stream_index(self, names):
            return {n: {"record": False, "clock": "episode/frame", "lengths": [2, 2]} for n in names}

        def flat_reader(self, stream, lengths):
            return lambda episodes, steps: steps

        def episode_fingerprint(self, e):
            return f"b{e}"

    base = RobotDataset(Indexed(), spec={})
    overlay = RobotDataset([Episode("o", {"label": RecordStream("label", [Record("r", 0, 1, {})])})], spec={})
    joined = base.with_overlay(
        overlay, joins=[OverlayJoin(1, 0, "b1", "o", "action", "fixture")], streams=["label"], revision="r"
    ).reader
    assert joined.ids is None and joined.episode_metadata() is None
    assert joined.stream_lengths("action") is None and joined.stream_index(["action"]) is None
    assert joined.flat_reader("action", [2]) is None and joined.episode_fingerprint(0) is None

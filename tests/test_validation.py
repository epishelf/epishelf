def _episode(eid, *, image, issues=()):
    import numpy as np

    from epishelf import Episode, Record, RecordStream, Stream, StreamSpec

    frames = np.zeros((2, 4, 5, 3), np.uint8) if image else np.zeros((2, 4, 5), np.float32)
    return Episode(
        eid,
        {
            "cam": Stream(StreamSpec("cam", "image", "uint8"), 2, frames.__getitem__),
            "state": Stream(StreamSpec("state", "source", "float32", (2,)), 2, lambda i: np.ones(2, np.float32)),
            "empty": Stream(StreamSpec("empty", "source", "float32"), 0, lambda i: None),
            "notes": RecordStream("notes", [Record("r", 0, 2, {})]),
        },
        {"validation_issues": list(issues)},
    )


def test_smoke_reports_each_stream_and_failure():
    import json

    from epishelf import RobotDataset
    from epishelf.validation import smoke

    dataset = RobotDataset([_episode("ok", image=True), _episode("bad", image=False, issues=["gap"])], spec={})
    result = smoke(dataset)
    json.dumps(result, default=str)
    ok, bad = result["results"]
    statuses = {name: s["status"] for name, s in ok["streams"].items()}
    assert statuses == {"cam": "read_pass", "state": "read_pass", "empty": "empty", "notes": "annotation_pass"}
    assert bad["streams"]["cam"]["status"] == "failed" and "HWC uint8" in bad["streams"]["cam"]["error"]
    assert bad["issues"] == ["gap"] and result["evidence"] == "sampled"
    assert smoke(RobotDataset([], spec={}))["evidence"] == "none"

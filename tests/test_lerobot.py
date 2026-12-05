"""LeRobot reader behaviour beyond the shared contract: published task annotations and the RGB video hook."""

import pyarrow.parquet as pq
import pytest
from builders import lerobot_v3

from epishelf import DataError


def test_lerobot_reads_annotated_tasks(tmp_path):
    import pyarrow as pa

    from epishelf.lerobot import LeRobotReader

    root = lerobot_v3(tmp_path / "d", lengths=(3, 2), rate=10)
    assert "tasks_annotated" not in LeRobotReader(root).episode_metadata()[0]
    pq.write_table(pa.table({"task": ["pick the cup"], "episode_index": [1]}), root / "meta/tasks_annotated.parquet")
    assert [r["tasks_annotated"] for r in LeRobotReader(root).episode_metadata()] == [[], ["pick the cup"]]


def test_a_reader_subclass_decides_which_videos_are_rgb(tmp_path):
    """LeRobot reads, resizes and copies a video as RGB only where `_rgb_video` says so (AgiBot overrides it)."""
    from builders import lerobot_v3

    from epishelf.lerobot import LeRobotReader

    class NotRGB(LeRobotReader):
        def _rgb_video(self, key):
            return False

    lerobot_v3(tmp_path, lengths=(2,), rate=10)
    assert LeRobotReader(tmp_path)[0]["cam"].encoded is not None
    stream = NotRGB(tmp_path)[0]["cam"]
    assert stream.encoded is None and not stream.resizable
    with pytest.raises(DataError, match="non-RGB"):
        stream[0]

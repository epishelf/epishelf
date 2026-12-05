import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from epishelf import RobotDataset
from epishelf.media.reader import TOLERANCE_S


@pytest.mark.parametrize("log", [False, True])
def test_depth_quantizer_endpoints_and_layout(tmp_path, log):
    meta = tmp_path / "meta"
    meta.mkdir()
    feature = {
        "dtype": "video",
        "shape": [1, 2, 1],
        "names": ["height", "width", "channel"],
        "info": {
            "is_depth_map": True,
            "video.depth_min": 0.01,
            "video.depth_max": 10.0,
            "video.shift": 3.5,
            "video.use_log": log,
        },
    }
    info = {
        "codebase_version": "v2.1",
        "fps": 10,
        "features": {"depth": feature},
        "data_path": "data/{episode_index}.parquet",
        "video_path": "videos/{episode_index}.mp4",
    }
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": 1}))
    (tmp_path / "data").mkdir()
    pq.write_table(pa.table({"timestamp": [0.0]}), tmp_path / "data/0.parquet")
    dataset = RobotDataset.open(tmp_path)

    class QuantizedVideo:
        def frames_at(self, path, seconds, **kwargs):
            assert kwargs["pixel_format"] == "gray12le" and kwargs["tolerance"] == TOLERANCE_S
            return [np.asarray([[0, 4095]], dtype=np.uint16) for _ in seconds]

    dataset.reader.video = QuantizedVideo()
    stream = dataset[0]["depth"]
    result = stream[0]
    assert stream.spec.units == "m"
    assert result.shape == (1, 2, 1)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result[0, :, 0], [0.01, 10.0], rtol=1e-4)


def test_tolerance_covers_float32_timestamps_past_2048_seconds():
    from epishelf.lerobot import _tolerance

    assert _tolerance([]) == _tolerance([1.0]) == TOLERANCE_S
    late = 2048 + 1 / 30
    rounded = float(np.float32(late))
    assert abs(rounded - late) > TOLERANCE_S and abs(rounded - late) <= _tolerance([rounded])

"""The shape of a conversion: a recording Epishelf does not read, turned into a BRCD dataset it does.

    python examples/convert/minimal.py OUT

Three steps, the same for any recording or logging format (MCAP, rosbag, a vendor's own files):

1. Read the source with its own library and decide what a step is. A log has no steps: streams tick at their own
   rates, so pick a clock (here the camera's frames) and say how the others are taken at it. That rule is the
   conversion's meaning; write it down in the stream's `semantics`.
2. Describe each episode as named streams, built when the episode is asked for (`Recordings` below), so only the
   recordings being converted are in memory.
3. `RobotDataset(episodes, spec=...).convert(OUT)`. The spec records where the data came from; the result opens with
   `RobotDataset.open(OUT)` and reads like any other dataset.

The "recording" here is synthetic so the file runs as it is. `egosuite.py`, beside it, is a full conversion of real
MCAP files: decoding, resampling with a stated rule, provenance, parallel workers.
"""

import sys

import numpy as np

from epishelf import Episode, Record, RecordStream, RobotDataset, Stream, StreamSpec, TimeIndex


def read_recording(index):
    """Stands for parsing one log file: a 30 Hz camera and 100 Hz joint states with their own timestamps (ns)."""
    rng = np.random.default_rng(index)
    frames = 20 + index
    camera_ns = np.arange(frames, dtype=np.int64) * 33_333_333
    joint_ns = np.arange(frames * 4, dtype=np.int64) * 10_000_000
    return {
        "name": f"recording-{index}",
        "task": "wipe the table",
        "camera_ns": camera_ns,
        "images": rng.integers(0, 255, (frames, 48, 64, 3), dtype=np.uint8),
        "joint_ns": joint_ns,
        "joints": rng.normal(size=(len(joint_ns), 7)).astype(np.float32),
    }


def episode(index):
    log = read_recording(index)
    steps = len(log["camera_ns"])  # 1. the clock: one step per camera frame
    # ... and the rule for everything else: the latest joint sample at or before each frame
    latest = np.searchsorted(log["joint_ns"], log["camera_ns"], side="right") - 1
    time = TimeIndex(log["camera_ns"], clock="recording/ns")  # the steps' times, shared by every stream of a step
    streams = {  # 2. named streams; `read` is called with a step index when a value is needed
        "camera": Stream(
            StreamSpec("camera", "image", "uint8", (48, 64, 3)), steps, lambda i: log["images"][i], time_index=time
        ),
        "joints": Stream(
            StreamSpec(
                "joints",
                "state",
                "float32",
                (7,),
                semantics={"sampling": "the latest 100 Hz sample at or before the camera frame"},
            ),
            steps,
            lambda i: log["joints"][latest[i]],
            time_index=time,
        ),
        # text and other records cover a span of steps; here one instruction over the whole episode
        "annotation.tasks": RecordStream("annotation.tasks", [Record("task", 0, steps, {"tasks": [log["task"]]})]),
    }
    return Episode(log["name"], streams, {"source_file": log["name"] + ".log"})


class Recordings:
    """The episodes as a sequence that opens a recording when it is indexed, not before."""

    def __init__(self, count):
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return episode(range(self.count)[index])


def main(out):
    dataset = RobotDataset(Recordings(3), spec={"source": "examples/convert/minimal.py: synthetic recordings"})
    dataset.convert(out, encoding="mkv/ffv1:gop=1")  # 3. lossless video here; see docs/formats.md for encodings
    converted = RobotDataset.open(out)
    print(len(converted), "episodes;", converted[0].id, "has", len(converted[0]["camera"]), "steps")
    return converted


if __name__ == "__main__":
    main(sys.argv[1])

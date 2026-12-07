"""examples/convert/robomme_h5.py against RoboMME's own LeRobot export, on episodes of two tasks.

    hf download Yinpei/robomme_data_h5 --repo-type dataset --revision a5e4e25ffe8af34f64944f9533d06455ce5f8337 \
        --local-dir H5 --include "*StopCube*" "*VideoUnmask*" tarxz_h5.py
    python H5/tarxz_h5.py decompress --input_dir H5
    hf download Yinpei/robomme_data_lerobot --repo-type dataset --revision 1510653cccb4d9e5165fb3141c06d88053decc20 \
        --local-dir LEROBOT --include "meta/*" "data/chunk-000/episode_00060[01].parquet" \
        "data/chunk-001/episode_00150[01].parquet"
    uv run python scripts/checks/robomme_h5.py --h5 H5 --lerobot LEROBOT --work WORK --report reports/robomme-h5.json

The listed HDF5 episodes are converted (lossless video) and read back as BRCD; the export's Parquet rows are read with
PyArrow. Per pair: the export's `state` against `obs/joint_state` and the first of `obs/gripper_state`, `actions`
against `action/joint_action` rounded to float32, `is_demo` against `info/is_video_demo`, every frame of both
cameras, each subgoal text at every step, and the export's task among `setup/task_goal`. The pairs were found by task
text and length. About 45 GB unpacked; WORK must not hold a `brcd` directory.
"""

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from common import PROJECT, equal, header, stack
from PIL import Image

from epishelf import RobotDataset

PAIRS = {  # HDF5 episode -> episode_index of the LeRobot export
    "StopCube/episode_0": 600,
    "StopCube/episode_1": 601,
    "VideoUnmask/episode_0": 1500,
    "VideoUnmask/episode_1": 1501,
}
TEXTS = ("simple_subgoal", "grounded_subgoal", "simple_subgoal_online", "grounded_subgoal_online")
CAMERAS = {"image": "obs/front_rgb", "wrist_image": "obs/wrist_rgb"}


def compare(episode, rows):
    steps = len(episode["action/joint_action"])
    state = np.concatenate([stack(episode, "obs/joint_state"), stack(episode, "obs/gripper_state")[:, :1]], axis=1)
    out = {
        "steps": [steps, len(rows["state"])],
        "state_equals_joint_state_and_first_gripper_state": equal(state, np.array(rows["state"], np.float32)),
        "actions_equal_joint_action_as_float32": equal(
            stack(episode, "action/joint_action").astype(np.float32), np.array(rows["actions"], np.float32)
        ),
        "is_demo_equals_is_video_demo": equal(stack(episode, "info/is_video_demo"), np.array(rows["is_demo"])),
        "video_demo_steps": int(stack(episode, "info/is_video_demo").sum()),
        "exec_start_idx": sorted(set(rows["exec_start_idx"])),
        "task_among_task_goal": None,
    }
    for theirs, ours in CAMERAS.items():
        frames = episode[ours].read_many(range(steps))
        out[f"{theirs}_frames_equal"] = sum(
            np.array_equal(frames[i], np.asarray(Image.open(io.BytesIO(rows[theirs][i]["bytes"]))))
            for i in range(steps)
        )
    for name in TEXTS:
        different = [i for i in range(steps) if episode[f"info/{name}"].at(i)[0].payload["text"] != rows[name][i]]
        out[f"{name}_steps_different"] = len(different)
        if different:
            i = different[0]
            out[f"{name}_first_difference"] = {
                "step": i,
                "hdf5": episode[f"info/{name}"].at(i)[0].payload["text"],
                "lerobot": rows[name][i],
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--lerobot", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--report")
    args = parser.parse_args()
    sys.path.insert(0, str(PROJECT / "examples/convert"))
    import robomme_h5

    out = args.work / "brcd"  # a new directory: the conversion refuses an existing one
    receipt = robomme_h5.main([str(args.h5), str(out), "--encoding", "mkv/ffv1:gop=1", "--episodes", *PAIRS])
    converted = RobotDataset.open(out)
    tasks = [json.loads(line) for line in (args.lerobot / "meta/episodes.jsonl").read_text().splitlines()]
    results = []
    for e, (name, index) in enumerate(PAIRS.items()):
        episode = converted[e]
        rows = pq.read_table(args.lerobot / f"data/chunk-{index // 1000:03d}/episode_{index:06d}.parquet").to_pydict()
        result = {"hdf5": name, "lerobot_episode_index": index, **compare(episode, rows)}
        goals = episode["annotation.tasks"].records[0].payload["tasks"]
        result["task_among_task_goal"] = tasks[index]["tasks"][0] in goals
        results.append(result)
        print(json.dumps(result), flush=True)
    episode = converted[0]
    report = {
        **header(__file__),
        "purpose": "Whether examples/convert/robomme_h5.py keeps RoboMME's HDF5 values, against the authors' "
        "LeRobot export of the same episodes",
        "hdf5": {"repository": "Yinpei/robomme_data_h5", "revision": "a5e4e25ffe8af34f64944f9533d06455ce5f8337"},
        "lerobot": {
            "repository": "Yinpei/robomme_data_lerobot",
            "revision": "1510653cccb4d9e5165fb3141c06d88053decc20",
        },
        "conversion": {k: receipt[k] for k in ("episodes", "steps", "encoding", "verification")},
        "streams": {
            key: [stream.spec.kind, stream.spec.dtype, list(stream.spec.shape)]
            for key, stream in episode.streams.items()
        },
        "pairs": results,
    }
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

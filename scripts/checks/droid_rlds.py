"""DROID 1.0.0's LeRobot conversion (cadene-1.0.0) against the RLDS 1.0.0 records themselves.

    uv run python scripts/checks/droid_rlds.py --report reports/droid-rlds.json

Per sampled episode i: cadene-1.0.0 episode i is prepared, and RLDS record i in shard order (dataset_info.json's shard
lengths) is range-read from the public GCS bucket and parsed without TensorFlow (rlds.py). The correspondence is not
assumed: lengths, and the exact relations of cadene's 8-D state and 7-D action to the RLDS fields, are checked per
episode. Then the language instructions against cadene's tasks, and for each cadene camera its PSNR against every RLDS
camera at the first, middle and last step. About 200 MB of downloads.
"""

import argparse
import json
import re
from io import BytesIO
from pathlib import Path

import numpy as np
from common import PROJECT, header, prepared
from PIL import Image
from rlds import Shards

from epishelf import load, release
from epishelf.dataset import SELECTION

CADENE = "droid/cadene-1.0.0/all"
EPISODES = [0, 1, 23058, 46116, 69174, 92232]
CAMERAS = ("exterior_image_1_left", "exterior_image_2_left", "wrist_image_left")


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return round(float(10 * np.log10(255**2 / mse)), 2) if mse else float("inf")


def steps(record, feature, n):
    return np.asarray(record[f"steps/{feature}"], np.float32).reshape(n, -1)


def relations(episode, record, n):
    """cadene's state and action against RLDS fields (float32, as RLDS stores them): equal at every step, and the
    largest difference."""
    state = np.stack(episode["observation.state"].read_many(range(n))).astype(np.float32)
    action = np.stack(episode["action"].read_many(range(n))).astype(np.float32)
    checks = {
        "observation.state[:6] = observation/cartesian_position": (
            state[:, :6],
            steps(record, "observation/cartesian_position", n),
        ),
        "observation.state[6] = 0": (state[:, 6:7], np.zeros((n, 1), np.float32)),
        "observation.state[7] = observation/gripper_position": (
            state[:, 7:],
            steps(record, "observation/gripper_position", n),
        ),
        "action[:6] = action_dict/cartesian_velocity": (
            action[:, :6],
            steps(record, "action_dict/cartesian_velocity", n),
        ),
        "action[6] = 1 - action_dict/gripper_position": (
            action[:, 6:],
            1 - steps(record, "action_dict/gripper_position", n),
        ),
        "action[6] = action_dict/gripper_position": (action[:, 6:], steps(record, "action_dict/gripper_position", n)),
    }
    out = {
        label: {"equal": bool(np.array_equal(a, b)), "max_abs_difference": round(float(np.abs(a - b).max()), 6)}
        for label, (a, b) in checks.items()
    }
    # RLDS's own `action` (described as "6x joint velocities, 1x gripper position") against its other fields
    rlds_action = steps(record, "action", n)
    composed = np.concatenate(
        [steps(record, "action_dict/cartesian_position", n), steps(record, "action_dict/gripper_position", n)], 1
    )
    out["rlds action = action_dict/cartesian_position + gripper_position"] = {
        "equal": bool(np.array_equal(rlds_action, composed))
    }
    return out


def cameras(episode, record, n):
    """For each cadene camera, its PSNR against every RLDS camera's decoded JPEG at the first, middle and last step,
    and the RLDS camera it matches best (highest lowest PSNR)."""
    sampled = sorted({0, n // 2, n - 1})
    theirs = {
        c: [np.asarray(Image.open(BytesIO(record[f"steps/observation/{c}"][i])).convert("RGB")) for i in sampled]
        for c in CAMERAS
    }
    out = {"steps": sampled}
    for camera in CAMERAS:
        ours = episode[f"observation.images.{camera}"].read_many(sampled)
        scores = {c: [psnr(a, b) for a, b in zip(ours, theirs[c])] for c in CAMERAS}
        out[camera] = {"psnr_db": scores, "matches": max(scores, key=lambda c: min(scores[c]))}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--destination", type=Path, default=PROJECT / "artifacts/droid-rlds")
    parser.add_argument("--report", type=Path, default=PROJECT / "reports/droid-rlds.json")
    args = parser.parse_args()
    shards = Shards("gresearch", "robotics/droid/1.0.0", "r2d2_faceblur")
    source = release("droid/cadene-1.0.0").source("all")
    report = {
        **header(__file__),
        "cadene": {"address": CADENE, **source.identity},
        "rlds": {"release": shards.base, "builder": {k: shards.info[k] for k in ("name", "version")}},
        "episodes": [],
    }
    downloaded = 0
    for e in EPISODES:
        path = prepared(CADENE, args.destination / str(e), episodes=[e], max_bytes=128 << 20)
        downloaded += json.loads((path / SELECTION).read_text())["download_bytes"]
        dataset = load(CADENE, path=path)
        episode, tasks = dataset[0], dataset.reader.episode_metadata()[0]["tasks"]
        shard, record_index, offset, record = shards.episode(e)
        n = len(episode["action"])
        texts = {
            k: sorted({v.decode() for v in record[f"steps/{k}"]})
            for k in ("language_instruction", "language_instruction_2", "language_instruction_3")
        }
        report["episodes"].append(
            {
                "episode": e,
                "rlds": {"shard": shard, "record": record_index, "offset": offset, "object": shards.object(shard)},
                "rlds_file_path": record["episode_metadata/file_path"][0].decode(),
                "length": [n, len(record["steps/is_first"])],
                "relations": relations(episode, record, n) if n == len(record["steps/is_first"]) else None,
                "language": {"cadene_tasks": tasks, "rlds": texts},
                "cameras": cameras(episode, record, n) if n == len(record["steps/is_first"]) else None,
            }
        )
    report["bytes"] = {"cadene_download": downloaded, "rlds_read": shards.bytes_read}
    text = json.dumps(report, indent=1)  # lists of scalars on one line: a summary, not a dump
    text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r",\s+", ", ", m[1]) + "]", text)
    args.report.write_text(text + "\n")
    print(args.report)


if __name__ == "__main__":
    main()

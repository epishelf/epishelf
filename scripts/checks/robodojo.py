"""Bounded RoboDojo preparations: every LeRobot release prepares a few episodes, opens offline and reads back.

    uv run python scripts/checks/robodojo.py --destination artifacts/robodojo --report reports/robodojo-prepared.json

Per release: preparation bytes and time, streams and lengths, decoded frames at the first, middle and last step of
every camera, numeric values against the source Parquet rows, the instruction record against meta/tasks, how action
t relates to state t + 1, and a 30-step action window.

Frame alignment: for episodes 0 and 1 every camera of the v3.0 exports is compared with v2.1 frame by frame, and for
episode 0 every LeRobot export is compared with the native HDF5 trajectory (state, action and each camera's JPEG
frames, range-read from the pinned revision: about 160 MB). At each step where the reference camera moves, the
offset (reference step - export step) of the reference frame closest to the export's frame is counted.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from common import prepared

from epishelf import families
from epishelf.dataset import SELECTION

CAMERAS = ("observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist")
RUNS = {  # release -> episodes, byte budget (v3.0 episodes share ~100 MB parquet and ~200 MB video files)
    "official-joint-v21": ([0, 1, 100, 3499], 128 << 20),
    "official-joint-v30": ([0, 1], 1 << 30),
    "official-ee": ([0, 1], 1 << 30),
}
RAW = "data/RoboDojo/arrange_largest_number/arx_x5/data/episode_0000000.hdf5"  # source of LeRobot episode 0


def _source_rows(root, episode):
    """The source Parquet rows of one episode, read directly (not through Epishelf)."""
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"].startswith("v2."):
        table = pq.read_table(root / info["data_path"].format(episode_chunk=episode // 1000, episode_index=episode))
    else:
        table = pq.read_table(root / "data/chunk-000/file-000.parquet")
        table = table.filter(np.asarray(table["episode_index"].to_numpy() == episode))
    return {k: np.stack(table[k].to_numpy(zero_copy_only=False)) for k in ("observation.state", "action")}


def check(release_name, destination, episodes, budget):
    release = families["robodojo"].release(release_name)
    started = time.perf_counter()
    path = prepared(f"{release.address}/all", destination / release_name, episodes=episodes, max_bytes=budget)
    prepared_s = time.perf_counter() - started
    selection = json.loads((path / SELECTION).read_text())
    dataset = release.load("all", path=path)
    meta = path / "meta"
    if (meta / "tasks.jsonl").exists():
        tasks = {json.loads(line)["task"] for line in (meta / "tasks.jsonl").read_text().splitlines() if line}
    else:
        tasks = set(pq.read_table(meta / "tasks.parquet").column("__index_level_0__").to_pylist())  # pandas index
    out = {
        "address": f"{release.address}/all",
        **release.source("all").identity,
        "episodes": episodes,
        "max_bytes": budget,
        "download_bytes": selection["download_bytes"],
        "files": len(selection["files"]),
        "prepare_seconds": round(prepared_s, 1),
        "per_episode": [],
    }
    view = dataset.view(anchor="action", offsets={"action": range(30), "observation.images.cam_high": [0]})
    for e in range(len(dataset)):
        episode = dataset[e]
        n = len(episode["action"])
        source = _source_rows(path, int(episode.id))
        state = np.stack(episode["observation.state"].read_many(range(n)))
        action = np.stack(episode["action"].read_many(range(n)))
        steps = sorted({0, n // 2, n - 1})
        frames = {}
        for camera in CAMERAS:
            pixels = episode[camera].read_many(steps)
            frames[camera] = {
                "steps": steps,
                "shape": list(pixels[0].shape),
                "dtype": str(pixels[0].dtype),
                "mean": [round(float(p.mean()), 2) for p in pixels],
            }
        (record,) = episode["annotation.tasks"].records
        first, end = int(view.counts[e]), int(view.counts[e + 1])  # this episode's anchors
        sample, last = view[first], view[end - 1]
        if {sample.episode_id, last.episode_id} != {episode.id}:
            raise AssertionError(f"window anchors of episode {episode.id} read another episode")
        expected = np.stack(episode["action"].read_many(range(last.anchor, last.anchor + 30)))
        diff = np.abs(action[:-1] - state[1:]).max(axis=1)
        row = {
            "id": episode.id,
            "steps": n,
            "streams": sorted(episode.streams),
            "state_dim": list(state.shape[1:]),
            "action_dim": list(action.shape[1:]),
            "values_equal_source_parquet": bool(
                np.array_equal(state, source["observation.state"]) and np.array_equal(action, source["action"])
            ),
            "action_t_equals_state_t_plus_1": f"{int((diff == 0).sum())}/{len(diff)}",
            "action_t_minus_state_t_plus_1_max_abs": float(diff.max()) if len(diff) else None,
            "state_min": np.round(state.min(0), 4).tolist(),
            "state_max": np.round(state.max(0), 4).tolist(),
            "frames": frames,
            "task_record": {
                "scope": [record.start, record.stop],
                "available_at": record.available_at,
                "tasks": record.payload["tasks"],
                "in_meta_tasks": all(t in tasks for t in record.payload["tasks"]),
            },
            "view_30_actions": {
                "anchors": end - first,
                "first_anchor": sample.anchor,
                "last_anchor": last.anchor,
                "shape": list(np.stack(last.values["action"]).shape),
                "last_window_equals_stream": bool(np.array_equal(np.stack(last.values["action"]), expected)),
                "mask_all_true": bool(sample.masks["action"].all() and last.masks["action"].all()),
            },
        }
        if release_name == "official-ee":
            quaternions = np.concatenate([state[:, 3:7], state[:, 11:15]])
            norms = np.linalg.norm(quaternions, axis=1)
            row["state_quaternion_norm_range"] = [round(float(norms.min()), 6), round(float(norms.max()), 6)]
        out["per_episode"].append(row)
    return out, dataset


def _small(frames):
    return np.stack([np.asarray(f)[::2, ::2] for f in frames]).astype(np.float32)


def _offsets(frames, reference):
    """Offset counts (reference step - frame step) of the closest reference frame, at steps where the reference moves
    (differs from both neighbours), and the first step whose offset is not 0."""
    counts, first = {}, None
    for t in range(1, len(frames) - 2):
        if min(np.mean((reference[t] - reference[t + d]) ** 2) for d in (-1, 1)) < 30:
            continue  # a still camera matches several steps equally
        offset = min(
            range(-2, 3), key=lambda d: np.mean((frames[t] - reference[min(max(t + d, 0), len(reference) - 1)]) ** 2)
        )
        counts[offset] = counts.get(offset, 0) + 1
        if offset and first is None:
            first = t
    return {"offsets": {str(k): v for k, v in sorted(counts.items())}, "first_shifted_step": first}


def _raw_episode():
    """Native HDF5 episode 0: joint state/action (arm then gripper per arm) and each camera's RGB frames."""
    import io

    import h5py
    from huggingface_hub import HfFileSystem
    from PIL import Image

    revision = families["robodojo"].release("official-joint-v21").source("all").revision
    handle = HfFileSystem().open(f"datasets/RoboDojo-Benchmark/RoboDojo@{revision}/{RAW}", "rb", block_size=1 << 20)
    with h5py.File(handle, "r") as f:

        def joints(group):
            return np.concatenate(
                [f[f"{group}/{side}_{part}_joint_states"][:] for side in ("left", "right") for part in ("arm", "ee")],
                axis=1,
            )

        def poses(group):  # per arm the end-effector pose, then the gripper joint
            keys = [f"{side}_{key}" for side in ("left", "right") for key in ("ee_poses", "ee_joint_states")]
            return np.concatenate([f[f"{group}/{key}"][:] for key in keys], axis=1)

        def rgb(data):
            image = Image.open(io.BytesIO(data))
            pixels = np.asarray(image.convert("RGB"))
            return pixels if image.info.get("comment") == b"XPL-RGB1" else pixels[..., ::-1]  # XPolicyLab's marker

        cameras = {
            camera: _small(rgb(bytes(b)) for b in f[f"vision/{name}/colors"][:])
            for camera, name in zip(CAMERAS, ("cam_head", "cam_left_wrist", "cam_right_wrist"))
        }
        return {
            "state": joints("state"),
            "action": joints("action"),
            "ee_state": poses("state"),
            "ee_action": poses("action"),
            "attributes": {k: str(v) for k, v in f.attrs.items()},
            "cameras": cameras,
        }


def alignment(opened):
    out = {"against_v21": {}, "against_native_hdf5_episode_0": {}}
    v21 = opened["official-joint-v21"]
    for name in ("official-joint-v30", "official-ee"):
        for e in range(2):
            a, b = opened[name][e], v21[e]
            for camera in CAMERAS:
                n = len(a[camera])
                key = f"{name} episode {a.id} {camera.rsplit('.', 1)[1]}"
                out["against_v21"][key] = _offsets(
                    _small(a[camera].read_many(range(n))), _small(b[camera].read_many(range(n)))
                )
    raw = _raw_episode()
    episode = v21[0]
    n = len(episode["action"])
    next_state = raw["action"][:-1] == raw["state"][1:]
    out["native_hdf5"] = {
        "file": RAW,
        "steps": len(raw["state"]),
        "attributes": raw["attributes"],
        "state_and_action_equal_v21_as_float32": bool(
            np.array_equal(raw["state"].astype(np.float32), np.stack(episode["observation.state"][:]))
            and np.array_equal(raw["action"].astype(np.float32), np.stack(episode["action"][:]))
        ),
        "action_t_equals_state_t_plus_1": f"{int(np.all(next_state, axis=1).sum())}/{n - 1}",
    }
    ee = opened["official-ee"][0]
    ee_state, ee_action = np.stack(ee["observation.state"][:]), np.stack(ee["action"][:])
    out["native_hdf5"]["ee_v3"] = {
        "state_equals_ee_poses_and_gripper_as_float32": bool(
            np.array_equal(raw["ee_state"].astype(np.float32), ee_state)
        ),
        "action_equals_ee_poses_and_gripper_as_float32": bool(
            np.array_equal(raw["ee_action"].astype(np.float32), ee_action)
        ),
        "action_t_minus_state_t_plus_1_max_abs": float(np.abs(ee_action[:-1] - ee_state[1:]).max()),
    }
    for name in ("official-joint-v21", "official-joint-v30", "official-ee"):
        for camera in CAMERAS:
            frames = _small(opened[name][0][camera].read_many(range(n)))
            key = f"{name} {camera.rsplit('.', 1)[1]}"
            out["against_native_hdf5_episode_0"][key] = _offsets(frames, raw["cameras"][camera])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--report")
    args = parser.parse_args()
    destination = Path(args.destination)
    results, opened = [], {}
    for name, (episodes, budget) in RUNS.items():
        result, opened[name] = check(name, destination, episodes, budget)
        results.append(result)
        print(json.dumps(result)[:400], flush=True)
    a, b = opened["official-joint-v30"][0], opened["official-joint-v21"][0]
    comparison = {
        "episode": a.id,
        "steps": [len(a["action"]), len(b["action"])],
        "state_and_action_equal": bool(
            np.array_equal(np.stack(a["action"][:]), np.stack(b["action"][:]))
            and np.array_equal(np.stack(a["observation.state"][:]), np.stack(b["observation.state"][:]))
        ),
    }
    import av
    import pyarrow

    import epishelf

    report = {
        "purpose": "Bounded RoboDojo LeRobot preparations and sampled reads, not the full corpus",
        "environment": {"epishelf": epishelf.__version__, "pyav": av.__version__, "pyarrow": pyarrow.__version__},
        "releases": results,
        "joint_v3_vs_v21_values": comparison,
        "frame_alignment": alignment(opened),
    }
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["frame_alignment"], indent=2))


if __name__ == "__main__":
    main()

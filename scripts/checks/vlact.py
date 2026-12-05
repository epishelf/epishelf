"""Bounded preparations of the releases added for VLAct's datasets: every family prepares a few episodes, opens offline
and reads back.

    uv run python scripts/checks/vlact.py --destination artifacts/vlact --report reports/vlact-sources.json

Per selection (common.check): preparation bytes and time, every stream's kind/dtype/shape/length, decoded frames at the
first, middle and last step of every camera, every non-media LeRobot feature against the source Parquet rows read
directly with PyArrow, and the task record against meta/tasks. Family probes: DROID 1.0.1 state/action composition
across its two exports, RoboInter's camera choice and action fields, InternData-A1, GR-1 and RoboCOIN action/state
relations and RoboCOIN's per-dimension spread, DOMINO joint vectors against h5py, and StarVLA's clean adjust_bottle
export against all 50 native HDF5 episodes of the pinned RoboTwin 2.0 archive (range-read). About 6 GB of downloads.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from common import check as check_release
from common import columns, equal, frames, header, inventory, native_vector, next_state, prepared, stack

import epishelf
from epishelf import RobotDataset, load
from epishelf.dataset import SELECTION

GB = 1 << 30
RUNS = (  # address, episodes, byte budget
    ("droid/cadene-1.0.1/all", [0, 95599], 256 << 20),  # 95599: beyond a 100,000-file repository listing
    ("droid/lerobot-1.0.1/all", [0], 3 * GB),
    ("droid/robointer/all", [0, 152985], 3 * GB),  # chunk tars 000 and 152
    ("molmoact/allenai/household", [0], 512 << 20),
    ("molmoact/allenai/tabletop", [1965], 512 << 20),
    ("interndata-a1/griffinlabs/split_aloha/basic_tasks/pour_water_left_arm", [0], 2 * GB),
    (
        "interndata-a1/griffinlabs/split_aloha/articulation_tasks/rotate_the_left_hearth_right_arm_counterclockwise",
        [0],
        GB,
    ),
    ("robocoin/official-agilex/Cobot_Magic_clean_blackboard", [0], 256 << 20),
    ("robocoin/official-agilex/Agilex_Cobot_Magic_fold_towel", [0, 99], 256 << 20),
    ("vla-arena/official-openpi/l0-l", [0, 3017], 256 << 20),
    ("vla-arena/official-openpi/l0-s", [0], 256 << 20),
    ("robotwin2/starvla-clean/adjust_bottle", [0], 128 << 20),
    ("robotwin2/starvla-all/clean/adjust_bottle", [0], 128 << 20),
    ("robotwin2/starvla-all/randomized/turn_switch", [0, 499], 256 << 20),  # beyond the listing limit
    ("robocasa-gr1/nvidia/PnPCanToDrawerClose", [0, 999], 128 << 20),
    ("robocasa-gr1/nvidia/PosttrainPnPNovelFromTrayToTieredshelfSplitA", [0], 128 << 20),
)
DOMINO = (  # task/config archives of the DOMINO release, range-read from the pinned repository
    ("adjust_bottle/aloha-agilex_clean_level1_50.zip", [0, 49]),
    ("adjust_bottle/ARX-X5_randomized_level3_200.zip", [0]),
)
NATIVE = "adjust_bottle/aloha-agilex_clean_50.zip"  # the RoboTwin 2.0 archive of StarVLA's clean adjust_bottle


def probe(family, collection, episode):
    if family == "droid" and "observation.state.joint_position" in episode.streams:
        state, action = stack(episode, "observation.state"), stack(episode, "action")
        joints = columns(episode, "observation.state.joint_position", "observation.state.gripper_position")
        commanded = columns(episode, "action.joint_position", "action.gripper_position")
        texts = {k: episode[k][0] for k in ("building", "task_category", "collector_id", "date")}
        return {
            "state_equals_joint_position_and_gripper": equal(state, joints),
            "action_equals_action_joint_position_and_gripper": equal(action, commanded),
            "action_original_dim": list(stack(episode, "action.original").shape[1:]),
            "date_equals_collector_id": texts["date"] == texts["collector_id"],
            "task_category_equals_building": texts["task_category"] == texts["building"],
            "language_instruction_empty": episode["language_instruction"][0] == "",
        }
    if family == "droid":  # RoboInter
        action, state = stack(episode, "action"), stack(episode, "state")
        return {
            "camera_view": sorted(set(episode["camera_view"].read_many(range(len(episode["camera_view"]))))),
            "episode_name": episode["episode_name"][0],
            "action_equals_action_delta_wrist_pose": equal(
                action, stack(episode, "other_information.action_delta_wrist_pose")
            ),
            "state_first_6_equal_observation_tcp_pose6d": equal(
                state[:, :6], stack(episode, "other_information.observation_tcp_pose6d")
            ),
            "state_last_equals_observation_gripper_open_state": equal(
                state[:, 6:], columns(episode, "other_information.observation_gripper_open_state")
            ),
        }
    if family == "robotwin2":
        state, action = stack(episode, "observation.state"), stack(episode, "action")
        return {
            "action_t_equals_state_t_plus_1": next_state(action, state),
            "last_action_equals_last_state": equal(action[-1], state[-1]),
        }
    if family == "interndata-a1":
        out = {}
        for side in ("left", "right"):
            key = f"{side}_joint.position"
            out[key] = next_state(stack(episode, f"actions.{key}"), stack(episode, f"states.{key}"))
            out[f"master_{key}_equals_action"] = equal(
                stack(episode, f"master_actions.{key}"), stack(episode, f"actions.{key}")
            )
        return out
    if family == "robocasa-gr1":
        state, action = stack(episode, "observation.state"), stack(episode, "action")
        modality = episode.metadata.get("source_modality", {})
        return {
            "state_slices": {k: [v["start"], v["end"]] for k, v in modality.get("state", {}).items()},
            "action_slices": {k: [v["start"], v["end"]] for k, v in modality.get("action", {}).items()},
            "action_t_vs_state_t_plus_1": next_state(action, state),
        }
    if family == "robocoin":
        state, action = stack(episode, "observation.state"), stack(episode, "action")
        return {
            "state_dims_varying": [int(i) for i in np.flatnonzero(state.std(0) > 1e-6)],
            "action_equals_state": equal(action, state),
            "action_t_vs_state_t_plus_1": next_state(action, state),
        }
    if family in {"molmoact", "vla-arena"}:
        action, state = stack(episode, "actions"), stack(episode, "state")
        return {
            "state_min": np.round(state.min(0), 4).tolist(),
            "state_max": np.round(state.max(0), 4).tolist(),
            "action_min": np.round(action.min(0), 4).tolist(),
            "action_max": np.round(action.max(0), 4).tolist(),
            "action_distinct_values_per_dim": [len(np.unique(column)) for column in action.T],
        }
    return {}


def starvla_native_mapping(destination):
    """Every StarVLA clean adjust_bottle episode against every native aloha-agilex_clean_50 episode of the pinned
    RoboTwin 2.0 archive: which native episode its state is a prefix of, and how many native steps it lacks."""
    release = epishelf.release("robotwin2/starvla-clean")
    path = prepared(
        f"{release.address}/adjust_bottle", destination / "starvla-all-50", episodes=list(range(50)), max_bytes=GB
    )
    export = release.load("adjust_bottle", path=path)
    target = destination / "native" / "adjust_bottle-aloha-agilex_clean_50"
    native = RobotDataset.open(
        prepared("robotwin2/official/all", target, episodes=list(range(50)), archive=NATIVE, max_bytes=GB)
    )
    vectors = {n: native_vector(native, n).astype(np.float32) for n in range(50)}
    mapping, missing, shifted = {}, set(), 0
    for e in range(len(export)):
        episode = export[e]
        state, action = stack(episode, "observation.state"), stack(episode, "action")
        hits = [n for n, v in vectors.items() if len(v) >= len(state) and np.array_equal(v[: len(state)], state)]
        mapping[episode.id] = hits
        if len(hits) == 1:
            vector = vectors[hits[0]]
            missing.add(len(vector) - len(state))
            shifted += equal(action, vector[1 : len(state) + 1])
    return {
        "native": f"robotwin2/official/all: {NATIVE}",
        "export_episode_to_native_episode": mapping,
        "every_export_episode_matches_one_native_episode": all(len(h) == 1 for h in mapping.values()),
        "native_episodes_matched": len({h[0] for h in mapping.values() if len(h) == 1}),
        "native_steps_missing_from_export": sorted(missing),
        "episodes_whose_action_is_native_vector_t_plus_1": f"{shifted}/{len(export)}",
    }


def check_domino(file, episodes, destination):
    started = time.perf_counter()
    path = prepared(
        "domino/official/all",
        destination / file.replace("/", "_"),
        episodes=episodes,
        archive=file,
        max_bytes=256 << 20,
    )
    prepared_s = time.perf_counter() - started
    dataset = RobotDataset.open(path)
    selection = json.loads((path / SELECTION).read_text())
    out = {"file": file, "episodes": episodes, "download_bytes": selection["download_bytes"]}
    out["prepare_seconds"], out["per_episode"] = round(prepared_s, 1), []
    for e in range(len(dataset)):
        episode = dataset[e]
        vector = native_vector(dataset, int(episode.metadata["source_episode_index"]))
        out["per_episode"].append(
            {
                "id": episode.id,
                "streams": inventory(episode),
                "frames": frames(episode),
                "joint_action_vector_equals_h5py": equal(stack(episode, "joint_action/vector"), vector),
                "instructions": sorted(episode.metadata.get("instructions", {})),
            }
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--report")
    args = parser.parse_args()
    results = []
    for address, episodes, budget in RUNS:
        results.append(check_release(address, episodes, budget, args.destination / address, probe))
        print(json.dumps(results[-1])[:300], flush=True)
    domino = [check_domino(file, episodes, args.destination / "domino") for file, episodes in DOMINO]
    a, b = (
        load(address, path=next((args.destination / address).glob("**/meta")).parent)[0]
        for address in ("droid/cadene-1.0.1/all", "droid/lerobot-1.0.1/all")
    )
    report = {
        **header(__file__),
        "purpose": "Bounded preparations and sampled reads of the releases added for VLAct",
        "releases": results,
        "domino_native": domino,
        "starvla_robotwin_against_native": starvla_native_mapping(args.destination),
        "droid_1.0.1_episode_0_across_exports": {
            "steps": [len(a["action"]), len(b["action"])],
            "state_and_action_equal": equal(stack(a, "action"), stack(b, "action"))
            and equal(stack(a, "observation.state"), stack(b, "observation.state")),
        },
    }
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["droid_1.0.1_episode_0_across_exports"]))


if __name__ == "__main__":
    main()

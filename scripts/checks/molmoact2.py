"""Bounded preparations of the releases added for MolmoAct2's datasets: every family prepares an episode or two,
opens offline and reads back, with the per-episode checks of common.check.

    uv run python scripts/checks/molmoact2.py --destination artifacts/molmoact2 --report reports/molmoact2-sources.json

Probes: MolmoAct2-DROID's filter (success flag, instruction present) and state composition; the MolmoAct re-export's
absolute and delta end-effector actions against each other and the state; YAM, OXE and SO-100/101 action/state
relations; the LIBERO export's episode total against IPEC's four no-op suites; LeRobot versions and state/action
widths of sampled SO-100/101 repositories. LeRobot v3.0 episodes share large files: about 12 GB of downloads.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from common import check, columns, equal, header, next_state, stack

from epishelf import release

GB = 1 << 30
RUNS = (  # address, episodes, byte budget
    ("droid/molmoact2/all", [0], 3 * GB),
    ("molmoact/molmoact2/tabletop", [0], 2 * GB),
    ("molmoact/molmoact2/household", [0], 2 * GB),
    ("bimanual-yam/molmoact2/all", [0], 3 * GB),
    ("oxe/molmoact2/bc-z", [0], 2 * GB),
    ("oxe/molmoact2/rt-1", [0], 2 * GB),
    ("oxe/molmoact2/bridge", [0], 2 * GB),
    ("libero/molmoact2/all", [0, 1692], GB),
)
SO100_SAMPLES = 4  # repositories sampled from the pinned list, spread over it


def probe(family, collection, episode):
    if family == "droid":
        state = stack(episode, "observation.state")
        joints = columns(episode, "observation.state.joint_position", "observation.state.gripper_position")
        return {
            "state_equals_joint_position_and_gripper": equal(state, joints),
            "is_episode_successful": bool(np.all(stack(episode, "is_episode_successful"))),
            "language_instruction_present": episode["language_instruction"][0] != "",
        }
    if family == "molmoact":
        state = stack(episode, "observation.state")
        absolute = stack(episode, "action.abs_ee_action")
        delta = stack(episode, "action.del_ee_action")
        return {
            "abs_ee_action_t_vs_state_t_plus_1": next_state(absolute, state),
            "del_ee_position_minus_abs_change_max_abs": float(
                np.abs(delta[:-1, :3] - (absolute[1:, :3] - absolute[:-1, :3])).max()
            ),
            "del_ee_position_minus_state_change_max_abs": float(
                np.abs(delta[:-1, :3] - (state[1:, :3] - state[:-1, :3])).max()
            ),
            "gripper_values": sorted({round(float(v), 4) for v in absolute[:, 6]})[:6],
        }
    if family in {"bimanual-yam", "so100"}:
        state, action = stack(episode, "observation.state"), stack(episode, "action")
        return {
            "state_dim": list(state.shape[1:]),
            "action_dim": list(action.shape[1:]),
            "action_equals_state": equal(action, state),
            "action_t_vs_state_t_plus_1": next_state(action, state),
            "action_minus_state_max_abs": float(np.abs(action - state).max()),
        }
    if family in {"oxe", "libero"}:
        action = stack(episode, "action")
        return {
            "action_min": np.round(action.min(0), 4).tolist(),
            "action_max": np.round(action.max(0), 4).tolist(),
            "action_distinct_values_per_dim": [len(np.unique(column)) for column in action.T],
        }
    return {}


def so100_runs():
    names = release("so100/molmoact2").collections
    picks = [names[int(i)] for i in np.linspace(0, len(names) - 1, SO100_SAMPLES)]
    return [(f"so100/molmoact2/{name}", [0], GB) for name in picks]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--report")
    args = parser.parse_args()
    results = []
    for address, episodes, budget in (*RUNS, *so100_runs()):
        try:
            results.append(check(address, episodes, budget, args.destination / address, probe))
        except Exception as error:  # a community repository can fail to prepare or open; record it
            results.append({"address": address, "error": f"{type(error).__name__}: {error}"})
        print(json.dumps(results[-1])[:300], flush=True)
    ipec = release("libero/ipec-no-noops").counts()
    so100 = release("so100/molmoact2")
    report = {
        **header(__file__),
        "purpose": "Bounded preparations and sampled reads of the releases added for MolmoAct2",
        "releases": results,
        "libero_episode_totals": {
            "molmoact2": release("libero/molmoact2").counts()["all"],
            "ipec-no-noops": ipec,
            "ipec_total_episodes": sum(v["episodes"] for v in ipec.values()),
        },
        "so100_manifest": {"pinned": len(so100.sources), "coverage": so100.coverage},
    }
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["libero_episode_totals"]))


if __name__ == "__main__":
    main()

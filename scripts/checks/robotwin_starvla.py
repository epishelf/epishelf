"""StarVLA's clean RoboTwin 2.0 export against the authors' clean archives, every task.

    epishelf download robotwin2/official/all --root artifacts/robotwin-eq --include "*/aloha-agilex_clean_50"
    epishelf download robotwin2/starvla-clean --root artifacts/robotwin-eq
    uv run python scripts/checks/robotwin_starvla.py --root artifacts/robotwin-eq --report reports/robotwin-starvla-clean.json

Per task: each export episode is paired with the native episode whose joint vectors its state is a prefix of; then
state[t] == vector[t] and action[t] == vector[t + 1] over the export's steps (the native float64 vectors rounded to
float32, the export's type), the native steps the export lacks, and
whether the export's instruction is one of the native episode's. For `--frames` episodes per task, the export's
re-encoded frames against the native JPEGs at the first, middle and last step of each camera (mean absolute
difference, 0-255, after reducing the export's frame to the native size where they differ). About 28 GB of downloads (the native archives unpacked, the export as published).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from common import header, stack
from PIL import Image

import epishelf

VECTOR = "joint_action/vector"
CAMERAS = {  # export stream -> native stream
    "observation.images.cam_high": "observation/head_camera/rgb",
    "observation.images.cam_left_wrist": "observation/left_camera/rgb",
    "observation.images.cam_right_wrist": "observation/right_camera/rgb",
}


def check_task(task, root, frames):
    native = epishelf.load("robotwin2/official/all", root=root, include=[f"{task}/aloha-agilex_clean_50"])
    export = epishelf.load(f"robotwin2/starvla-clean/{task}", root=root)
    vectors = [stack(native[n], VECTOR).astype(np.float32) for n in range(len(native))]
    pairs, unmatched, missing, state_equal, action_equal, instruction_in, differences = {}, [], set(), 0, 0, 0, []
    shapes: set = set()
    for e in range(len(export)):
        episode = export[e]
        state, action = stack(episode, "observation.state"), stack(episode, "action")
        hits = [n for n, v in enumerate(vectors) if len(v) >= len(state) and np.array_equal(v[: len(state)], state)]
        if len(hits) != 1:
            unmatched.append({"export_episode": e, "native_candidates": hits})
            continue
        n = hits[0]
        pairs[e] = n
        vector = vectors[n]
        missing.add(len(vector) - len(state))
        state_equal += 1  # by the pairing
        action_equal += len(vector) > len(state) and np.array_equal(action, vector[1 : len(state) + 1])
        text = episode["annotation.tasks"].records[0].payload["tasks"][0]
        payload = native[n]["annotation.instructions"].records[0].payload
        instruction_in += text in payload.get("seen", []) + payload.get("unseen", [])
        if e < frames:
            for ours, theirs in CAMERAS.items():
                for step in (0, len(state) // 2, len(state) - 1):
                    a, b = np.asarray(episode[ours][step]), np.asarray(native[n][theirs][step])
                    shapes.add((a.shape[:2], b.shape[:2]))
                    if a.shape != b.shape:  # the export is larger: reduce it to the native size to compare
                        a = np.asarray(Image.fromarray(a).resize(b.shape[1::-1], Image.Resampling.BOX))
                    differences.append(float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()))
    return {
        "task": task,
        "native_episodes": len(native),
        "export_episodes": len(export),
        "native_steps": int(sum(len(v) for v in vectors)),
        "export_steps": int(sum(len(export[e]["action"]) for e in range(len(export)))),
        "paired": len(pairs),
        "native_episodes_paired": len(set(pairs.values())),
        "unmatched": unmatched,
        "state_equals_native_vector": state_equal,
        "action_equals_native_vector_t_plus_1": action_equal,
        "native_steps_missing_per_episode": sorted(missing),
        "export_instruction_among_native_instructions": instruction_in,
        "frames_compared": len(differences),
        "frame_sizes_export_native": sorted([list(x), list(y)] for x, y in shapes),
        "frame_mean_abs_difference_max": max(differences, default=None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report")
    parser.add_argument("--frames", type=int, default=2, help="episodes per task whose frames are compared")
    parser.add_argument("--tasks", nargs="*", help="default: every task of starvla-clean")
    args = parser.parse_args()
    release = epishelf.release("robotwin2/starvla-clean")
    tasks = args.tasks or list(release.collections)
    results = []
    for task in tasks:
        results.append(check_task(task, args.root, args.frames))
        print(json.dumps({k: v for k, v in results[-1].items() if k != "unmatched"}), flush=True)
    total = lambda key: sum(r[key] for r in results)  # noqa: E731
    report = {
        **header(__file__),
        "purpose": "Whether robotwin2/starvla-clean holds the benchmark's fixed training set: every clean "
        "aloha-agilex demonstration of robotwin2/official, by joint vectors",
        "precision": "native joint vectors are float64 and are rounded to float32, the export's type, to compare",
        "native": {
            "release": "robotwin2/official",
            "revision": epishelf.release("robotwin2/official").source("all").revision,
        },
        "export": {"release": release.address, "revision": release.source(tasks[0]).revision},
        "tasks": len(results),
        "native_episodes": total("native_episodes"),
        "export_episodes": total("export_episodes"),
        "paired": total("paired"),
        "native_episodes_paired": total("native_episodes_paired"),
        "action_equals_native_vector_t_plus_1": total("action_equals_native_vector_t_plus_1"),
        "native_steps_missing_per_episode": sorted(
            {m for r in results for m in r["native_steps_missing_per_episode"]}
        ),
        "export_instruction_among_native_instructions": total("export_instruction_among_native_instructions"),
        "frames_compared": total("frames_compared"),
        "frame_sizes_export_native": sorted({json.dumps(x) for r in results for x in r["frame_sizes_export_native"]}),
        "frame_mean_abs_difference_max": max(
            (r["frame_mean_abs_difference_max"] for r in results if r["frame_mean_abs_difference_max"] is not None),
            default=None,
        ),
        "tasks_with_differences": [
            r["task"]
            for r in results
            if not (r["paired"] == r["export_episodes"] == r["native_episodes"] == r["native_episodes_paired"])
            or r["action_equals_native_vector_t_plus_1"] != r["paired"]
            or r["native_steps_missing_per_episode"] != [1]
            or r["export_instruction_among_native_instructions"] != r["paired"]
        ],
        "results": results,
    }
    if args.report:  # one line per task
        rows = ",\n".join("    " + json.dumps(r) for r in results)
        text = json.dumps({**report, "results": "ROWS"}, indent=2).replace('"ROWS"', f"[\n{rows}\n  ]")
        Path(args.report).write_text(text + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()

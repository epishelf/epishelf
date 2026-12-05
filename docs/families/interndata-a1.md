# InternData-A1

Corpus · sim · [paper](https://arxiv.org/abs/2511.16651) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

A mostly synthetic manipulation corpus: 70 tasks over four robots (its card lists ARX Lift-2, AgileX Split Aloha, A2D
and Franka; the folders are `lift2`, `split_aloha`, `genie1` and `franka`), each task a LeRobot dataset. The official
repository ([`InternRobotics/InternData-A1`](https://huggingface.co/datasets/InternRobotics/InternData-A1), gated)
publishes them only as tar.gz archives of 1 to 36 GB, from which a single episode needs a full archive scan.

## Start here

Start with `griffinlabs`, a third-party extraction of the official LeRobot v3.0 archives regrouped by robot; the
official archives have no reader here. It is the same corpus family, not verified to be byte-identical to the
official archives. A v3.0 episode shares about 90 MB of Parquet and 100 to 200 MB of video per camera with its
neighbours; budget about 1 GB per task.

```python
import epishelf

release = epishelf.families["interndata-a1"].release("griffinlabs")
name = "split_aloha/articulation_tasks/rotate_the_left_hearth_right_arm_counterclockwise"
path = "data/interndata"
release.download([name], local_dir=path, episodes=[0], max_bytes=1024**3)
dataset = release.load(name, path=path)
basic = release.select(["split_aloha/basic_tasks"])  # every task of one category, from local mirrors
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `griffinlabs` | lerobot-v3.0 | 1,488: `franka-1/articulation_tasks/close_the_electriccooker`, `franka-1/articulation_tasks/close_the_laptop`, `franka-1/articulation_tasks/close_the_microwave_part1`, `franka-1/articulation_tasks/close_the_microwave_part2`, `franka-1/articulation_tasks/close_the_pot`, … | [griffinlabs/InternData-A1-LeRobot-v3.0-by-embodiment](https://huggingface.co/datasets/griffinlabs/InternData-A1-LeRobot-v3.0-by-embodiment/tree/c621c2e12e1f4aaa634f3d89e3573ca969087235) | [sampled](#checks) | — |
| `official-v21-archives` | lerobot-v2.1-archives | — | [document](https://huggingface.co/datasets/InternRobotics/InternData-A1/blob/56450d831fff01a9091ccde5a8b68c103a775a60/README.md) | reference only | — |
| `official-v30-archives` | lerobot-v3.0-archives | — | [document](https://huggingface.co/datasets/InternRobotics/InternData-A1/blob/56450d831fff01a9091ccde5a8b68c103a775a60/README.md) | reference only | — |

- `griffinlabs`: A third-party extraction of InternData-A1's LeRobot v3.0 archives, regrouped by embodiment; collections are <embodiment>/<category>/<task>[/<subset>].
- `official-v21-archives`: Official sim_updated LeRobot v2.1 tar.gz archives (1 to 36 GB each).
- `official-v30-archives`: Official sim_updated_lerobotv30 tar.gz archives, the source of griffinlabs.
<!-- /generated:releases -->

`griffinlabs` has 1,488 collections over five robot folders: `split_aloha` (332), `genie1` (517), `lift2` (382),
`franka-1` (241) and `franka-2` (16, the Franka datasets with a different image size and gripper range). Categories
are `articulation_tasks`, `basic_tasks`, `long_horizon_tasks` and `pick_and_place_tasks`, whose tasks split further
by object (e.g. `split_aloha/pick_and_place_tasks/single_pick_left_arm/omniobject3d-banana`). A parent name
(`split_aloha`, `split_aloha/basic_tasks`) selects every collection under it, and the opened collections include
the parents as unions of their children.

A split_aloha dataset at 30 fps holds three cameras (`images.rgb.head` 360×640, `images.rgb.hand_left` and
`images.rgb.hand_right` 480×640), camera intrinsics and camera-to-robot extrinsics per step, and per arm:
`states.*` and `actions.*` joint positions (6), gripper position, end-effector and TCP poses in the arm base and robot
frames, plus `master_actions.*` (teleoperation commands: joint and gripper position, gripper openness). `actions.*`
streams are actions; the rest are source streams. In the sampled episodes `actions.<arm>_joint.position[t]` equals
`states.<arm>_joint.position[t + 1]` at every step, and `master_actions` differ from both
([evidence](../../reports/vlact-sources.json)).

## Caveats

- `capture` is `scripted`: the [paper](https://arxiv.org/abs/2511.16651) generates trajectories with scripted skills
  and the CuRobo motion planner; no person drives the robot, although some columns are named as teleoperation
  commands.
- The extraction realigned nested directories of some subsets; byte equivalence to the official archives is not
  verified.
- For `lift2/basic_tasks/fold_towels` the extraction lists episodes with unreadable video in
  `meta/removed_episodes.json`; Epishelf does not apply that list.
- The official `sim` and `real` trees, and AgiBot/ARX/Franka data, are in the same family but only the extracted
  datasets above are readable here.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [VLAct](https://arxiv.org/html/2608.27550v1#A8) ([data map](../recipes/vlact.md)) | `griffinlabs` | `split_aloha/...` | Family | AgileX continued-pretraining source; downstream scores do not isolate it | The authors read the official `sim_updated` v2.1 archives (`official-v21-archives`) and an unpublished split_aloha task list ([guide](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/scripts/run_scripts/Pretrain/README.md)). |

## Checks

<!-- generated:checks -->
- `griffinlabs`: Two split_aloha tasks, episode 0 each, prepared and read; `actions.*_joint.position[t]` equals the next state. [Report](../../reports/vlact-sources.json).
<!-- /generated:checks -->

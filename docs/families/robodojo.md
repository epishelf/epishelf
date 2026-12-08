# RoboDojo

Benchmark · simulation · [paper](https://arxiv.org/abs/2607.04434) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

RoboDojo ([site](https://robodojo-benchmark.com), [leaderboard](https://robodojo-benchmark.com/LeaderBoard)) evaluates
dual-arm ARX X5 policies in Isaac Sim on 42 tasks in five dimensions, plus random-layout variants of the 12
Generalization tasks: 54 scored tasks, evaluated by the official cloud evaluator. Its training data is the Hugging
Face dataset `RoboDojo-Benchmark/RoboDojo`, pinned here at a 2026-12-01 revision, in joint-space and end-effector
LeRobot exports and native HDF5 trajectories.

## Start here

Start with `epishelf`: the official joint-space LeRobot v2.1 export (`official-joint-v21`) in BRCD, 39 files instead
of 14,004, downloaded faster and read at least as fast ([comparison](../../reports/brcd-releases.json)). In the sampled episodes the
v2.1 export's state, action and all three cameras match the native HDF5 trajectory step for step. `official-joint-v30` holds the same episodes and
values, but in the sampled episodes some of its camera streams run **one frame ahead of the state** for most of the
episode ([frame alignment](#frame-alignment)); several leaderboard entries name it, so use it when reproducing them and
know what it pairs. Choose `official-ee` for an end-effector policy: its state and action are the HDF5 end-effector
poses and gripper, but its converter and pose frame are unpublished, and it shows the same kind of frame shift.

```python
import epishelf

release = epishelf.families["robodojo"].release("epishelf")
path = "data/robodojo"
release.download(["all"], local_dir=path, episodes=[0, 100], max_bytes=64 * 1024**2)
dataset = release.load("all", path=path)
episode = dataset[0]
episode["annotation.tasks"].records[0].payload  # {'tasks': ['Arrange the numbers ...']}
```

`release.counts()` reads each pinned export's totals (3,500 episodes, 1,856,102 frames) from its `meta/info.json`. A
v3.0 episode shares about 100 MB of Parquet and 200 MB per camera of video with its neighbours, so even one v3.0
episode needs a budget near 1 GB.

## Standard training data

| | Data | Source |
| --- | --- | --- |
| Standard | All 35 task directories, 3,500 trajectories: `all` of one LeRobot export (`official-joint-v21`, `official-joint-v30` or `official-ee`; the same episodes). That is 100 demonstrations for each of 34 training tasks plus `dlc`, 100 pick-and-place trajectories under domain randomization that belong to no evaluation task. | [paper, §3.1.2](https://arxiv.org/html/2607.04434v3#S3.SS1.SSS2), [Appendix D.1](https://arxiv.org/html/2607.04434v3#A4.SS1) |
| Held out | The eight Open tasks (`align_blocks`, `solve_equation`, `stack_blocks_by_language`, `general_pickup`, `classify_objects_by_language`, `pick_from_conveyor_by_image`, `store_tools_in_toolbox`, `pour_by_language`): "The Open dimension is excluded from the training set". No demonstrations of them, or of the 12 random-layout Generalization variants, are published; Generalization demonstrations are collected "without domain randomization". A policy trained on an export has seen 34 of the 54 scored tasks. | [paper, §3.1.2](https://arxiv.org/html/2607.04434v3#S3.SS1.SSS2) |
| Additional | `official-real`: the demonstrations of the separate real-robot benchmark (18 tasks, three embodiments). | [paper, §3.2.2](https://arxiv.org/html/2607.04434v3#S3.SS2.SSS2) |
| Not established | Whether leaderboard entries may add other data or drop `dlc` (one entry [below](#published-use-and-results) trains without it): the paper states what is provided and gives no rule on other data. | — |

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `official-joint-v30` | lerobot-v3.0 | `all` | [RoboDojo-Benchmark/RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo_lerobot_v30_video) | [sampled](#checks) | — |
| `official-joint-v21` | lerobot-v2.1 | `all` | [RoboDojo-Benchmark/RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo_lerobot_v21_video) | [sampled](#checks) | — |
| `epishelf` | brcd | `all` | [epishelf/robodojo-brcd](https://huggingface.co/datasets/epishelf/robodojo-brcd/tree/6526c5d2535e6cedf4228ea9fc48d8bdd31f35a8) | [sampled](#checks) | fine-tuning |
| `official-ee` | lerobot-v3.0 | `all` | [RoboDojo-Benchmark/RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo_ee_lerobot_v30_video) | [sampled](#checks) | — |
| `official-hdf5` | hdf5 | — | [document](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo) | reference only | — |
| `official-depth` | hdf5 | — | [document](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/commit/dd25f96dcaff15be721168c8a067c3a3589f09b4) | reference only | — |
| `official-real` | hdf5 | — | [document](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo_real) | reference only | — |

- `official-joint-v30`: Official LeRobot v3.0 export: 14-D joint and gripper state/action, three 640x480 AV1 cameras at 25 fps.
- `official-joint-v21`: Official LeRobot v2.1 export, one file per episode: 14-D joint and gripper state/action, three 640x480 AV1 cameras at 25 fps; encoded separately from official-joint-v30.
- `epishelf`: Epishelf's BRCD conversion of official-joint-v21: the same 3,500 episodes, values and AV1 videos (copied byte for byte), 39 files in place of 14,004.
- `official-ee`: LeRobot v3.0 end-effector export: 16-D pose and gripper state/action (frame unstated), three 640x480 AV1 cameras at 25 fps.
- `official-hdf5`: Native per-episode HDF5 trajectories (XPolicyLab trajectory format).
- `official-depth`: HDF5 trajectories with depth observations; the publisher removed them from the repository on 2026-12-01.
- `official-real`: Real-robot HDF5 trajectories on ARX X5, Piper X and Piper.
<!-- /generated:releases -->

Sizes at the pinned revision: `official-joint-v30` 120 GB, `official-ee` 65 GB, `official-joint-v21` 63 GB,
`official-hdf5` 1.85 TB, `official-real` 0.27 TB (`official-depth` was 4.11 TB before the publisher removed it); the
[download script](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/266130a3ec41ba9b20b0e5648d2f3542f219c06c/scripts/RoboDojo/download_data.sh)
quotes others. Each LeRobot export holds 3,500 episodes (1,856,102 frames) of 35 task directories, with three AV1
cameras: `observation.images.cam_high` (the head camera), `cam_left_wrist` and `cam_right_wrist`. Their native
`meta/info.json`, task list and episode metadata are kept; LeRobot's episode `tasks` become the `annotation.tasks`
record over the whole episode (availability unknown). Each export has one collection, `all`: select tasks with
collection filters on the native `tasks` column, e.g. `release.select(["all"])["all"].contains("tasks", text)`.

The HDF5 folders hold one file per episode in
[XPolicyLab's trajectory format](https://github.com/XPolicyLab/XPolicyLab/blob/5b0674017b9c1525fd8a9d7c25f2b76cae64e945/README.md)
(every state and action key, end-effector poses, camera parameters; images as encoded bytes whose channel order
depends on a JPEG comment marker). No epishelf reader maps that format yet; a raw episode is 0.5–0.8 GB (a depth
episode was 1.2–2 GB), so a reader would also need range reads. `official-real` is a different, real-robot dataset (18
task directories on ARX X5, Piper X and Piper).

### Tasks

The 35 task directories are 34 training tasks and `dlc`, 100 pick-and-place trajectories under domain randomization
that belong to no evaluation task. Dimensions and data sources are the paper's (Appendix I, Table 10). The episode
column is an observation, not a declared mapping: in every export, episodes `100k`–`100k + 99` carry one instruction,
in the alphabetical order of the HDF5 task directories, and `meta/tasks` lists the same 35 instructions in that order.

| Episodes | Task directory | Dimension | Episodes | Task directory | Dimension |
| --- | --- | --- | --- | --- | --- |
| 0–99 | `arrange_largest_number` | Generalization | 1800–1899 | `pack_objects_into_box` | Generalization |
| 100–199 | `build_tower` | Precision | 1900–1999 | `play_Xylophone` | Precision |
| 200–299 | `classify_objects` | Long-Horizon | 2000–2099 | `play_stacking_toy` | Long-Horizon |
| 300–399 | `cover_blocks` | Memory | 2100–2199 | `play_tic_tac_toe` | Long-Horizon |
| 400–499 | `deposit_coin` | Precision | 2200–2299 | `plug_in_charger` | Precision |
| 500–599 | `dlc` | — (augmentation) | 2300–2399 | `pour_balls_into_vase` | Precision |
| 600–699 | `fasten_screws` | Precision | 2400–2499 | `pour_liquid_into_cup` | Generalization |
| 700–799 | `fill_egg_holder` | Long-Horizon | 2500–2599 | `press_by_number` | Memory |
| 800–899 | `fill_pen_holder` | Long-Horizon | 2600–2699 | `push_T` | Generalization |
| 900–999 | `fold_clothes` | Generalization | 2700–2799 | `put_bottles_into_dustbin` | Long-Horizon |
| 1000–1099 | `hang_mugs` | Generalization | 2800–2899 | `sort_nesting_dolls_by_size` | Generalization |
| 1100–1199 | `imitate_sorting_sequence` | Memory | 2900–2999 | `stack_blocks` | Generalization |
| 1200–1299 | `insert_key` | Precision | 3000–3099 | `stack_bowls` | Generalization |
| 1300–1399 | `insert_tubes` | Precision | 3100–3199 | `store_laptop_and_headphones` | Generalization |
| 1400–1499 | `make_kong` | Long-Horizon | 3200–3299 | `swap_T` | Memory |
| 1500–1599 | `make_toast` | Generalization | 3300–3399 | `swap_blocks` | Memory |
| 1600–1699 | `match_and_pick_from_conveyor` | Memory | 3400–3499 | `sweep_blocks` | Generalization |
| 1700–1799 | `organize_table` | Long-Horizon | | | |

**No training data** exists for the eight Open tasks or for the 12 random-layout Generalization variants, which keep
the objective and change the initial arrangement; `dlc` is the only randomized data
([standard training data](#standard-training-data)).

### State and action

**Joint exports** (`official-joint-v30`, `official-joint-v21`): `observation.state` and `action` are 14 float32
values named `left_joint_0`–`left_joint_6`, `right_joint_0`–`right_joint_6`. XPolicyLab's
[official converter](https://github.com/XPolicyLab/XPolicyLab/blob/5b0674017b9c1525fd8a9d7c25f2b76cae64e945/README.md#official-lerobot-conversion)
concatenates, per arm, the arm joint states and then the end-effector (gripper) joint state; for `arx_x5` that is 6
arm joints and 1 gripper value per arm
([`_robot_info.json`](https://github.com/XPolicyLab/XPolicyLab/blob/5b0674017b9c1525fd8a9d7c25f2b76cae64e945/utils/robot/_robot_info.json)).
`action` takes the same layout from the trajectory's `action/` group. Adapters that train on these exports describe
them as absolute joint and gripper vectors
([OpenDM](https://github.com/XPolicyLab/XPolicyLab/blob/5b0674017b9c1525fd8a9d7c25f2b76cae64e945/policy/OpenDM/README.md),
[Meituan-Robotics-0](https://github.com/XPolicyLab/XPolicyLab/blob/5b0674017b9c1525fd8a9d7c25f2b76cae64e945/policy/Meituan_Robotics_0/README.md)).

Observed, not declared by the source ([evidence](../../reports/robodojo-prepared.json)): the joint state and action
equal the HDF5 trajectory's (as float32), and `action[t]` equals `observation.state[t + 1]` exactly at every sampled
step, in the exports and in the HDF5 file itself. The action is therefore the next recorded joint state. The
controller that tracks it and the gripper's units (about 0.29 to 1.0 in the samples) are not stated; epishelf reports
`action_semantics: unknown`.

**End-effector export** (`official-ee`): 16 float32 values named `l_x, l_y, l_z, l_w, l_wx, l_wy, l_wz, l_g` and the
same for `r_`. In episode 0 they equal, as float32, the HDF5 trajectory's `{left,right}_ee_poses` (XPolicyLab's pose
order `[x, y, z, qw, qx, qy, qz]`; the end-effector pose, not the TCP pose) followed by the gripper joint, for state
and action alike; `action[t]` is within 1.2e-4 of `state[t + 1]` but not equal. The converter is not published
(XPolicyLab's official converters are joint-space only), and the pose frame (robot base or world), the action's
timing and the gripper's units are not stated. Leaderboard policies that act in end-effector space (X-WAM,
Xiaomi-Robotics-0/1) convert the HDF5 trajectories themselves instead.

**Frame counts.** The exports and the HDF5 trajectories agree (episode 0: 578 steps in each). The paper's Table 10
counts exactly one frame more per episode in every task category (1,859,602 against 1,856,102). The HDF5 files carry
the attribute `fix_obs_shift_rgb = "shift_drop_first_drop_last+rgb_jpeg"`, which suggests a post-collection fix that
shifted observations and dropped edge frames; it is not otherwise documented.

### Frame alignment

Each camera of episode 0 was compared with the native HDF5 trajectory, and each camera of episodes 0 and 1 of the
v3.0 exports with `official-joint-v21`. At every step where the reference camera moves, the offset of the reference
frame closest to the export's frame is counted:

| Export | Episode 0 vs HDF5 | Episodes 0 and 1 vs `official-joint-v21` |
| --- | --- | --- |
| `official-joint-v21` | every camera aligned | — |
| `official-joint-v30` | `cam_high` and `cam_left_wrist` one frame ahead from about step 33 | the same in episode 0; `cam_high` from about step 55 in episode 1 |
| `official-ee` | every camera aligned | `cam_left_wrist` one frame ahead from about step 48 in episode 1 |

"One frame ahead" means that the export's frame at step *t* is the trajectory's frame at *t* + 1, while state and
action stay at *t*. The last frame of such a stream then belongs to no step of the trajectory. Two samples cannot
say how much of the v3.0 exports is affected. Prefer `official-joint-v21`, or check alignment on the episodes you
use; the check is in `scripts/checks/robodojo.py`.

## Caveats

- `capture` is `scripted` for the simulated releases on weaker evidence: each of the 34 training tasks was either
  synthesized from skills with motion planning or, where that was hard, teleoperated in VR, and the
  [paper](https://arxiv.org/abs/2607.04434) (Sections 3.1.2, 4.1.4) does not say how many of each. `official-real` is
  `teleop` (leader-follower arms).
- The v3.0 exports' frame shifts (above) survive conversion; a copy cannot repair them.
- The cameras are AV1, decoded through TensorCodec's dav1d decoder; a random read of an AV1 frame decodes from its
  keyframe. For random-access training, [convert](../usage.md#converting-a-dataset-to-brcd) the selection:
  `encoding="copy"` keeps the AV1 videos byte for byte (a v3.0 file is stored once), and a short-gop encoding trades
  size for random-read cost. Choose streams explicitly: the native `timestamp`, `frame_index` and `index` columns are
  streams too, and each episode's task text is kept in the episode table's `tasks` column.
- The LeRobot exports carry no end-effector poses (joint exports), depth or camera parameters of the HDF5
  trajectories.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction. Scores are the official leaderboard's (score / success rate, three seeds), checked 2026-10-05;
data statements are the XPolicyLab adapter READMEs at commit `5b06740`. Scores belong to models, recipes and
evaluations, not to a data release; these entries also differ in history inputs, action chunking and training budget.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [DM0.5 (OpenDM), Dexmal](https://github.com/XPolicyLab/XPolicyLab/blob/5b0674017b9c1525fd8a9d7c25f2b76cae64e945/policy/OpenDM/README.md#data-processing) | `official-joint-v30` | `all` without `dlc` | Source | 24.90 / 19.34 % | "Latest" export from `main`, not a pinned revision; 20 head frames of memory. v2.1 is also supported by the adapter. |
| [GalaxeaVLA (G0.5), Galaxea AI](https://github.com/XPolicyLab/XPolicyLab/blob/5b0674017b9c1525fd8a9d7c25f2b76cae64e945/policy/G05/README.md#data-processing) | `official-joint-v30` | `all` | Source | 20.23 / 14.88 % | Export named, revision and task population unreported. |
| [KinRT Full35, IIGroup](https://github.com/XPolicyLab/XPolicyLab/blob/5b0674017b9c1525fd8a9d7c25f2b76cae64e945/policy/KinRT/README.md#data-processing) | `official-joint-v30` | `all` | Source | 13.02 / 8.80 % | All 35 directories named; revision unreported. |
| [VLAct](https://huggingface.co/StarVLA/VLAct-Qwen3VL4B-OFT-RoboDojo/blob/9b6579c93836bdd46e90f4d6d42c02adafb73c49/README.md) ([data map](../recipes/vlact.md)) | `official-joint-v21` | `all` | Source | 10.66 / 7.60 % (paper Table 3, leaderboard 2026-08-24) | "35-task RoboDojo LeRobot v2.1 mixture" (`robodojo_v21_all_h50_q99`); revision unreported. |
| [AHA-WAM, RoboDojo team](https://github.com/XPolicyLab/XPolicyLab/blob/5b0674017b9c1525fd8a9d7c25f2b76cae64e945/policy/AHA_WAM/README.md#data-processing) | `official-joint-v21` | `all` | Source | 4.8 | Export named; revision unreported. |
| [Xiaomi-Robotics-1, Xiaomi](https://github.com/XPolicyLab/XPolicyLab/blob/5b0674017b9c1525fd8a9d7c25f2b76cae64e945/policy/Xiaomi_Robotics_1/README.md#data-processing) | `official-hdf5` | — (reference only) | Source | 20.07 / 13.93 % | Converts the HDF5 trajectories to relative end-effector actions; not the `official-ee` export. |
| [Rex-M1 Preview, Futian Lab & VisIncept](https://github.com/XPolicyLab/XPolicyLab/pull/131) | `official-hdf5` | — (reference only) | Family | 33.79 / 27.44 % | Fine-tuned from Xiaomi-Robotics-1 weights with 20 head frames of history; its training data and steps are undisclosed (XPolicyLab PR #131, open). |
| [π0.5, RoboDojo team](https://github.com/XPolicyLab/XPolicyLab/blob/5b0674017b9c1525fd8a9d7c25f2b76cae64e945/policy/Pi_05/README.md#data-processing) | `official-hdf5` | — (reference only) | Source | 11.44 / 6.93 % | Converts the trajectories to LeRobot with the official keys itself; `official-joint-v30` is the same layout, not established as the same data. |

## Checks

<!-- generated:checks -->
- `official-joint-v30`: Episodes 0 and 1 prepared and read. Against the native HDF5 trajectory of episode 0, two of three cameras run one frame ahead of the state for most of the episode; against official-joint-v21, one camera of episode 1 does. [Report](../../reports/robodojo-prepared.json).
- `official-joint-v21`: Episodes 0, 1, 100 and 3,499 prepared within byte budgets and read (cameras, values against the source Parquet, task records, 30-step windows); `action[t] = state[t+1]`, and episode 0's cameras align with its native HDF5 trajectory. [Report](../../reports/robodojo-prepared.json).
- `epishelf`: The conversion read back against official-joint-v21 (first, middle and last step of every stream of every episode); 100 random training windows equal to official-joint-v21's. Read throughput and download time against official-joint-v21. [Report](../../reports/brcd-releases.json).
- `official-ee`: Episodes 0 and 1 prepared and read; episode 0's cameras align with its native HDF5 trajectory, while one camera of episode 1 runs one frame ahead against official-joint-v21. [Report](../../reports/robodojo-prepared.json).
<!-- /generated:checks -->

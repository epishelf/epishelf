# MolmoBot data

[Catalog](../catalog.md) · [Usage](../usage.md) · [Evidence](../catalog.md#evidence)

MolmoBot ([paper, arXiv 2603.16861v3](https://arxiv.org/html/2603.16861v3), [code at `be82891`](https://github.com/allenai/MolmoBot/tree/be82891b50437fb081589fe3be353567241053da))
trains manipulation policies on simulated [MolmoBot-Data](../families/molmobot.md) alone and evaluates them zero-shot
on real Franka (DROID) and RB-Y1 robots. This page maps the paper's data mixtures (Tables 5 and 6) to collections
(`epishelf.recipes["molmobot"]`). Collections are `<config>/<split>`; the Franka mixture names parts within them,
which episode metadata carries (`part`). Scores belong to models and evaluation protocols; they are pointers, not
validation of this release.

<!-- generated:recipe -->
### Franka multitask (Table 5)

Table 5: Pick 20%, pick-and-place fixed height 10%, random height 35%, next-to 20%, colour 15%. The [README command that replicates MolmoBot-DROID](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/README.md#L84-L136) samples `--data_paths` at `--dataset_sample_rates 0.35 0.2 0.1 0.2 0.15`: FrankaPickAndPlaceOmniCamConfig part 1, FrankaPickOmniCamConfig part 0, FrankaPickAndPlaceOmniCamConfig part 0, FrankaPickAndPlaceNextToOmniCamConfig part 2, FrankaPickAndPlaceColorOmniCamConfig part 0, train splits only. 200,000 steps at global batch 1024; per-trajectory then weighted per-frame sampling ([train_init_utils.py](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/olmo/train_init_utils.py#L196-L207): final grasp floor 2, failed grasp x0.5, release after a failed grasp floor 3, going home floor 2).

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [Pick-and-place, random height](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/README.md#L84-L136) | `FrankaPickAndPlaceOmniCamConfig/part1/train`, sample rate 0.35; cameras `randomized_zed2_analogue_1` and `wrist_camera_zed_mini` (the farther ZED 2 instead with probability 0.5); `actions/joint_pos` arm (7) and gripper (1), 16 actions from step + 1; `obs/agent/qpos` arm and the first gripper value | [`molmobot/allenai/FrankaPickAndPlaceOmniCamConfig/train`](../families/molmobot.md) | Source | part 1 of the collection (`where(part=1)`); random height only because part 1 takes Table 5's random-height share (0.35) in the README command; neither the code nor the data labels heights; bulk_download.py fetches the repository's main branch; the revision trained on is not reported |
| [Pick](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/README.md#L84-L136) | `FrankaPickOmniCamConfig/part0/train`, sample rate 0.2; cameras `randomized_zed2_analogue_1` and `wrist_camera_zed_mini` (the farther ZED 2 instead with probability 0.5); `actions/joint_pos` arm (7) and gripper (1), 16 actions from step + 1; `obs/agent/qpos` arm and the first gripper value | [`molmobot/allenai/FrankaPickOmniCamConfig/train`](../families/molmobot.md) | Source | part 0 of the collection (`where(part=0)`); bulk_download.py fetches the repository's main branch; the revision trained on is not reported |
| [Pick-and-place, fixed height](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/README.md#L84-L136) | `FrankaPickAndPlaceOmniCamConfig/part0/train`, sample rate 0.1; cameras `randomized_zed2_analogue_1` and `wrist_camera_zed_mini` (the farther ZED 2 instead with probability 0.5); `actions/joint_pos` arm (7) and gripper (1), 16 actions from step + 1; `obs/agent/qpos` arm and the first gripper value | [`molmobot/allenai/FrankaPickAndPlaceOmniCamConfig/train`](../families/molmobot.md) | Source | part 0 of the collection (`where(part=0)`); fixed height only because part 0 takes Table 5's fixed-height share (0.1) in the README command; bulk_download.py fetches the repository's main branch; the revision trained on is not reported |
| [Pick-and-place next-to](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/README.md#L84-L136) | `FrankaPickAndPlaceNextToOmniCamConfig/part2/train`, sample rate 0.2; cameras `randomized_zed2_analogue_1` and `wrist_camera_zed_mini` (the farther ZED 2 instead with probability 0.5); `actions/joint_pos` arm (7) and gripper (1), 16 actions from step + 1; `obs/agent/qpos` arm and the first gripper value | [`molmobot/allenai/FrankaPickAndPlaceNextToOmniCamConfig/train`](../families/molmobot.md) | Source | part 2 of the collection (`where(part=2)`); parts 0 and 1 are not read; bulk_download.py fetches the repository's main branch; the revision trained on is not reported |
| [Pick-and-place colour](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/README.md#L84-L136) | `FrankaPickAndPlaceColorOmniCamConfig/part0/train`, sample rate 0.15; cameras `randomized_zed2_analogue_1` and `wrist_camera_zed_mini` (the farther ZED 2 instead with probability 0.5); `actions/joint_pos` arm (7) and gripper (1), 16 actions from step + 1; `obs/agent/qpos` arm and the first gripper value | [`molmobot/allenai/FrankaPickAndPlaceColorOmniCamConfig/train`](../families/molmobot.md) | Source | part 0 of the collection (`where(part=0)`); bulk_download.py fetches the repository's main branch; the revision trained on is not reported |

Result (held-out MolmoSpaces simulation (Table 1, oracle success) and 120 real DROID pick-and-place trials in four environments (Table 11)): MolmoBot (H=1) 64.1% average simulation success; 79.2% real-world success against 39.2% for pi0.5-DROID. Table 1's caption says 1,000 episodes per task, Table 10 lists 200 for all but Pick v1.

### RB-Y1 multitask (Table 6)

Table 6, MolmoBot Multitask: Open 20%, Door-open 20%, Pick 30%, Pick-and-place 30%; 100,000 steps at global batch 256 ([README](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/README.md#L214-L242)). Table 6 also lists a door specialist (door 100%) and MolmoBot-SPOC mixtures.

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [Open (cabinets and drawers)](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/olmo/data/synthmanip_presets.py#L27-L101) | Table 6: 20% of MolmoBot Multitask; `--action_preset RBY1_multitask`: base, arms and torso joint targets from `actions/joint_pos_rel` and `joint_pos`, grippers from `joint_pos`; cameras `wrist_camera_r`, `head_camera`, `wrist_camera_l` | [`molmobot/allenai/RBY1OpenDataGenConfig/train`](../families/molmobot.md) | Family | the code's only RB-Y1 command trains on RBY1OpenDataGenConfig/part0 alone, as an example; no command or config gives Table 6's mixture, its parts or splits; matched by task name |
| [Door-open](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/olmo/data/synthmanip_presets.py#L27-L101) | Table 6: 20% of MolmoBot Multitask; `--action_preset RBY1_multitask`: base, arms and torso joint targets from `actions/joint_pos_rel` and `joint_pos`, grippers from `joint_pos`; cameras `wrist_camera_r`, `head_camera`, `wrist_camera_l` | [`molmobot/allenai/DoorOpeningDataGenConfig/train`](../families/molmobot.md) | Family | the code's only RB-Y1 command trains on RBY1OpenDataGenConfig/part0 alone, as an example; no command or config gives Table 6's mixture, its parts or splits; matched by task name |
| [Pick](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/olmo/data/synthmanip_presets.py#L27-L101) | Table 6: 30% of MolmoBot Multitask; `--action_preset RBY1_multitask`: base, arms and torso joint targets from `actions/joint_pos_rel` and `joint_pos`, grippers from `joint_pos`; cameras `wrist_camera_r`, `head_camera`, `wrist_camera_l` | [`molmobot/allenai/RBY1PickDataGenConfig/train`](../families/molmobot.md) | Family | the code's only RB-Y1 command trains on RBY1OpenDataGenConfig/part0 alone, as an example; no command or config gives Table 6's mixture, its parts or splits; matched by task name |
| [Pick-and-place](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/olmo/data/synthmanip_presets.py#L27-L101) | Table 6: 30% of MolmoBot Multitask; `--action_preset RBY1_multitask`: base, arms and torso joint targets from `actions/joint_pos_rel` and `joint_pos`, grippers from `joint_pos`; cameras `wrist_camera_r`, `head_camera`, `wrist_camera_l` | [`molmobot/allenai/RBY1PickAndPlaceDataGenConfig/train`](../families/molmobot.md) | Family | the code's only RB-Y1 command trains on RBY1OpenDataGenConfig/part0 alone, as an example; no command or config gives Table 6's mixture, its parts or splits; matched by task name |

Result (real RB-Y1 door opening (Section 5.1.2)): Door handle grasped in 4 of 9 trials, door opened in 2.

### Outside the catalog

- FrankaPickAndPlaceOmniCamConfig_ObjectBackfill: published, but 'not used to train any of our shared models' (dataset card).
<!-- /generated:recipe -->

## How the Franka mapping was established

Table 5 names tasks, not configurations or parts. The
[README command that replicates MolmoBot-DROID](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/README.md#L84-L136)
lists five `--data_paths` with `--dataset_sample_rates 0.35 0.2 0.1 0.2 0.15`. Pick (20%), next-to (20%) and colour
(15%) are separate configurations; the two FrankaPickAndPlaceOmniCamConfig parts take 0.35 (part 1) and 0.1
(part 0), Table 5's random-height and fixed-height shares. That pairing is the only evidence: neither the code nor
the data labels a part's height, and the README does not say the released checkpoint was trained by exactly this
command. The command reads the train splits (`.../part<N>/train`) that `bulk_download.py` extracts from the
repository's main branch.

What the training code reads per sample, for reference (the trainer's behaviour, not the reader's):

- Cameras: preset `franka_one_random_then_wrist`, `randomized_zed2_analogue_1` and `wrist_camera_zed_mini`
  ([synthmanip_presets.py](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/olmo/data/synthmanip_presets.py#L113)),
  with `--furthest_camera_prob=0.5` choosing the farther ZED 2 instead.
- Actions: preset `franka_joint`, `actions/joint_pos` arm (7) and gripper (1); 16 actions from step + 1
  ([synthmanip_dataset.py](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/olmo/data/synthmanip_dataset.py#L660-L662)).
  The gripper command is on a 0–255 scale (the weighting's `gripper_threshold` is 127.5); not rescaled here.
- State: `obs/agent/qpos` arm and the gripper's first value
  ([synthmanip_dataset.py](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/olmo/data/synthmanip_dataset.py#L735)).
- Normalization from a `--stats_path` file the trainer computes, not the release's `stats/`.
- Frame weighting with `--weighted_sampling`
  ([train_init_utils.py](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/olmo/train_init_utils.py#L196-L207)):
  final grasp floor 2, failed grasp x0.5, release after a failed grasp floor 3, going home floor 2. The paper's
  Section 4.1 summarizes it as retries x3, successful grasps x2 and task completion x2.

To select a part from a collection:

```python
import epishelf

pnp = epishelf.release("molmobot/allenai").select(["FrankaPickAndPlaceOmniCamConfig/train"])
random_height = pnp["FrankaPickAndPlaceOmniCamConfig/train"].where(part=1)  # Table 5's random height, by the README
```

## RB-Y1

Table 6 gives MolmoBot Multitask as Open 20%, Door-open 20%, Pick 30% and Pick-and-place 30%; the collections are
matched by task name only. The README's RB-Y1 command trains on `RBY1OpenDataGenConfig/part0` as an example with
`--action_preset RBY1_multitask` (base, arms and torso from `joint_pos_rel` and `joint_pos`, grippers from
`joint_pos`) and `--camera_preset RBY1_full_with_head_gopro` (`wrist_camera_r`, `head_camera`, `wrist_camera_l`);
no command or config in the code gives Table 6's mixture, its parts or its splits.

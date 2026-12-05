# DROID

Corpus · real · [project](https://droid-dataset.github.io/) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

A general real-robot Franka corpus for training mixtures. DROID has two RLDS releases, 1.0.0 (92,233 episodes) and
1.0.1, and several LeRobot conversions of each; only the conversions are read here.

## Start here

Choose the conversion that matches the DROID release and the fields you need; for 1.0.1, `cadene-1.0.1` keeps every
RLDS field as its own feature.

```python
import epishelf

release = epishelf.families["droid"].release("cadene-1.0.1")
path = "data/droid-1.0.1"
release.download(["all"], local_dir=path, episodes=[0], max_bytes=64 * 1024**2)
dataset = release.load("all", path=path)
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `official-rlds` | rlds | — | [document](https://droid-dataset.github.io/) | reference only | — |
| `cadene-1.0.0` | lerobot-v2.1 | `all` | [cadene/droid](https://huggingface.co/datasets/cadene/droid/tree/c8fbc029c9786fd4377ea20d9535e86d88199c0f) | [sampled](#checks) | — |
| `cadene-1.0.1` | lerobot-v2.1 | `all` | [cadene/droid_1.0.1](https://huggingface.co/datasets/cadene/droid_1.0.1/tree/56b622ac23335c2bb5909e1e3c72416033c65acf) | [sampled](#checks) | — |
| `lerobot-1.0.1` | lerobot-v3.0 | `all` | [lerobot/droid_1.0.1](https://huggingface.co/datasets/lerobot/droid_1.0.1/tree/0eabc778f959c54b8c5aa3626cc1128d2d2e54d4) | [sampled](#checks) | — |
| `robointer` | lerobot-v2.1 | `all` | [InternRobotics/RoboInter-Data](https://huggingface.co/datasets/InternRobotics/RoboInter-Data/tree/0208b79c34eca4d214cdb5d07f5ae0f7cc634340/Annotation_with_action_lerobotv21/lerobot_droid_anno) | [sampled](#checks) | — |
| `molmoact2` | lerobot-v3.0 | `all` | [allenai/MolmoAct2-DROID-Dataset](https://huggingface.co/datasets/allenai/MolmoAct2-DROID-Dataset/tree/e44d3138c64cfeb1c24fbbce087b475fb1233728) | [sampled](#checks) | pre-training ([MolmoAct2](../recipes/molmoact2.md)) |

- `official-rlds`: The official RLDS releases 1.0.0 and 1.0.1 in Google Cloud Storage.
- `cadene-1.0.0`: A 15 Hz LeRobot v2.1 conversion of the 92,233-episode DROID 1.0.0 RLDS release.
- `cadene-1.0.1`: A LeRobot v2.1 conversion of the DROID 1.0.1 RLDS release: every RLDS action/state field, camera extrinsics, three language instructions and success flags as separate features; 180x320 video.
- `lerobot-1.0.1`: LeRobot's v3.0 export of DROID 1.0.1 with the same features as cadene-1.0.1; per-episode correspondence between the two exports is not established.
- `robointer`: RoboInter's DROID episodes with actions, in LeRobot v2.1 at 10 fps: primary and wrist cameras, DROID proprioception under other_information.*, per-frame RoboInter annotations as JSON strings.
- `molmoact2`: Successful DROID 1.0.1 episodes with a valid instruction and idle frames removed; DROID fields as in lerobot-1.0.1. Ai2's MolmoAct2 training export, LeRobot v3.0; language_annotations/ (re-annotated instructions) is not read.
<!-- /generated:releases -->

Each release has one collection, `all`.

- `cadene-1.0.0`: three 180×320 cameras
  (`observation.images.{exterior_image_1_left,exterior_image_2_left,wrist_image_left}`), 8-D `observation.state`, 7-D
  `action` and task labels. Six sampled episodes (0, 1, 23,058, 46,116, 69,174 and 92,232) were compared with the same
  RLDS 1.0.0 records ([report](../../reports/droid-rlds.json)): the lengths and instructions are equal;
  `observation.state` is the RLDS `observation/cartesian_position`, a zero and `observation/gripper_position`, and
  `action` is `action_dict/cartesian_velocity` followed by 1 − `action_dict/gripper_position`, exactly. **The exterior
  cameras are swapped in five of the six**: there `exterior_image_1_left` matches the RLDS's `exterior_image_2_left`
  and the reverse (34–38.5 dB PSNR, against 7–12 dB for other pairings); episode 46,116 is not swapped. The source's
  names are kept. In the same episodes the RLDS's own `action` is `action_dict/cartesian_position` followed by
  `action_dict/gripper_position`, although its features.json describes it as "6x joint velocities, 1x gripper
  position".
- `cadene-1.0.1` (95,600 episodes) and `lerobot-1.0.1` (95,658, 58 more, unexplained) keep each RLDS field as a
  feature: `action.{joint,cartesian}_{position,velocity}`, `action.gripper_{position,velocity}`, `action.original`
  (7-D), the joint, cartesian and gripper state, camera extrinsics, three language instructions,
  `is_episode_successful`, `building`, `collector_id` and `date`. In the sampled episodes the 8-D `observation.state`
  is the joint position followed by the gripper position, and the 8-D `action` is `action.joint_position` followed by
  `action.gripper_position`. Episode 0 of the two exports holds equal values
  ([report](../../reports/vlact-sources.json)).
- `molmoact2` (74,604 episodes): idle frames were removed with the DROID authors' filter (MolmoAct2 paper, Section
  3.3). Its sampled episode 0 is marked successful, has an instruction, and its state is joint position plus gripper
  ([report](../../reports/molmoact2-sources.json)).
- `robointer` (152,986 episodes): `observation.images.primary` is **one exterior camera chosen per episode**, named by
  the per-frame `camera_view` (`exterior_image_1_left` or `exterior_image_2_left`); the other camera is
  `observation.images.wrist`. The 7-D `action` equals `other_information.action_delta_wrist_pose`, and the 7-D `state`
  is the TCP pose (`other_information.observation_tcp_pose6d`) followed by the binary
  `observation_gripper_open_state`. DROID's joint, cartesian and gripper fields are under `other_information.*`;
  RoboInter's annotations (`annotation.*`, `Q_annotation.*`) stay per-frame JSON strings.

Preparation cost differs by layout:

- `robointer` publishes each 1,000-episode chunk as one uncompressed tar (`data/chunk-NNN.tar`, about 240 MB, and
  `videos/chunk-NNN.tar`, about 860 MB). Preparation downloads the chunk tars an episode needs (Hub-verified), extracts
  only the selected episodes to their LeRobot paths, deletes the tars and records their hashes in
  `epishelf-selection.json`: one episode needs a budget of about 1.1 GB and keeps about 10 MB.
- `lerobot-1.0.1` episodes share about 86 MB of Parquet and 500 MB of video per camera with their neighbours: one
  episode needs a budget near 2 GB.
- `molmoact2` episode 0 takes about 0.7 GB, in shared v3.0 files.

## Caveats

- All conversions re-encode video lossily.
- `cadene-1.0.0` swaps the two exterior cameras in some episodes and no rule for which is known: check camera identity
  per episode (against the RLDS, as `scripts/checks/droid_rlds.py` does) when it matters.
- In `cadene-1.0.1`, sampled episodes repeat the collector ID as `date` and the building as `task_category`; the source
  values are kept.
- Many DROID episodes have empty language instructions (episode 0 of 1.0.1 among them); filtering them is a training
  decision.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [VLAct](https://arxiv.org/html/2608.27550v1#S4) ([data map](../recipes/vlact.md)) | `cadene-1.0.0`, `cadene-1.0.1` | `all` | Family | DROID 1.0.0 and 1.0.1 among continued pre-training sources; scores do not isolate DROID | The authors' conversion (renamed cameras, 7-D delta end-effector action) and its revision are unpublished ([statistics script](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/DROID/compute_stats_gr00t_mp.py)). |
| [VLAct](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/DROID/prepare_droid_100.py) | `robointer` | `all` | Source | `DROID_100` in the same mixture links this folder | Revision unreported; the authors add their own modality file. |
| [MolmoAct2](https://arxiv.org/html/2605.02881v1#S6.SS2) ([data map](../recipes/molmoact2.md)) | `molmoact2` | `all` | Source | 30% of the robot pre-/post-training mixture; MolmoAct2-DROID fine-tune: 37.7% MolmoSpaces, 20.6% MolmoBot, 87.1% on five real tasks, 15 trials each (Tables 4–6) | [The mixture](https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7/experiments/launch_scripts/data_mixtures.py) reads an internal copy (`allenai/droid_lerobot`); revision unreported. |

## Checks

<!-- generated:checks -->
- `cadene-1.0.0`: Episode 0 prepared in 13.8 MB; all declared streams read and numeric values equal the source. [Report](../../reports/real-and-plus-sources.json).
- `cadene-1.0.0`: Episodes 0, 1, 23,058, 46,116, 69,174 and 92,232 against the same RLDS 1.0.0 records (GCS, range-read): equal lengths; observation.state is the cartesian position, 0 and the gripper position, action the commanded cartesian velocity and 1 - the commanded gripper position, exactly; instructions equal. Each camera matches one RLDS camera at 34.0-38.5 dB (other pairings 6.7-11.6 dB): the wrist camera always, the exterior cameras swapped in five of the six. [Report](../../reports/droid-rlds.json).
- `cadene-1.0.1`: Episodes 0 and 95,599 (past a 100,000-file repository listing) prepared and read; every non-video feature equals the source Parquet. 8-D state/action are joint position plus gripper; `date` and `task_category` repeat other fields. [Report](../../reports/vlact-sources.json).
- `lerobot-1.0.1`: Episode 0 prepared and read; every non-video feature equals the source Parquet and agrees with cadene-1.0.1. [Report](../../reports/vlact-sources.json).
- `robointer`: Episodes 0 and 152,985 extracted from their chunk tars and read; every non-video feature equals the source Parquet; `primary` is a per-episode exterior camera choice. [Report](../../reports/vlact-sources.json).
- `molmoact2`: One or two episodes prepared and read; numeric values equal the source Parquet. language_annotations/ is not read. [Report](../../reports/molmoact2-sources.json).
<!-- /generated:checks -->

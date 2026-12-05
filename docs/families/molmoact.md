# MolmoAct Dataset

Corpus · real · [paper](https://arxiv.org/abs/2508.07917) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Single-arm Franka demonstrations collected by Ai2 in household and tabletop scenes: a general training corpus, not a
benchmark's train split. Two exports exist, the original and MolmoAct2's re-export with video.

## Start here

Use `allenai` for the original release (the data of the VLAct recipe) and `molmoact2` when you need video and named
absolute and delta end-effector actions (the MolmoAct2 recipe). They are not the same episode population.

```python
import epishelf

release = epishelf.families["molmoact"].release("allenai")
path = "data/molmoact"
release.download(["household"], local_dir=path, episodes=[0], max_bytes=256 * 1024**2)
dataset = release.load("household", path=path)
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `allenai` | lerobot-v2.1 | `household`, `tabletop` | [allenai/MolmoAct-Dataset](https://huggingface.co/datasets/allenai/MolmoAct-Dataset/tree/857e34c4d81fba3a3a45aa4982deec7fd11a5d3c) | [sampled](#checks) | — |
| `molmoact2` | lerobot-v3.0 | `tabletop`, `household` | [allenai/MolmoAct2-MolmoAct-Dataset-Tabletop](https://huggingface.co/datasets/allenai/MolmoAct2-MolmoAct-Dataset-Tabletop/tree/fe932b71549b3f01fc5b89ef8be452ca8f51de68)<br>[allenai/MolmoAct2-MolmoAct-Dataset-Household](https://huggingface.co/datasets/allenai/MolmoAct2-MolmoAct-Dataset-Household/tree/13ac3afd9bb26b0811f493f5c7c825a6582cda3b) | [sampled](#checks) | pre-training ([MolmoAct2](../recipes/molmoact2.md)) |

- `allenai`: Franka demonstrations in LeRobot v2.1 at 10 fps with images stored in Parquet (two external views and a wrist view, 480x640); 7-D state and 7-D action whose frames and conventions the release does not state.
- `molmoact2`: The MolmoAct Dataset subsets re-exported with video: three 480x640 cameras, 7-D state, absolute and delta end-effector actions (`action.abs_ee_action`, `action.del_ee_action`). Ai2's MolmoAct2 training export, LeRobot v3.0; language_annotations/ (re-annotated instructions) is not read.
<!-- /generated:releases -->

Both releases have the collections `household` and `tabletop`.

- `allenai`: the training splits, `household` (5,936 episodes) and `tabletop` (1,966). Cameras are `first_view` and
  `second_view` (external) and `wrist_image`; numeric streams are a 7-D `state`, a 7-D `actions` and the task text. In
  the sampled episodes the state looks like a position, a roll-pitch-yaw orientation and a gripper value, and the
  actions are small per-step changes with a gripper value of 0 or 1 ([report](../../reports/vlact-sources.json));
  VLAct's converter names them `eef_*` and `delta_eef_*`, which is the authors' reading, not a source declaration.
  Images in Parquet make an episode file large (tens of MB).
- `molmoact2`: `tabletop` (2,959 episodes, 20 fps) and `household` (7,529, 15 fps), cameras
  `observation.images.primary`, `secondary` and `wrist`, and a 7-D `observation.state`. MolmoAct2 trains on
  `action.del_ee_action`. In the sampled episodes its first three components equal
  `observation.state[t + 1] - observation.state[t]` exactly (the position change to the next step), while
  `action.abs_ee_action` is not the next state ([report](../../reports/molmoact2-sources.json)). Episode 0 of each
  collection takes 0.4–0.7 GB to prepare, in shared v3.0 files.

## Caveats

- `capture` is `teleop` on weaker evidence: the [MolmoAct paper](https://arxiv.org/abs/2508.07917) (Section 3.2) says
  five full-time operators collected the data on a Franka over two months, without naming the interface.
- `allenai` does not state its state/action frames, rotation convention or gripper units.
- The two releases differ in episode counts and frame rates; do not treat them as the same episodes.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [MolmoAct2](https://arxiv.org/html/2605.02881v1#S3.SS4) ([data map](../recipes/molmoact2.md)) | `molmoact2` | `tabletop`, `household` | Source | 2.5% of the robot pre-/post-training mixture; no isolated score | [The mixture](https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7/experiments/launch_scripts/data_mixtures.py) reads internal copies; revision unreported. |
| [VLAct](https://arxiv.org/html/2608.27550v1#S4) ([data map](../recipes/vlact.md)) | `allenai` | `household`, `tabletop` | Source | Franka continued pre-training source; downstream scores do not isolate it | The authors [re-encode the images to MP4 and rename keys](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/MolmoAct/convert_molmoact_to_lerobot_v21.py); revision unreported. |

## Checks

<!-- generated:checks -->
- `allenai`: Household episode 0 and tabletop episode 1,965 prepared and read; values equal the source. [Report](../../reports/vlact-sources.json).
- `molmoact2`: One or two episodes prepared and read; numeric values equal the source Parquet. language_annotations/ is not read. [Report](../../reports/molmoact2-sources.json).
<!-- /generated:checks -->

# RoboCasa-GR1

Benchmark · simulation · [all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

RoboCasa-GR1 is the RoboCasa tabletop evaluation of a simulated Fourier GR-1 humanoid (arms, waist and dexterous
hands) used to post-train [GR00T N1](https://github.com/NVIDIA/Isaac-GR00T). Its training data is the 24
`gr1_unified.<task>_GR1ArmsAndWaistFourierHands_1000` folders of NVIDIA's GR00T X-Embodiment simulation dataset. This
is a different robot and task set from [RoboCasa](robocasa.md) and [RoboCasa365](robocasa365.md), which use a Panda
mobile manipulator.

## Start here

There is one release, `nvidia`, with one collection per task.

```python
import epishelf

release = epishelf.families["robocasa-gr1"].release("nvidia")
path = "data/gr1"
release.download(["PnPCanToDrawerClose"], local_dir=path, episodes=[0], max_bytes=64 << 20)
episode = release.load("PnPCanToDrawerClose", path=path)[0]
episode.metadata["source_modality"]["action"]  # {'left_arm': {'start': 0, 'end': 7, ...}, ...}
```

## Standard training data

| | Data | Source |
| --- | --- | --- |
| Standard | `nvidia`, all 24 collections: 1,000 demonstrations per task ("We generate 1000 demonstrations for each task using the DexMimicGen system"), which the dataset card lists as "Humanoid robot tabletop manipulation - downsampled: 24k trajectories" among the "datasets used for post-training of GR00T N1". | [GR00T N1, §4.1](https://arxiv.org/html/2503.14734v2#S4.SS1), [dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/blob/ea7ac0b68f87da62f1e726771bba0fe74300802f/README.md) |
| Held out | No demonstrations. The 18 `PosttrainPnPNovel*` tasks use receptacle combinations "unseen in our pre-training data", a statement about GR00T N1's pre-training, not about this release. | [GR00T N1, §4.1](https://arxiv.org/html/2503.14734v2#S4.SS1) |
| Additional | In the same repository, not cataloged: `gr1_arms_waist.*` (10,000 per task, "240k trajectories"). In another repository, not cataloged: the GR00T Teleop Simulation dataset, "1000 human-collected demos per task". | [dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/blob/ea7ac0b68f87da62f1e726771bba0fe74300802f/README.md), [task repository](https://github.com/robocasa/robocasa-gr1-tabletop-tasks/blob/4840e671596f93ca03651524b9f72ffb1aadfeff/README.md#playback-of-demonstration-trajectories) |
| Left open | The budget. The paper's scores post-train on 30, 100 and 300 demonstrations per task (Table 2 uses 100) and those subsets are not published; the VLAct result below uses all 1,000. State the budget with any score. | [GR00T N1, §4.4](https://arxiv.org/html/2503.14734v2#S4.SS4.SSS0.Px2) |

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `nvidia` | lerobot-v2.0 | 24: `PnPBottleToCabinetClose`, `PnPCanToDrawerClose`, `PnPCupToDrawerClose`, `PnPMilkToMicrowaveClose`, `PnPPotatoToMicrowaveClose`, … | [nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/tree/ea7ac0b68f87da62f1e726771bba0fe74300802f) | [sampled](#checks) | fine-tuning |

- `nvidia`: NVIDIA's GR00T simulation data: per task, 1,000 simulated GR-1 (arms, waist, Fourier hands) demonstrations of one RoboCasa tabletop task, a 256x256 ego view at 20 fps, and 44-D state and action laid out by the folder's meta/modality.json.
<!-- /generated:releases -->

Six tasks pick and place an object and close a container (`PnP*Close`); eighteen move a novel object between two
receptacles (`PosttrainPnPNovelFrom<A>To<B>SplitA`). Each folder is a LeRobot v2.0 dataset of 1,000 episodes: one
256×256 ego view (`observation.images.ego_view`), a 44-D `observation.state` and a 44-D `action`, `next.reward`,
`next.done`, and `annotation.human.coarse_action` indexing a task text such as
`unlocked_waist: pick up the can, place it into the drawer and close the drawer`.

LeRobot v2.0 declares the state and action dtype as `object`; epishelf reads their Parquet element type (`float64`)
and records the declaration in the stream semantics. The folder's `meta/modality.json` names the 44 dimensions by
body part (left arm 0–7, left hand 7–13, left leg 13–19, neck 19–22, right arm 22–29, right hand 29–35, right leg
35–41, waist 41–44, for both state and action) and is exposed as `episode.metadata["source_modality"]`.

The repository's other GR-1 folders (`gr1_arms_waist.*`, 10,000 episodes per task, and `gr1_arms_only` /
`gr1_full_upper_body` tasks) are not cataloged.

## Caveats

- `capture` is `scripted`: [GR00T N1](https://arxiv.org/abs/2503.14734) (Section 4.1) generated 1,000 demonstrations per task with DexMimicGen from human
  source demonstrations.
- Units, frames and the action's timing are not stated; in the sampled episodes `action[t]` is not `state[t + 1]`.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [VLAct, Fig. 5(d)](https://arxiv.org/html/2608.27550v1#S4.SS4) ([data map](../recipes/vlact.md)) | `nvidia` | all 24 | Source | 54.0% with all trajectories, 51.0% with 50%, 49.5% with 20% (OFT head) | Folders named in [the download script](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/Robocasa_tabletop/train_files/download_gr00t_ft_data.py), revision unreported; the 20% and 50% subsets are not published. |

## Checks

<!-- generated:checks -->
- `nvidia`: Two of 24 tasks (three episodes) prepared and read; v2.0 `object` features read as float64 with the source modality layout. [Report](../../reports/vlact-sources.json).
<!-- /generated:checks -->

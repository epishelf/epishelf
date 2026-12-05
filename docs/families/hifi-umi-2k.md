# HiFi-UMI-2K

Corpus · real · [paper](https://arxiv.org/abs/2607.25895) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Simple AI's recordings of people manipulating with two handheld, glove-like grippers (a UMI-style interface) and a
head-mounted stereo rig: six cameras (the head pair and two fisheye views per hand), both hands' end-effector poses
from offline stereo-inertial SLAM and marker tracking, and gripper angles.
[`simple-world-lab/HiFi-UMI-2K`](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K) is public under CC
BY 4.0; the card calls it a curated 2,000-hour subset of a corpus over 20,000 hours.

## Start here

There is one release, `simpleai`, with one collection per LeRobot v3.0 folder, named by its chunk (`chunk-0000` for
`chunk-0000/part-0000`); the 398 folders are pinned in a [manifest](../../src/epishelf/catalog/manifests/hifi_umi_2k.json).
A folder keeps each camera in one video file (up to 7.5 GB), so preparing any episode downloads the whole folder,
about 40 GB (20 GB for the last, `chunk-0397`).

```python
import epishelf

release = epishelf.families["hifi-umi-2k"].release("simpleai")
path = "data/hifi-umi-2k"
release.download(["chunk-0397"], local_dir=path, episodes=[0], max_bytes=24 * 1024**3)
dataset = release.load("chunk-0397", path=path)
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `simpleai` | lerobot-v3.0 | 398: `chunk-0000`, `chunk-0001`, `chunk-0002`, `chunk-0003`, `chunk-0004`, … | [simple-world-lab/HiFi-UMI-2K](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/tree/a53b7b5784afdd50b2fda9195c9f724ef75ffdaf) | [sampled](#checks) | — |

- `simpleai`: Simple AI's release: 398 LeRobot v3.0 folders (chunk-NNNN/part-0000) at 25 fps with H.264 video of six 512x640 cameras (head stereo pair, two per hand); 20-D state and action (per hand, right first: position, 6D rotation, gripper angle) with per-dimension validity masks and a per-frame `valid.frame` flag; faces mosaicked.
<!-- /generated:releases -->

The 398 folders hold 482,060 episodes and 192,297,515 frames (2,137 h at 25 fps), by their `meta/info.json`; every
folder has the same features. Each folder's `info.json` also records how it was exported (`state_layout`,
`action_layout`, `video_processing`, `invalid_policy`, `source`), and `meta/modality.json` the slices below.

| Feature | Shape | What it is |
| --- | --- | --- |
| `observation.images.head_main`, `…head_main_stereo_right` | 512×640 H.264 | head stereo pair (`head_main` and its right partner) |
| `observation.images.left_hand_up`, `…left_hand_down`, `…right_hand_up`, `…right_hand_down` | 512×640 H.264 | two fisheye cameras per hand |
| `observation.state` | 20 | right hand then left: position (m), 6D rotation (first two rows of the rotation matrix), gripper angle (rad) |
| `action` | 20 | the same layout, the next state as an absolute target; the last row repeats the last state |
| `observation.state_valid`, `action_valid` | 20 bool | validity per dimension |
| `valid.frame` | bool | whether the frame is recommended for training |

In the sampled episode (`chunk-0397`, episode 0; [evidence](../../reports/humanoid-umi-ego-sources.json)),
`action[t]` equals `observation.state[t + 1]` exactly at every step and the last action equals the last state, as
`action_layout.shift_policy` says; every frame and dimension is valid there, gripper angles stay within 0 to 0.30 rad
and the 6D rotation rows have unit norm. All six cameras decode to 512×640×3; `info.json` declares them
channels first (`[3, 512, 640]`, named `channels`, `height`, `width`), which the reader reorders by the names.

## Caveats

- Rows with `valid.frame` false are kept, with black frames where a camera's frame was missing; filter them in the
  trainer, and recompute normalization statistics on what remains, as the card advises.
- Positions are in a world frame whose origin is arbitrary per recording, with Z aligned with gravity: compare them within
  a recording, not across recordings.
- Faces were mosaicked before encoding (`video_processing.face_anonymization`).
- The card's 2,000 hours and the paper's 482,100+ episodes (Table 3) are approximate; the totals above are summed
  from the folders.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [HiFi-UMI, Section 6.2](https://arxiv.org/html/2607.25895#S6.SS2) | `simpleai` | — | Family | Post-training on UMI data alone against in-domain teleoperation, 160 rollouts each (four tasks on a bimanual Marvin M6 platform): StarVLA-QwenPI 82 vs 86, OpenPI-π0.5 124 vs 119, LingBot-VA 91 vs 92 successes | 3,200 UMI trajectories per task from the source corpus; the paper does not say they are in HiFi-UMI-2K. |
| [HiFi-UMI, Section 6.3](https://arxiv.org/html/2607.25895#S6.SS3) | `simpleai` | — | Family | 4,000-hour pre-training: held-out action error 61% lower over one pass, unseen-task error 41% lower, StarVLA-QwenPI post-training success 18.1 points higher than from a randomly initialized action policy | The 4,000 hours are drawn from the source corpus; their overlap with the 2,000-hour release is not stated. |

## Checks

<!-- generated:checks -->
- `simpleai` (`chunk-0397`): Episode 0 of chunk-0397 (the smallest folder, 20 GB) prepared and read: every non-video feature equals the source Parquet; action[t] equals observation.state[t + 1] at every step and the last action the last state. [Report](../../reports/humanoid-umi-ego-sources.json).
<!-- /generated:checks -->

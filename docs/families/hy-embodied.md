# Hy-Embodied-0.5-VLA-Data

Corpus · real · [paper](https://arxiv.org/abs/2606.14409) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Tencent's bimanual demonstrations recorded by people with a fingertip UMI device tracked by optical motion capture,
the open part (about 20%, its card says) of the data behind Hy-Embodied-0.5-VLA.
[`tencent/Hy-Embodied-0.5-VLA-Data`](https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data) is public
under CC BY 4.0. The card states 70+ tasks with Chinese task strings.

## Start here

Epishelf has no Lance reader, so the only release, `tencent`, is reference-only: it cannot be prepared or loaded.
Each of the 22 tables (`table_000` to `table_021`, about 100 h each) is a Lance dataset (`table_NNN.lance/`, data
files of up to 5.3 GB) beside LeRobot v3.0 metadata (`meta/info.json`, `meta/episodes/`, `meta/tasks.parquet`,
`meta/stats.json`). The card points to Tencent's `LanceTableReader` and to `lance`, `lancedb` and `lerobot-lancedb`
for reading.

```python
import epishelf

release = epishelf.families["hy-embodied"].release("tencent")
release.inspect()  # format, note and source document; release.readable is False
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `tencent` | lance | — | [document](https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data/blob/80cb414b241823a9a276fe3bb67831cd088cb1c5/README.md) | reference only | — |

- `tencent`: Tencent's release: 22 Lance tables, each with LeRobot v3.0 metadata (meta/info.json, episodes, tasks, stats); per frame three JPEG images (head and both wrists, 240x424), a 16-D state (per hand position, quaternion x, y, z, w and gripper) and a 2-D action, at 30 fps.
<!-- /generated:releases -->

The 22 tables hold 250,304 episodes and 233,600,314 frames (2,163.0 h at 30 fps) by their `meta/info.json`, which
agree with the root `tables.parquet` and with the episode rows of `meta/episodes/`; the pinned revision is 20.72 TB.
In the two Lance files read, each episode's rows match its `meta/episodes/` length and are 1/30 s apart
([evidence](../../reports/humanoid-umi-ego-sources.json)).

| Column in the Lance files | Values |
| --- | --- |
| `observation_images_cam_high`, `…cam_left_wrist`, `…cam_right_wrist` | JPEG bytes, 240×424 |
| `observation_state` | 16 `float32`: per hand, left first, x, y, z, qx, qy, qz, qw, gripper |
| `action` | 2 `float32`: the left and right gripper values |
| `episode_index`, `frame_index`, `index`, `timestamp`, `task_index` | bookkeeping; `task_index` into `meta/tasks.parquet` |

## Caveats

- **The column names differ from the card and from `info.json`.** The Lance files name columns with underscores
  (`observation_state`, `observation_images_cam_high`) where both say `observation.state`,
  `observation.images.cam_high`; there is no `task` column, only `task_index`.
- **`action` is not a future target.** In the two Lance files read (16 whole episodes), it equals the state's gripper
  values at the same step in 77 and 83% of rows and is within 0.01 of them in 90%, at most 13.4 off; it equals the
  next step's in under 6%. The card says it is "derived from state". The arm poses have no action.
- **Placeholder rows exist.** The first row of an episode in one file has a single zero byte for each wrist image
  and an all-zero state; check images and states before use.
- Gripper values range from 0 to 90 (units not stated); the frame of the poses is not stated.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [Hy-Embodied-0.5-VLA, Section 6.1](https://arxiv.org/html/2606.14409#S6.SS1) | `tencent` | — | Family | RoboTwin 2.0: 90.9% Clean, 90.1% Randomized (Table 1); without the memory encoder 88.8% / 88.6%, without it and the UMI pre-training 88.1% / 87.9% | Pre-trained on the whole UMI corpus (about 10,000 h), of which this release is about 20%; the paper does not say which part is public. |

## Checks

<!-- generated:checks -->
No release of this family has a reader here.
<!-- /generated:checks -->

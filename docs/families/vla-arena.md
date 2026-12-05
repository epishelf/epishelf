# VLA-Arena

Benchmark · simulation · [paper](https://arxiv.org/abs/2512.22539) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

VLA-Arena ([code](https://github.com/PKU-Alignment/VLA-Arena)) evaluates single-arm Franka policies in a
LIBERO-derived simulator on 11 suites in four domains (Safety, Distractor, Extrapolation, Long Horizon), each at
difficulty levels L0 to L2. Its training data is level-0 human demonstrations, published in three nested sizes (Large
contains Medium contains Small) and several formats.

## Start here

Use `official-openpi`, the openpi LeRobot export, and pick a size; `l0-l` is the Large set (3,018 episodes in its
metadata; its dataset card says 3,000, 50 for each of 60 tasks).

```python
import epishelf

release = epishelf.families["vla-arena"].release("official-openpi")
path = "data/vla-arena-l0-l"
release.download(["l0-l"], local_dir=path, episodes=[0], max_bytes=64 << 20)
episode = release.load("l0-l", path=path)[0]
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `official-openpi` | lerobot-v2.1 | `l0-s`, `l0-m`, `l0-l` | [VLA-Arena/VLA_Arena_L0_S_lerobot_openpi](https://huggingface.co/datasets/VLA-Arena/VLA_Arena_L0_S_lerobot_openpi/tree/d195a5f5aabcbb67ac070abaec6844d1e2c9286c)<br>[VLA-Arena/VLA_Arena_L0_M_lerobot_openpi](https://huggingface.co/datasets/VLA-Arena/VLA_Arena_L0_M_lerobot_openpi/tree/4fd411eb48e05bfc02736e94e69483485a0a69a4)<br>[VLA-Arena/VLA_Arena_L0_L_lerobot_openpi](https://huggingface.co/datasets/VLA-Arena/VLA_Arena_L0_L_lerobot_openpi/tree/8c6cdcac185c7c97582a78f8ad8c2ef3757ce2c7) | [sampled](#checks) | — |
| `official-rlds` | rlds | — | [document](https://huggingface.co/VLA-Arena) | reference only | — |

- `official-openpi`: Official level-0 training demonstrations in openpi's LeRobot v2.1 layout: 256x256 agent and wrist images stored in Parquet, 8-D state, 7-D action, 10 fps.
- `official-rlds`: RLDS and HDF5 copies of the same demonstrations (VLA_Arena_<level>_<size>_rlds / _hdf5).
<!-- /generated:releases -->

Each size of `official-openpi` is its own repository and collection (`l0-s`, `l0-m`, `l0-l`); because the sizes are
nested, a union of them duplicates episodes. Streams are `image` (third-person view) and `wrist_image`, `state`,
`actions` and the task text. An L1 level exists upstream but is not cataloged.

## Caveats

- The dataset card describes the action as "7-DoF continuous control signals (End-effector pose + Gripper)". In the
  sampled episodes the translation components of `actions` take only −1, 0 and 1, the rotation components are 0 and
  the gripper is ±1 ([evidence](../../reports/vlact-sources.json)). The state layout is not declared.
- The card says the third-person images were rotated by 180 degrees at both training and test time.
- The card also says wrist images were discarded, but this export carries a populated `wrist_image` column.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [VLAct, Table 4](https://arxiv.org/html/2608.27550v1#A2.SS1) ([data map](../recipes/vlact.md)) | `official-openpi` | `l0-l` | Source | 54.8% average success over 11 suites (OFT head) | Repository named in [the preparation script](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/VLA-Arena/data_preparation.sh); revision unreported. The released checkpoint uses a PI head. |

## Checks

<!-- generated:checks -->
- `official-openpi` (`l0-l`, `l0-s`): L0 Large episodes 0 and 3,017 and Small episode 0 prepared and read; translation actions take only -1/0/1 in the samples. [Report](../../reports/vlact-sources.json).
<!-- /generated:checks -->

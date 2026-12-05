# ABC-130k

Corpus · real · [project](https://abc.bot/) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Bimanual real-robot teleoperation recordings with structured language: a general training corpus, not a simulator
benchmark's train/evaluation pair.

## Start here

Use `lerobot`, the readable export, when its preserved fields and 224px images suit the workload; the original MCAP
release is reference only.

```python
import epishelf

release = epishelf.families["abc130k"].release("lerobot")
path = "data/abc130k-train"
release.download(["train"], local_dir=path, episodes=[0])  # or a local mirror: release.load("train")
dataset = release.load("train", path=path)
splits = release.select(["train", "validation"])  # Collections over local mirrors, one per split
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `lerobot` | lerobot-v3.0 | `train`, `smoke`, `validation` | [lerobot/abc_130k_v3_train](https://huggingface.co/datasets/lerobot/abc_130k_v3_train/tree/68651e4929d9fb00f798937b2d62617cab5c771d)<br>[lerobot/abc_130k_v3_smoke](https://huggingface.co/datasets/lerobot/abc_130k_v3_smoke/tree/b342a0ff262195d49bae3eece6e3f40c6e1dbe15)<br>[lerobot/abc_130k_v3_val](https://huggingface.co/datasets/lerobot/abc_130k_v3_val/tree/46ca817c39d3df08115a75c31b3cd3867e3d875a) | [sampled](#checks) | — |
| `official` | mcap | — | [document](https://huggingface.co/datasets/XDOF/ABC-130k) | reference only | — |

- `lerobot`: LeRobot's v3.0 export: 224px AV1 cameras and native structured language columns. Not the original MCAP recording.
- `official`: Native MCAP trajectories and separate annotation files.
<!-- /generated:releases -->

`lerobot` publishes each split as its own repository; the collections are `train`, `smoke` and `validation`. Streams
are three RGB cameras, robot state and actions, and the structured `language_persistent` and `language_events` columns,
read as native lists rather than flattened into strings.

## Caveats

- `lerobot` video is lossy 224px AV1; calibration and channel equivalence with the original MCAP recordings are not
  verified.
- `validation` is a dataset partition, not a closed-loop policy evaluation protocol.

## Checks

<!-- generated:checks -->
- `lerobot`: Episode 0 of each split, all streams at first/middle/last positions; three 224px cameras and numeric values checked; structured language columns stay native lists. [Report](../../reports/real-and-plus-sources.json).
<!-- /generated:checks -->

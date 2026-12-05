# Push-T

Benchmark · simulation · [all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Image-based pushing demonstrations with RGB, state and actions, in LeRobot's export.

## Start here

`lerobot` is the only release.

```python
import epishelf

release = epishelf.families["pusht"].release("lerobot")
path = "data/pusht"
release.download(["all"], local_dir=path, episodes=[0, 1])  # or a local mirror: release.load("all")
dataset = release.load("all", path=path)
```

## Standard training data

`lerobot/all` is the published demonstrations: 206 episodes in one split, `train: 0:206`
([meta/info.json](https://huggingface.co/datasets/lerobot/pusht/blob/7628202a2180972f291ba1bc6723834921e72c19/meta/info.json)).
[Diffusion Policy](https://arxiv.org/html/2303.04137v5#S5.SS1) (Table 3) lists 200 proficient-human demonstrations for
Push-T; neither the paper nor the dataset card explains the difference, and which episodes the paper's policies were
fitted on is not established here. The export's split says what the files hold, not a training protocol. The benchmark
holds out no task: the paper scores simulated rollouts "across 3 training seeds and 50 environment initializations"
([§5.2](https://arxiv.org/html/2303.04137v5#S5.SS2)), which are not part of the release, and its text does not say
whether those initializations are disjoint from the demonstrations'.

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `lerobot` | lerobot-v3.0 | `all` | [lerobot/pusht](https://huggingface.co/datasets/lerobot/pusht/tree/7628202a2180972f291ba1bc6723834921e72c19) | [sampled](#checks) | fine-tuning |

- `lerobot`: LeRobot's Push-T demonstrations.
<!-- /generated:releases -->

The release has one collection, `all`. Its split and recorded actions are the source's, distinct from any trainer's
augmentation or normalization.

## Caveats

- `capture` is `teleop`: [Diffusion Policy](https://arxiv.org/abs/2303.04137) lists Push-T's demonstrations as proficient-human (Table 3); the input device
  was not read.
- Do not attach a score from another Push-T conversion because the task name matches; observation settings and
  evaluation protocols also matter.

## Checks

<!-- generated:checks -->
- `lerobot`: Selected image and numeric streams read; bounded offline reopen. [Report](../../reports/pusht-prepared.json).
<!-- /generated:checks -->

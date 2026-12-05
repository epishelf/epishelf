# RLBench

Benchmark · simulation · [paper](https://arxiv.org/abs/1909.12271) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

A third-party LeRobot conversion of RLBench training demonstrations with RGB, state and actions. The original RLBench
pickled demonstrations are not read here.

## Start here

Use `daixianjie`, the only release, when that conversion matches your experiment.

```python
import epishelf

release = epishelf.families["rlbench"].release("daixianjie")
path = "data/rlbench"
release.download(["train"], local_dir=path, episodes=[0])  # or a local mirror: release.load("train")
dataset = release.load("train", path=path)
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `daixianjie` | lerobot-v2.0 | `train` | [daixianjie/rlbench_lerobot_train](https://huggingface.co/datasets/daixianjie/rlbench_lerobot_train/tree/91b64b9f13bd5fca57672154c319d6a736a1efaf) | [sampled](#checks) | — |

- `daixianjie`: A third-party LeRobot conversion of RLBench training demonstrations; not the original pickled demos.
<!-- /generated:releases -->

The release has one collection, `train`. Read its metadata for task labels and the population it holds; source
completeness is not asserted.

## Caveats

- Original simulator pickles, camera regeneration and equivalence to a paper's own demonstration collection are outside
  this integration. A shared benchmark name is not a source match.

## Checks

<!-- generated:checks -->
- `daixianjie`: One episode read. [Report](../../reports/remaining-smoke.json).
<!-- /generated:checks -->

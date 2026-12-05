# BEHAVIOR

Benchmark · simulation · [project](https://behavior.stanford.edu/challenge/) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Human teleoperation demonstrations of the 2026 BEHAVIOR Challenge household tasks, with RGB, depth, robot state and
actions.

## Start here

`official-2026` is the only release: the 2026 challenge recordings. The 2025 export that [Cortex](cortex.md)
annotates is a different source.

```python
import epishelf

release = epishelf.families["behavior"].release("official-2026")
path = "data/behavior"
release.download(["all"], local_dir=path, episodes=[0])  # or a local mirror: release.load("all")
dataset = release.load("all", path=path)
```

## Standard training data

| | Data | Source |
| --- | --- | --- |
| Standard | `official-2026/all`: 20,000 human teleoperation demonstrations, 200 for each of the 100 tasks. "The training instances and human demonstrations (200 per task) are released to the public." | [evaluation and rules](https://github.com/StanfordVL/BEHAVIOR-1K/blob/5d37e4c872127bdae614ff59ab6a81a18fbfedcc/docs/challenge/evaluation.md#evaluation-protocol-and-logistics), [dataset](https://github.com/StanfordVL/BEHAVIOR-1K/blob/5d37e4c872127bdae614ff59ab6a81a18fbfedcc/docs/challenge/dataset.md) |
| Held out | Test instances, which are simulator configurations (initial object states and robot poses) and not demonstrations: per task, 20 public instances "in addition to the 200 human-collected demonstrations" (indices 0–9 for reported results, 10–19 as a test set) and hidden ones for the final evaluation. The rules give the hidden set twice, differently: "indices 20-39 are hidden instances reserved for final evaluation" and "We will hold out 10 more instances". | [evaluation and rules](https://github.com/StanfordVL/BEHAVIOR-1K/blob/5d37e4c872127bdae614ff59ab6a81a18fbfedcc/docs/challenge/evaluation.md#evaluation-protocol-and-logistics) |
| Additional | The same demonstrations as raw HDF5 replay data (`2026-challenge-rawdata`), not cataloged. | [dataset](https://github.com/StanfordVL/BEHAVIOR-1K/blob/5d37e4c872127bdae614ff59ab6a81a18fbfedcc/docs/challenge/dataset.md) |
| Left open | The training data itself: "You may also collect additional data yourself via teleoperation, RL, scripted policies, or other approaches", and privileged information is allowed during training, not during evaluation. | [evaluation and rules](https://github.com/StanfordVL/BEHAVIOR-1K/blob/5d37e4c872127bdae614ff59ab6a81a18fbfedcc/docs/challenge/evaluation.md#challenge-track) |

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `official-2026` | lerobot-v3.0 | `all` | [behavior-1k/2026-challenge-demos](https://huggingface.co/datasets/behavior-1k/2026-challenge-demos/tree/4f50b44796641a4d526a19d9aeadc8aa51e2f2c2) | [sampled](#checks) | fine-tuning |

- `official-2026`: The BEHAVIOR 2026 challenge demonstrations in LeRobot v3.0. Not the 2025 export that Cortex annotates; depth and segmentation decoding need a source-specific profile.
<!-- /generated:releases -->

The release has one collection, `all`: RGB, metric depth, robot state and actions. Inspect the native task labels
rather than inferring a task hierarchy from export row indices.

## Caveats

- Depth is source-declared gray12 video, decoded to metres as float32; the quantization cannot be undone.
- Do not attach Cortex's 2025 annotations to 2026 recordings by matching task or episode numbers. Cortex's
  `behavior/train` collection reads the 2025 export; its check is on the [Cortex](cortex.md) page.

## Checks

<!-- generated:checks -->
- `official-2026`: Selected RGB, depth and numeric streams read. [Report](../../reports/profile-regression.json).
<!-- /generated:checks -->

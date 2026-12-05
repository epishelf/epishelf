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
path = release.prepare("all", "data/behavior", episodes=[0])  # or a local mirror: release.load("all")
dataset = release.load("all", path=path)
```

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

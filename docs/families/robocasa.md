# RoboCasa

Benchmark · simulation · [paper](https://arxiv.org/abs/2406.02523) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Kitchen manipulation demonstrations for RoboCasa, in DAVIAN Robotics' LeRobot v3.0 exports of the human (H50) and
MimicGen (MG_3000) sets. [RoboCasa365](robocasa365.md) and [RoboCasa-GR1](robocasa-gr1.md) are separate families
with their own data and protocols.

## Start here

Start with the H50 export. MG_3000 is a different data choice, not a larger interchangeable copy of the same training
population.

```python
import epishelf

release = epishelf.families["robocasa"].release("davian-h50")
path = release.prepare("all", "data/robocasa-h50", episodes=[0, 1])
dataset = release.load("all", path=path)
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `davian-h50` | lerobot-v3.0 | `all` | [DAVIAN-Robotics/robocasa-H50](https://huggingface.co/datasets/DAVIAN-Robotics/robocasa-H50/tree/7e9802803a02be938683ea3f14e56e877d1c1ef7) | [sampled](#checks) | fine-tuning |
| `davian-mg3000` | lerobot-v3.0 | `all` | [DAVIAN-Robotics/robocasa-MG_3000](https://huggingface.co/datasets/DAVIAN-Robotics/robocasa-MG_3000/tree/534cd107e4c5c770db20140a615a54836645828f) | [sampled](#checks) | — |

- `davian-h50`: DAVIAN Robotics' LeRobot v3.0 export of the RoboCasa human (50 per task) demonstrations.
- `davian-mg3000`: DAVIAN Robotics' LeRobot v3.0 export of the RoboCasa MimicGen (3,000 per task) demonstrations.
<!-- /generated:releases -->

Both releases hold one collection, `all`, with RGB, state, actions and native task labels. They are named
DAVIAN-Robotics exports; choosing the benchmark name alone does not select a data protocol.

## Caveats

- MG_3000's shard metadata is inconsistent. Opt in with `release.load("all", repair_shard_index=True)`; the reader
  validates a unique repair instead of silently rewriting the source.
- No published score is matched to these exports here. Do not transfer scores from official bundles to these
  conversions without checking source equivalence.

## Checks

<!-- generated:checks -->
- `davian-h50`: RGB and numeric reads sampled. [Report](../../reports/profile-regression.json).
- `davian-mg3000`: Shard metadata is inconsistent; `repair_shard_index=True` validates a unique repair instead of changing it silently. [Report](../../reports/robocasa-repair-smoke.json).
<!-- /generated:checks -->

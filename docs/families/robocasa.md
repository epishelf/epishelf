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
path = "data/robocasa-h50"
release.download(["all"], local_dir=path, episodes=[0, 1])
dataset = release.load("all", path=path)
```

## Standard training data

The paper names no single training set. It trains one multi-task policy on each of four datasets and compares them
([§V-A](https://arxiv.org/html/2406.02523v1#S5.SS1)); later work picks one of them.

| | Data | Source |
| --- | --- | --- |
| Standard, per the paper | Either Human-50 ("1250 human demonstrations spanning all 25 atomic tasks, each with 50") or Generated-3000 (72,000 MimicGen demonstrations, 24 atomic tasks × 3,000), and its 300 and 100 per-task subsets. `davian-h50` and `davian-mg3000` are exports of the two (1,293 and 70,513 episodes; not checked against the paper's 1,250 and 72,000). | [paper, §V-A](https://arxiv.org/html/2406.02523v1#S5.SS1) |
| Held out | No demonstrations. Evaluation is 50 trials per task in "five fixed evaluation scenes", "only on unseen object instances", two scenes with unseen styles: simulator-side, not part of a release. | [paper, §V-A](https://arxiv.org/html/2406.02523v1#S5.SS1) |
| Left open | Which dataset and how many demonstrations per task. GR00T N1's 24-task evaluation uses the MimicGen data ("the publicly available dataset of 3000 demonstrations ... generated with MimicGen"), post-training on 30, 100 and 300 demonstrations per task; the subsets are not published. State the dataset and budget with any score. | [GR00T N1, §4.1](https://arxiv.org/html/2503.14734v2#S4.SS1), [§4.4](https://arxiv.org/html/2503.14734v2#S4.SS4.SSS0.Px2) |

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

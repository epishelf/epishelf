# RoboCasa365

Benchmark · simulation · [paper](https://arxiv.org/abs/2603.04356) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Pretraining and target-task demonstrations for RoboCasa365's kitchen tasks: EMBER Lab's six LeRobot v3.0 exports and
the official task bundles, which are reference-only here. RoboCasa365's PandaOmron data and the GR1 tabletop fork
([RoboCasa-GR1](robocasa-gr1.md)) have different contracts and protocols; [RoboCasa](robocasa.md) is a separate family.

## Start here

The readable starting point is `ember`. For a paper that used the official task bundles, use that source rather than
silently substituting Ember.

```python
import epishelf

release = epishelf.families["robocasa365"].release("ember")
path = release.prepare("target-atomic", "data/robocasa365-target-atomic", episodes=[0])
dataset = release.load("target-atomic", path=path)
pretrain = release.select(["pretrain-atomic", "pretrain-composite"])  # Collections over local mirrors
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `ember` | lerobot-v3.0 | 6: `pretrain-mg`, `pretrain-atomic`, `pretrain-composite`, `target-atomic`, `target-composite-seen`, … | 6 repositories ([document](https://huggingface.co/collections/ember-lab-berkeley/robocasa365)) | [sampled](#checks) | fine-tuning |
| `official` | lerobot | — | [document](https://github.com/robocasa/robocasa/blob/4f8a2980def75a55dff96b990745b83540425f09/docs/datasets/using_datasets.md) | reference only | — |

- `ember`: Six flat LeRobot v3.0 exports by EMBER Lab (Berkeley); task_index counts language phrasings, not RoboCasa task classes.
- `official`: Task-specific official pretrain and target bundles, downloaded by RoboCasa's own scripts.
<!-- /generated:releases -->

`ember` keeps each export as its own collection: `pretrain-mg`, `pretrain-atomic`, `pretrain-composite`,
`target-atomic`, `target-composite-seen` and `target-composite-unseen`. Pretraining and target subsets serve different
roles; record which target tasks were actually included in training.

## Caveats

- `capture` is `scripted`, the dominant value: in `ember`, `pretrain-mg` (536,030 episodes) is MimicGen-generated,
  while `pretrain-atomic`, `pretrain-composite` and the three `target-*` collections (57,350 episodes) are human
  teleoperation ([paper](https://arxiv.org/abs/2603.04356)).
- Target composite exports declare no per-frame subtask fields in `meta/info.json`.
- The sampled Ember reads do not establish equivalence to the official task bundles.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [StarVLA-PI, archived 2026-08-30 snapshot](https://github.com/starVLA/starVLA/blob/4507931a625c844404c4a76128fb116536d8ca7c/examples/simBenchmarks/Robocasa_365/README.md#7-archived-local-research-snapshot) | `official` | — (reference only) | Source | 40.64% overall success at 150k steps; target/human seen-34 → 50 tasks, 50 trials each, RoboCasa v1.0.1 | Official bundle source association; exact revisions are unreported. |
| Same StarVLA-PI experiment | `ember` | `target-atomic`, `target-composite-seen`, `target-composite-unseen` are related exports, not a mapped seen-34 selection | Family | Same reported result, **not** an Ember result | Readable alternative only. Conversion equivalence and the experiment's task population are unverified. |

This is a published local research snapshot, not an official leaderboard result. The source warns that complete
configs, checkpoints and logs are not provided there and environment seeds were not forwarded. "Composite-Unseen" is
defined relative to Human300: training on target-50 is not the same as holding those tasks out.

## Checks

<!-- generated:checks -->
- `ember`: RGB and numeric streams of episodes 0 and 1 read in all six subsets. [Report](../../reports/local-smoke.json).
<!-- /generated:checks -->

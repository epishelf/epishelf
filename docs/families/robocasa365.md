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
path = "data/robocasa365-pretrain-atomic"
release.download(["pretrain-atomic"], local_dir=path, episodes=[0])
dataset = release.load("pretrain-atomic", path=path)
human300 = release.select(["pretrain-atomic", "pretrain-composite"])  # Ember's exports of the human pretraining data
```

## Standard training data

RoboCasa365 defines more than one benchmark, and they train on different collections
([benchmarking overview](https://github.com/robocasa/robocasa/blob/8471065f52d088a0070d310c0d6ed599d099089e/docs/benchmarking/benchmarking_overview.md)).
The 16 Composite-Unseen tasks are "unseen in the pretraining data"
([paper, §3.4.2](https://arxiv.org/html/2603.04356v1#S3.SS4.SSS2)): no pretraining collection holds them, and
`target-composite-unseen` is their only demonstrations.

| Benchmark | Trains on | Must not train on | Source |
| --- | --- | --- | --- |
| Multi-task learning, the [official leaderboard](https://robocasa.ai/leaderboard.html) | The human pretraining data (`pretrain_human300`, 300 tasks × 100 demonstrations), which `pretrain-atomic` and `pretrain-composite` export | Everything else: `pretrain-mg` and all three `target-*` collections. "The only RoboCasa data allowed is the `pretrain_human300` dataset, used unaltered. Do not add subtask annotations or finetune on any other RoboCasa data beyond it". Composite-Unseen is evaluated zero-shot. | [leaderboard rules](https://github.com/robocasa/robocasa-web/blob/56b66ad38f0f2ed6c9157ebc31d1ef33385c7c43/leaderboard.html#L251-L293), [multi-task learning](https://github.com/robocasa/robocasa/blob/8471065f52d088a0070d310c0d6ed599d099089e/docs/benchmarking/multitask_learning.md) |
| Foundation model learning | Pretraining on the two human collections and `pretrain-mg` (`pretrain_human300_mg60`), then fine-tuning "independently on three separate splits": `target-atomic`, `target-composite-seen`, `target-composite-unseen`, each evaluated on its own tasks, with 10%, 30% or 100% of the split | Not stated | [foundation model learning](https://github.com/robocasa/robocasa/blob/8471065f52d088a0070d310c0d6ed599d099089e/docs/benchmarking/foundation_model_learning.md), [paper, §4.2](https://arxiv.org/html/2603.04356v1#S4.SS2) |

So `target-composite-unseen` is never training data for a leaderboard result, and is training data only for the
foundation-model benchmark's own Composite-Unseen fine-tuning run. Record which target tasks a model trained on.
`ember`'s two human pretraining collections hold 300 task directories (65 atomic, 235 composite) with 100 to 503
demonstrations each, 32,043 episodes, where the paper counts 300 × 100. The official
[dataset registry](https://github.com/robocasa/robocasa/blob/8471065f52d088a0070d310c0d6ed599d099089e/robocasa/utils/dataset_registry.py#L3021-L3023)
builds `pretrain_human300` from every human demonstration of those 300 tasks, without a per-task limit, so the counts
are consistent; the exports' content is not compared with the official bundles. The leaderboard requires the official
dataset unaltered (`official`, reference only here).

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
`target-atomic`, `target-composite-seen` and `target-composite-unseen`. Pretraining and target collections serve
different roles ([standard training data](#standard-training-data)).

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

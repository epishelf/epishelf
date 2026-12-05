# Bimanual YAM

Corpus · real · [paper](https://arxiv.org/html/2605.02881v1#S3.SS1) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Ai2's teleoperated demonstrations on a bimanual YAM setup, collected with Cortex AI: 32,246 episodes (the MolmoAct2
paper counts 34.5k demonstrations, over 720 hours) of more than 28 household, factory and coffee-shop tasks.

## Start here

There is one release, `molmoact2`, with one collection, `all`. Episodes share large LeRobot v3.0 Parquet and video
files with their neighbours: episode 0 (1,732 steps) took about 0.8 GB to prepare; budget about 2 GB for one.

```python
import epishelf

release = epishelf.families["bimanual-yam"].release("molmoact2")
path = "data/yam"
release.download(["all"], local_dir=path, episodes=[0], max_bytes=2 * 1024**3)  # or a mirror: release.load("all")
dataset = release.load("all", path=path)
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `molmoact2` | lerobot-v3.0 | `all` | [allenai/MolmoAct2-BimanualYAM-Dataset](https://huggingface.co/datasets/allenai/MolmoAct2-BimanualYAM-Dataset/tree/e9f21ae15074330839f2ac25ed4b49d76dfa1f9c) | [sampled](#checks) | pre-training ([MolmoAct2](../recipes/molmoact2.md)) |

- `molmoact2`: Teleoperated bimanual YAM demonstrations at 30 fps: top, left and right 360x640 cameras, 14-D absolute joint state and action. Ai2's MolmoAct2 training export, LeRobot v3.0; language_annotations/ (re-annotated instructions) is not read.
<!-- /generated:releases -->

The cameras are `observation.images.top`, `left` and `right`. `info.json` does not name the 14 dimensions of
`observation.state` and `action`; MolmoAct2 trains on them as absolute joint poses with 30-step chunks
([mixture](https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7/experiments/launch_scripts/data_mixtures.py)).
In the sampled episode `action` differs from both the current and the next `observation.state` at every step, so it
is not a copy or a shift of the state. MolmoAct2's code reads the same demonstrations as 737 per-session
repositories (`data_constants.py`); only the merged repository is cataloged.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [MolmoAct2](https://arxiv.org/html/2605.02881v1#S4.SS1) ([data map](../recipes/molmoact2.md)) | `molmoact2` | `all` | Source | 30% of the robot pre-/post-training mixture; also the MolmoAct2-BimanualYAM fine-tune | No score isolates this dataset; the code reads per-session copies, revision unreported. |

## Checks

<!-- generated:checks -->
- `molmoact2`: One or two episodes prepared and read; numeric values equal the source Parquet. language_annotations/ is not read. [Report](../../reports/molmoact2-sources.json).
<!-- /generated:checks -->

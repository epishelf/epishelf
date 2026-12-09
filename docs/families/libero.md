# LIBERO

Benchmark · simulation · [paper](https://arxiv.org/abs/2306.03310) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Language-conditioned manipulation demonstrations for LIBERO's Spatial, Object, Goal, 10 (Long) and 90 suites,
published in several conversions. For the LIBERO-Plus training corpus see [LIBERO-Plus](libero-plus.md);
[LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO) publishes evaluation definitions only.

## Start here

Start with `epishelf`: IPEC's no-op-filtered four-suite export (`ipec-no-noops`, the data of the StarVLA and VLAct
recipes) in BRCD, the same episodes, values and videos in eight files per suite instead of about 1,300, downloaded faster and
read at least as fast ([comparison](../../reports/brcd-releases.json)). Choose another release when reproducing a recipe that
names it; the recommendation does not make the releases equivalent.

```python
import epishelf

release = epishelf.families["libero"].release("epishelf")
path = "data/libero-spatial"
release.download(["spatial"], local_dir=path, episodes=[0, 1])  # or a local mirror: release.load("spatial")
dataset = release.load("spatial", path=path)
suites = release.select(["spatial", "object", "goal", "10"])  # Collections over local mirrors, one per suite
```

## Standard training data

LIBERO publishes 50 human-teleoperated demonstrations for every task
([paper, §4.4](https://arxiv.org/html/2306.03310v2#S4.SS4)) and has no held-out tasks: a policy is evaluated on the
tasks it was trained on. The four-suite fine-tuning setup below is
[OpenVLA's (Appendix E.1)](https://arxiv.org/html/2406.09246v3#A5.SS1).

| | Data | Source |
| --- | --- | --- |
| Standard | The demonstrations of Spatial, Object, Goal and Long (`10`): 10 tasks × 50 each. OpenVLA re-renders them at 256×256, filters no-op actions and drops demonstrations that fail on replay, leaving 432, 454, 428 and 379 episodes. `ipec-no-noops` holds those four suites with the same episode counts; equivalence beyond the counts is unchecked. | [OpenVLA, Appendix E.1](https://arxiv.org/html/2406.09246v3#A5.SS1) |
| Held out | No demonstrations. The test environments are unchanged and use "the same initial environment configurations provided by the original LIBERO benchmark"; those are simulator files, not part of any release here. | [OpenVLA, Appendix E.1](https://arxiv.org/html/2406.09246v3#A5.SS1) |
| Additional | `90` (`nvidia`): LIBERO-90 "serves as the data source for pretraining" and is not one of the four evaluated suites. The [LIBERO-Plus](libero-plus.md) corpus is another benchmark's additional data. | [paper, §4.2](https://arxiv.org/html/2306.03310v2#S4.SS2) |
| Left open | One policy per suite or one for all four: OpenVLA fine-tunes "on the target task suite"; the StarVLA and VLAct results below train the four jointly. | [OpenVLA, Appendix E.1](https://arxiv.org/html/2406.09246v3#A5.SS1) |

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `nvidia` | lerobot-v3.0 | `spatial`, `object`, `goal`, `90`, `10` | [nvidia/LIBERO_LeRobot_v3](https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3/tree/e5907374380b8f96511957e6ba5582be52a1e179) | [sampled](#checks) | — |
| `ipec-no-noops` | lerobot-v2.1 | `spatial`, `object`, `goal`, `10` | 4 repositories ([document](https://github.com/starVLA/starVLA/blob/4507931a625c844404c4a76128fb116536d8ca7c/examples/simBenchmarks/LIBERO/README.md)) | [sampled](#checks) | — |
| `epishelf` | brcd | `spatial`, `object`, `goal`, `10` | [epishelf/libero-brcd](https://huggingface.co/datasets/epishelf/libero-brcd/tree/bc1f569520d2b5d447b9d460d741124be89245c1) | [sampled](#checks) | fine-tuning |
| `lerobot-video` | lerobot-v3.0 | `all` | [lerobot/libero](https://huggingface.co/datasets/lerobot/libero/tree/a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4) | reader | — |
| `huggingfacevla-images` | lerobot-v3.0 | `all` | [HuggingFaceVLA/libero](https://huggingface.co/datasets/HuggingFaceVLA/libero/tree/86958911c0f959db2bbbdb107eb3e17c5f9c798e) | reader | — |
| `molmoact2` | lerobot-v3.0 | `all` | [allenai/MolmoAct2-LIBERO-Dataset](https://huggingface.co/datasets/allenai/MolmoAct2-LIBERO-Dataset/tree/fe3ead447f44c0ea950396360b304cc2fb6be8f8) | [sampled](#checks) | — |
| `official` | hdf5 | — | [document](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/README.md) | reference only | — |

- `nvidia`: NVIDIA's LeRobot v3.0 conversion of the LIBERO demonstrations, one folder per suite.
- `ipec-no-noops`: IPEC-COMMUNITY's no-op-filtered LeRobot v2.1 release, one repository per suite; the exact no-op predicate and source-frame correspondence are not verified.
- `epishelf`: Epishelf's BRCD conversion of ipec-no-noops, one dataset per suite: the same episodes, values and AV1 videos (copied byte for byte), eight files per suite in place of about 1,300.
- `lerobot-video`: LeRobot's four-suite, 40-task video release; video encoding is lossy and not source-equivalent to other exports.
- `huggingfacevla-images`: HuggingFaceVLA's four-suite LeRobot v3.0 image release; source equivalence is declared by LeRobot, not checked here.
- `molmoact2`: Spatial, Object, Goal and Long in one repository, images in Parquet. Ai2's MolmoAct2 training export, LeRobot v3.0; language_annotations/ (re-annotated instructions) is not read.
- `official`: The authors' robomimic-style HDF5 demonstrations.
<!-- /generated:releases -->

Sources expose RGB, robot state, actions and task labels. `nvidia` and `ipec-no-noops` keep the suites as separate
collections; the other readable releases hold the four suites in one collection, `all`, without a suite column.
`molmoact2` has 1,693 episodes, the same total as IPEC's four suites (432 + 454 + 428 + 379); per-episode
correspondence is unchecked.

## Caveats

- NVIDIA's `90` holds 73 task IDs; it is not the complete LIBERO-90.
- `nvidia/goal` episode 82 is left out by default: one wrist-camera AV1 packet (step 105) is rejected by the dav1d
  decoder, so the episode cannot be read whole; every other packet of the four suites decodes
  ([report](../../reports/libero-nvidia-video-scan.json)). The dataset's `spec["excluded"]` names it, and
  `load(..., keep_excluded=True)` keeps it.
- LIBERO-Pro is an evaluation extension that uses these training releases: its official extra assets are task
  definitions and initial states, not training data ([instructions](https://github.com/Zxy-MLlab/LIBERO-PRO)).
- IPEC's exact no-op predicate and original-frame correspondence are unverified. Matching episode and frame counts do
  not establish identical samples; do not treat the releases as interchangeable without a content comparison.

To train on NVIDIA's four standard suites from one BRCD dataset, convert their union. Suites repeat episode IDs, so
converted IDs are qualified by source, with the local ID kept in `source_episode_id`:

```python
suites = epishelf.families["libero"].release("nvidia").select(["spatial", "object", "goal", "10"])
union = suites["spatial"] | suites["object"] | suites["goal"] | suites["10"]
receipt = union.dataset().convert("libero-brcd", encoding="copy", workers=8)
```

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction. The models differ in pretraining and recipe; these scores are not a controlled comparison of
data releases.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [StarVLA Qwen3-VL OFT](https://github.com/starVLA/starVLA/blob/4507931a625c844404c4a76128fb116536d8ca7c/examples/simBenchmarks/LIBERO/README.md) | `ipec-no-noops` | four, jointly | Source | 96.6% average LIBERO success at 30k steps; 500 trials per suite | Same IPEC repositories; training revisions unreported. |
| [VLAct, Table 1](https://arxiv.org/html/2608.27550v1#S4.SS1) ([data map](../recipes/vlact.md)) | `ipec-no-noops` | four, jointly | Source | LIBERO fine-tuning → 82.6% LIBERO-Plus success (OFT head) | [Its preparation script](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/LIBERO/data_preparation.sh) downloads these repositories; revisions unreported; the released checkpoint uses a PI head. |
| [MolmoAct2, Table 8](https://arxiv.org/html/2605.02881v1#S6.SS3) ([data map](../recipes/molmoact2.md)) | `molmoact2` | `all` | Source | 97.2% average LIBERO success (98.1% MolmoAct2-Think) | [The mixture](https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7/experiments/launch_scripts/data_mixtures.py) names this repository; revision unreported. |
| [GAM, §5.2 / Appendix A.2](https://arxiv.org/html/2606.17046v1) | `ipec-no-noops` | four, separately | Family | Filtered LIBERO → 97.6% LIBERO / 85.5% Plus success | Filter equivalence unverified; GAM's public assets also include depth. |

## Checks

<!-- generated:checks -->
- `nvidia`: Selected streams of episodes 0 and 1 of every suite read; the suites stay distinct. [Report](../../reports/local-smoke.json).
- `nvidia` (`spatial`, `object`, `goal`, `10`): Every video packet of Spatial, Object, Goal and 10 decodes except Goal episode 82's wrist camera (step 105), which the release excludes; `90` was not scanned. [Report](../../reports/libero-nvidia-video-scan.json).
- `ipec-no-noops`: Every frame of both cameras of every episode of the four suites decoded (546,930 camera frames, the excluded episode included): only goal episode 82's wrist-camera steps 104-105 fail, so that episode is excluded. [Report](../../reports/libero-frames.json).
- `ipec-no-noops` (`spatial`): Episode 0 prepared under 64 MiB; an action element read and stream keys enumerated. Values of other suites and source-frame equivalence are unchecked.
- `epishelf`: Every frame of both cameras of every episode of the four suites decoded (546,930 camera frames, the excluded episode included): only goal episode 82's wrist-camera steps 104-105 fail, so that episode is excluded. [Report](../../reports/libero-frames.json).
- `epishelf`: Each suite's conversion read back against ipec-no-noops (first, middle and last step of every stream of every episode; the receipt in the repository). 100 random training windows of `10` equal to ipec-no-noops'; whole download and a selected-episode download (`goal` 0:2) from the Hub, read and compared with the whole dataset. Read throughput and download time against ipec-no-noops. [Report](../../reports/brcd-releases.json).
- `molmoact2`: One or two episodes prepared and read; numeric values equal the source Parquet. language_annotations/ is not read. [Report](../../reports/molmoact2-sources.json).
- Reader scope only, nothing sampled: `lerobot-video`, `huggingfacevla-images`.
<!-- /generated:checks -->

# RoboTwin 2.0

Benchmark · simulation · [paper](https://arxiv.org/abs/2506.18088) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Bimanual demonstrations of RoboTwin 2.0's 50 tasks across robot embodiments, clean and domain-randomized: the
authors' native task/config archives, LeRobot's unified export and StarVLA's per-task LeRobot conversions of the
aloha-agilex demonstrations. [DOMINO](domino.md) publishes its data in the same native layout.

## Start here

Start with `epishelf`: the benchmark's fixed training set, the 50 clean aloha-agilex demonstrations of each task, as
`starvla-clean` holds them (LeRobot v2.1, 4.0 GB) in one BRCD dataset of 11 files instead of 10,404, downloaded faster and
read at least as fast ([comparison](../../reports/brcd-releases.json)); an episode's task is in its ID. It holds the same 2,500
episodes as the authors' clean archives: their joint vectors rounded to float32 ([comparison](#releases)), with
`action[t]` the next step's joint vector. Take the native data
(`official`) for the other embodiments, the domain-randomized demonstrations, every instruction of an episode or the
original camera JPEGs; `download` unpacks its ZIP archives into `<task>/<configuration>/` directories. Choose
`lerobot-unified` only when matching a recipe that names it.

```python
import epishelf

epishelf.download("robotwin2/epishelf")
dataset = epishelf.load("robotwin2/epishelf/all")  # 2,500 episodes; starvla-clean has one collection per task
```

The native data:

```python
import epishelf

release = epishelf.families["robotwin2"].release("official")
path = "data/robotwin2"
release.download(["all"], local_dir=path, episodes=[0], include=["adjust_bottle/aloha-agilex_clean_50"])
dataset = release.load("all", path=path)
release.download(["all"], include=["*/aloha-agilex_clean_50"])  # every task's clean archive, unpacked: 23.8 GB
clean = epishelf.load("robotwin2/official/all", include=["*/aloha-agilex_clean_50"])
```

## Standard training data

The benchmark trains on clean demonstrations only and evaluates in clean (Easy) and domain-randomized (Hard) scenes:
"these two settings differ only in evaluation conditions, while the training setup remains identical"
([paper, Appendix K](https://arxiv.org/html/2506.18088v2#A11)).

| | Data | Source |
| --- | --- | --- |
| Standard | 50 clean aloha-agilex demonstrations of each of the 50 tasks (2,500): `official/all` with `include=["*/aloha-agilex_clean_50"]` over all 50 task directories, or `starvla-clean` (all 50 collections). | [leaderboard](https://github.com/RoboTwin-Platform/robotwin-platform.github.io/blob/293893a47090320f7b29d1b58ca4f466b29ff75c/leaderboard.html#L50): "Training data is fixed to 50 demo_clean trajectories × 50 tasks (2,500 demos total) on Aloha-AgileX, then evaluated 100 trials/task under demo_clean and demo_randomized"; [paper, §4.5](https://arxiv.org/html/2506.18088v2#S4.SS5) |
| Held out | No demonstrations; Easy and Hard are evaluation conditions. The domain-randomized demonstrations are not in the fixed training set, so training on them is another setting than the leaderboard's Hard (clean → randomized) column. | [leaderboard](https://github.com/RoboTwin-Platform/robotwin-platform.github.io/blob/293893a47090320f7b29d1b58ca4f466b29ff75c/leaderboard.html#L50) |
| Additional | `*_randomized_500.zip` (500 domain-randomized demonstrations per task and embodiment), the clean archives of the other embodiments, and `starvla-all`'s `randomized/<task>`: the rest of the authors' pre-collected dataset of over 100,000 trajectories. The paper studies pre-training on domain-randomized data as a separate experiment (§4.3), not as the benchmark. | [paper, §3.2](https://arxiv.org/html/2506.18088v2#S3.SS2), [§4.3](https://arxiv.org/html/2506.18088v2#S4.SS3) |
| Left open | One policy per task or one for all 50: the paper fine-tunes "in the single-task setting"; the leaderboard ranks "Co-train and Single-task SFT" on one board. | [paper, §4.5](https://arxiv.org/html/2506.18088v2#S4.SS5), [leaderboard](https://github.com/RoboTwin-Platform/robotwin-platform.github.io/blob/293893a47090320f7b29d1b58ca4f466b29ff75c/leaderboard.html#L50) |

The official
[download script](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/scripts/download_xpolicylab_data.sh)
fetches `<task>/demo_clean.zip`, the same repository's XPolicyLab-format archive, as the training data. For
`click_bell`, it holds the same 50 episodes as `aloha-agilex_clean_50.zip`: the same seeds, and in four compared
episodes the same camera JPEG bytes and joint vectors, re-packaged as `state[t]` and `action[t] = state[t + 1]` with one
step fewer. The reader here opens the `aloha-agilex_clean_50.zip` layout, not `demo_clean.zip`.

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `official` | robotwin-native | `all` | [TianxingChen/RoboTwin2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/c15cc97be71e35244b6605d2d84c187f8565cc4d/dataset) | [sampled](#checks) | — |
| `lerobot-unified` | lerobot-v3.0 | `all` | [lerobot/robotwin_unified](https://huggingface.co/datasets/lerobot/robotwin_unified/tree/1287871839fae2296bc27b88a5457c3e1eba8e1f) | reader | — |
| `starvla-clean` | lerobot-v2.1 | 50: `adjust_bottle`, `beat_block_hammer`, `blocks_ranking_rgb`, `blocks_ranking_size`, `click_alarmclock`, … | [StarVLA/RoboTwin-Clean](https://huggingface.co/datasets/StarVLA/RoboTwin-Clean/tree/070d3b86d7db06f924702a82725dba0f4d89a433) | [sampled](#checks) | — |
| `epishelf` | brcd | `all` | [epishelf/robotwin2-brcd](https://huggingface.co/datasets/epishelf/robotwin2-brcd/tree/75eae07de7fbd9cd7dadecea94ccb0a387130d78) | [sampled](#checks) | fine-tuning |
| `starvla-all` | lerobot-v2.1 | 100: `clean/adjust_bottle`, `clean/beat_block_hammer`, `clean/blocks_ranking_rgb`, `clean/blocks_ranking_size`, `clean/click_alarmclock`, … | [StarVLA/RoboTwin-Randomized](https://huggingface.co/datasets/StarVLA/RoboTwin-Randomized/tree/188c8b372b8945621726a70f4a9399047a922009) | [sampled](#checks) | — |

- `official`: The authors' native data: per-episode HDF5 files and instructions, published as one ZIP per task and configuration (`<task>/<embodiment>_<clean|randomized>_<count>.zip`) and unpacked by `download` into `<task>/<configuration>/`. Source JPEGs decode to RGB; controller semantics stay native.
- `lerobot-unified`: LeRobot's unified v3.0 export; task_index counts language labels, not the 50 benchmark tasks.
- `starvla-clean`: StarVLA's LeRobot v2.1 conversion of the 50 aloha-agilex clean demonstrations of each task: 15 fps, three 640x480 cameras, 14-D joint state; its converter takes action[t] from the next step's joint vector. The same 2,500 episodes as the authors' clean archives, one step shorter each.
- `epishelf`: Epishelf's BRCD conversion of starvla-clean: its 2,500 episodes in one dataset, values and videos (copied byte for byte) unchanged, ten files in place of 10,404; an episode's task is in its ID (StarVLA/RoboTwin-Clean::<task>@<revision>/<episode>).
- `starvla-all`: StarVLA's LeRobot v2.1 conversion of the aloha-agilex clean (50 per task) and domain-randomized (500 per task) demonstrations, 15 fps, three 640x480 cameras, 14-D joint state.
<!-- /generated:releases -->

**Native data.** The publisher ships `<task>/<config>.zip`; `download` unpacks each archive into the directory
`<task>/<config>/` (the archive's files, without its top-level folder), checked against the archive's Hub hash and
its members' CRCs, and removes the archive. `official/all` holds the directories present in the local mirror; the
reader discovers them, so the sampled task names are not a whitelist. `include=` selects them by relative path or
glob, for `download` and for reading alike (`"*/aloha-agilex_clean_50"`: every task's clean aloha-agilex
demonstrations); a pattern matching nothing is an error. Episode metadata adds `robotwin_task`, `robotwin_config`,
`robotwin_embodiment` and `robotwin_split` (`clean`/`randomized`, from the config name), so collections filter on
them and conversion keeps them. Episode IDs are `<task>/<config>::<config>/<N>`: unique across tasks and splits and
stable for a selection.

Downloading selected episodes (`include=` names one configuration) takes their native HDF5 files and instruction
JSONs from the unpacked mirror when it holds that configuration, else from the archive by range requests, with byte
budgets and content receipts. Instruction lookup works at both task-directory and config-directory depth. The episode's instruction JSON (`seen`/`unseen` lists) is in
`episode.metadata["instructions"]` and, as an `annotation.instructions` record over the whole episode with unknown
availability, converts into the BRCD dataset's annotation layer `layers/source/`. Convert from the unpacked mirror:

```sh
epishelf convert robotwin2/official/all ./robotwin-clean --include "*/aloha-agilex_clean_50"
```

That is the standard training set only when the mirror holds all 50 tasks' directories: the reader takes those
present and the pattern only has to match one, so check for 50 tasks and 2,500 episodes. Adding the randomized
archives builds a different, larger training population
([additional data](#standard-training-data)); keep it in its own dataset and say so with any score:

```sh
epishelf convert robotwin2/official/all ./robotwin-clean-and-randomized \
    --include "*/aloha-agilex_clean_50" --include "*/aloha-agilex_randomized_500"
```

Episode numbers restart in every `<config>/data/` directory. Opening one configuration directory with
`RobotDataset.open(path, backend="robotwin")` keeps IDs `<directory name>/<N>`; a directory holding several (an
extracted tree spanning tasks or splits) names each episode `<config directory relative to it>/<N>` and orders
episodes by directory, so its IDs no longer repeat. Selecting such a tree by `episodes=[N]` is ambiguous and refused.

**StarVLA conversions.** One LeRobot v2.1 dataset per task: `starvla-clean` names collections by task, `starvla-all`
by `clean/<task>` and `randomized/<task>` (`release.select(["clean"])` selects every `clean/<task>`). `clean/<task>`
mostly shares files with `starvla-clean` (10,251 of 10,404 identical). Each holds three 480×640 cameras
(`observation.images.cam_high`, `cam_left_wrist`, `cam_right_wrist`) and a 14-D joint state and action. Against the
pinned native clean archives, **every task of `starvla-clean` is a permutation of its 50 native episodes** (2,500 of
2,500 paired by joint vectors, the native float64 values rounded to float32; `adjust_bottle`'s episode 0 is native
episode 37), one step shorter:
`observation.state[t]` is the native `joint_action/vector[t]` and `action[t]` is `joint_action/vector[t + 1]`, so the
native last vector appears only as the last action (549,787 steps against 552,287). Each episode carries one
instruction, one of the several the native episode holds. Its frames are 480×640 where the archives' JPEGs are
240×320; reduced to that size, 900 sampled frames differ by at most 3.0 of 255 on average, so they show the same
scenes, and where the larger frames come from is not established
([evidence](../../reports/robotwin-starvla-clean.json)). StarVLA's published converter instead writes
`action[t] = vector[min(t + 1, last)]` over every step; the two agree on all but the final step.

## Caveats

- Native and `starvla-clean` episode numbers differ: pair episodes by their joint vectors, as
  `scripts/checks/robotwin_starvla.py` does. `starvla-all` is not compared with the native data.
- The export fixes an alignment the native data leaves open: its sample at step `t` pairs the observation at `t`
  with `joint_action/vector[t + 1]`. To train on the native data with the same supervision, read the vector one step
  ahead of the observation and drop each episode's last observation; pairing the observation with the vector of its
  own step is a different target.
- The archives are not read in place: a path to a ZIP is refused, and `download` unpacks them
  ([why](../design.md#formats-packaging-and-readers)).
- [Cortex](cortex.md)'s referenced collect_100 conversion is not interchangeable with the native archives.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [VLAct, Table 2 Base](https://arxiv.org/html/2608.27550v1#S4.SS2) ([data map](../recipes/vlact.md)) | `starvla-clean` | all 50 tasks | Source | 80.5% Clean / 41.5% Random (OFT head) | StarVLA's own conversion; revision unreported. |
| [VLAct, Table 2 Data Scaling](https://arxiv.org/html/2608.27550v1#S4.SS2) | `starvla-all` | `clean` and `randomized` | Source | 92.5% Clean / 90.8% Random (OFT head) | Mixture `robotwin_all_wrap_32` over `Clean/<task>` and `Randomized/<task>`; revision unreported. |

## Checks

<!-- generated:checks -->
- `official`: `adjust_bottle` and `dump_bin_bigbin` sampled, the latter on five embodiments. [Report](../../reports/robotwin-task-selectors.json).
- `official`: All 510 archive paths of the pinned revision (50 tasks) parse into task, config, embodiment and split.
- `starvla-clean` (`adjust_bottle`): All 50 `adjust_bottle` episodes mapped onto the 50 native episodes of the pinned archive: a permutation, one native step fewer each; `action[t]` is the native vector at `t + 1`. [Report](../../reports/vlact-sources.json).
- `starvla-clean`: Every task against the authors' clean aloha-agilex archive: all 2,500 episodes pair one to one with the 2,500 native ones by joint vectors (native float64 rounded to float32); `observation.state[t]` is the native vector at `t` and `action[t]` at `t + 1`, one native step fewer per episode (549,787 of 552,287 steps); each instruction is one of the native episode's. Frames are 480x640 against the archives' 240x320: reduced to that size, 900 sampled frames differ by at most 3.0 of 255 on average. [Report](../../reports/robotwin-starvla-clean.json).
- `epishelf`: The conversion read back against starvla-clean (first, middle and last step of every stream of every episode); 100 random training windows equal to starvla-clean's; whole download and episodes 1200-1202 downloaded from the Hub, read and compared. Read throughput and download time against starvla-clean. [Report](../../reports/brcd-releases.json).
- `starvla-all` (`randomized/turn_switch`): `randomized/turn_switch` episodes 0 and 499 read. [Report](../../reports/vlact-sources.json).
- Reader scope only, nothing sampled: `lerobot-unified`.
<!-- /generated:checks -->

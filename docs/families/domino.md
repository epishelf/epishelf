# DOMINO

Benchmark · simulation · [paper](https://arxiv.org/abs/2603.15620) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

DOMINO ([code](https://github.com/H-EmbodVis/DOMINO)) evaluates dynamic manipulation, with moving targets, on 35 tasks
built on RoboTwin 2.0, reporting success rate (SR) and a manipulation score (MS). Its training data uses RoboTwin's
native archive layout, so [RoboTwin's](robotwin2.md) native reader opens it.

## Start here

There is one release, `official`; prepare one task/config archive at a time. Configurations are
`<embodiment>_<clean|randomized>_level<k>_<count>`: clean (50 demonstrations) or domain-randomized (200), dynamic
level 1 to 3 (harder motion as `k` grows), and five embodiments: `aloha-agilex` for all 35 tasks, `ARX-X5` and
`franka-panda` for 33, `ur5-wsg` for 32 and `piper` for 23 (936 archives). Preparation range-reads only the selected
episodes from the pinned archive.

```python
import epishelf

release = epishelf.families["domino"].release("official")
path = "data/domino"
release.download(
    ["all"],
    local_dir=path,
    episodes=[0],
    include=["adjust_bottle/aloha-agilex_clean_level1_50"],
    max_bytes=64 << 20,
)
episode = release.load("all", path=path)[0]
episode["joint_action/vector"]  # aloha-agilex: 14-D, per arm 6 joints then the gripper, as in RoboTwin
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `official` | robotwin-native | `all` | [H-EmbodVis/DOMINO](https://huggingface.co/datasets/H-EmbodVis/DOMINO/tree/8da54aa2e08b5b4d691ba79822c92f669144de83/dataset) | [sampled](#checks) | — |

- `official`: Dynamic manipulation tasks in RoboTwin's native layout: `<task>/<embodiment>_<clean|randomized>_level<k>_<count>.zip` (35 tasks, five embodiments, levels 1-3), unpacked by `download` into `<task>/<archive name>/`.
<!-- /generated:releases -->

`download` unpacks each archive into `<task>/<archive name>/` (the archive's own top-level folder leaves the count
out, e.g. `ARX-X5_clean_level1`; the directory keeps the archive's name). `all` reads the directories under
`dataset/` in the local mirror; `include=` selects them by relative path or glob, e.g.
`"*/aloha-agilex_clean_level1_50"`. Episode metadata adds `robotwin_task`, `robotwin_config`,
`robotwin_embodiment`, `robotwin_split` and `robotwin_level`, so collections filter on them. Each episode holds the
RoboTwin native fields: `joint_action/*`, `endpose/*` and the cameras (`observation/<camera>/rgb`, 240×320, with
intrinsics and extrinsics per step; aloha-agilex has `head`, `front`, `left` and `right`, the sampled ARX-X5 archive
no `front`), plus the instruction file. The archives' `_traj_data/` and `video/` folders are not prepared.

## Caveats

- RoboTwin's [native-reader caveats](robotwin2.md#caveats) apply: downloading selected episodes takes their HDF5
  files and instructions only, and the archives are not read in place.
- Units and the timing of `joint_action` relative to the observations are as in RoboTwin and are not converted.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [VLAct, Table 5](https://arxiv.org/html/2608.27550v1#A2.SS2) ([data map](../recipes/vlact.md)) | `official` | clean configurations | Family | 18.50 SR / 34.20 MS on 35 dynamic tasks, clean setting (OFT head) | Trained on `Clean_Dynamic` of the authors' unpublished LeRobot conversion ([README](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/DOMINO/README.md)); embodiment and levels are not stated. |

## Checks

<!-- generated:checks -->
- `official`: Native `adjust_bottle` aloha-agilex clean level-1 episodes 0 and 49 and ARX-X5 randomized level-3 episode 0 range-read; joint vectors equal h5py. [Report](../../reports/vlact-sources.json).
<!-- /generated:checks -->

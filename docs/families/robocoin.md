# RoboCOIN

Corpus · real · [paper](https://arxiv.org/abs/2511.17441) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

A real-robot bimanual corpus ([site](https://flagopen.github.io/RoboCOIN/)) published as one gated LeRobot v2.1
repository per robot and task under the [RoboCOIN organization](https://huggingface.co/RoboCOIN). Epishelf catalogs
the 160 repositories of the AgileX Cobot Magic robot (`Cobot_Magic_*`, 62, and `Agilex_Cobot_Magic_*`, 98), each
pinned at its revision of 2026-10-05 ([manifest](../../src/epishelf/catalog/manifests/robocoin.json)). Other RoboCOIN
robots (Airbot, Galaxea R1, Galbot, Leju, Unitree and more, about 650 repositories) use the same format but are not
cataloged; open a downloaded copy with `RobotDataset.open(path)`.

## Start here

There is one release, `official-agilex`, with one collection per repository. Accept the repository terms on the Hub
before preparing, and check what a repository's `action` means before mixing it with others (see Caveats).

```python
import epishelf

release = epishelf.families["robocoin"].release("official-agilex")
name = "Cobot_Magic_clean_blackboard"
path = "data/robocoin"
release.download([name], local_dir=path, episodes=[0], max_bytes=64 * 1024**2)
dataset = release.load(name, path=path)
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `official-agilex` | lerobot-v2.1 | 160: `Agilex_Cobot_Magic_basket_storage_banana`, `Agilex_Cobot_Magic_basket_storage_bread`, `Agilex_Cobot_Magic_basket_storage_egg_yolk_pastry`, `Agilex_Cobot_Magic_basket_storage_long_bread`, `Agilex_Cobot_Magic_basket_storage_orange`, … | 160 repositories ([document](https://huggingface.co/RoboCOIN)) | [sampled](#checks) | — |

- `official-agilex`: RoboCOIN's AgileX Cobot Magic task repositories (Cobot_Magic_*, Agilex_Cobot_Magic_*), LeRobot v2.1: three cameras, 26-D state/action and per-frame RoboCOIN annotation features. The gated repositories need accepted terms.
<!-- /generated:releases -->

Collections are the repository names without the `RoboCOIN/` prefix, e.g. `Cobot_Magic_clean_blackboard`. Episodes
run at 30 fps with three 480×640 cameras (`observation.images.cam_high_rgb` or `cam_head_rgb`, `cam_left_wrist_rgb`,
`cam_right_wrist_rgb`), a 26-D `observation.state` and `action`, and RoboCOIN's per-frame annotation features
(`subtask_annotation`, `scene_annotation`, end-effector simulated pose, direction, velocity and acceleration classes,
gripper mode, activity and opening scale). The repositories' `annotations/*.jsonl` files (subtask and scene
vocabularies) are not prepared.

## Caveats

- `info.json` does not name the 26 dimensions. VLAct's converter reads dimensions 0–5 and 13–18 as the left and
  right arm joints and 6 and 19 as the grippers; that is the authors' reading, not a source declaration.
- **The meaning of `action` differs between repositories**: in the sampled `Cobot_Magic_clean_blackboard` episode it
  equals `observation.state` at every step (no future command is stored), while in both sampled
  `Agilex_Cobot_Magic_fold_towel` episodes (0 and 99) `action[t]` equals `observation.state[t + 1]` exactly
  ([evidence](../../reports/vlact-sources.json)). Check a repository before treating `action` as a command.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [VLAct](https://arxiv.org/html/2608.27550v1#A8) ([data map](../recipes/vlact.md)) | `official-agilex` | AgileX repositories | Source | AgileX continued-pretraining source; downstream scores do not isolate it | The authors select local folders named `Cobot_Magic_*` or `Split_aloha_*` ([script](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/RoboCoin/compute_stats_gr00t.py)); the repositories and revisions are not listed. |

## Checks

<!-- generated:checks -->
- `official-agilex`: Two repositories (three episodes) prepared and read: `action` equals `observation.state` in Cobot_Magic_clean_blackboard but the next state in Agilex_Cobot_Magic_fold_towel. [Report](../../reports/vlact-sources.json).
<!-- /generated:checks -->

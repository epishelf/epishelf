# Cortex

Annotations · sim + real · [project](https://github.com/InternRobotics/Cortex) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Cortex, a robotics model project, publishes segment-level subgoal and memory annotations over episodes of six other
data families. They are optional labels for existing recordings, not a benchmark and not a replacement for the base
observations and actions. The catalog pins the annotation revision independently of the base data.

## Start here

There is one release, `official`, with one collection per annotated family and split. Preparing a collection fetches
the selected annotation rows only; for AgiBot Beta, Galaxea and BEHAVIOR 2025, `include_media=True` also prepares
the exact camera videos those rows reference.

```python
import epishelf

release = epishelf.families["cortex"].release("official")
path = "data/cortex-behavior"
release.download(["behavior/train"], local_dir=path, episodes=[0], include_media=True, max_bytes=2 * 1024**3)
dataset = release.load("behavior/train", path=path)  # annotation.subgoals, annotation.memory and three cameras
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `official` | jsonl | 11: `agibot/train`, `agibot/val`, `agibot26/train`, `agibot26/val`, `galaxea/train`, … | [Steinate/Cortex](https://huggingface.co/datasets/Steinate/Cortex/tree/1b561c78c94e931b56eb1464158ead5c9445abc5) | [sampled](#checks) | — |

- `official`: Subgoal and memory annotations over other datasets' episodes; the referenced media is resolved separately. Empty validation files stay empty.
<!-- /generated:releases -->

| Collections | Base data | Media | Base-data caveat |
| --- | --- | --- | --- |
| `agibot/train`, `agibot/val` | AgiBot World Beta (real) | `include_media=True`, from a complete local mirror of the task's Beta archives (`hf/agibot-world/AgiBotWorld-Beta`) | Episodes are mapped by the official sorted episode order, checked against frame count and rate; raw Beta is not authenticated as Cortex's unpublished conversion. |
| `agibot26/train`, `agibot26/val` | [AgiBot World 2026](agibot.md) (real) | none | Archive-local IDs do not establish a join with raw 2026 data. |
| `galaxea/train`, `galaxea/val` | Galaxea Open-World Dataset (real) | `include_media=True`, extracting the referenced cameras from local archives (`hf/OpenGalaxea/Galaxea-Open-World-Dataset/lerobot`) | Archive scans can be large. |
| `behavior/train`, `behavior/val` | BEHAVIOR 2025 challenge demos (sim) | `include_media=True`, downloading from the pinned `behavior-1k/2025-challenge-demos` | Requires the exact 2025 export, not the [2026 challenge release](behavior.md). |
| `robotwin/train`, `robotwin/val` | [RoboTwin 2.0](robotwin2.md) (sim) | the local `robotwin2/official/all` mirror, passed as `robotwin_root` | The authors' demo conversion and the missing collect_100 configurations are distinct. |
| `robocerebra/train` | [RoboCerebra](robocerebra.md) (sim) | the local `robocerebra/official/all` mirror, passed as `media_root` | External video alignment is not established. |

Local mirror paths are under `$EPISHELF_DATA_ROOT`. `load` passes the RoboTwin and RoboCerebra mirrors when they
exist; without media, the annotation records read but the cameras do not. `max_bytes` bounds the prepared output and
`max_source_read_bytes` the compressed archive input of a media recipe.

`episodes=[0]` selects annotation row zero, not task-local episode ID zero. Subgoal and memory payloads keep their
source fields and provenance as records. Join them to a base dataset with explicit episode-ID and temporal joins
(`dataset.with_overlay(...)`), and persist the joined records as an [annotation layer](../formats.md#annotation-layers)
with `write_layer`; matching names, lengths or row numbers is not proof of alignment. Unknown availability must not
be treated as information available to an online policy; see
[records and native meaning](../usage.md#views-records-and-native-meaning).

## Caveats

- Strict alignment fails rather than truncating silently: besides the RoboTwin mismatch under [Checks](#checks), one
  RoboCerebra video is shorter than its annotation extent.
- The released annotations are not a complete verified training corpus; base conversions and joins remain
  source-specific.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [Cortex authors](https://github.com/InternRobotics/Cortex) | `official` | family-specific train/val collections | Partial | Project experiments; no score attributed to the exact resolved combination | Base conversions and joins remain source-specific; matching labels does not establish matching observations/actions. |

## Checks

<!-- generated:checks -->
- `official` (`agibot/train`): AgiBot Beta: labels and three cameras prepared for one task episode with the official sorted-ID mapping; not authenticated as Cortex's unpublished conversion. [Report](../../reports/cortex-beta-prepared.json).
- `official` (`galaxea/train`): Galaxea: one archive-backed labels/cameras episode prepared and read. [Report](../../reports/cortex-galaxea-prepared.json).
- `official` (`behavior/train`): BEHAVIOR: one episode's labels and three RGB cameras read from the exact public 2025 export; label interval inconsistencies remain. [Report](../../reports/cortex-behavior-smoke.json).
- `official` (`robotwin/train`): RoboTwin: the authors' ten-episode converted demo read; the native first episode has 171 frames against a 170-frame label, so strict raw alignment fails. [Report](../../reports/cortex-robotwin-demo-smoke.json).
<!-- /generated:checks -->

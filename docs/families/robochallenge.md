# RoboChallenge

Benchmark · real · [Table30 card](https://huggingface.co/datasets/RoboChallenge/Table30/blob/d5efc192f7efa5a2d55bdab4b5d74afea49c7afc/README.md) ·
[Table30v2 card](https://huggingface.co/datasets/RoboChallenge/Table30v2/blob/c4034ca5565cfd46cf724fc48cebaf97e331d89f/README.md) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

## Start here

The `robochallenge` backend opens extracted UR5 demonstrations. The catalog covers six Table30 tasks
(`arrange_fruits_in_basket`, `hang_toothbrush_cup`, `set_the_plates`, `shred_scrap_paper`, `sort_books`,
`stack_color_blocks`) and three Table30v2 tasks (`arrange_fruits`, `item_classification`, `shred_paper`).
Collections are `ur5/<task>` under each release. The task repositories' revisions are pinned in the catalog.

```python
import epishelf
from epishelf import RobotDataset

dataset = epishelf.load(
    "robochallenge/table30/ur5/stack_color_blocks",
    path="data/task_table30_stack_color_blocks",  # extracted repository with raw/<task>/data/episode_*
    episodes=[0],
)
episode = dataset[0]
episode["joint_positions"][0]
episode["annotation.subtasks"].at(100)
dataset.reader.skipped  # IDs and reasons for rejected episodes

dataset.convert("data/robochallenge-sample", encoding="copy", threads=1)
converted = RobotDataset.open("data/robochallenge-sample")
converted[0]["wrist"][0]  # decoded RGB from the original, unchanged MP4
```

Direct opening uses `RobotDataset.open(path, backend="robochallenge")`. Accepted roots are the parent of the
repositories, a repository, `raw/`, a task directory, or one episode directory. Release detection uses the complete
camera filename pair; `release="table30"` or `"table30v2"` requires that pair. `repo=` supplies repository identity
when its name is absent from the path; catalog loading supplies it. The local reader accepts either
`<task>/meta/task_desc.json` or `<task>/task_desc.json` (the latter in the sampled files). Conflicting copies fail
validation. `meta/task_info.json`, when present, is retained too.

Episodes sort lexically by repository, task and episode directory (the source's episode numbers are zero-padded).
`episodes=` selects positions in that order **before** validation, retains sorted order, and never replaces a failed
selection. IDs are `<repo>/<task>/<episode_directory>`; metadata also exposes `repo`, `task` and `episode_id`.
Without a repository identity the ID is `<task>/<episode_directory>` and `repo` is null.

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `table30` | jsonl | 6: `ur5/arrange_fruits_in_basket`, `ur5/hang_toothbrush_cup`, `ur5/set_the_plates`, `ur5/shred_scrap_paper`, `ur5/sort_books`, … | 6 repositories ([document](https://huggingface.co/datasets/RoboChallenge/Table30/blob/d5efc192f7efa5a2d55bdab4b5d74afea49c7afc/README.md)) | [sampled](#checks) | — |
| `table30v2` | jsonl | `ur5/arrange_fruits`, `ur5/item_classification`, `ur5/shred_paper` | [RoboChallenge/task_table30v2_arrange_fruits](https://huggingface.co/datasets/RoboChallenge/task_table30v2_arrange_fruits/tree/4a51e1b8441b0da20c46caf30917c309db8dff77)<br>[RoboChallenge/task_table30v2_item_classification](https://huggingface.co/datasets/RoboChallenge/task_table30v2_item_classification/tree/4e86cd9e9d0737b9708b11a92e6077debde029f5)<br>[RoboChallenge/task_table30v2_shred_paper](https://huggingface.co/datasets/RoboChallenge/task_table30v2_shred_paper/tree/ad2685ab74d459d039faf2e2083eadfcb38e5164) | [sampled](#checks) | — |

- `table30`: UR5 states and two RGB MP4s per episode; raw integer gripper, task instructions and timed labels.
- `table30v2`: UR5 states and two RGB MP4s per episode; measured gripper_width in metres.
<!-- /generated:releases -->

## Streams and semantics

The cards describe one state row per video frame. Each numeric stream and camera uses the same ordinal
`episode/frame` clock. There is no action stream, timestamp rescaling, pose transformation, or resampling.

| Stream | Source and representation | Documented meaning |
| --- | --- | --- |
| `joint_positions` | `joint_positions`, float64 (6,) | Radians, ordered from base toward the end effector |
| `ee_position` | `ee_positions[:3]`, float64 (3,) | Position relative to the arm base; UR5 card does not state distance units |
| `ee_quaternion` | `ee_positions[3:7]`, float64 (4,) | Quaternion in x, y, z, w order; values are not normalized |
| `gripper` | Table30 only, int64 scalar | Raw scale: 0 open, 255 closed; no width conversion |
| `gripper_width` | Table30v2 only, float64 scalar | Measured width in metres |
| `timestamp` | float64 scalar, unchanged | Cards say milliseconds; see discrepancy below |
| `global`, `wrist` | RGB HWC uint8 | Camera roles documented by the cards |
| `annotation.instruction` | One episode-wide record | The `prompt` plus the complete task description |
| `annotation.subtasks` | Records from `label_meta.steps` | Frame scopes, stage text and original segment/stage payloads |
| `annotation.state_fields` | One record per row with additional fields | Unknown state fields retained unchanged, without invented semantics |

Table30 uses `global_realsense_rgb.mp4` and `handeye_realsense_rgb.mp4`; Table30v2 uses `cam_global_rgb.mp4` and
`cam_arm_rgb.mp4`. The sampled files are respectively 1280×720 and 640×480, at 30 fps. Dimensions come from each
video's header. The reader demuxes MP4 samples for their actual presentation times, sorts them into presentation
order, and checks sample count and strictly increasing PTS before exposing the video. It does not derive PTS from
state timestamps or assume a constant rate. `encoded` supplies the original file, times and 0.1 ms tolerance to
generic BRCD `copy` conversion. No pixel decode is needed for these references.

Table30 documents base axes as x front-to-back, y left-to-right, z upwards; Table30v2 does not state the axis
directions. The cards call the state columns "control" but describe proprioception; they do not establish target
commands, controller mode or action/observation lag. Epishelf exposes state values, without claiming action semantics.

## Observed conventions and limits

- Sampled timestamps are around 1.7 billion with roughly 0.033 increments, consistent with Unix seconds and the
  episode metadata, despite both cards saying milliseconds. This is an observation, not a unit correction: the
  timestamp stream has no asserted units or physical time index. Camera/state pairing is ordinal, based on the
  per-frame source schema and count validation; this does not prove hardware synchronization.
- The cards do not document `label_meta`. Sampled segments have `start_frame`, `end_frame` and
  `frame_count == end_frame - start_frame + 1`, establishing inclusive end frames for this mapping. The reader checks
  that equality and episode bounds, then exposes `[start_frame, end_frame + 1)`. `action_index` selects the stage
  within the corresponding track's `action_stages`; source seconds, indices, colors and other fields stay in the
  payload/metadata. Overlaps and gaps are preserved. Label availability and evidence timing are unknown, so causal
  use is refused. Missing labels produce an empty stream, not fabricated subtasks.
- Opening counts state lines and compares them with `episode_meta.frames` and both MP4 header frame counts. Empty,
  mismatched or malformed metadata/media episodes are skipped, with a warning and `{id, reason}` entries in
  `dataset.reader.skipped` and `dataset.spec["skipped"]`; conversion records that spec. Numeric schema or packet/PTS
  errors discovered when reading fail explicitly. No complete video corruption scan is claimed by header checks.
- All task/episode metadata is retained, including calibration and raw `label_meta`. Unknown state fields are
  records; additional video files are listed as unmapped. BRCD conversion preserves metadata as episode-table
  columns (nested objects as JSON text) and records in its source annotation layer. Use the converted source's
  `episode_metadata()` to retrieve those columns.
- Opening a whole repository validates all its candidates; use `episodes=` or an episode directory for a bounded
  sample. The input files should remain immutable after indexing. Mixing releases requires explicit stream
  selection for conversion, because their gripper streams have different names and meanings.
- Acquisition of the publishers' split tar files is not implemented. Extract the UR5 files before loading; the
  catalog does not claim preparation, other embodiments, all 30 tasks, or throughput.

## Published use and results

No model score is attributed to these nine extracted UR5 subsets here.

## Checks

<!-- generated:checks -->
- `table30`: Episode 0 from each of six UR5 repositories converted to BRCD with copy encoding; every numeric value, metadata and annotation equal on reopen, episode boundaries checked, MP4 bytes/PTS unchanged and first/middle/last decoded frames equal. [Report](../../reports/robochallenge-sources.json).
- `table30v2`: Episode 0 from each of three UR5 repositories converted to BRCD with copy encoding; every numeric value, metadata and annotation equal on reopen, episode boundaries checked, MP4 bytes/PTS unchanged and first/middle/last decoded frames equal. [Report](../../reports/robochallenge-sources.json).
<!-- /generated:checks -->

`tests/test_robochallenge.py` generates tiny MP4s and JSONL episodes for both releases, including irregular PTS,
inclusive labels, missing labels, extra fields, and count mismatches. It checks native values, stable ordering,
pickle/reopen behavior and BRCD copy preservation. Run the real-source check with:

```sh
PYTHONPATH=src uv run --no-sync python scripts/checks/robochallenge.py SOURCE_ROOT BRCD_DESTINATION
```

This selects episode 0 of each repository explicitly, compares all numeric rows against JSONL, checks annotation
bounds and metadata, hashes copied MP4 bytes, and compares decoded frames after reopening. It covers those nine
episodes, not the complete releases or their performance.

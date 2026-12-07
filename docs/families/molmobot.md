# MolmoBot-Data

Corpus · simulation · [paper](https://arxiv.org/html/2603.16861v3) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Ai2's simulated manipulation data for MolmoBot: scripted experts drive a Franka FR3 (DROID setup) and a Rainbow RB-Y1
mobile manipulator through procedurally generated MolmoSpaces scenes, one configuration per task. Policies trained
only on it are evaluated zero-shot on real robots ([recipe](../recipes/molmobot.md)). Licence: ODC-BY 1.0; the
Objaverse assets in the scenes keep their own licences, and the publisher lists the packages whose objects all allow
commercial use in `commercial_episodes.parquet` (reference only here, see [caveats](#caveats)).

## Start here

Start with a val split: one or two shards, under 3 GB. `download` unpacks the publisher's shard tars into its own
layout, `<config>/part<N>/<split>/house_<N>/`, the layout of the publisher's `bulk_download.py`, so its training code
reads the same directory. A train split is hundreds of shards of about 2.1 GB each; `include` selects houses by
`part<N>/<split>/house_<N>` (globs), and each selected part's trajectory index and statistics come with them. A
collection with some of its houses is marked `partial`.

```sh
epishelf download molmobot/allenai/FrankaPickOmniCamConfig/val
epishelf download molmobot/allenai/FrankaPickOmniCamConfig/train --include 'part0/train/house_1*' --dry-run
```

```python
import epishelf

dataset = epishelf.load("molmobot/allenai/FrankaPickOmniCamConfig/val")
episode = dataset[0]  # part0/house_<N>/batch_<b>_of_<n>/traj_<i>
episode["actions/joint_pos/arm"], episode["obs/sensor_data/wrist_camera_zed_mini"]
episode["annotation.tasks"].records[0].payload["tasks"]  # [obs_scene.task_description]
```

Parts the publisher did not post-process are not downloaded ([unprocessed parts](#unprocessed-parts)); the plan lists
them as skipped. The RBY1Pick, RBY1PickAndPlace and RBY1Open val splits consist only of such parts and have no
collection: take RB-Y1 samples from DoorOpening val or a few train houses. `download --episodes` is refused for this
release: packages hold several trajectories and nothing numbers episodes globally.

## What is in it

Each configuration has a train and a val split (ObjectBackfill: train only), published as shard tars
(`<config>/<split>_shards/NNNNN.tar`) indexed by `<config>/<split>_pkgs-00000-of-00001.parquet`: one row per package
with its shard, byte offset, size, decompressed size and part. A package is one house (scene) of one part, a
zstd-compressed tar of `house_<N>/trajectories_batch_<b>_of_<n>.h5` files and one MP4 per trajectory and camera.
Parts are generation runs; house numbers repeat across parts, so episode IDs carry the part.

| Configuration | Robot | Train packages / shards | Val packages | Paper's Table 3 row: episodes, hours |
| --- | --- | --- | --- | --- |
| `FrankaPickOmniCamConfig` | Franka | 73,291 / 753 | 194 | Pick: 781.8k, 1,042 h |
| `FrankaPickAndPlaceOmniCamConfig` | Franka | 92,543 / 1,598 | 239 | Pick-and-Place: 554.2k, 2,638 h |
| `FrankaPickAndPlaceNextToOmniCamConfig` | Franka | 58,074 / 592 | 90 | PnP Next-To: 182.7k, 1,022 h |
| `FrankaPickAndPlaceColorOmniCamConfig` | Franka | 5,341 / 92 | 115 | PnP Color: 28.6k, 138 h |
| `FrankaPickAndPlaceOmniCamConfig_ObjectBackfill` | Franka | 26,231 / 140 | — | not in the paper |
| `DoorOpeningDataGenConfig` | RB-Y1 | 16,998 / 394 | 104 | Door-open: 79.0k, 429 h |
| `RBY1OpenDataGenConfig` | RB-Y1 | 10,522 / 120 | 22 | Open: 46.6k, 192 h |
| `RBY1PickDataGenConfig` | RB-Y1 | 30,750 / 205 | 51 | Pick: 62.3k, 184 h |
| `RBY1PickAndPlaceDataGenConfig` | RB-Y1 | 9,905 / 70 | 27 | Pick-and-Place: 14.8k, 58 h |

Package counts include each part's non-episode packages. [Table 3](https://arxiv.org/html/2603.16861v3) totals
1.7M episodes and 5,704 h; it names tasks, not configurations (matched here by task and robot), and the paper pins
no dataset revision, so its counts are not this release's. The train shards total about 8.7 TB.

## Streams

Stream names are the HDF5 paths inside `traj_<i>`. Every per-step dataset has the trajectory's T rows.

| Stream | Kind | What it holds |
| --- | --- | --- |
| `actions/<key>/<move group>` | action | `commanded_action`, `joint_pos`, `joint_pos_rel`, `ee_pose`, `ee_twist`: JSON per step, one float64 stream per move group (`arm`, `gripper`, `base`; RB-Y1: `left_arm`, `right_arm`, `left_gripper`, `right_gripper`, `torso`, `head`, `base`) |
| `obs/agent/qpos/<group>`, `obs/agent/qvel/<group>` | state | the same, for joint positions and velocities |
| `<stream>.present` | source | bool per step: whether the JSON row holds that key. Absent values are NaN (False for booleans) |
| `obs/extra/task_info/<key>`, `obs/extra/grasp_state_<object>/<gripper>/<key>` | source | JSON leaves; booleans as bool, numbers as float64, anything else (strings) as a record per step |
| `obs/extra/*`, `obs/sensor_param/<camera>/*`, `env_states/articulations/<robot>`, `rewards`, `success`, `terminated`, `truncated`, `fail` | source | numeric arrays as stored |
| `obs/sensor_data/<camera>` | image | the camera's H.264 video decoded to RGB, frame *i* at step *i* (Franka 624x352, RB-Y1 1024x576) |
| `annotation.tasks` | record | one record over the episode: `tasks` = [`task_description`] and the other `obs_scene` fields |

Every step stream has a time index *i* x `policy_dt_ms` from the episode's own `obs_scene`: 66 ms for the Franka
configurations and some RB-Y1 parts, 100 ms for others (RBY1Pick part 0 is 66 ms, part 2 is 100 ms). The videos'
container times are *i* x 20/303 s; frames are taken by order, not by time. Episode metadata holds the part, house,
batch, trajectory, length, the trajectory's `stats/` and `frozen_config` as base64 text. Episodes are the
trajectories the trajectory index lists, which `valid_traj_mask` marks valid.

**Alignment.** The publisher states it ([molmospaces docs/data_format.md](https://github.com/allenai/molmospaces/blob/735138876887eb64650742631b8dda841dd264bf/docs/data_format.md)):
"the `i`-th state corresponds to the `i+1`-th action. This means that the first action is dummy and should not be
used. Furthermore, a special `done` sentinel action is used during datagen, which is also included as the last
action." Rows are read as stored; the first `commanded_action` row is `{}` and the last rows of the other action
datasets are `{}` (their `.present` is False there). Dropping the dummy and the sentinel is the trainer's choice: an
action window that reaches the episode's end holds the sentinel's NaN row, and `boundary="clamp"` repeats it, so
mask with `.present` or end windows one step early.

## Download and opening costs

A whole download fetches the selected packages by HTTP range requests at the pinned revision, one request per run of
packages adjacent in a shard (a whole shard when all of its packages are selected), and streams each package through
zstd and tar into its directory, never holding a package in memory or on disk packed. Planning fetches the split's
package index (Parquet, about 1 MB, checked against its Hub hash) and installs it beside the split only when
unpacking. The plan (`--dry-run`, which writes nothing) gives the packages, the compressed bytes requested
(`max_bytes` bounds them), the decompressed bytes as indexed, what is already present and the parts skipped.
Integrity: a whole-shard request is checked against the shard's SHA-256 on the Hub before its packages are
published; other requests are checked by the shard's tar header before each package (its checksum, name and size)
and by decoding (the zstd frames carry no checksum; the inner tar's headers are checked). Each package is unpacked
into a staging directory and renamed into place, then appended to `<config>/.epishelf-unpack/<split>.jsonl` (the
source's revision, then per package its shard, offset, size and files); a rerun skips recorded packages whose files
are present, redoes the rest, and refuses a receipt of another revision. A collection is marked partial when houses
or processed parts that the package index lists are absent.

Opening lists the episodes and their lengths from each split directory's `valid_trajectory_index.json`; views and
`stream_lengths` open only the first episode, to learn which names are step streams. For training, convert once:

```sh
epishelf convert molmobot/allenai/FrankaPickOmniCamConfig/train franka-pick --encoding copy \
  --stream obs/sensor_data/randomized_zed2_analogue_1 --stream obs/sensor_data/wrist_camera_zed_mini \
  --stream actions/joint_pos/arm --stream actions/joint_pos/gripper \
  --stream obs/agent/qpos/arm --stream obs/agent/qpos/gripper --stream annotation.tasks --workers 8
```

Name the streams: trajectories of one configuration do not all have the same JSON keys (`actions/joint_pos_rel/base`
appears in some only), and conversion refuses a stream that some episodes lack. Leave `--rate` out where parts
differ in `policy_dt_ms`; each episode's time index is kept.

Measured on `FrankaPickOmniCamConfig/val` (379 episodes, 27,989 steps; the two cameras,
actions, state, outcome and task record MolmoBot-DROID trains on; 8 workers of one encoder thread):

| | Time | Size | Random training windows per second |
| --- | --- | --- | --- |
| Download and unpack | 51 s (network-bound) | 799 MB of shards, 1,048 MB unpacked | 8.9 from the unpacked files |
| `--encoding copy` | 32 s | 91 MB | 17.6 |
| `--encoding mp4/h264:crf=18` | 102 s | 546 MB | 55.7 |

`copy` keeps the source's video files: all 55,978 copied frames are identical to the source's.
A window is 16 actions and both cameras at the anchor, 300 drawn at random and read in one process; reading the
unpacked files opens the episode's HDF5 file and video headers each time, and the H.264 conversion writes a keyframe
every two frames (`gop=2`) where the copied videos keep the source's ([report](../../reports/molmobot-sources.json)).

## Caveats

- **Depth.** Depth videos (H.264 `gbrp`) are not read; the publisher does not state their encoding.
- **Pickle.** `obs_scene.frozen_config` is a base64 pickle of the generator's configuration; it is never unpickled.
- **Not read.** The `.h5.bak` copies and each part's `aggregated_stats.json` are unpacked but not read.
  DoorOpening val's `_cache` package (a pickled training-code index), an `Untitled` package in FrankaPickAndPlace
  train part 1 (one 11-byte file), and the `shards/` directories and `arrow_table.json` of three configurations (an
  earlier unsplit layout whose shards mostly duplicate `train_shards` with parts numbered differently) are not
  downloaded.
- **Commercial-use list.** `commercial_episodes.parquet` has one row per package (config, split, part, path):
  `valid_episodes_string` is `*` (every episode), empty (none) or a list of episode ordinals. The card does not define
  an ordinal's order across a package's batch files, and many packages have no row, so it is not mapped to episodes.
- ObjectBackfill: the card says it was "not used to train any of our shared models"; the MolmoSpaces code has no
  generator config of that name.

## Unprocessed parts

The publisher's post-processing ([data_processing.md](https://github.com/allenai/molmospaces/blob/735138876887eb64650742631b8dda841dd264bf/docs/data_processing.md))
adds `valid_traj_mask` and `stats/` to every file, video names to `obs/sensor_data` and a trajectory index package
per part. These parts publish no index, and every file sampled from them lacks the rest (no valid mask, no video
names), so they are not downloaded:

- FrankaPickAndPlaceNextToOmniCamConfig: train parts 0 and 1, val part 0
- RBY1PickDataGenConfig, RBY1PickAndPlaceDataGenConfig and RBY1OpenDataGenConfig: val (all parts; no collection)

NextTo train part 1 and RBY1PickAndPlace val part 1 were not sampled. A selection holding only such parts is an
error; a split directory without `valid_trajectory_index.json` (from another tool) does not open.

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `allenai` | molmobot-tar-zst | 14: `DoorOpeningDataGenConfig/train`, `DoorOpeningDataGenConfig/val`, `FrankaPickAndPlaceColorOmniCamConfig/train`, `FrankaPickAndPlaceColorOmniCamConfig/val`, `FrankaPickAndPlaceNextToOmniCamConfig/train`, … | [allenai/molmobot-data](https://huggingface.co/datasets/allenai/molmobot-data/tree/159a5aecaf2ba73855940ad325b477b27d85da73) | [sampled](#checks) | — |

- `allenai`: Ai2's MolmoBot-Data, published as shard tars of zstd-compressed per-house packages; download unpacks them into the publisher's own layout (bulk_download.py's `<config>/part<N>/<split>/house_<N>/`) of HDF5 trajectory files (JSON-per-step actions and joint states, numeric observations, camera parameters, outcomes) and one H.264 video per trajectory and camera, Franka cameras 624x352 and RB-Y1 1024x576. JSON fields become one stream per move group or key; controller semantics stay native.
<!-- /generated:releases -->

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction. The [MolmoBot recipe](../recipes/molmobot.md) maps the paper's mixtures to collections.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [MolmoBot, Tables 1, 5 and 11](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/README.md#L84-L136) | `allenai` | Franka train: Pick part 0, PickAndPlace parts 0 and 1, NextTo part 2, Color part 0 | Source | MolmoBot (H=1): 64.1% average success in held-out simulation; 79.2% on 120 real DROID pick-and-place trials against 39.2% for π0.5-DROID | The README command reads these parts; its downloader takes the repository's main branch, revision unreported. |
| [MolmoBot RB-Y1 multitask, Table 6](https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot/olmo/data/synthmanip_presets.py#L27-L101) | `allenai` | RB-Y1 train configurations | Family | Real door opening: handle grasped in 4 of 9 trials, door opened in 2 | No released command gives the mixture's parts or splits. |

## Checks

<!-- generated:checks -->
- `allenai` (`FrankaPickOmniCamConfig/val`, `FrankaPickAndPlaceOmniCamConfig/val`, `FrankaPickAndPlaceNextToOmniCamConfig/val`, `DoorOpeningDataGenConfig/val`, `RBY1PickDataGenConfig/train`): The 2-4 smallest houses of four val splits and 2 of each of RBY1Pick train parts 0 and 2 downloaded with include (the unpacker against the Hub: whole-shard and partial range requests) and compared with an independent read (range reads, the zstd tool, tarfile, h5py, PyAV): unpacked files byte for byte, the episode set and lengths against each part's trajectory index and valid_traj_mask, every HDF5 value and JSON key with its absence, the task record, frame counts and first/middle/last frames of 78 RGB videos (18 episodes, 2,513 steps). FrankaPickOmniCamConfig/val downloaded whole and converted with copy (all 55,978 copied frames equal the source's) and with H.264. Other packages are unchecked. [Report](../../reports/molmobot-sources.json).
<!-- /generated:checks -->

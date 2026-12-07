# EgoSuite-Open100K

Corpus · real · [card](https://huggingface.co/datasets/LightwheelAI/EgoStandard) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Lightwheel's egocentric recordings of people doing household, retail and workshop tasks with a head-mounted stereo
camera. The part described here is EgoStandard: head video with tracked hand poses (sub-SKU `EgoStandard`, planned
80,000 hours) and the same with full-body poses (`EgoStandard-body`, planned 10,000 hours). The files are in a gated
Hub bucket, [`LightwheelAI/EgoStandard`](https://huggingface.co/buckets/LightwheelAI/EgoStandard), under the license
`commercial-training-no-resale-v1.0`; the card calls the bucket "large and mutable", its current listing the source of
truth. One episode is one MCAP file, `<sub-SKU>/mcap/<task>/<uuid>.mcap`, with protobuf messages whose schemas the
file embeds. On 2026-09-29 the bucket listed 301,272 files (43.7 TB) and 26,382 files (5.56 TB) in the two sub-SKUs.

## Start here

Epishelf has no reader for these files, so the release is reference-only: it cannot be prepared or loaded. 1920×1456
H.264 inside messages, at 25 or 30 Hz depending on the episode, is a conversion input. A script in this repository
converts a local copy to a BRCD dataset at the rate and size a trainer reads:

```bash
hf buckets sync hf://buckets/LightwheelAI/EgoStandard/EgoStandard/mcap EgoStandard/mcap  # or `hf buckets cp` per file
uv run examples/convert/egosuite.py EgoStandard/mcap egostandard-20hz --rate 20 --size 364 480 --workers 8
```

```python
from epishelf import RobotDataset

dataset = RobotDataset.open("egostandard-20hz")  # BRCD: nothing of EgoSuite is needed to read it
```

The script states its own dependencies (the MCAP packages, which Epishelf does not depend on) and uses the checkout
it lies in as `epishelf`; `uv run` provides both. It reads each file in order once, decodes every packet and keeps
the frames the ticks select, resized, in memory (one episode per worker, refused above `--max-episode-bytes`, 8 GiB by
default). An episode is its file's uuid, found wherever it lies under the directory: the bucket renames its task
directories. `--uuids FILE` converts the listed episodes, `--cameras head_left head_right` adds the right camera,
`--encoding` takes any of [the encodings](../formats.md) but `copy`.

### The resampling profile `egosuite/latest-frame@1`

`--rate` resamples, which loses frames, so it has a name and leaves counts:

- A frame is a candidate when every per-frame topic the script writes has a message at the frame's `log_time`.
- Ticks start at the first candidate's time and follow every `int(1e9 / rate)` ns up to the last candidate's time.
- A tick takes the latest candidate at or before it: the video frame, and every pose, calibration and flag of that
  same frame. Nothing is interpolated. A source slower than the rate repeats frames; a faster one skips some.
- An episode with one candidate has one tick; one with none is an error.

The converted dataset states the rate, keeps the tick times in `time_ns`, and carries two streams,
`resampling.source_frame` and `resampling.source_time_ns` (which recorded frame a tick shows and when it was
recorded). `mapping.json` records the profile, rate, period, size and filter in every stream's semantics. The
receipt `epishelf-conversion.json` records the script, its version and commit and its arguments under
`source.converter`. `episodes.arrow` has per episode `source_frames`, `complete_frames`, `ticks`, `frames_used`,
`frames_repeated`, `frames_skipped` and `max_lag_ns`, and the session message, the topic inventory, the count of
messages off the frames and the segments outside the ticks as JSON text (`session_json`, `topics_json`,
`messages_off_the_frames_json`, `segments_outside_ticks_json`). Without `--rate` every frame is kept at its recorded
time and no rate is claimed; an episode in which a frame lacks a topic's message is then refused.

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `lightwheel-egostandard` | mcap | — | [document](https://huggingface.co/datasets/LightwheelAI/EgoStandard) | reference only | — |

- `lightwheel-egostandard`: EgoStandard as Lightwheel publishes it in a gated Hub bucket: one MCAP file per episode with protobuf messages, the two head cameras as H.264 packets, camera and hand poses, body poses in the body sub-SKU, bad-frame flags and semantic segments.
<!-- /generated:releases -->

## Converted streams

A stream is a topic, `/pose/left_hand` → `pose.left_hand`. In the checked episodes every per-frame topic has one
message per video frame with the same `log_time`. Nothing is an action: the poses are observations of a person.

| Stream | Values |
| --- | --- |
| `sensor.camera.head_left.video` (and `…head_right.video` when asked for) | RGB `uint8`, (1456, 1920, 3) as recorded or `size=` |
| `sensor.camera.<camera>.intrinsic` | `float64` (3, 3), K in pixels of the recorded size; size, distortion, R and P in the stream's semantics |
| `sensor.camera.<camera>.extrinsic` | `float64` (7,), the camera in `world`; published as x, y, z, w and read in the pose order |
| `pose.headcam`, `pose.right_eye_cam`, `pose.head` | `float64` (7,): x, y, z, qw, qx, qy, qz in `world`, metres |
| `pose.left_hand`, `pose.right_hand` | `float64` (21, 7), one transform per hand joint |
| `pose.upper_body` (14, 7), `pose.lower_body` (8, 7), `pose.body` (22, 7) | body joints, in `egostandard-body` only |
| `annotation.bad_frame.pose.hand` (and `.upper_body`, `.lower_body`) | `bool` per step; `<stream>.problems` holds a record per flagged step with the published `problem_type` strings |
| `annotation.semantic_segments` | records over steps: the subtask text, with the published seconds in the payload |
| `resampling.source_frame`, `resampling.source_time_ns` | `int64` per tick, with `rate=` only |

## Caveats

- The bucket has no commits and moves files; a local copy made over time can hold an episode under both its old and
  new directory. The script converts one file and counts the others once their bytes are found equal
  (`copies_skipped` in the receipt); copies that differ are refused.
- An episode's uuid identifies it within a sub-SKU. On 2026-09-29, 158 uuids were in both, as different files (the
  body one is larger): convert one sub-SKU's `mcap` directory, not their parent; a directory that holds one uuid at
  two sizes is refused.
- In the four episodes checked, `pose.head` is `pose.headcam` times one fixed transform per episode (about 3 cm and
  7 cm off the camera): derived, not a second measurement. The right eye lies 6.4 cm along the head camera's x, and
  each camera's extrinsic repeats its pose. `pose.body` is not the upper and lower body concatenated.
- The declared rate differs between episodes (25 and 30 Hz in the checked ones) and matched the frame times.
  At 20 Hz a tick shows a frame up to one source period old (`max_lag_ns`).
- The joint order of the hand and body transforms and the axis conventions of `world` and of the camera frames are
  not documented with the files; the streams keep the published order and say so. The card states quaternions as
  (qw, qx, qy, qz) and poses as world coordinates.
- Semantic segments are published in seconds from the first frame. Their bounds are the steps whose time lies in
  [start, end); a segment that covers no step is left out of the stream and kept in `segments_outside_ticks_json`.
  When they were annotated is unknown, so a causal view refuses them.
- The session metadata declares a `head_depth_camera`; the files have no depth topic.
- The intrinsics stay those of the recorded size; with `--size` scale them by the ratio (the stream's semantics hold
  the recorded width and height).
- The script does not check that a file is whole: a partly downloaded MCAP fails to read or converts short. Compare
  sizes with the bucket's listing after copying.
- EgoPro (wrist cameras) and the EgoDemo sample are not described here. EgoDemo's LeRobot v3.0 form is one LeRobot
  dataset per episode.

## Published use and results

No published training result that names this data was found when the family was added.

## Checks

<!-- generated:checks -->
No release of this family has a reader here.
<!-- /generated:checks -->

The conversion script has a check of its own, `scripts/checks/egosuite.py`
([report](../../reports/egosuite-sources.json)): four episodes of a local copy (two per sub-SKU; 25 and 30 Hz,
435–1,330 frames) converted with the command above and compared with the same files read with the mcap library and
PyAV alone. The ticks and the frame each takes equal a loop over the frame times; every pose, intrinsic, extrinsic
and hand-flag value equals the message at that frame; the converted frames have 31.8–40.3 dB PSNR against the
selected frame decoded and area-resized independently.

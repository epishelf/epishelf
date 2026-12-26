# Formats

Epishelf reads robot data in the layouts its publishers chose, and writes one layout of its own, BRCD, when asked. This
page lists the readers, then the files Epishelf writes: prepared selections, BRCD datasets and their conversion,
annotation layers; and how media is decoded.

## Sources read as published

| Layout | Backend | On disk | Families, for example |
| --- | --- | --- | --- |
| LeRobot v2.x and v3.0: Parquet with MP4 video or embedded images | `lerobot` | as published; files published inside tars are unpacked for selected episodes | LIBERO, DROID, RoboDojo, RoboCasa, MolmoAct2's exports |
| Robomimic-style HDF5: `data/demo_*` or `traj_*` groups | `hdf5`, `hdf5-files` | as published | ManiSkill, RoboCerebra |
| RoboTwin native: per-episode HDF5 files in `<task>/<config>/` directories | `robotwin`, `robotwin-files` | ZIPs, unpacked by `download` into a directory per archive | RoboTwin 2.0, DOMINO |
| CALVIN recording directories (NPZ per frame) | `calvin` | unpacked from the upstream ZIP for selected episodes | CALVIN |
| AgiBot World 2026 LeRobot datasets | `agibot2026` | unpacked from the tar.gz archives for selected episodes | AgiBot World |
| Cortex annotation JSONL | `cortex` | as published; media unpacked from task tars for selected episodes | Cortex |
| RoboChallenge UR5: extracted JSONL states, metadata and two MP4s per episode | `robochallenge` | extracted beforehand; acquiring the split tars is not implemented | [RoboChallenge Table30 and Table30v2](families/robochallenge.md) |
| MolmoBot-Data: `part<N>/<split>/house_<N>/` directories of HDF5 trajectories and MP4s | `molmobot` | unpacked by whole downloads from shard tars of zstd packages | [MolmoBot-Data](families/molmobot.md) |
| BRCD (below) | `brcd` | written by `convert` | converted or your own data |

Readers read formats, not packaging ([design](design.md#formats-packaging-and-readers)): packaged files are unpacked
when downloaded. Every reader gives the same episodes of named streams, keeping the source's values, names and
clocks; nothing is converted to read. `RobotDataset.open(path)` detects LeRobot, BRCD, CALVIN, HDF5 and MolmoBot (a
directory with `valid_trajectory_index.json`, or `part<N>/<split>/` directories of them) and takes `backend=` for the
others. The catalog also lists releases with no reader (RLDS, MCAP, WebDataset, Lance, InternData-A1's tar archives),
as reference only.

Reader options are keyword arguments of `RobotDataset.open` beside `episodes` and `layers`; an option a reader does
not take is an error that lists those it does.

| Backend | Reader options |
| --- | --- |
| `lerobot`, `agibot2026` | `random_access`: no readahead on video files (training windows); `repair_shard_index`: find a v3 episode's data shard by its index range, after auditing the source |
| `brcd` | `mapping`: a dict or JSON path (default: the dataset's `mapping.json`); `random_access` |
| `hdf5` | `profile`: a semantic profile (`maniskill/pickcube-motionplanning@1`) |
| `hdf5-files`, `robotwin-files` | `include`: paths or glob patterns under the root; `max_open_readers`; `opened` |
| `robotwin` | none |
| `calvin` | `profile` (`calvin/official@1`); `trust_pickle`: load the pickled language annotations |
| `robochallenge` | `release`: the camera layout; `repo`: the repository named in episode IDs |
| `cortex` | `media_root`, `video_keys`, `robotwin_root`, `limit` |
| `molmobot` | `split`: the split of a configuration directory's `part<N>/<split>/` directories |

## Prepared selections

`download` with `episodes` and `local_dir` prepares a selection there: the selected source files at their
repository paths and three markers:

| File | Content |
| --- | --- |
| `epishelf-prepared.json` | Written last: schema, catalog address, source (repository, revision, path), request (episodes, `include_media`), entrypoint, backend, reader options and every file's size and SHA-256 |
| `epishelf-pending.json` | Present while a preparation runs or after it stopped; opening refuses the destination |
| `<entrypoint>/epishelf-selection.json` | The selected episodes, files, download bytes and, per recipe, archive receipts |

`.epishelf-prepare.lock` serializes writers; `.epishelf-receipts/` holds per-member receipts of archive extraction, so
an interrupted extraction resumes.

## BRCD datasets

A Blob-Referenced Columnar Dataset (the BRCD layout of the [blobpack
spec](https://github.com/epishelf/blobpack/blob/main/SPEC.md)) keeps columnar tables, read through Hugging Face
Datasets' Arrow files or parquet, beside Blob Pack shards that table cells reference as `zip://member::shard`. Epishelf
converts any readable source to it (below), so that every dataset a trainer mixes has one layout, read by step or by
episode, with its annotations and provenance beside it. The layout says how data is stored, not which table holds
episodes or what a column means, so the reader takes a **mapping**: a dict, or the path of a JSON file kept wherever
the caller likes. The dataset itself needs no Epishelf file.

```python
mapping = {
    "schema": "epishelf/brcd-mapping@1",
    "episodes": {"table": "episodes.arrow", "id": "uuid"},
    "steps": {"table": "ticks.arrow", "start": "start", "length": "frames"},
    "rate": 20.0,
    "streams": {
        "head": {"kind": "image", "ref": "video"},
        "proprio": {"kind": "state", "column": "proprio", "units": "m"},
        "supervised": {"kind": "source", "column": "supervised"},
    },
    "provenance": {"source": "…", "profile": "…"},
}
dataset = RobotDataset.open("data/egostandard", mapping=mapping)  # without mapping=: the directory's mapping.json
```

- **Per-step rows** (`steps` present): one row per step, each episode's steps contiguous from its `start`. Every step
  stream shares the `episode/frame` clock; `rate` gives them a time index.
- **Per-episode rows** (no `steps`): each stream nested in its episode's row, as a list of samples or a struct field
  (`values`) with a rate field (`rate`); `item` selects one element of a list of structs, e.g. a camera by `{"id":
  "head"}`. Streams at different rates get different clocks (`episode/20.0hz`, the rate's lossless repr), and a stream
  without a rate gets its own, so ordinal views never align them by position.
- **Video**: one blob per episode (a reference column per step layout, a `ref` field per episode layout); step *i* is
  the frame whose presentation time lies within 0.1 ms of *i* / rate. Per step, a `pts` steps column may give each
  step's presentation time in seconds instead (episodes may then share one video). With `pts`, a `frame_map` episode
  column may hold each episode's frame map, JSON `{"time_base": [num, den], "pts": deltas, "last_duration": int,
  "keys": deltas}`: the stream's integer PTS in presentation order and the key frames' positions, each stored as its
  first value and successive differences, int64 little-endian, zlib-compressed and base64-encoded; every frame lasts
  until the next one, the last for `last_duration`. A null cell means no map.
  Readers expand it to the decoder's `custom_frame_mappings` and seek exactly on it, without a scan or the lookahead
  timestamp seeking needs. Without a step table, a
  stream's length is `length` or the container header's frame count.
- **Frames**: per step, an image stream may instead name a `frames` steps column holding one image reference per step
  (PNG, JPEG or another Pillow format; RGB only).
- **Values**: `dtype` and `shape` default to the column's Arrow type (a fixed-size list fixes the shape). With a shape
  every row must fit it; without one (a variable-length list) each sample keeps its own length, alone or batched.
  Values never move between rows, and nulls are rejected. Kinds are `image`, `state`, `action` and `source`; an
  action's controller meaning is `unknown` unless its `semantics` states it. Columns the mapping does not name stay in
  the tables and are listed as unmapped in each episode's `field_inventory`.
- **Random access**: `RobotDataset.open(path, random_access=True)` (BRCD) reads its videos without the kernel's readahead
  (see [media decoding](#media-decoding)): for training windows, short spans at random places. Leave it off (the
  default) to read episodes front to back.
- **Annotation layers**: a BRCD dataset's `layers/source/` (written by conversion) is opened with it, adding its record
  streams; `layers=()` leaves them out, `layers=("source", "other")` adds more (see [annotation
  layers](#annotation-layers)).

Arrow tables are memory-mapped and rows are sliced out of their record batches; each Blob Pack shard is opened on
first use. The maps are advised for random access: a window faults in its own pages,
not the kernel's readahead window (megabytes on a network filesystem), so reading by window costs about the bytes it
needs and the page cache holds only what was read. A run of more than 256 KiB of fixed-width values asks for its byte
range at once. Table paths and references must resolve inside the dataset root.

BRCD Parquet tables load their footer at open and decode only requested columns and row groups. Each table caches at
most 64 MiB of decoded columns; a larger row-group column can be read but is not cached. Episode IDs and requested
metadata still require reading their columns. Arrow IPC numeric slices within one record batch can share the mapped
buffer and may be read-only; copy before mutating returned values.

### Converting a dataset to BRCD

Some layouts read slowly by step: RoboTwin keeps camera frames as JPEGs inside each episode's HDF5, CALVIN one file
per frame, MolmoBot-Data its values as JSON rows. Converting writes the opened episodes as a BRCD dataset (per-step
rows), which reads fast both by episode and flat. A format with no reader here (MCAP and other logs) is converted by
your own code: the [examples](../examples/README.md) show how. Conversion runs only when asked for; no reader
converts on its own:

```
epishelf convert <address or path> <destination> [--backend B] [--stream S ...] [--rate HZ] [--encoding E]
                 [--workers N] [--threads T] [--unit-episodes U] [--include F ...]
```

```python
receipt = dataset.convert(destination, streams=None, rate=None, encoding="mkv/ffv1:gop=1", workers=8)
converted = RobotDataset.open(destination)  # its mapping.json; spec["derived_from"] names the catalog source
```

The same command accepts every readable source backend, including LeRobot v2/v3. Encoding is selected by stream
capabilities: `copy` stores a stream's existing RGB video unchanged (shared files are stored once); `frames/png` stores
decoded RGB images losslessly. Neither requires a source-specific conversion command. For example:

```sh
epishelf convert ./dataset ./brcd --stream cam --stream action --encoding copy
```

`--include` selects the task/config directories of a `robotwin-files` source or the files of an `hdf5-files` one by relative path or glob pattern
(`include=` in Python); a pattern that matches nothing is an error. Use stream names declared by the source. The output
always has `mapping.json`, Arrow tables, media packs and a conversion receipt: one BRCD dataset, whatever the number of
workers. Selecting streams is explicit; this output represents the selected data, not a byte-for-byte archive of source
metadata.

- **Streams** must share one clock, length and time index per episode (a row holds one step of each); choose them with
  `streams` / `--stream`. Without a choice every episode must hold the same streams. Non-RGB images are refused, not
  dropped; so are streams whose kind, units or clock change between episodes.
- **Records** (record streams such as LeRobot's `annotation.tasks`, RoboTwin's `annotation.instructions` or CALVIN's
  language intervals) are written as the [annotation layer](#annotation-layers) `layers/source/`: identity join, every
  episode covered, each record with its scope, availability, evidence and provenance, payloads typed. They read back as
  record streams on the steps' clock (evidence on the source step clock is renamed with it; evidence already on
  `episode/frame` while the steps use another clock is refused, since the rename would merge the two). Only records
  counting the converted steps (their clock, ordinal) convert; others are refused, as is a selection of records alone.
  Every record is compared on read-back, and resumed units' fingerprints cover every record.
- **Values** go to an Arrow steps table with their dtype and shape, depth included.
- **RGB images** go to Blob Packs as `encoding` says (below). A video holds one episode of one stream; the times its
  container stored for its frames go to a `pts.<stream>` steps column, and reads ask for exactly those (Matroska rounds
  *i* / rate to milliseconds); its frame map, read from its packets, goes to a `framemap.<stream>` episode column. PNG
  frames are referenced from a `frames.<stream>` steps column.
- **Time**: with `rate`, the mapping states a time index *i* / rate; without it, each source time index stays in the
  steps table's `time_ns` column and no time index is claimed.
- **Metadata**: the reader's metadata-only episode index (a collection's, when converting one) becomes episode-table
  columns, nested values as JSON text. Stream semantics equal in every episode go to the mapping; the rest stay per
  episode in `semantics.<stream>` columns. Image streams keep their frame shape when every episode has the same one. A
  provided metadata index must have one row per episode; a length mismatch or an additional metadata column overwriting
  generated semantics/qualified IDs is an error. Sources without a metadata provider remain supported.
- **IDs**: episodes keep their IDs; a union of collections that repeat a local ID gets `<source>@<revision>/<id>`, with
  the local ID in `source_episode_id`.
- **Receipt**: `epishelf-conversion.json` (written last) records the source spec (for a catalog collection, its address
  and pinned source, which the converted dataset reports as `spec["derived_from"]`), streams, the resolved encoding,
  encoder threads, work units, sizes and the read-back check of the first, middle and last step of every stream of
  every episode: values and lossless images must be equal; for lossy images it records the lowest PSNR and the largest
  difference. The destination must be new; nothing appears there until the conversion is complete.

#### Workers, units and resuming

The episodes are split into **work units** of `unit_episodes` (16) consecutive episodes, fixed before any work starts;
with `copy`, a unit grows until no source video is shared with the next one, so each video is stored once. A worker
converts and reads back a whole unit, then writes a unit receipt. The coordinator commits units in episode order (IDs
unique across units; kinds, units, clocks and value types equal to the first episode's), byte-copying each unit's
staged media into **one** Blob Pack writer and its rows into **one** steps table: the published `steps.arrow` and
`media/pack-NNNN.zip` are exactly what a single writer over every episode in order produces, whatever `workers` and
`unit_episodes` are. Staged media sits beside the packs until the dataset is published, so conversion needs about
twice the media's size on disk.

- **Workers** (`workers`, `--workers`): processes converting units at once. They are spawned, not forked, and receive
  the dataset pickled once each, as spawned DataLoader workers do; a dataset that does not pickle is an error, not a
  reason to run in one process. A script that converts with workers needs the usual `if __name__ == "__main__":` guard.
- **Threads** (`threads`, `--threads`): each encoder's thread count, never FFmpeg's automatic one, which starts a
  thread per core in every process. By default the available CPUs are divided among the workers; AV1 defaults to 1.
  `workers × threads` may not exceed the CPUs the process may use. Workers also cap Arrow's CPU and I/O thread pools
  at `threads`; source decoders already use one thread. SVT-AV1 takes only `threads=1` (it has no exact count).
- **Determinism**: a unit's bytes depend on the source, the options and its episodes, not on the worker count or the
  order units finish in; videos are muxed bit-exact (no random Matroska segment UID). Any worker count therefore writes
  identical tables, packs and mapping; only the receipt's timing fields differ. H.264's bitstream depends on its thread
  count, so for H.264 `threads` is part of a conversion's identity (give it explicitly for bytes that do not depend on
  the machine or on the worker count through the default); FFV1, AV1, PNG and `copy` bytes do not depend on it.
- **Resuming**: work happens in `.<destination>.partial/` beside the destination. If a conversion stops (an interrupt,
  a killed process, a read error), running the same conversion again keeps every unit whose receipt matches and
  converts the rest; the steps table and packs are rebuilt from the kept units' staged output (a copy). "The same"
  means the same source spec, episode count and IDs (when the reader has a metadata index), streams, rate, encoding,
  threads (H.264 only), units and verification; partial work of a different conversion is an error, not silently
  replaced. Reader options and files are not all in a spec, so each kept unit must also still read the same: its IDs,
  lengths, stream specs, semantics and time indexes, and the first, middle and last samples of every stream are hashed
  when it is converted and again on resuming. A mismatch stops with an error and keeps the partial work; changes those
  samples miss (other steps, reader code) remain the caller's to rule out. A source that breaks the contract (a
  `DataError`) discards the partial work, since the same conversion would fail the same way.
- **Progress**: `progress=` is called after each committed unit with units, episodes and steps done; the CLI prints a
  line per unit to stderr (`--quiet` stops it).

Each unit buffers numeric values in batches of at most 16 MiB and 65,536 rows (a single larger row stays whole) and
image reads of 16 MiB of decoded pixels (at most 256 frames); source readers may have their own caches. Depth is
stored lossless as uncompressed typed Arrow data: select streams deliberately when storage size matters. Episode
cameras share a Blob Pack placement group; `media_groups_split` in the receipt counts groups that still span shards.

#### Choosing an encoding

- **Default: `mkv/ffv1:gop=1`.** Lossless RGB, every frame a keyframe: the converted pixels are the source's.
  `frames/png` decodes faster but is larger; `mp4/h264:lossless:gop=1` is lossless where FFV1 cannot be read.
- **Large datasets: `mp4/h264:crf=18:gop=2`.** Lossy 4:2:0, far smaller than lossless (21.4 KB per 640x480 frame at
  40.4 dB PSNR, [report](../reports/encodings.json)); with gop 2 and no B-frames any step decodes at most two frames.
  AV1 needs about three quarters of the bytes for the same PSNR but about three times the encode CPU and reads slightly
  slower; at 128x128 it saves nothing.
- **LeRobot sources: `copy`.** LeRobot encodes its videos as AV1, `mp4/av1:crf=30:gop=2` here ([LeRobot's
  defaults](https://github.com/huggingface/lerobot/blob/8c920c4270460851cedd2737657584586d3dc66f/src/lerobot/configs/video.py#L86-L110));
  `copy` keeps them unchanged, while a re-encode adds a second loss for no faster read. LeRobot now uses SVT-AV1 preset
  12 and Epishelf preset 8, so the two encoders do not write the same bytes.

Lossy encodings change pixels: train on them only knowing that. More decoder threads (the reader's `threads`) barely
help random reads.

#### Encodings

`--encoding <container>/<codec>[:key=value...]`, or `copy`. Unknown codecs, keys and container pairings are errors; the
receipt and the mapping's `provenance.encoding` hold the resolved form, every default written out.

| Codec | Containers | Keys (default) | Pixels |
|---|---|---|---|
| `ffv1` | `mkv` | `gop` (1) | RGB, lossless |
| `h264` | `mp4`, `mkv` | `crf` (23) or `lossless`; `gop` (2) | 4:2:0 at `crf`; RGB with `lossless` (QP 0) |
| `av1` | `mp4`, `mkv` | `crf` (30), `gop` (2) | 4:2:0 (SVT-AV1, preset 8) |
| `png` | `frames` | `level` (3) | RGB, lossless, one file per step |
| `copy` | the source's | none | the source's video files unchanged, each added once |

`gop` is the distance between keyframes: a read decodes from the keyframe before the frame, so `gop=1` makes every
frame one decode and a larger gop trades read time for size. 4:2:0 needs even frame sizes. `copy` takes the videos a
source reads RGB frames from (LeRobot, BRCD videos) and keeps each step's stored presentation time; a LeRobot v3 file
that holds several episodes is added once. A stream without such a video is an error.

x264 is told a fixed 25 frames per second whatever the conversion's rate (its rate control reads the frame rate), and
the container stamps frame *i* at *i* / rate. H.264 is encoded without B-frames, so a read at a keyframe decodes that
frame alone. AV1 videos, LeRobot's included, decode through TensorCodec's dav1d decoder.

## Annotation layers

An annotation layer persists record streams against a base dataset, inside a BRCD dataset at `layers/<name>/` or
anywhere else (its own repository, say):

```
layer.json              schema epishelf/annotation-layer@1, name, revision,
                        base {clock, stream, release?}, join {evidence, method},
                        streams {<name>: {table, payload, index_kind, semantics}}, provenance
episodes.arrow          base_episode_id | length | fingerprint: one row per annotated episode
records/NNNN.arrow      per stream (named by position; layer.json maps streams to tables): one row per record,
                        grouped by base episode (in base order), then by start
```

```python
from epishelf import write_layer

write_layer(
    "layers/subgoals",
    base=dataset,
    stream="state",
    records={"subgoals": {"e0": [record, ...]}},
    name="subgoals",
    revision="2026-10-05",
    join={"evidence": "episode IDs in the label rows", "method": "id"},
    episodes=["e0", "e1"],  # annotated (default: every episode of base)
)
annotated = dataset.with_layer("layers/subgoals")
```

- **Rows** map 1:1 to `Record` / `EvidenceRef`: `base_episode_id, record_id, start, stop, available_at` (nullable),
  `evidence` (nullable list of structs `source, available_at, clock, privileged`; a plain-string evidence has a null
  clock) and `provenance` (JSON text; per-record source locations belong here). There is no join table: records are
  keyed by base episode ID, and `join.evidence` says how that matching was established.
- **Payloads are typed**: one `payload.<key>` column per key. Strings stay strings, NumPy arrays become fixed-size
  lists of their dtype and read back as arrays of that dtype, NumPy scalars columns of their dtype (read back as NumPy
  scalars of it; int64 and float64 as Python numbers), arrays with a zero-sized dimension a declared
  `ndarray<dtype>[shape]`, lists and mappings Arrow lists and structs; tuples come back as lists. When records of a
  stream have different keys, a `payload_keys` column keeps each record's own. Only a key whose values cannot share one
  type (or that Arrow would change, such as nested mappings with different keys) is stored as JSON text, declared
  `"json"` in `layer.json`; a key that is not JSON either (an array beside a string, say) is an error.
- **Coverage** is `episodes.arrow`: a row means the episode is annotated (without records it has an empty record
  stream); a base episode without a row has no such stream at all.
- **Base**: records count steps of `base.clock`, the base's ordinal clock, as long as `base.stream`: there is no clock
  mapping yet, so time-indexed or other-clock records are refused, and a record outside its episode is an error, when
  written and again when opened. `base.release` (a catalog address and pinned source) is provenance and not checked.
- **Two checks**, as for the stream index. Opening (`with_layer(layer_or_path)`) compares each annotated episode's
  `length` with the base's length of `base.stream` (its index, without opening episodes), so a layer opens on any
  selection of any base: BRCD, LeRobot, a collection; selected episodes without a row are simply not annotated. Reading
  an annotated episode first compares its `fingerprint`, a content hash the reader computes without decoding video, and
  a mismatch is an error naming the episode. BRCD hashes the episode's step-table values, frame times (or the rate that
  places them) and blob or frame references; LeRobot its non-video values, stored image bytes, and each video's file
  and row times; other readers default to opening the episode and hashing its value streams and its videos' names and
  frame times (`epishelf.layers.episode_fingerprint`). A frame shift of a value stream, or of a video's times or
  references, changes the fingerprint; pixels re-encoded under unchanged references and times do not.
- **Opening** also refuses layer streams that would replace base streams. The layer's streams join the stream index
  with each episode's presence from `episodes.arrow`, so views build without opening episodes; a view that selects a
  layer stream refuses unannotated episodes (select the annotated ones first). Payloads are decoded per episode when it
  is opened.

`with_overlay(overlay, joins=..., streams=..., revision=...)` stays the in-memory join of another opened dataset (its
population is the joined episodes); write its records with `write_layer` to persist them.

## Media decoding

Media handling lives in `epishelf.media`; `media.reader.VideoReader` owns the per-process decoders and the selection
rules. Decoding is [TensorCodec](https://github.com/epishelf/tensorcodec)'s, through
[MediaRef](https://github.com/open-world-agents/MediaRef) (`mediaref`): FFmpeg bundled, no PyTorch, seeking by
timestamp, or exactly on a dataset's frame map, one FFmpeg thread per decoder (DataLoader workers supply the
parallelism; `VideoReader(threads=0)` lets FFmpeg choose). A BRCD dataset written without frame maps (by earlier versions)
reads the same frames but costs more to decode (on 640 px H.264 at GOP 2, about 30% more CPU per sparse read);
converting it again with `encoding="copy"` keeps its video bytes and adds the maps (pass its `rate` again: the copy
states a time index only when given one, and it does not carry a `time_ns` column over). Readers ask for frames by one of two
rules:

- `frames_played_at(media, seconds)`: the frame displayed at each time, by actual PTS (half-open display intervals;
  past the last frame is an error).
- `frames_at(media, seconds, tolerance=1e-4)`: the frame whose presentation time lies within `tolerance` of each time:
  the one displayed at t + tolerance, its PTS checked, so a time just below a frame's PTS still selects it. A time with
  no frame that close raises `DataError`. `read_indices(media, indices, rate)` asks for *i* / rate: frame *i* is the
  one whose PTS is *i* / rate.

Both return RGB HWC NumPy `uint8`, or with `pixel_format` (`gray`, `gray12le`, `gray16le`, `gray16be`) native values HW
`uint16`, decoded value-preserving and not converted through RGB. With `size=(height, width)` RGB frames are resized in
the decoder (TensorCodec's `Resize`: bilinear, antialiased, after RGB conversion), so a full-size frame is never copied
out; each size has its own decoder. `read` and `read_many` are the earlier names of `frames_played_at`; their
`tolerance` is unused. Batch reads preserve order and duplicates, and every returned frame is the caller's. There is no
silent fallback when decoding fails.

The LeRobot reader selects as LeRobot does, RGB and depth alike: `frames_at` with LeRobot's default `tolerance_s` (1e-4
s); a float32 timestamp plus the episode's float offset into a shared v3 video can land just below the PTS.

Each worker keeps up to eight decoders (`max_decoders`) and caches up to 1,024 parsed Blob Pack indices
(`max_shards`); open shard files are limited to 16 or one more than the decoder count, whichever is larger. Parsed
indices survive pickling into spawned workers; decoders and open files do not, and a forked worker never frees what it
inherited.

`VideoReader(random_access=True)` (a BRCD or LeRobot dataset opened with `random_access=True`) advises every media file
it opens `POSIX_FADV_RANDOM`: a decoder's ~128 KiB reads then fetch what they ask for instead of the kernel's readahead
window. Use it for training windows, short spans at random places: on a network filesystem with 8 MiB readahead, a 4 s
window of 20 fps 480x364 H.264 moved 5.12 MB with readahead and 0.66 MB without. Keep the default (readahead) to read
videos front to back, as conversion, export and sequential iteration do. The flag survives pickling into spawned
workers and is inherited by forked ones.

Declared gray12 LeRobot depth decodes to metric float32 but cannot undo the source's quantization. Packed CALVIN
tactile channels stay native, not mislabeled RGB.

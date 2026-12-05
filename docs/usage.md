# Using Epishelf

How to choose, download and read data, and how to build training samples. [Catalog](catalog.md#how-it-is-organized)
defines families, releases, collections and sources; [formats](formats.md) describes the files Epishelf reads and
writes; family pages under [families](catalog.md) say what each dataset needs. Reading a compatible file does not
establish controller or benchmark semantics.

## Choose a release

A family (a benchmark, a corpus or an annotation set) has releases: each publisher's files, named
`<publisher>[-<variant>]`. Choose the release before its collections, so that filtering and re-encoding stay visible.
Everything below is offline.

```python
import epishelf

family = epishelf.families["libero"]
print(family.table())  # its releases side by side: format, collections, transforms, reported results
release = family.release("ipec-no-noops")  # or epishelf.release("libero/ipec-no-noops")
release.collections  # ('spatial', 'object', 'goal', '10')
info = release.inspect()  # format, note, coverage, every collection's repository/revision/path, transforms, checks
release.reported_results()  # published experiments that name this data, with their match strength
release.evidence  # 'reference', 'reader' or 'sampled' (see release.checks)
```

```sh
epishelf list                       # every family
epishelf list libero                # its releases
epishelf list libero/nvidia         # a release's collections and their local mirror paths
epishelf list --format brcd         # releases of one format
epishelf show libero/nvidia/goal    # one collection in full
```

One benchmark name covers several published exports, and they are distinct experiment inputs (LIBERO has six; its
[family page](families/libero.md) compares them). No alias hides filtering or re-encoding, and `inspect()` says what
was done:

```python
info["collections"][0]["repo"]  # 'IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot'
info["transforms"]  # [{'operation': 'remove_no_ops', 'fidelity': 'filtered', ...}]
release.reported_results()[0].match  # 'source named; exact dataset revisions not reported'
```

A name that does not exist fails with the closest names. A release without collections is documented but has no reader
here (`evidence == "reference"`).

`release.counts()` returns each pinned LeRobot source's upstream episode and frame totals (not local coverage),
downloading only its `meta/info.json` on first use (`local_files_only=True` requires the Hub cache).

## Download and load

Every collection is a pinned source: a Hub repository at a commit and a path in it (or an HTTP archive). Its local
mirror lives at `$EPISHELF_DATA_ROOT/hf/<org>/<repo>/<path>` (default root `./data`); `epishelf show` prints it.
Loading reads that mirror, or `path=`; nothing downloads implicitly. `download` is the one command that does, modelled
on `hf download`.

Given a release (`family/release`) or a collection, `download` puts every file under each source's path at its pinned
commit, and its companions, in the local mirror, so `load` and `select` open it with no further argument:

```python
epishelf.download("libero/ipec-no-noops")  # four suites, 1.9 GB
```

```sh
epishelf download robotwin2/official/all --include "*/aloha-agilex_clean_50.zip"  # 50 archives, 23.8 GB
```

It plans first and returns the plan: each collection's files, bytes and local path, and what is already present.
`dry_run=True` (`--dry-run`) only returns the plan; `max_bytes` (`--max-bytes`), when given, downloads nothing if the
bytes still missing exceed it. `max_workers` (`--max-workers`, default 8) files download at once. A file present at its
pinned size is kept, so a rerun resumes; one of another size, or one downloaded earlier from a commit where its content
differed, is an error. Downloads are checked against the Hub's content hash. Files a newer pin no longer has are left
in place: download a moved pin into a fresh root. `include=` and `exclude=` (`--include`, `--exclude`) are globs
relative to the source's path; HTTP archives (CALVIN) are downloaded only as selected episodes.

With `local_dir=` (`--local-dir`), `download` prepares one collection's `episodes` (default: every one) there instead:

```python
import epishelf

dataset = epishelf.load("libero/nvidia/goal")  # the local mirror, as a RobotDataset
release = epishelf.release("libero/ipec-no-noops")
release.download(["spatial"], episodes=[0, 1], local_dir="data/spatial")
dataset = release.load("spatial", path="data/spatial")
episode = dataset[0]
```

```sh
epishelf download libero/ipec-no-noops/spatial --episodes 0:2 --local-dir data/spatial
epishelf check data/spatial
```

Preparation downloads the selected source episodes and the metadata they need, checks every file against the pinned
repository and publishes a marker; the result reopens offline. A dry run of a selection leaves `local_dir` untouched:
it downloads a LeRobot source's metadata elsewhere to plan from, states only the archive bytes it would read where the
selection is found while reading (AgiBot World archives), and does not plan `include_media`. LeRobot preparation looks up exactly the files a selection needs, so it reaches
episodes past the 100,000 files a repository listing returns; a chunk directory published as one uncompressed tar
(RoboInter) is downloaded whole and only the selected episodes extracted. Reusing a destination verifies sizes and
SHA-256 receipts; a different selection needs a different destination. Writer locks and markers keep incomplete
preparations from opening, and an interrupted preparation resumes. These are local POSIX guarantees, not distributed
transactions. `episodes` without `local_dir` is an error: a partial copy in the mirror would pass for a whole one.

Loading a prepared selection checks that it was prepared from the same source (repository, revision and path): a name
is not identity. Collections of files (RoboTwin and DOMINO task/config ZIPs, RoboCerebra cases) read the files present
locally, `files=` selects some by path or glob, and a selection takes the one archive that `include` selects:

```python
epishelf.load("robotwin2/official/all", files=["adjust_bottle/*.zip"])
epishelf.download(
    "robotwin2/official/all",
    episodes=[0],
    local_dir="data/adjust",
    include=["adjust_bottle/aloha-agilex_clean_50.zip"],
)
```

A source may list episodes unusable as published, each with a reason and pinned evidence; loading drops them and
records them in `dataset.spec["excluded"]` (and conversion receipts carry it); `keep_excluded=True` keeps them. With
`local_dir`, `include_media=True` additionally prepares the media that annotation rows reference, where the source has
a verified recipe (Cortex).

`RobotDataset.open(path)` reads a local dataset without the catalog: a LeRobot v2/v3 root, a BRCD dataset, a CALVIN
recording directory or an HDF5 file are detected; give `backend=` for others (`robotwin` for a native ZIP or extracted
tree, `cortex` for annotation JSONL, `robotwin-files` / `hdf5-files` for a directory of archives). A prepared
destination opens with its recorded backend and options. `episodes=` selects episodes, `layers=` the annotation layers
stored with a BRCD dataset (default `("source",)`), and other keywords are the reader's options
([formats](formats.md#sources-read-as-published)).

## Episodes and streams

![Core class structure: Collection opens RobotDataset; indexing returns Episode with named Streams. Streams hold specifications and optional time indexes. RecordStream inherits Stream and holds Records with evidence references. Both window-view classes reference RobotDataset.](assets/epishelf-architecture.svg)

Diamonds denote held objects or references, dashed arrows return values and the hollow triangle inheritance; the
[design](design.md#source-set-view-read) has the full contract.

An **episode** holds named **streams** and metadata. Each stream has its own kind, length, clock and lazy reader; an
episode may hold several cameras or robots, or no action at all. A **record stream** holds scoped, structured records:
an instruction over an episode, a subgoal over a segment, a reasoning record. A record keeps the interval it describes
apart from when its information was available, with evidence and provenance.

A **collection** selects episodes (set operations, metadata filters, manifests); a **view** selects samples within
them: windows of steps (`view`) or of times (`time_view`), with explicit alignment and boundary policies. Model
encoding and losses stay in the trainer. `dataset[i]` returns a lazy episode; `episode[key][j]` reads one element.

## Collections

A collection is an explicit episode set. Task, suite, scene and embodiment are optional metadata; time-scoped labels
stay records, not episode labels.

```python
from epishelf import Collections, families

suites = families["libero"].release("nvidia").select(["spatial", "goal"], root="/data")
spatial, goal = suites["spatial"], suites["goal"]
selected = spatial | goal
selected = selected - goal.contains("tasks", "native task label")
metadata = selected.metadata()  # Arrow table; no media decoding.
dataset = selected.dataset()

registry = Collections({"all": spatial | goal, "all/spatial": spatial, "all/goal": goal})
print(registry.table())  # name, parent, depth, count, coverage.
```

`Release.select` returns such a registry for a release's collections, with every parent name (`clean` for
`clean/<task>`) the union of its children. A collection selected from a local copy of an HTTP source (CALVIN) needs
`revision=`, the ETag its preparation recorded; a pinned Hub commit cannot be overridden. A dataset loaded from the
catalog (`epishelf.load(address)`) gives the same collection through `dataset.collection()`; any other dataset needs
explicit `source=` and `revision=`.

`Collection.where(task=value)` performs scalar equality; `contains("tasks", value)` tests membership in a native list
column. Null values do not match. Unknown columns, wrong types and incompatible schema unions raise errors.
Arrow/pandas can analyze `metadata()`; use `select([EpisodeKey(...)])` to return to the exact set. Caller-supplied
metadata must have one row per episode in reader order and a string `id`; `schema=` types empty or all-null columns.
Built-in metadata providers cover LeRobot, CALVIN, HDF5, RoboTwin, Cortex and multi-file readers. Explicit rows or
`scan=True` are required for readers without metadata support; scanning may read source containers. Current indexes are
in-memory and set operations are linear; `max_episodes` is a count guard, not a memory guarantee.

In a `Collections` registry, every `a/b` is a subset of registered `a`; for `a/b/c`, `a/b` must also exist. Parents may
have extra episodes, siblings may overlap, and slash names do not imply task ownership. Missing parents and
out-of-parent members fail. `children`, `descendants` and `parent` inspect a registry without reading media.

Episode identity is `(source, revision, native episode ID)`, not a local row number. Union keeps left order then unseen
right members; intersection and difference keep left order. Conflicting metadata for the same identity fails; different
revisions never collapse. Cross-export equivalence is never inferred. `manifest()` records ordered membership and
coverage; `population_id` hashes membership, not file content. `available.restore(manifest)` validates membership
against a supplied local population. Neither receipt reconstructs a full reader, view or overlay. Prepared subsets have
`partial` coverage; unverified local copies must not be described as complete upstream releases.

## Views

```python
view = dataset.view(anchor="action", offsets={"action": [0, 1, 2]})
selection = view.select(0)  # Indices/references, not dense media.
sample = view.read(selection)  # Equivalent content to view[0].
batch = view.read_many(view.select_many([2, 0, 2]))
```

Ordinal `view` and physical `time_view` are distinct. Time views require signed integer nanoseconds on declared clocks
and explicit `Alignment` policies (exact/previous/nearest), tolerances and causal rules. `ClockMap` states rational
cross-clock scaling; unavailable mappings are errors, not guessed synchrony. Nearest ties choose the earlier sample.
Positions outside the episode follow the view's explicit `boundary` policy (below). No implicit interpolation of
rotations, commands or discrete events occurs. LeRobot row timestamps are retained natively; their rounded-nanosecond
index does not prove pre/post-action meaning.

| `boundary` | Anchors | A position outside the episode | Mask there |
| --- | --- | --- | --- |
| `drop` (default) | only those whose whole window lies inside | does not occur | — |
| `pad` | every step | no value (`None`; `source_indices` holds `None`) | False |
| `clamp` (ordinal views) | every step | the episode's first or last step of that stream | False |

`clamp` is the action-chunk convention of many trainers: a 16-step chunk anchored three steps before the end repeats
the last action, and history before the first step repeats the first frame. Its `source_indices` hold the steps
actually read; the mask still says which positions were not the requested step, so a trainer can weight or drop them.
Physical-time views refuse it: they select by alignment, not by step.

```python
view = dataset.view(anchor="action", offsets={"action": range(16), "cam": [-4, -2, 0]}, boundary="clamp")
```

### The task instruction

A LeRobot source exposes each episode's task as the record stream `annotation.tasks`: one record over the whole
episode, with payload `{"tasks": [...]}`. A view returns it when asked with `records=`, whose value is the causal flag.
Pass `False`: the export does not say when the instruction became available (`available_at` and evidence are unknown),
so `True` raises `DataError` instead of presuming it preceded the anchor.

```python
cam = "observation.images.image"
view = dataset.view(anchor="action", offsets={"action": range(16), cam: [0]}, records={"annotation.tasks": False})
sample = view[0]
actions, frame = sample.values["action"], sample.values[cam][0]  # 16 actions; one HWC uint8 frame
instruction = sample.records["annotation.tasks"][0].payload["tasks"][0]
```

An RGB stream decoded from a video (BRCD, LeRobot and Cortex exports; `stream.resizable`) can be read resized in the
decoder: `stream.read_many(indices, size=(height, width))` (TensorCodec `Resize`: bilinear, antialiased; the stored
size reads the stored frames). Other streams refuse a size. `with_streams` derives streams from a dataset's own, for
any reader, so a view can read one camera at two sizes:

```python
from epishelf import resize

dataset = dataset.with_streams(cam_head_history=resize("cam_head", (128, 128)))
view = dataset.view(
    anchor="action",
    offsets={"action": range(30), "cam_head": [0], "cam_head_history": range(-500, 0, 25)},
    boundary="clamp",
)
```

A derived stream has its base stream's frames, length, clock, time index and semantics (plus `resized_from`), and
`encoded` is None, so `copy` never keeps it. It may take a new name or replace its own base stream
(`with_streams({name: resize(name, size)})` for every camera at one size). Views still build from the base's stream
index, masks and clamping apply as usual, and a batch decodes each (episode, video, size) once, each size with its own
decoder. Fingerprints, and so annotation layers, are the base's. The resize runs after full-size RGB conversion, so it
saves memory and transfer rather than read time (20 history frames of a 640x480 camera: 18.4 MB at native size, 0.98 MB
at 128x128; [report](../reports/stream-sizes.json)).

Selection can read metadata, times and annotation indexes, but no dense payload. Batched execution coalesces requests
and restores caller order, duplicates and masks. Selections are bound to a runtime view, not portable cache artifacts.
Masks show selected positions, not every possible source-invalid value; persistent indexes and streaming views are not
implemented.

Ordinal views build from the reader's stream index when it has one (BRCD per-step tables, LeRobot metadata, or a
collection of such sources): each stream's kind, clock and per-episode lengths, without opening an episode. Each
episode is checked against the index again when it is first read, and a disagreement is an error. Without an index
(other readers, per-episode BRCD layouts, record streams whose presence varies), and for every physical-time view,
construction opens every selected episode. Once an index-built view has checked an episode, BRCD step streams of later
samples are read across episodes in one steps-table read.

A flat view lays one stream of every episode end to end:

```python
action = dataset.flat("action")  # lazy; len(action) is the total step count
action[np.array([[5, 6], [90, 91]])]  # (2, 2, *sample shape), read grouped by episode
action.bounds  # episode e spans bounds[e]:bounds[e + 1]
```

Indexing does not stop at episode boundaries; `bounds` and `locate(indices)` say where they are. For windows that stay
inside an episode, use a view with a `boundary` policy. Lengths come from `dataset.stream_lengths(stream)`, which reads
a reader's own index when it has one (BRCD, LeRobot) and otherwise opens every episode. Reads go through each episode's
stream (the last few episodes stay built per process); BRCD step streams read straight from the steps table instead,
and a slice over episodes stored in table order is one table slice.

## Process resource budgets

Readers keep per-source resources (video decoders, Blob Pack shard indices and descriptors, Parquet footers and Arrow
payloads) under one process-local LRU manager. These are the defaults:

```python
from epishelf import configure_resources, resource_stats

configure_resources(decoders=8, arrow_bytes=64 << 20, parquet_footers=256, shard_indices=1024, shard_descriptors=16)
print(resource_stats())
```

Limits bound idle retention only; active resources can exceed them, and they are not an RSS guarantee. Reader
constructor limits are additional local idle ceilings and never raise the process limits. Changing the configuration
during reads trims idle resources immediately. `resource_stats()` gives idle and in-use counts, cumulative decoder
opens and evictions, and the inherited quarantine count. Decoder and Arrow payloads are not shared across readers.

FFmpeg threads are a per-reader option, one by default (`threads=0` lets FFmpeg choose). For LeRobot or BRCD training,
pass `random_access=True` to `RobotDataset.open`; the default keeps sequential readahead.

A decoder operation holds an exclusive lease; a busy decoder never blocks another request, which opens a new one.
Eviction leaves returned arrays and frames valid. `close()` releases idle resources and retires outstanding leases
when they finish; later reads reopen what they need. Live Blob Pack handles stay valid after a reader closes and can
move between threads. Parquet columns larger than the cache are read but not cached. Failures while closing discarded
resources are logged; errors from creating or using a resource propagate.

After a fork, inherited resources are quarantined without closing their native objects, and the child's limits apply
to what it retains itself; close readers before forking to avoid that baseline. Pickles carry configuration only. Spawn
workers start with the default limits: call `configure_resources` in the worker initializer to change them.

## Mixtures and sampling

`Mixture` samples components by explicit weights, with replacement, then uniform indices within each component.
Overlaps contribute probability more than once: equal weights are not uniform over the union. `start` and
`rank/world_size` partition deterministic draw positions; to reproduce draws, record the seed, NumPy version and
consumed position beside `manifest()`. Streaming and without-replacement mixtures are not implemented.
`EpochSampler.advance(n)` must be called after consumption so worker prefetch does not skip unseen samples on resume;
it does not checkpoint the trainer or optimizer.

```python
import epishelf
from epishelf import Mixture

suites = epishelf.release("libero/ipec-no-noops").select(["spatial", "object"])  # local mirrors
libero = suites["spatial"] | suites["object"]
clean = ["*/aloha-agilex_clean_50.zip"]  # the clean demonstrations: the standard training set
robotwin = epishelf.select(["robotwin2/official/all"], files=clean)["robotwin2/official/all"]
views = {  # each component keeps its own streams and chunk length
    "libero": libero.dataset().view(anchor="action", offsets={"action": range(16)}, boundary="clamp"),
    "robotwin": robotwin.dataset().view(
        anchor="joint_action/vector", offsets={"joint_action/vector": range(50)}, boundary="clamp"
    ),
}
mixture = Mixture(views, weights={"libero": 1, "robotwin": 1})
mixture.manifest()  # weights, sizes, sources, revisions: a record of what was trained on
```

A component built from a `Collection` (the collection, its `dataset()`, layered or derived versions of that, or a view
of them) takes the collection's `population_id`; any other component needs `population_ids={name: ...}`, never an
identity guessed from a path. The unit is `episode` when every component is a dataset, `step` when every one is a
view, and otherwise must be passed as `unit=`.

## Custom streams and records

`Episode.streams` is a mapping of names to `Stream` objects, not a fixed observation/action schema. Each stream owns
its length, reader and specification; timestamps are optional, independent `TimeIndex` objects. `RecordStream` is a
stream of scoped records whose payloads are mappings, not necessarily text. For example, this action-free episode
combines state with structured reasoning:

```python
from epishelf import Episode, EvidenceRef, Record, RecordStream, RobotDataset, Stream, StreamSpec

states = [(0.0, 0.1, 0.2), (0.1, 0.1, 0.2), (0.2, 0.1, 0.2)]
state = Stream(StreamSpec("state", "state", "float64", (3,), clock="robot/step"), len(states), states.__getitem__)
plan = Record(
    "plan/0",
    0,
    3,
    {"goal": "grasp", "target_xyz": (0.2, 0.1, 0.2), "confidence": 0.8},
    available_at=0,
    evidence=(EvidenceRef("state/0", 0, clock="robot/step"),),
    provenance={"producer": "example-planner"},
)
reasoning = RecordStream("reasoning", [plan], clock="robot/step")
episode = Episode("example", {"state": state, "reasoning": reasoning})
dataset = RobotDataset([episode], spec={"source": "in-memory example"})
view = dataset.view(anchor="state", offsets={"state": [0]}, records={"reasoning": True})
assert view[1].records["reasoning"][0].payload["confidence"] == 0.8
```

`records={"reasoning": True}` requests causal eligibility checks; `False` permits noncausal records, such as offline
supervision. Availability and evidence come from the producer and are never inferred from a label's scope.

Data already in memory, such as a simulator's demonstrations, converts the same way: a list of episodes is a reader,
and a stream over an array reads by indexing it. For example:

```python
import numpy as np

from epishelf import Episode, RobotDataset, Stream, StreamSpec


def array_stream(name, kind, values):
    spec = StreamSpec(name, kind, str(values.dtype), values.shape[1:])
    return Stream(spec, len(values), values.__getitem__, values.__getitem__)


frames = np.zeros((40, 224, 224, 3), np.uint8)  # one episode's camera frames, states and actions
states = np.zeros((40, 7), np.float32)
actions = np.zeros((40, 7), np.float32)
episodes = [
    Episode(
        "demo-0",
        {
            "front": array_stream("front", "image", frames),
            "state": array_stream("state", "state", states),
            "action": array_stream("action", "action", actions),
        },
        metadata={"instruction": "put the red block on the blue pad"},
    )
]
RobotDataset(episodes, spec={"source": "my simulator, generator v1"}).convert("demos-brcd", rate=10)
```

Data stored compressed (frames in files) uses a reader that decodes in `read` / `read_many` instead of holding arrays.

Custom sensor or annotation readers use this same contract. A new name does not supply a decoder: the adapter
implements `read`, optionally `read_many`, and declares source meaning. `read_many` receives the requested indices
checked, as an int64 array with negatives resolved, and returns as many samples in that order: a sequence, or one
ndarray for a fixed-shape stream. `StreamSpec` describes
values; it is not an automatic payload-schema validator. The existing `RecordStream` API uses nonempty half-open
intervals; record-event anchors and a merged event iterator are not implemented. Physical-time views currently select
timestamped value streams, while ordinal views can include scoped records on their anchor clock.

## Records and overlays

`Record.start:stop` is scope, `available_at` is information availability and `EvidenceRef` describes evidence including
future or privileged sources. Causal selection rejects unknown/future/unmapped/privileged evidence; noncausal access
remains possible. `with_overlay` joins another opened dataset's record streams on explicit episode IDs, stream and
bounds, in memory; `with_layer` opens a persisted [annotation layer](formats.md#annotation-layers). Same length is not
proof of alignment.

## Action meaning

`ActionSpec` describes named components, command mode, units, frames, controller and observation timing; unknowns
remain unknown. `calvin/official@1` distinguishes absolute TCP targets from clipped normalized relative actions;
clipping is not invertible. [CALVIN renderer and
derivation](https://github.com/mees/calvin_env/blob/1431a46bd36bde5903fb6345e68b5ccc30def666/calvin_env/utils/utils.py)
ground that profile. `maniskill/pickcube-motionplanning@1` describes Panda joint targets and T-command/T+1-state
alignment including the terminal state; see the [official
recorder](https://github.com/haosulab/ManiSkill/blob/652ad9353c0223507a938f0e8d990dd6f1c771ad/mani_skill/utils/wrappers/record.py).
Generic readers do not inherit those claims from tensor shapes.

## Episode ranges and concatenation

`dataset.slice(start, stop)` selects episodes in `[start, stop)` in order; `dataset[index]` reads one episode.
Bounds follow Python slices: omitted bounds select the ends, negative bounds count from the end, oversized bounds clip,
and reversed bounds give an empty dataset. There is no step argument. The spec records `parent`, the normalized
`range`, and the episode count.

`RobotDataset.concat(datasets)` joins an iterable of datasets in order, including empty parts; an empty iterable
returns an empty dataset. Its spec lists the input `parts` and the total episode count. IDs, including duplicates,
and episode contents stay unchanged; operations requiring unique IDs still enforce their own constraints.

```python
from epishelf import RobotDataset

# Each worker converts its assigned contiguous range to a separate destination.
dataset.slice(start, stop).convert(shard_path)
combined = RobotDataset.concat(RobotDataset.open(path) for path in shard_paths)
```

Both operations are lazy and open no episode to answer metadata, IDs, lengths, stream indexes or flat reads: each of
these is answered completely from the parts' indexes or not at all (`None`), and stream indexes also need compatible
kinds and clocks. Nested ranges normalize to spans of the original dataset; derived streams and layers stay intact.
Without complete indexed lengths, `flat()` first scans every selected episode for its lengths. A part that cannot
supply a fast flat read disables the fast path for that stream across the whole composition. Backend failures
propagate. Homogeneous array batches keep their shape and dtype; heterogeneous batches stay lists; an empty request
returns `[]`. For scalar streams the slow path can return a flat list of NumPy scalars where the fast path keeps the
index shape. Fingerprints are per episode and keep the parent's identity through ranges, concatenations and wrappers.

Converting a nonempty composition requires complete indexed metadata, so that no field that exists only in an index is
lost; otherwise it refuses. Supply rows through `dataset.collection(source=..., revision=..., metadata=rows)` and
convert its `dataset()`, or convert the parts separately. `collection(scan=False)` likewise requires indexed or
supplied rows; `scan=True` scans the selected episodes, which recovers episode metadata only, not index-only fields.

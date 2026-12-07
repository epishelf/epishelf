# Design

Epishelf's data contract and what it leaves to other tools. [Usage](usage.md) describes the API;
[evidence](catalog.md#evidence) says how far each release has been checked. No design recovers unpublished data,
establishes controller meaning or guarantees throughput on arbitrary hardware.

## Mission and boundaries

Make heterogeneous robot demonstrations usable in an existing trainer with minimal preparation, stable meaning and
predictable resource costs. The design aims at three goals:

- **Convenience**: a pinned source, one explicit download and offline reopen, without manual conversion or file
  repair.
- **Standardization**: source-backed mappings that behave the same on every backend, keep native values and mark
  unknown, missing and lossy fields explicitly.
- **Performance**: throughput, batch wait, memory, disk and bytes read that can be measured on a declared workload and
  compared with a native loader on equal content.

Correctness and information preservation are constraints, not expendable goals. "Standard" means this library's stable,
documented contract—not industry adoption. Extensibility means new sources can be represented without replacing the
core or silently dropping data, not unlimited operations at zero cost.

A typical use is to compare releases, prepare and inspect a sample, write a thin adapter to the trainer, check its
batches and masks, train, and evaluate rollouts with [vla-eval](https://github.com/allenai/vla-evaluation-harness).
Epishelf does not execute training or simulation. Model formatting, tokenization, augmentations, teacher forcing,
objectives, optimization and checkpoints belong to the trainer. There is no mandatory new on-disk format, universal
action vector, model conversation schema or simulator dependency in the reader.

## Source, set, view, read

```text
Pinned source + reader -> episode streams and metadata
                      -> collection: named episode set
                      -> view: anchors, alignment, validity
                      -> selection: payload references and output order
                      -> read: coalesced physical reads -> trainer samples
```

The catalog names exact releases, revisions, processing and reported-result pointers. Choose a release before its
collections: filtered, re-encoded and original data are not interchangeable. A report association has an explicit match
strength; a score is a property of a model and evaluation, not a dataset. Reference releases are discoverable but
cannot be opened through an unverified reader. Existing local data can be used without a catalog entry.

Episode is the recording unit. Task, suite, scene and embodiment are optional metadata, not required classes or
exclusive ownership hierarchies. A collection is an explicit episode set; `a/b` must be a subset of registered `a`,
while siblings may overlap. Slash only constrains membership, not task meaning. Metadata and Arrow set operations let
researchers inspect a suite, exclude a bad task or form mixtures without decoding media. Mixture weights and sampling
units are separate from collection membership. Segment annotations retain parent-recording identity rather than
becoming unrelated episodes.

An episode is independently indexed, typed streams, references and metadata. Actions are streams, not mandatory fields;
multiple robots, clocks, sparse events, ragged data and action-free recordings must remain representable. Annotations
use the same scoped-record model as other streams. A record's subject/scope, availability to an actor, evidence and
producer provenance are distinct. A hindsight label about time *t* may use future frames and must not silently become
an observation available at *t*. Preserve beliefs and later corrections separately; unknown availability is not causal
permission.

Normalize established common representations, not arbitrary tensor shapes: decoded RGB is HWC `uint8`, declared gray12
depth becomes metric float32, timestamp conversion retains native precision/provenance, intervals are half-open, and
action components have source-backed controller meaning when known. Do not infer coordinate frames, gripper mode,
action duration, T/T+1 alignment or clock synchronization from array dimensions. Native access and a field inventory
preserve what a standard projection cannot express. A selected source field is mapped, retained natively, or explicitly
omitted with fidelity; lossy filtering, compression, resampling and annotation rewrites get named profiles and counts
(release transforms do; most source-specific action and camera profiles are not written yet).
A reduced third-party export cannot recover missing upstream fields.

Views select training inputs and targets without changing source meaning. Ordinal offsets and physical-time offsets are
separate. Exact/previous/nearest alignment requires declared clocks, tolerances and causality; no automatic resampling,
cross-clock guess or terminal observation synthesis. History stays inside episode and continuity bounds. Missingness,
padding and causal admissibility are distinct; trainer-specific attention/loss masks remain in the trainer. Sparse
subgoals should not be broadcast across frames without an explicit weighting policy. Batch execution may reorder
physical I/O but must restore sample order and never replace failed samples or alter sampling.

Nothing downloads implicitly: `download` is the one explicit acquisition, of a whole release or collection or of
selected episodes. A dry run shows what a whole download would take; a byte budget (`max_bytes`) is an optional
guard, not a requirement. Preparing selected episodes is resolve -> acquire -> verify -> stage -> validate -> publish.
Use explicit selections, checksums where available, immutable published artifacts, resumable interrupted state and
explicit partial-coverage labels. Do not keep
duplicate media merely to serve alternate views. Materialize an index or representation only when equivalent-content
measurements justify its construction and storage cost. A persistent cache (none exists yet) must bind source, reader,
selection, view, clock and overlay revisions; a mutable filename is insufficient.

### Maintained and recorded

The catalog keeps a short maintained set (`catalog/maintained.py`) of widely used data for fine-tuning and for
pre-training: releases, and mixtures (a recipe's stage) with the releases their inputs correspond to. Maintained data
has breakage fixed before a release, and when the publisher revises it the pin is moved and re-checked. Everything else
is recorded as it was when added: read the same way where a reader exists, not followed. This says what is kept
working; it is separate from [evidence levels](catalog.md#evidence), which say how far a release has been checked.

## Formats, packaging and readers

A reader reads a format, never the packaging it travels in:

1. **Files addressable as published** (LeRobot, HDF5 or NPZ files, Parquet) are read as published.
2. **Plain packaging around such files** (tar, ZIP, zstd, gzip and nestings of them) is transport, not format.
   `download` unpacks it into the publisher's own file layout, and the reader reads the unpacked files. Reading
   through packaging would decompress a whole package to read one episode and put archive handling into the read
   path, where every worker repeats it.
3. **Formats not made for training reads** (recording and logging formats such as MCAP and rosbag, time-ordered
   message logs) get no reader. They are converted once to BRCD by the user's own code; `examples/convert/` shows
   how, and a conversion there is an example, not a supported source.

Where sources stand: MolmoBot-Data (shard tars of zstd packages) and the RoboTwin 2.0 and DOMINO archives (a ZIP per
task and configuration) are unpacked by whole downloads. CALVIN (ZIP), AgiBot World 2026 (tar.gz), RoboInter's
LeRobot files (tars) and Cortex's AgiBot Beta and Galaxea media (task tars) are unpacked when selected episodes are
downloaded. RoboChallenge is read from extracted files; acquiring its split tars is not implemented. The MCAP releases (ABC-130K, EgoSuite, RealOmin, HIW-500) are case 3 and catalogued as reference; EgoSuite's has a
conversion example. The RLDS releases are catalogued as reference only, as there is no RLDS reader; so are the Lance
(Hy-Embodied), WebDataset (Egocentric-100K) and InternData-A1 LeRobot archive releases.

## Why this boundary

[MediaRef](https://github.com/open-world-agents/MediaRef) with [TensorCodec](https://github.com/epishelf/tensorcodec)
supplies PTS-based frame selection without a PyTorch runtime; native depth bypasses RGB conversion. Epishelf keeps
worker-local resource ownership, clock alignment and the interpretation of sensor units, scale and invalid values;
MediaRef is not an episode/stream schema. PyAV validates source headers and encodes conversions; it adds no pixel
decoding path.

Pinned [RLDS](https://github.com/google-research/rlds/blob/b35dac3a6b73396b0cb8773095999c4b5d70947c/README.md) and
[OWA data](https://github.com/open-world-agents/open-world-agents/blob/366fb37e9f8346bc20ec7f36c0ee5275fd55be0a/projects/owa-data/README.md)
snapshots informed the decision; neither is a dependency or adopted format.
[Dexbotic](https://github.com/dexmal/dexbotic/blob/main/docs/Data.md), [StarVLA](https://github.com/starVLA/starVLA),
[robomimic](https://robomimic.github.io/docs/datasets/overview.html) and
[LeRobot](https://github.com/huggingface/lerobot) are precedents for multi-benchmark data paths. Epishelf's target is a
trainer-independent contract joining source-specific preparation, preserved semantics and measured resource costs.

| Material | Useful observation | Epishelf decision |
| --- | --- | --- |
| [RLDS nested operations](https://github.com/google-research/rlds/blob/b35dac3a6b73396b0cb8773095999c4b5d70947c/rlds/transformations/nested_ops.py) | Episode-local sequences and element transforms differ. | Keep episode boundaries; flattening is a view of the same selection, not a second meaning. |
| [RLDS batching](https://github.com/google-research/rlds/blob/b35dac3a6b73396b0cb8773095999c4b5d70947c/rlds/transformations/flexible_batch.py) | Logical samples can execute in batches. | Deduplicate reads without changing examples or weights. |
| [OWA architecture](https://github.com/open-world-agents/open-world-agents/blob/366fb37e9f8346bc20ec7f36c0ee5275fd55be0a/projects/owa-data/ARCHITECTURE.md) | Recording, event processing and model-ready sequences are different stages. | Separate source meaning, selection and execution; leave model encoding to trainers. |
| [OWA event conversion](https://github.com/open-world-agents/open-world-agents/blob/366fb37e9f8346bc20ec7f36c0ee5275fd55be0a/projects/owa-data/owa/data/processing/mcap_to_event.py) | Interval selection and resampling can occur during conversion. | Event serialization is not automatically lossless; scope and conversions stay explicit. |
| [OWA media transform](https://github.com/open-world-agents/open-world-agents/blob/366fb37e9f8346bc20ec7f36c0ee5275fd55be0a/projects/owa-data/owa/data/datasets/transforms/fsl.py) | Deferred media loading supports batches; some failures substitute images. | Defer/coalesce reads, but fail instead of silently substituting observations. |

Uniform synchronized step rows suit behavior cloning but force early alignment across independent rates and
overlapping labels. A universal event store adds conversion and storage for data already efficient as arrays; point
events alone cannot encode interval scope or availability. Native dicts avoid conversion but push all semantic research
into every trainer. A general query optimizer and model-specific materialization would add machinery before measured
need. Read good existing exports directly; permit compact derived indexes without redefining the episode.

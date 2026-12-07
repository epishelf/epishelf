# Contributing

Read [design](docs/design.md) and [current API](docs/usage.md) before changing source semantics. Preserve native
meaning; do not infer controller conventions from tensor sizes. Dataset licenses and credentials remain external to the
repository.

## Layout

- `src/epishelf/`: contracts (`core.py`), views, readers, preparation and conversion.
- `src/epishelf/catalog/`: the registry: `model.py` (Family, Release, Source), one module per family, the sampled
  evidence (`evidence.py`), the maintained set (`maintained.py`) and pinned listings (`manifests/`).
- `tests/`: synthetic contract, resource and regression tests; no corpus downloads. Shared fixtures are in
  `tests/builders.py`; `-m "not slow"` skips multi-process conversion and wall-clock budgets.
- `docs/`: catalog, usage, formats, design, one page per family (`docs/families/`) and per recipe
  (`docs/recipes/`).
- `scripts/`: real-data checks (`checks/`), benchmarks (`bench/`) and maintenance (`maintenance/`); see its index.
- `examples/`: code to copy, not library code: conversions of formats Epishelf does not read (`convert/`).
- `reports/`: the reports checks and documented numbers cite, not training data.
- `artifacts/`, `data/`, `.venv/`: ignored local working data/environments.

Do not reorganize readers into a framework of empty layers. Selection and reading are separate responsibilities;
ordinal and time views share `views.py`. Storage-specific behavior belongs in the respective reader or preparation
recipe, and source-specific options in the catalog's `Source`, never in a branch on a name.

## Development

```bash
make sync     # uv sync --group dev
make check    # what CI runs: lint, types (ty), generated docs, tests
make e2e      # real Hub data, before changing preparation or readers
make format   # ruff fixes and formatting
make docs     # regenerate the documentation blocks from the catalog
```

The library is typed and ships `py.typed`; `make check` runs ty over `src`, and Ruff requires parameter and return
annotations on every function there. Shared aliases live in `src/epishelf/_typing.py`.

Tests come in three tiers:

| Tier | Where | Runs | What it covers |
| --- | --- | --- | --- |
| Unit and synthetic integration | `tests/` | CI, `make test` (`make test ARGS='-m "not slow"'` skips multi-process conversion and wall-clock budgets) | Contracts, readers, views, conversion, preparation against a fake Hub, resource counts, docs consistency |
| End to end | `tests/e2e/` | `make e2e`; skipped elsewhere | Real pinned Hub data, about 80 MB, one source of each kind: episode downloads within budget, CLI check, conversion provenance, offline reuse. Data stays in `EPISHELF_E2E_DIR` (default `artifacts/e2e`) and is reused |
| Source checks and benchmarks | `scripts/checks/`, `scripts/bench/` | By hand; gigabytes | Sampled evidence for the catalog (`catalog/evidence.py`) and the encoding and stream-size reports under `reports/` |

Run `make e2e` before handing off changes to preparation, readers or the catalog's sources: synthetic tests cannot see
a wrong path, field or marker on real data.

Use the uv environment; do not modify system Python. `uv.lock` stays ignored; advance `tool.uv.exclude-newer`
deliberately. Record resolved versions for actual experiments rather than treating a cutoff as a cross-platform
lockfile.

CI runs lint, format, tests and package builds on Python 3.11–3.14 without dataset downloads. GitHub Actions are pinned
to release commit hashes; Dependabot checks for action updates monthly. Ruff uses a 119-character target.

## Adding a family or a release

1. Read the publisher's files and documentation; pin the Hub commit (or record that an HTTP source has none).
2. Add `src/epishelf/catalog/<family>.py` with `FAMILY = Family(...)` and register it in `catalog/__init__.py`, or add
   a release to its family. Say who produced the actions, `capture=` (`ego`, `umi`, `teleop`, `scripted`; see
   `CAPTURES` in `model.py`), and `domain=` (`sim`, `real`, `sim + real`; see `DOMAINS`), on the family and on a release
   that differs; a corpus needs a capture. Name releases `<publisher>[-<variant>]`; give the format (verify the
   LeRobot version in `meta/info.json`), a note saying what the files are, the source document, transforms, coverage
   and omissions, and every reported result that names the data, with its match strength. Put reader options,
   companion files, media and exclusions in the `Source`, not in reader code keyed by names. Many repositories or
   folders go in a pinned manifest written by `scripts/maintenance/pin_hub_manifests.py`.
3. Prepare and read a few episodes with a check script; compare values with the source read independently. Record what
   was checked in `catalog/evidence.py` with the report it wrote; never describe reader scope as checked.
4. Add or update `docs/families/<family>.md` (template: `docs/families/libero.md`), then run
   `scripts/maintenance/render_docs.py`. A benchmark family's page has a `## Standard training data` section: what
   the benchmark's protocol trains on, in releases and collections, what is held out and must not be trained on, and
   what is additional, each with a pinned primary source; say so where the sources do not state it. Tests keep the
   generated blocks, the cited reports and the catalog's invariants honest.

## Adding a reader

First classify the source by the [design's three cases](docs/design.md#formats-packaging-and-readers): files
addressable as published get a reader; packaging around them (tar, ZIP, zstd, gzip) is unpacked by `download` (an
`Unpack` on the `Source`, an entry of `UNPACKERS` in `acquire.py`) and the reader reads the unpacked files; recording
and logging formats get no reader: a conversion of one is an example under `examples/convert/`, not library code.
Never write a reader for a container.

Subclass `Reader` (`core.py`): `__len__` and `__getitem__`, plus only the capabilities the layout answers without
opening episodes. Add one row to `BACKENDS` in `dataset.py` (and a rule to `DETECT` if a path identifies the layout);
the constructor's keyword arguments are the reader options, listed in `docs/formats.md`.

## The maintained set

A new family, release or recipe enters the catalog unmaintained: recorded as it was when added. The maintained set is
`src/epishelf/catalog/maintained.py` and changes only by maintainers' decision. It groups data by what it is for,
fine-tuning or pre-training; in either group an entry is a release or a mixture (a recipe's stage, whose releases
come with it). An entry should be widely used, and every maintained release sampled against its source.

Removing an entry keeps the address and its page. A source-specific reader is written only for maintained data; other
layouts are documented as reference with a conversion script.

## Releasing

Set the version in `pyproject.toml` and `src/epishelf/__init__.py`, merge, then push the tag `v<version>`:
`.github/workflows/release.yml` checks that the tag is the package version, runs the checks, builds and publishes to
PyPI (trusted publishing). The PyPI page shows `README.md` with its links pointed at that tag.

## Dependencies

| Dependency | Purpose | Where used |
| --- | --- | --- |
| NumPy | Numeric stream values, masks, time alignment and sampling | Core contracts and readers |
| PyArrow | Typed episode metadata tables, native Parquet access and zstd decompression | Collections, releases, LeRobot, unpacking (MolmoBot) |
| MediaRef (`mediaref`) | Frame selection by presentation time over TensorCodec decoders | Media reader |
| TensorCodec (`tensorcodec`) | Video and image decoding (FFmpeg bundled, dav1d for AV1), decoder-side resizing | Media reader |
| PyAV (`av`) | Source header frame counts and rates; video encoding in conversion | Preparation, Cortex, RoboChallenge and MolmoBot readers, `convert` |
| blobpack | Blob Pack shards of BRCD datasets | BRCD reader and conversion |
| h5py | Native HDF5 demonstrations, including archived RoboTwin files | HDF5, RoboTwin and MolmoBot readers |
| Pillow | Encoded JPEG/PNG and image-file decoding, distinct from video | LeRobot and RoboTwin readers |
| huggingface-hub | Pinned repository metadata, authenticated URLs and verified downloads | Acquisition and preparation |
| Hatchling | Wheel and source-distribution building | Isolated build backend, not runtime |
| pytest | Synthetic contract and regression tests | Development only |
| Ruff | Lint, import ordering and formatting | Development only |
| ty | Type checking of `src` | Development only |
| pyarrow-stubs | PyArrow type information, so ty checks Arrow calls (PyArrow ships none); the organisation's fork at a pinned commit, which fixes stubs that disagree with PyArrow at runtime | Development only |

NumPy and PyArrow are part of the core API. The other runtime dependencies serve specific readers/acquisition; they are
currently installed together so documented sources work without extra-install discovery. That is a convenience choice,
not a claim that every reader needs every dependency. No simulator, LeRobot, pandas or TensorFlow installation is
required. PyTorch and TorchCodec are not dependencies.

Dependencies have no speculative version bounds; each lower bound in `pyproject.toml` says what it is for (MediaRef's
TensorCodec decoders and native output, TensorCodec's AV1 decoder, decoder-side resizing and image codecs). CI tests
the resolution selected under `exclude-newer`, not every allowed version. The Python 3.11 floor matches the supported
CI matrix.

MediaRef brings Pydantic, OpenCV, fsspec and other transitive dependencies; it is not a dependency-free decoder.
TensorCodec bundles its own FFmpeg, so no PyTorch runtime or system FFmpeg setup is needed. PyAV stays direct for
source header checks, where a decoder's estimated frame count is no substitute for a declared one, and for encoding.
Pillow stays direct for image files.

## Real data

Set `EPISHELF_DATA_ROOT` to the mirror (`hf/<org>/<repo>/...`, see `epishelf show`; `epishelf download` fills it),
or pass explicit locations. Existing source files are read-only. Scripts write only project artifacts/reports and must
use explicit episode/download selections. Before committing reports, replace private path prefixes with `<DATA_ROOT>` or `<PROJECT_ROOT>` and remove
host identifiers. Keep source revisions, workload, software versions and measurements; do not publish machine-specific
instructions.

A reader that opens a task does not establish its semantics or performance. Document reader scope, the episodes
actually checked and unresolved source issues separately. Update regression tests and affected reports
when changing mappings, preparation or views.

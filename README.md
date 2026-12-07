# Epishelf

<!-- generated:badges -->
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyPI](https://img.shields.io/pypi/v/epishelf?logo=pypi&logoColor=white&cacheSeconds=3600)](https://pypi.org/project/epishelf/)
[![CI](https://github.com/epishelf/epishelf/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/epishelf/epishelf/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE)
[![Datasets: 14 maintained · 62 catalogued](https://img.shields.io/badge/datasets-14%20maintained%20%C2%B7%2062%20catalogued-087E8B)](docs/catalog.md)
<!-- /generated:badges -->

**Robot datasets. One episode interface.**

![Fine-tuning datasets (LIBERO, RoboTwin) and pre-training datasets (DROID, YAM) share an episode interface. Each episode contains named streams; views select samples for your trainer.](docs/assets/epishelf-workflow.svg)

Epishelf makes robot demonstrations available to your training code as **episodes of typed streams**: cameras, robot
state, actions, language, subgoals and reasoning records, each with its own indices and timing. It downloads only what the
episodes you select need, leaves models and losses to your trainer, and names every release's publisher, pinned source and
what was done to the data.

It reads LeRobot v2.x and v3.0 and robomimic-style HDF5, and the layouts particular to RoboTwin 2.0, CALVIN and other
datasets ([formats](docs/formats.md#sources-read-as-published)), as they are published, and can
[convert](#convert-for-faster-training-reads) any of them to a layout made for fast training reads.

## What you can do with it

- **[Train on a benchmark's data](#train-on-a-benchmarks-data).** LIBERO, RoboTwin 2.0, CALVIN, RoboDojo and more: pick
  the release your evaluation expects, download it or a few episodes, read action chunks.
- **[Follow a published recipe](#follow-a-published-recipe).** MolmoAct2 and VLAct: which releases each input of the
  recipe corresponds to and how closely, and the mixture rebuilt the way the recipe weights its inputs.
- **[Compose your own](#compose-your-own).** Filter and combine collections, choose streams and windows, mix releases,
  and read your own data, or wrap it as [custom streams](docs/usage.md#custom-streams-and-records).

## Install

```bash
pip install epishelf  # or: uv add epishelf
```

Python 3.11+. Video decoding uses [MediaRef](https://github.com/open-world-agents/MediaRef) with
[TensorCodec](https://github.com/epishelf/tensorcodec); PyTorch is not required. To work from a source checkout, see
[Contributing](CONTRIBUTING.md#development).

## Quick start

Nothing downloads implicitly: `download` fetches a whole release (`--dry-run` shows its size first) or selected
episodes, and everything after it runs offline.

### Train on a benchmark's data

One benchmark name covers several exports (LIBERO has six), and they are different experiment inputs: each [family
page](docs/catalog.md) says which release to start with and which published results name it.

```bash
epishelf list libero      # its releases: publisher, format, transforms
epishelf download libero/ipec-no-noops/spatial --episodes 0:2 --local-dir data/spatial
```

```python
import epishelf
from epishelf import collate_samples

dataset = epishelf.load("libero/ipec-no-noops/spatial", path="data/spatial")
view = dataset.view(
    anchor="action",
    offsets={"action": range(16), "observation.images.image": [0], "observation.state": [0]},
    boundary="clamp",  # a chunk past the episode's end repeats its last action
)
batch = collate_samples([view[i] for i in range(4)])  # also a DataLoader collate_fn; view is map-style
batch["values"]["action"].shape  # (4, 16, 7)
```

Other benchmarks read the same way, with their own stream names:

```python
address = "robotwin2/official/all"
archive = ["adjust_bottle/aloha-agilex_clean_50"]
epishelf.download(address, episodes=[0], local_dir="data/robotwin", include=archive)
robotwin = epishelf.load(address, path="data/robotwin")
view = robotwin.view(anchor="joint_action/vector", offsets={"joint_action/vector": range(50)}, boundary="clamp")
```

### Follow a published recipe

A recipe records, for each input of each training stage, the releases that correspond to it, how closely (match
strength) and what is not established:

```python
from epishelf import recipes

for use in recipes["molmoact2"].stage("pre-post-train").uses:
    print(use.input, use.releases, use.match, use.gap)  # MolmoAct2-DROID ('droid/molmoact2',) Source ...
```

Each recipe page ends with the stage's mixture rebuilt from those releases, weighted the way the recipe's own loader
weights them, and lists what still differs: [MolmoAct2](docs/recipes/molmoact2.md#building-a-similar-mixture) (group
shares, the square root of each dataset's size) and [VLAct](docs/recipes/vlact.md#building-a-similar-mixture) (step
counts, Franka twice AgileX). Download the addresses it names first; a few episodes each make a dry run.

### Compose your own

Collections combine with set operations and metadata filters before any media is read. `select` reads local mirrors,
which `epishelf download` fills:

```bash
epishelf download libero/ipec-no-noops  # 1.9 GB
```

```python
import epishelf
from epishelf import RobotDataset

suites = epishelf.release("libero/ipec-no-noops").select(["spatial", "object", "goal", "10"])  # local mirrors
train = suites["spatial"] | suites["object"] | suites["goal"] | suites["10"]
train -= suites["goal"].contains("tasks", "open the top drawer of the cabinet")  # metadata only
view = train.dataset().view(anchor="action", offsets={"action": range(16)}, boundary="clamp")

mine = RobotDataset.open("path/to/dataset")  # LeRobot v2/v3, BRCD, CALVIN or HDF5, without the catalog
```

Releases of any families mix by explicit weights; the manifest records what was trained on:

```python
import functools
import operator

from epishelf import Mixture

tasks = epishelf.release("robotwin2/starvla-clean").select()  # the clean demonstrations: the standard training set
robotwin = functools.reduce(operator.or_, tasks.values())  # all 50 tasks
views = {  # each component keeps its own streams and chunk length
    "libero": train.dataset().view(anchor="action", offsets={"action": range(16)}),
    "robotwin": robotwin.dataset().view(anchor="action", offsets={"action": range(50)}),
}
mixture = Mixture(views, weights={"libero": 1, "robotwin": 1})
mixture.manifest()  # weights, sizes, sources and revisions of each component
```

See [mixtures and sampling](docs/usage.md#mixtures-and-sampling) for identities, units and resumable draws.
[Usage](docs/usage.md) also covers [custom streams and records](docs/usage.md#custom-streams-and-records), camera
history and physical-time views, resized decoding, annotation layers and batch reading.

### Convert for faster training reads

`epishelf convert` writes any readable source as a BRCD (Blob-Referenced Columnar Dataset): memory-mapped tables of
values beside zip shards of media, stored with [blobpack](https://github.com/epishelf/blobpack). It opens with the same
streams and views as its source ([choosing an encoding](docs/formats.md#choosing-an-encoding)):

```bash
# one of:
epishelf convert data/spatial data/spatial-brcd                                   # default: mkv/ffv1:gop=1, lossless
epishelf convert data/spatial data/spatial-brcd --encoding mp4/h264:crf=18:gop=2  # recommended for large datasets
epishelf convert data/spatial data/spatial-brcd --encoding copy                   # keep the source's encoded video
```

```python
dataset = RobotDataset.open("data/spatial-brcd", random_access=True)
```

`random_access=True` turns off kernel readahead on the media files, so a training loader reading short windows at random
places reads about the bytes it decodes. Readers that go through episodes front to back keep the default
([media decoding](docs/formats.md#media-decoding)).

## Catalog

The data below is maintained: breakage is fixed before a release, and when the publisher revises the data the pin is
moved and re-checked. Everything else is recorded as it was when added: read the same way where a reader exists, not
followed. [Evidence](docs/catalog.md#evidence) says how far each release has been checked.

<!-- generated:maintained -->
### Fine-tuning datasets

Data to fine-tune a policy on, commonly for a benchmark.

| Dataset | Release | Format | Domain |
| --- | --- | --- | --- |
| [LIBERO](docs/families/libero.md) | `ipec-no-noops` | lerobot-v2.1 | sim |
| [CALVIN](docs/families/calvin.md) | `official` | calvin-npz | sim |
| [RoboTwin 2.0](docs/families/robotwin2.md) | `starvla-clean` | lerobot-v2.1 | sim |
| [RoboCasa](docs/families/robocasa.md) | `davian-h50` | lerobot-v3.0 | sim |
| [RoboCasa365](docs/families/robocasa365.md) | `ember` | lerobot-v3.0 | sim |
| [RoboCasa-GR1 tabletop](docs/families/robocasa-gr1.md) | `nvidia` | lerobot-v2.0 | sim |
| [RoboDojo](docs/families/robodojo.md) | `official-joint-v21` | lerobot-v2.1 | sim |
| [BEHAVIOR](docs/families/behavior.md) | `official-2026` | lerobot-v3.0 | sim |
| [Push-T](docs/families/pusht.md) | `lerobot` | lerobot-v3.0 | sim |

### Pre-training datasets

Data to pre-train on: a corpus, or a published checkpoint's mixture.

| Mixture | Releases |
| --- | --- |
| [MolmoAct2: Pre- and post-training](docs/recipes/molmoact2.md) | [`bimanual-yam/molmoact2`](docs/families/bimanual-yam.md), [`so100/molmoact2`](docs/families/so100.md), [`droid/molmoact2`](docs/families/droid.md), [`molmoact/molmoact2`](docs/families/molmoact.md), [`oxe/molmoact2`](docs/families/oxe.md) |

The [catalog](docs/catalog.md) also records 48 more releases (34 families in all) and 2 more recipes as they were when added: documented the same way, read the same way where a reader exists, and not followed.
<!-- /generated:maintained -->

## Documentation

- [Catalog](docs/catalog.md): how families, releases, collections and sources are organized; evidence levels and
  match strength; every family page (releases, caveats, published results, checks), every release's checks and
  reports, and every recipe page.
- [Usage](docs/usage.md): choosing, downloading and loading; episodes and collections; views, mixtures, custom streams.
- [Examples](examples/README.md): converting a format Epishelf does not read (MCAP and other logs) to BRCD.
- [Formats](docs/formats.md): the layouts read as published; prepared selections, BRCD datasets and conversion,
  annotation layers, media decoding.
- [Design](docs/design.md): the data contract and the convenience, standardization and performance goals.
- [Contributing](CONTRIBUTING.md): development, adding a family.

For closed-loop policy evaluation, see [vla-eval](https://github.com/allenai/vla-evaluation-harness); Epishelf and
vla-eval can be used independently.

## License

Epishelf is licensed under the [Apache License 2.0](LICENSE). It does not redistribute datasets: each release is
downloaded from its publisher and stays under the publisher's own license and terms, which you are responsible for
following. Family pages link each release's source.

# AgiBot World

Corpus · real · [all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

AgiBot World 2026's official real-world recordings, LeRobot v2.1 datasets packed in tar.gz archives, with RGB, depth
and skill annotations. It is a multi-track corpus, not a single fine-tuning split paired with a simulator benchmark.
AgiBot World Beta, the 2026 simulation archives and the AgiBot episodes referenced by [Cortex](cortex.md) are
separate sources.

## Start here

There is one release, `official-2026`, with one collection per archive. An archive cannot be loaded directly: prepare
explicit archive-local episodes first, then load the prepared path.

```python
import epishelf

release = epishelf.families["agibot"].release("official-2026")
archive = "RichInteraction/CommercialSpaces/task_4439/458713_458713"
path = "data/agibot"
release.download([archive], local_dir=path, episodes=[0], max_bytes=512 * 1024**2, max_source_read_bytes=512 * 1024**2)
dataset = release.load(archive, path=path)
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `official-2026` | lerobot-v2.1-archives | 323: `ImitationLearning/CommercialSpaces/task_3400/313498_314085`, `ImitationLearning/CommercialSpaces/task_3400/314096_314575`, `ImitationLearning/CommercialSpaces/task_3400/314576_315886`, `ImitationLearning/CommercialSpaces/task_3400/315903_317024`, `ImitationLearning/CommercialSpaces/task_3400/317029_317933`, … | [agibot-world/AgiBotWorld2026](https://huggingface.co/datasets/agibot-world/AgiBotWorld2026/tree/4423752b8fa754533c0cd1e6fa3ff9e4cc690566) | [sampled](#checks) | — |

- `official-2026`: Official real-world LeRobot v2.1 archives of AgiBot World 2026. Prepare explicit archive-local episode IDs before opening. Skill segments and dual key frames read as record streams; original IDs, single key frames, calibration and takeover data stay in source metadata.
<!-- /generated:releases -->

Collections are named `track/scene/task/archive`: 323 pinned archives across 37 task directories in
`ImitationLearning`, `ReinforcementLearning` and `RichInteraction`. A parent name (`RichInteraction`, or a task
directory such as `RichInteraction/CommercialSpaces/task_4439`) selects every archive under it; pass the prepared
paths with `release.select([...], paths={...})`.

Preparation makes one forward pass over one compressed archive, verifies its pinned SHA256 and keeps the metadata
plus the selected episodes' files. `max_bytes` bounds the output and `max_source_read_bytes` the compressed input
(default 8 GiB); an archive larger than the input budget is refused. When the local mirror holds the archive
(`$EPISHELF_DATA_ROOT/hf/agibot-world/AgiBotWorld2026/<archive>.tar.gz`, size-checked against the pin), preparation
reads it instead of the Hub. A manually extracted dataset root opens with
`RobotDataset.open(path, backend="agibot2026")`; prepared directories record their backend.

## Caveats

- `capture` is `teleop` on weaker evidence: the [AgiBot World paper](https://arxiv.org/abs/2503.06669) (Section III-A,
  VR and whole-body motion capture) describes the 2025 release; the 2026 card says only "free-form collection mode".
- Episode IDs are archive-local.
- Native gray16 depth stays HWC uint16 with unknown physical units.
- Skill segments and dual key frames become the record streams `annotation.instructions` and
  `annotation.keyframes`; their availability to an online policy is unknown. Single key frames, calibration and
  takeover fields stay in `episode.metadata["source_info"]`.

## Checks

<!-- generated:checks -->
- `official-2026`: One complete RichInteraction recording prepared from a 325.9 MB archive; all streams read, six RGB cameras and native uint16 depth checked. [Report](../../reports/real-and-plus-sources.json).
<!-- /generated:checks -->

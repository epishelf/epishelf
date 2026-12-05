# Egocentric-100K

Corpus · real · [card](https://huggingface.co/datasets/builddotai/Egocentric-100K) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Build AI's recordings of factory workers from a monocular head-mounted fisheye camera: video only, with no poses,
actions or language. [`builddotai/Egocentric-100K`](https://huggingface.co/datasets/builddotai/Egocentric-100K) is
gated (contact details are asked for) under Apache 2.0. Its card states 100,405 hours in 2,010,759 clips (median 180
s), 456×256 H.265 at 30 fps, 24.79 TB.

## Start here

Epishelf has no WebDataset reader, so the only release, `builddotai`, is reference-only: it cannot be prepared or
loaded. The files are WebDataset shards, `<factory>/<worker>/partNNNNN.tar` (each at most about 1 GB), holding one
MP4 and one JSON per clip, and one `intrinsics.json` per worker (OpenCV fisheye model, four distortion
coefficients, at 456×256). A shard can be streamed with the `datasets` library as the card shows, or read member by
member: every member is a whole clip.

```python
import epishelf

release = epishelf.families["egocentric-100k"].release("builddotai")
release.inspect()  # format, note and source document; release.readable is False
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `builddotai` | webdataset | — | [document](https://huggingface.co/datasets/builddotai/Egocentric-100K/blob/fae604b751b25337d6fd8c4c53e595910c28f68f/README.md) | reference only | — |

- `builddotai`: Build AI's release in a gated repository: WebDataset tar shards per factory and worker, each clip an H.265 MP4 (456x256, 30 fps, about 3 minutes) with a JSON of its metadata, and the worker's fisheye intrinsics; video only, no poses or actions.
<!-- /generated:releases -->

The pinned revision lists 29,966 shards (25.41 TB) from 238 factories and 14,228 worker folders, each with an
`intrinsics.json`, and one more `intrinsics.json` at the root ([evidence](../../reports/humanoid-umi-ego-sources.json)). The clip and hour totals are the card's; they were
not recounted, which would need every shard's headers.

## Caveats

- The clip JSON differs from the card's example: it has `clip_number` where the card shows `video_index`, and the
  members are named `factory_001_worker_001_0000.mp4` rather than `factory001_worker001_00001.mp4`.
- Calibration is per worker folder (that worker's device), not per clip.
- The shards add up to 25.41 TB (23.1 TiB) against the card's 24.79 TB.
- The first clip of the first shard, read by range, is HEVC, 456×256, 30 fps, 5,391 frames (179.7 s) by its header;
  its first frame decodes.

## Published use and results

No published result in the catalog names this release.

## Checks

<!-- generated:checks -->
No release of this family has a reader here.
<!-- /generated:checks -->

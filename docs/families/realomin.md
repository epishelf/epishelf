# RealOmin

Corpus · real · [all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

[`genrobot2025/10Kh-RealOmin-OpenData`](https://huggingface.co/datasets/genrobot2025/10Kh-RealOmin-OpenData) (gated)
records people doing household tasks with two handheld GenDAS grippers (a UMI-style interface): over 13,000 hours in
several stages, about 95 TB. Each clip is one MCAP file whose protobuf topics hold, per gripper (`robot0` left,
`robot1` right), H.264 fisheye video at 1600×1296 and 30 fps, camera calibration, IMU, a magnetic-encoder gripper
opening and a visual-inertial end-effector trajectory.

## Start here

Epishelf has no MCAP reader, so the only release, `official`, is reference-only: listed with its provenance and
reported use, but it cannot be prepared or loaded. The publisher's
[das-datakit](https://github.com/genrobot-ai/das-datakit) converts the format.

```python
import epishelf

release = epishelf.families["realomin"].release("official")
release.inspect()  # format, note, source document and reported results; release.readable is False
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `official` | mcap | — | [document](https://huggingface.co/datasets/genrobot2025/10Kh-RealOmin-OpenData) | reference only | — |

- `official`: Handheld dual-gripper (UMI-style) recordings in MCAP with protobuf topics and H.264 fisheye video, about 95 TB.
<!-- /generated:releases -->

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [VLAct, Appendix G](https://arxiv.org/html/2608.27550v1#A7) ([data map](../recipes/vlact.md)) | `official` | — | Source | Adding 20K trajectories to continued pre-training: 83.7% versus 82.6% LIBERO-Plus success (Table 11) | An ablation, not the main mixture. The 20K selection (filtered for continuity and replayability) and its delta end-effector conversion are unpublished. |

## Checks

<!-- generated:checks -->
No release of this family has a reader here.
<!-- /generated:checks -->

# Open X-Embodiment

Corpus · real · [project](https://robotics-transformer-x.github.io/) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Open X-Embodiment aggregates many robot datasets in RLDS. Epishelf catalogs the three that MolmoAct2 trains on, as
Ai2 re-exported them to LeRobot v3.0: BC-Z and RT-1 (Fractal) on the Google Robot, and BridgeData V2 on a WidowX.
The original RLDS releases and the other OXE datasets are not cataloged.

## Start here

There is one release, `molmoact2`, with one collection per dataset. Episode 0 of each took 0.3–0.9 GB to prepare,
since episodes share LeRobot v3.0 files with their neighbours.

```python
import epishelf

release = epishelf.families["oxe"].release("molmoact2")
path = "data/bridge"
release.download(["bridge"], local_dir=path, episodes=[0], max_bytes=1024**3)
dataset = release.load("bridge", path=path)
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `molmoact2` | lerobot-v3.0 | `bc-z`, `rt-1`, `bridge` | [allenai/MolmoAct2-BC-Z-Dataset](https://huggingface.co/datasets/allenai/MolmoAct2-BC-Z-Dataset/tree/cc12f4f4567edd1ecbf2d0ce72e806d6cbbfe22d)<br>[allenai/MolmoAct2-RT-1-Dataset](https://huggingface.co/datasets/allenai/MolmoAct2-RT-1-Dataset/tree/56f8834c03a6d92820a6d0a0731cf2f85b5689a7)<br>[allenai/MolmoAct2-Bridge-Dataset](https://huggingface.co/datasets/allenai/MolmoAct2-Bridge-Dataset/tree/6d5664ef3879f734c7270840dd7b099c07913ace) | [sampled](#checks) | pre-training ([MolmoAct2](../recipes/molmoact2.md)) |

- `molmoact2`: Three Open X-Embodiment datasets as used by MolmoAct2, with delta end-effector actions: BC-Z and RT-1/Fractal (Google Robot; one camera, 8-D state, 7-D action at 10 and 3 fps) and BridgeData V2 (WidowX; four cameras, 5 fps). Ai2's MolmoAct2 training export, LeRobot v3.0; language_annotations/ (re-annotated instructions) is not read.
<!-- /generated:releases -->

Collections: `bc-z` (39,350 episodes), `rt-1` (87,212) and `bridge` (53,192), one repository each. The exports do
not name the dimensions of the 8-D `observation.state` and 7-D `action`; MolmoAct2 treats the action as a delta
end-effector pose with 3–10 step chunks. In the sampled episodes the last action dimension takes only 0 and 1 (a
binary gripper command). Cameras: `observation.images.image` (RT-1 256×320; BC-Z declared 171×213 in `info.json` but
decoded as 172×214) and Bridge's `observation.images.image_0` to `image_3` (256×256).

## Caveats

- `capture` is `teleop`, the dominant value: BridgeData V2 has 50,365 teleoperated demonstrations and 9,731
  trajectories from a scripted policy ([paper](https://arxiv.org/abs/2308.12952)); whether MolmoAct2's export keeps
  the scripted ones is not checked. RT-1 was teleoperated with VR remotes ([paper](https://arxiv.org/abs/2212.06817),
  Appendix C.2); for BC-Z, on weaker evidence, the abstract says only "demonstrations and interventions".

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [MolmoAct2](https://arxiv.org/html/2605.02881v1#S3.SS4) ([data map](../recipes/molmoact2.md)) | `molmoact2` | `bc-z`, `rt-1`, `bridge` | Source | 2.5% of the robot pre-/post-training mixture each | No score isolates them; [the mixture](https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7/experiments/launch_scripts/data_mixtures.py) names the exports, revision unreported. |

## Checks

<!-- generated:checks -->
- `molmoact2`: One or two episodes prepared and read; numeric values equal the source Parquet. language_annotations/ is not read. [Report](../../reports/molmoact2-sources.json).
<!-- /generated:checks -->

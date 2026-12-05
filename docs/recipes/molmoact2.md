# MolmoAct2 data

[Catalog](../catalog.md) · [Usage](../usage.md) · [Evidence](../catalog.md#evidence)

MolmoAct2 ([paper, arXiv 2605.02881](https://arxiv.org/html/2605.02881v1), [code at `6070080`](https://github.com/allenai/molmoact2/tree/6070080a20321b4f498ab30f28e1d09ac465edb7))
turns the Molmo2-ER vision-language model into a robot policy in three stages: discrete-token pre-training on robot
trajectories mixed with multimodal data, post-training that adds a flow-matching action expert, and
embodiment-specific fine-tuning. Ai2 publishes every robot dataset of the pre- and post-training mixture as a
LeRobot v3.0 export; this page maps them to Epishelf releases (`epishelf.recipes["molmoact2"]`). The training code
reads internal copies under other names and pins no revision, so matches are Source at best
([definitions](../catalog.md#match-strength)). The paper re-annotates instructions with Qwen3.5-27B (Section 3.6);
the exports ship them under `language_annotations/`, which Epishelf does not read: episodes carry the source's own
tasks. Scores belong to models and evaluation protocols; they are pointers, not validation of these exports.

<!-- generated:recipe -->
### Pre- and post-training

[Maintained](../catalog.md#maintained): the releases below are kept working with this stage.

`build_molmoact2_pre_post_train` ([data_mixtures.py](https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7/experiments/launch_scripts/data_mixtures.py)): 90% robot trajectories and 10% multimodal data (paper Section 4.1.2); of the robot share, BimanualYAM, SO-100/101 and DROID 30% each, MolmoAct 2.5%, BC-Z, RT-1 and BridgeData V2 2.5% each; within a group, each dataset in proportion to the square root of its frame count ([data_loader.py](https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7/experiments/olmo/data/data_loader.py#L295-L328)).

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [MolmoAct2-BimanualYAM](https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7/experiments/launch_scripts/data_mixtures.py) | `yam_dual_molmoact2`, 30% of robot sampling; absolute joint actions, 30-step chunks | [`bimanual-yam/molmoact2`](../families/bimanual-yam.md) | Source | the training code reads internal copies under other names; revision not reported; the code lists 737 per-session repositories, the Hub export merges them into one |
| [MolmoAct2-SO100/101](https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7/experiments/launch_scripts/data_mixtures.py) | `so100_so101_molmoact2`, 30% of robot sampling | [`so100/molmoact2`](../families/so100.md) | Source | community repositories pinned at their current heads; the revisions MolmoAct2 read are unknown |
| [MolmoAct2-DROID](https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7/experiments/launch_scripts/data_mixtures.py) | `franka_droid`, 30% of robot sampling | [`droid/molmoact2`](../families/droid.md) | Source | the training code reads internal copies under other names; revision not reported |
| [MolmoAct Dataset (tabletop, household)](https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7/experiments/launch_scripts/data_mixtures.py) | `franka_molmoact`, 2.5% of robot sampling; `action.del_ee_action` as the delta end-effector target | [`molmoact/molmoact2`](../families/molmoact.md) | Source | a re-export of the MolmoAct Dataset, not the `allenai` files; the training code reads internal copies under other names; revision not reported |
| [BC-Z, RT-1 (Fractal), BridgeData V2](https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7/experiments/launch_scripts/data_mixtures.py) | `google_robot_bc_z`, `google_robot_fractal` and `widowx_bridge`, 2.5% of robot sampling each | [`oxe/molmoact2`](../families/oxe.md) | Source | the training code reads internal copies under other names; revision not reported |

Result (MolmoAct2 pre-/post-training): Pre- and post-training source; scores after embodiment fine-tuning do not isolate it.

### Franka fine-tune (Tables 4-6)

MolmoAct2-DROID alone.

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [MolmoAct2-DROID](https://arxiv.org/html/2605.02881v1#S6.SS2) | `build_molmoact2_droid`: absolute joint actions, 15-step chunks, original instructions | [`droid/molmoact2`](../families/droid.md) | Source | the training code reads internal copies under other names; revision not reported |

Result (MolmoSpaces and MolmoBot (zero-shot simulation); five real Franka tasks, 15 trials each): 37.7% MolmoSpaces, 20.6% MolmoBot, 87.1% real-world average (paper Tables 4-6).

### SO-100 fine-tune (Table 7)

MolmoAct2-SO100/101 alone.

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [MolmoAct2-SO100/101](https://arxiv.org/html/2605.02881v1#S6.SS2) | `build_molmoact2_so100_so101`: absolute joint actions, 30-step chunks, annotated instructions | [`so100/molmoact2`](../families/so100.md) | Source | community repositories pinned at their current heads; the revisions MolmoAct2 read are unknown |

Result (Five real SO-100 pick-and-place tasks with random camera poses, 15 trials each): 56.7% average score (paper Table 7).

### LIBERO fine-tune (Table 8)

The four suites jointly.

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [MolmoAct2-LIBERO](https://arxiv.org/html/2605.02881v1#S6.SS3) | `build_molmoact2_libero`: four suites jointly, front then wrist camera, original instructions | [`libero/molmoact2`](../families/libero.md) | Source | the training code reads internal copies under other names; revision not reported |

Result (LIBERO four suites): 97.2% average success; 98.1% for MolmoAct2-Think (paper Table 8).

### Outside the catalog

- The multimodal share (Molmo2 and Molmo2-ER image and video corpora, Tulu text; Section 3.5) and MolmoAct2-Think's monocular depth tokens (Section 5.1): not recorded episodes.
- RoboEval (Fig. 6) bimanual Panda demonstrations and the real bimanual YAM evaluation tasks (Fig. 7): not released as training data.
<!-- /generated:recipe -->

## Building a similar mixture

The record says which releases correspond; the mixture itself, its action representation, chunking and
preprocessing, is the trainer's. This assembles the robot share of `build_molmoact2_pre_post_train` from the same
releases: each group's share, chunk length and action stream as `data_mixtures.py` sets them, and within a group
each dataset weighted by the square root of its frame count, as MolmoAct2's loader does:

```python
from math import sqrt

import epishelf
from epishelf import Mixture

so100 = epishelf.release("so100/molmoact2")  # one collection per community repository
molmoact = ("tabletop", "household")
groups = {  # MolmoAct2 tag: (robot share, chunk length, action stream, addresses)
    "yam_dual_molmoact2": (0.3, 30, "action", ["bimanual-yam/molmoact2/all"]),
    "so100_so101_molmoact2": (0.3, 30, "action", [f"{so100.address}/{c}" for c in so100.collections]),
    "franka_droid": (0.3, 15, "action", ["droid/molmoact2/all"]),
    # remaining 10%: 2.5% each in data_mixtures.py; the paper gives only the total
    "franka_molmoact": (0.1 / 4, 10, "action.del_ee_action", [f"molmoact/molmoact2/{s}" for s in molmoact]),
    "google_robot_bc_z": (0.1 / 4, 10, "action", ["oxe/molmoact2/bc-z"]),
    "google_robot_fractal": (0.1 / 4, 3, "action", ["oxe/molmoact2/rt-1"]),
    "widowx_bridge": (0.1 / 4, 5, "action", ["oxe/molmoact2/bridge"]),
}
views, weights = {}, {}
for share, horizon, action, addresses in groups.values():
    for address, part in epishelf.select(addresses).items():
        views[address] = part.dataset().view(anchor=action, offsets={action: range(horizon)}, boundary="clamp")
    roots = {a: sqrt(len(views[a])) for a in addresses}
    weights |= {a: share * root / sum(roots.values()) for a, root in roots.items()}
mixture = Mixture(views, weights=weights)
mixture.manifest()  # weights, sizes, and each component's sources, revisions and excluded episodes
```

Every address must be mirrored locally (`epishelf download`, or `paths=`). The SO-100/101 group is the 1,206
repositories still reachable of the 1,220 MolmoAct2 lists, at their current heads rather than the revisions
MolmoAct2 read, and their cameras and joint conventions vary by repository. Left out: the 10% multimodal share,
the re-annotated instructions, MolmoAct2's normalization and image preprocessing. The `allenai` releases are
LeRobot v3.0, so an episode shares Parquet and video files with its neighbours: budget hundreds of MB to a few GB
per prepared selection ([evidence](../../reports/molmoact2-sources.json)).

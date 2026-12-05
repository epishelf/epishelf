# VLAct data

[Catalog](../catalog.md) · [Usage](../usage.md) · [Evidence](../catalog.md#evidence)

VLAct ([paper, arXiv 2608.27550](https://arxiv.org/html/2608.27550v1), [code at `4c41b66`](https://github.com/starVLA/VLAct/tree/4c41b666228b70d8ae166bb65ac8f6b392ea7919))
continues pre-training Qwen3-VL-4B on open robot trajectories mixed with image-text data, then fine-tunes a fresh
action head per benchmark. This page maps every robot dataset the paper and its code use to Epishelf releases
(`epishelf.recipes["vlact"]`). The paper names datasets and the code names repositories; neither pins a revision,
and several inputs are the authors' own conversions, so most matches are Source or Family
([definitions](../catalog.md#match-strength)). Paper tables 1, 4 and 5 report an OFT head; the released LIBERO-Plus
and VLA-Arena checkpoints use a PI head (VLAct README). Scores belong to models and evaluation protocols: they are
pointers, not validation of the releases.

<!-- generated:recipe -->
### Continued pre-training

`agilex_franka_5data_manualvel_balance_50` ([mixtures](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/starVLA/dataloader/gr00t_lerobot/mixtures.py)): AgileX bimanual data from InternData-A1 and RoboCOIN and Franka data from DROID and MolmoAct, each dataset sampled by its step count with the Franka side scaled to twice the AgileX mass, mixed with image-text data. Every input is a LeRobot v2.1 directory the authors prepared ([guide](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/scripts/run_scripts/Pretrain/README.md)).

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [DROID 1.0.0 (Appendix H)](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/DROID/compute_stats_gr00t_mp.py) | `DROID`: the authors' LeRobot v2.1 conversion, cameras `exterior_1`/`exterior_2`/`wrist`, 8-D joint state, 7-D delta end-effector action | [`droid/cadene-1.0.0`](../families/droid.md) | Family | the conversion and its revision are unpublished; the public exports keep DROID's own fields instead of a delta end-effector action |
| [DROID 1.0.1 (Appendix H)](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/DROID/compute_stats_gr00t_mp.py) | `DROID`: the authors' LeRobot v2.1 conversion of 1.0.1, as for 1.0.0 | [`droid/cadene-1.0.1`](../families/droid.md), [`droid/lerobot-1.0.1`](../families/droid.md) | Family | the conversion and its revision are unpublished |
| [(DROID)](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/DROID/prepare_droid_100.py) | `DROID_100`: a link to RoboInter-Data's `lerobot_droid_anno` with a new modality file | [`droid/robointer`](../families/droid.md) | Source | revision not reported |
| [MolmoAct](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/MolmoAct/convert_molmoact_to_lerobot_v21.py) | `allenai/MolmoAct-Dataset` household and tabletop, re-encoded by the authors to MP4 with renamed keys | [`molmoact/allenai`](../families/molmoact.md) | Source | the re-encoding is local; revision not reported |
| [InternData-A1](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/scripts/run_scripts/Pretrain/README.md) | split_aloha tasks of the official `sim_updated` LeRobot v2.1 archives, from an unpublished `split_aloha_tasks.txt` | [`interndata-a1/griffinlabs`](../families/interndata-a1.md) | Family | the official v2.1 archives versus this third-party extraction of the v3.0 ones; the task list is unknown |
| [RoboCOIN](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/RoboCoin/compute_stats_gr00t.py) | local folders named `Cobot_Magic_*` or `Split_aloha_*` | [`robocoin/official-agilex`](../families/robocoin.md) | Source | which of the 160 pinned AgileX repositories the authors used is not listed |

Result (Downstream fine-tunes: LIBERO-Plus, VLA-Arena, RoboTwin 2.0, DOMINO): Pre-training source; downstream scores (82.6% LIBERO-Plus, 92.5% RoboTwin 2.0) do not isolate it.

### RealOmin ablation (Appendix G)

20K RealOmin trajectories added to the pre-training mixture.

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [10Kh-RealOmin-OpenData](https://arxiv.org/html/2608.27550v1#A7) | 20K trajectories filtered for continuity and replayability, converted to delta end-effector actions | [`realomin/official`](../families/realomin.md) | Source | selection, revision and conversion unpublished; MCAP has no reader here |

Result (LIBERO-Plus after LIBERO fine-tuning): 83.7% versus 82.6% without it (paper Table 11).

### LIBERO-Plus (Table 1)

One benchmark's training data, fine-tuning a fresh action head.

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [LIBERO](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/LIBERO/data_preparation.sh) | the four IPEC no-op LIBERO repositories (`libero_all`) | [`libero/ipec-no-noops`](../families/libero.md) | Source | exact dataset revisions not reported |

Result (LIBERO-Plus robustness evaluation after standard LIBERO fine-tuning): 82.6% total success (paper Table 1, OFT head); released checkpoint uses a PI head.

### VLA-Arena (Table 4)

One benchmark's training data, fine-tuning a fresh action head.

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [VLA-Arena L0 Large](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/VLA-Arena/data_preparation.sh) | `VLA-Arena/VLA_Arena_L0_L_lerobot_openpi` (data_mix `vla_arena_L0_L`) | [`vla-arena/official-openpi/l0-l`](../families/vla-arena.md) | Source | revision not reported |

Result (VLA-Arena, 11 suites, levels L0-L2): 54.8% average success (paper Table 4, OFT head); released checkpoint uses a PI head.

### RoboTwin 2.0 Base (Table 2)

One benchmark's training data, fine-tuning a fresh action head.

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [RoboTwin 2.0 clean](https://arxiv.org/html/2608.27550v1#S4.SS2) | 50 clean aloha-agilex demonstrations per task, StarVLA's conversion (`Clean/<task>`) | [`robotwin2/starvla-clean`](../families/robotwin2.md) | Source | StarVLA's own published conversion; revision not reported |

Result (RoboTwin 2.0, 50 tasks x 100 episodes, Clean and Random): 80.5% Clean / 41.5% Random (paper Table 2, OFT head).

### RoboTwin 2.0 Data Scaling (Table 2)

One benchmark's training data, fine-tuning a fresh action head.

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [RoboTwin 2.0 clean and randomized](https://arxiv.org/html/2608.27550v1#S4.SS2) | `Clean/<task>` and `Randomized/<task>` of StarVLA's conversion (`robotwin_all_wrap_32`) | [`robotwin2/starvla-all`](../families/robotwin2.md) | Source | StarVLA's own published conversion; revision not reported |

Result (RoboTwin 2.0, 50 tasks x 100 episodes, Clean and Random): 92.5% Clean / 90.8% Random (paper Table 2, OFT head).

### DOMINO (Table 5)

One benchmark's training data, fine-tuning a fresh action head.

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [DOMINO clean](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/DOMINO/README.md) | `Clean_Dynamic` of the authors' LeRobot conversion of DOMINO clean archives (`domino_clean_wrap`) | [`domino/official`](../families/domino.md) | Family | the conversion is unpublished; embodiment and levels not stated |

Result (DOMINO, 35 dynamic tasks, clean setting): 18.50 SR / 34.20 MS (paper Table 5, OFT head).

### RoboCasa-GR1 (Fig. 5(d))

One benchmark's training data, fine-tuning a fresh action head.

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [GR00T simulation data, GR-1](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/examples/Robocasa_tabletop/train_files/download_gr00t_ft_data.py) | the 24 `gr1_unified.*_1000` folders (`fourier_gr1_unified_1000`), 20%, 50% or all trajectories | [`robocasa-gr1/nvidia`](../families/robocasa-gr1.md) | Source | folders named in the authors' download script; revision not reported (repository head) |

Result (RoboCasa-GR1 tabletop evaluation): 54.0% (all data), 51.0% (50%), 49.5% (20%) (paper Fig. 5(d), OFT head).

### RoboDojo (Table 3)

One benchmark's training data, fine-tuning a fresh action head.

| Input | What the code reads | Release | Match | Gap |
| --- | --- | --- | --- | --- |
| [RoboDojo](https://huggingface.co/StarVLA/VLAct-Qwen3VL4B-OFT-RoboDojo/blob/9b6579c93836bdd46e90f4d6d42c02adafb73c49/README.md) | the 35-task RoboDojo LeRobot v2.1 mixture (`robodojo_v21_all_h50_q99`) | [`robodojo/official-joint-v21`](../families/robodojo.md) | Source | export named; revision not reported |

Result (Official RoboDojo cloud evaluation): 10.66 score / 7.60% success (paper Table 3, leaderboard snapshot 2026-08-24).

### Outside the catalog

- Image-text co-training data (LLaVA-ReCap-CC3M; ShareGPT4V COCO captions from `StarVLA/LLaVA-OneVision-COCO`; in the Appendix D ablation RefCOCO, COCO-ReM, PixMo-Points, RoboPoint, SenseNova-SI-800K and Nemotron-SFT-Instruction-Following-Chat-v2): image and text corpora, not recorded episodes.
- Real Franka tasks (Section 4.3): 50 or 100 GELLO demonstrations per task collected by the authors, not released.
<!-- /generated:recipe -->

## Building a similar mixture

The record says which releases correspond; the mixture itself, its action representation and preprocessing, is
the trainer's. This assembles the robot part of `agilex_franka_5data_manualvel_balance_50` from the closest
releases. VLAct samples each dataset in proportion to its step count (`balance_dataset_weights`), then scales the
Franka datasets so that they carry twice the AgileX mass
([mixtures.py](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/starVLA/dataloader/gr00t_lerobot/mixtures.py#L555-L614)): AgileX 1/3, Franka 2/3, and within
each side, by steps. Every dataset is read in 50-step action chunks:

```python
import epishelf
from epishelf import Mixture


def addresses(release, prefix=""):
    release = epishelf.release(release)
    return [f"{release.address}/{c}" for c in release.collections if c.startswith(prefix)]


split_aloha = [f"actions.{part}.position" for part in ("left_joint", "right_joint", "left_gripper", "right_gripper")]
agilex = {  # bimanual AgileX, absolute joints and grippers
    **dict.fromkeys(addresses("interndata-a1/griffinlabs", "split_aloha/"), split_aloha),
    **dict.fromkeys(addresses("robocoin/official-agilex"), ["action"]),
}
franka = {  # single Franka, end-effector pose and gripper
    "droid/cadene-1.0.1/all": ["action.cartesian_position", "action.gripper_position"],
    "droid/robointer/all": ["action"],  # VLAct's DROID_100
    "molmoact/allenai/household": ["actions"],
    "molmoact/allenai/tabletop": ["actions"],
}
views, weights = {}, {}
for share, group in ((1 / 3, agilex), (2 / 3, franka)):
    for address, part in epishelf.select(list(group)).items():
        streams = group[address]
        views[address] = part.dataset().view(
            anchor=streams[0], offsets={s: range(50) for s in streams}, boundary="clamp"
        )
    steps = sum(len(views[a]) for a in group)
    weights |= {a: share * len(views[a]) / steps for a in group}
mixture = Mixture(views, weights=weights)
mixture.manifest()  # weights, sizes, and each component's sources, revisions and excluded episodes
```

Every address must be mirrored locally (`epishelf download`, or `paths=`). Where this departs from VLAct:

- VLAct reads its own LeRobot v2.1 conversions, none published: DROID with a delta end-effector action, MolmoAct
  re-encoded with renamed keys. The streams above are the public exports' nearest ones; the 20-D action layout
  that joins the two arms (Appendix I.2) is the trainer's.
- Its InternData-A1 tasks come from an unpublished `split_aloha_tasks.txt` and its RoboCOIN folders are whatever
  was downloaded; this takes all 332 split_aloha datasets and all 160 AgileX repositories.
- On the Franka side VLAct drops steps whose end-effector deltas exceed fixed limits, and DROID episodes with
  invalid tasks ([data_config.py](https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919/starVLA/dataloader/gr00t_lerobot/data_config.py#L119-L152)),
  which changes step counts and so the shares within that side.
- Image-text co-training runs as a separate batch (16 robot and 2 image-text samples per device, loss scale 0.2)
  and is not recorded episodes.

## What the sources say about actions

Each guide states what the source declares and what [the sampled check](../../reports/vlact-sources.json) observed;
none of it is VLAct's own action layout (a 20-D vector of AgileX absolute joints, Franka delta end-effector pose and
shared gripper coordinates, Appendix I.2), which a trainer builds from these streams.

- StarVLA's clean RoboTwin export is a permutation of the native episodes (`adjust_bottle` episode 0 is native
  episode 37), each one native step shorter: `state[t]` is the native joint vector at `t` and `action[t]` the one at
  `t + 1`.
- InternData-A1's `actions.*_joint.position` equals the next step's `states.*_joint.position` exactly in the
  sampled episodes; `master_actions.*` (teleoperation commands) differ from both.
- RoboCOIN's `action` differs by repository: in `Cobot_Magic_clean_blackboard` it equals `observation.state` at
  every sampled step (no future command), in `Agilex_Cobot_Magic_fold_towel` it equals the next step's state.
- RoboInter's `primary` camera is one DROID exterior camera chosen per episode (`camera_view`), its 7-D `action`
  equals `other_information.action_delta_wrist_pose`, and its state ends with a binary gripper-open flag.

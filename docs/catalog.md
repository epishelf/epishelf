# Catalog

`epishelf.families` is the one registry of what Epishelf can read: every family below, its releases and their pinned
sources. `epishelf list` shows the same from the command line and `epishelf show <family>/<release>` a release in full;
[evidence](#evidence) says how far each release has been checked.

## How it is organized

| Term | What it is | Example |
| --- | --- | --- |
| **Family** | A benchmark, a corpus or an annotation set (`kind`), whatever its publishers | `libero`, `droid`, `cortex` |
| **Release** | One publisher's files of a family: a format, a note, a source document, transforms, reported results, evidence | `libero/ipec-no-noops` |
| **Collection** | A named part of a release, read as one dataset; names may nest with slashes | `libero/ipec-no-noops/spatial`, `robotwin2/starvla-all/clean/adjust_bottle` |
| **Source** | Where a collection's files are: a Hub repository at a commit and a path in it, or an HTTP archive, with what reading it needs | `IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot@bf14d62…` |

An **address** names any of them: `family`, `family/release` or `family/release/collection`. A parent collection name
selects its children (`robotwin2/starvla-all/clean`). Unknown names fail with the closest ones.

Release names are `<publisher>[-<variant>]`: who produced the files (`official` for the benchmark's or dataset's
authors), and a variant where one publisher has several (`official-joint-v30`, `official-ee`). The format is a field
(`lerobot-v2.1`, `lerobot-v3.0`, `robotwin-native`, `hdf5`, `brcd`, …) and appears in a name only when it is all that
tells two releases apart. Two releases of a family are different experiment inputs even when they hold the same
episodes: filtering, re-encoding and conversion stay visible in `transforms`.

**Identity is location.** A source's local mirror is `$EPISHELF_DATA_ROOT/hf/<org>/<repo>/<path>` (HTTP archives:
`http/<host>/<archive directory>/<path>`), one per repository. A prepared selection records the repository, revision
and path it came from, and loading checks them against the catalog; episodes are keyed by source, revision and native
episode ID. Names are labels, not identity.

**Derived data.** A release whose publisher re-packaged another release's episodes names it in `derived_from` (an
address and revision). A dataset converted locally with `epishelf convert` is not a release: its receipt records the
catalog collection it came from, and `RobotDataset.open(path).spec["derived_from"]` reports it. Published conversions,
BRCD ones included, become releases of their family with their own format and pinned source.

## Evidence

Every release states how far it has been checked (`Release.evidence`):

| Evidence | Meaning |
| --- | --- |
| `reference` | Documented, no reader here |
| `reader` | A reader opens it; nothing has been sampled |
| `sampled` | Selected episodes were prepared and read, values compared with the source where stated; `Release.checks` says which and where the report is |

A sampled check establishes what it states for the episodes it read: that they prepare, open and read, and where
stated, that their values equal the source read independently. It says nothing about the rest of the release, action
meaning beyond what it compares, or performance. A release without a check has not been compared, which is
not the same as found wrong.

## Match strength

Family and recipe pages link published experiments to releases. The match says how closely the experiment's data
corresponds to the release, not whether a score reproduces:

| Match | Evidence required |
| --- | --- |
| Exact | The experiment's data revision or content, selected population and preprocessing match the release. |
| Source | The same named upstream source; revision, population or processing equivalence not fully established. |
| Family | Only the benchmark or corpus is shared; the conversion or filtering may differ. |
| Partial | Only an identified component (labels without their base recordings, say) is connected. |
| Unverified | No source-backed association with a particular experiment. |

Even Exact would not guarantee the same training recipe, evaluation protocol or score. A family page without a linked
result does not mean the data has no published uses.

## Maintained

The catalog keeps a short list of maintained data (`epishelf.catalog.maintained`, `epishelf list --maintained`).
Breakage is fixed before a release, and when the publisher revises the data the pin is moved and re-checked. Everything
else is recorded as it was when added: read the same way where a reader exists, not followed. Being maintained is
separate from [evidence](#evidence), which says how far a release has been checked.

Maintained data is grouped by what it is for, **fine-tuning** (commonly for a benchmark) or **pre-training**. In
either group an entry is a release, or a mixture: a stage of a [recipe](#published-training-recipes), whose
releases are maintained with it. Every maintained release is sampled against its source.

A maintained release is not, by itself, a benchmark's training set: a release may also hold held-out or additional
collections. Each benchmark's family page says which collections its protocol trains on and which it holds out, under
"Standard training data".

<!-- generated:maintained -->
### Fine-tuning datasets

Data to fine-tune a policy on, commonly for a benchmark.

| Dataset | Release | Format | Domain |
| --- | --- | --- | --- |
| [LIBERO](families/libero.md) | `epishelf` | brcd | sim |
| [CALVIN](families/calvin.md) | `official` | calvin-npz | sim |
| [RoboTwin 2.0](families/robotwin2.md) | `epishelf` | brcd | sim |
| [RoboCasa](families/robocasa.md) | `davian-h50` | lerobot-v3.0 | sim |
| [RoboCasa365](families/robocasa365.md) | `ember` | lerobot-v3.0 | sim |
| [RoboCasa-GR1 tabletop](families/robocasa-gr1.md) | `nvidia` | lerobot-v2.0 | sim |
| [RoboDojo](families/robodojo.md) | `epishelf` | brcd | sim |
| [BEHAVIOR](families/behavior.md) | `official-2026` | lerobot-v3.0 | sim |
| [Push-T](families/pusht.md) | `lerobot` | lerobot-v3.0 | sim |

### Pre-training datasets

Data to pre-train on: a corpus, or a published checkpoint's mixture.

| Mixture | Releases |
| --- | --- |
| [MolmoAct2: Pre- and post-training](recipes/molmoact2.md) | [`bimanual-yam/molmoact2`](families/bimanual-yam.md), [`so100/molmoact2`](families/so100.md), [`droid/molmoact2`](families/droid.md), [`molmoact/molmoact2`](families/molmoact.md), [`oxe/molmoact2`](families/oxe.md) |
<!-- /generated:maintained -->

## Families

<!-- generated:catalog -->
35 families, 68 releases (52 with a reader), 3,911 pinned sources. Maintained releases are in bold.

### Benchmark training data

Data for training policies evaluated on a closed-loop benchmark.

| Family | Domain | Releases | Data |
| --- | --- | --- | --- |
| [LIBERO](families/libero.md) | sim | `nvidia`, `ipec-no-noops`, **`epishelf`**, `lerobot-video`, `huggingfacevla-images`, `molmoact2`, `official` | Four-suite demonstrations in several conversions |
| [LIBERO-Plus](families/libero-plus.md) | sim | `official`, `lerobot` | Additional LIBERO-Plus training corpus |
| [CALVIN](families/calvin.md) | sim | **`official`** | D→D, ABC→D and ABCD→D recordings with language |
| [RoboTwin 2.0](families/robotwin2.md) | sim | `official`, `lerobot-unified`, `starvla-clean`, **`epishelf`**, `starvla-all` | Task/config demonstrations across robot embodiments; StarVLA's clean/randomized LeRobot exports |
| [DOMINO](families/domino.md) | sim | `official` | Dynamic-object task/config demonstrations in RoboTwin's native layout |
| [RoboDojo](families/robodojo.md) | sim | `official-joint-v30`, `official-joint-v21`, **`epishelf`**, `official-ee`, `official-hdf5`, `official-depth`, `official-real` | Dual-arm joint and end-effector LeRobot exports, 35 task directories |
| [RoboCasa](families/robocasa.md) | sim | **`davian-h50`**, `davian-mg3000` | H50 and MG_3000 exports |
| [RoboCasa365](families/robocasa365.md) | sim | **`ember`**, `official` | Pretraining and target-task exports |
| [RoboCasa-GR1 tabletop](families/robocasa-gr1.md) | sim | **`nvidia`** | 24 GR-1 humanoid tabletop tasks from the GR00T simulation data |
| [VLA-Arena](families/vla-arena.md) | sim | `official-openpi`, `official-rlds` | Level-0 Small/Medium/Large demonstrations (openpi LeRobot export) |
| [BEHAVIOR](families/behavior.md) | sim | **`official-2026`** | 2026 challenge demonstrations with RGB and depth |
| [RoboCerebra](families/robocerebra.md) | sim | `official` | Native scene/case state and action recordings |
| [RoboChallenge](families/robochallenge.md) | real | `table30`, `table30v2` | UR5 demonstrations from six Table30 and three Table30v2 task repositories |
| [RoboMME](families/robomme.md) | sim | `epishelf`, `official-lerobot`, `official-h5` | Memory-dependent Franka Panda manipulation, 16 tasks x 100 demonstrations |
| [ManiSkill](families/maniskill.md) | sim | `official` | PickCube motion-planning state/action export |
| [RLBench](families/rlbench.md) | sim | `daixianjie` | Named LeRobot training export |
| [Push-T](families/pusht.md) | sim | **`lerobot`** | Image/state/action demonstrations |

### Training corpora

Corpora for training mixtures, without a prescribed evaluation.

#### Ego

People's own hands recorded from a head-worn camera, without a robot.

| Family | Domain | Releases | Data |
| --- | --- | --- | --- |
| [EgoSuite-Open100K](families/egosuite.md) | real | `lightwheel-egostandard` | Egocentric recordings of people in MCAP; reference-only, with a conversion script |
| [Egocentric-100K](families/egocentric-100k.md) | real | `builddotai` | Head-mounted fisheye video of factory work in WebDataset tars; reference-only |

#### UMI

People holding a device that stands in for a robot's end effector, without a robot.

| Family | Domain | Releases | Data |
| --- | --- | --- | --- |
| [RealOmin](families/realomin.md) | real | `official` | Handheld gripper recordings in MCAP; reference-only |
| [HiFi-UMI-2K](families/hifi-umi-2k.md) | real | `simpleai` | Handheld bimanual gripper recordings (UMI-style) with six cameras, in 398 LeRobot v3.0 folders |
| [Hy-Embodied-0.5-VLA-Data](families/hy-embodied.md) | real | `tencent` | Bimanual fingertip-UMI demonstrations with motion capture, in Lance tables; reference-only |

#### Teleop

People driving a real robot.

| Family | Domain | Releases | Data |
| --- | --- | --- | --- |
| [ABC-130k](families/abc130k.md) | real | `lerobot`, `official` | Bimanual recordings with structured language |
| [DROID](families/droid.md) | real | `official-rlds`, `cadene-1.0.0`, `cadene-1.0.1`, `lerobot-1.0.1`, `robointer`, **`molmoact2`** | 1.0.0 and 1.0.1 LeRobot conversions; MolmoAct2's filtered subset; RoboInter's annotated subset |
| [MolmoAct Dataset](families/molmoact.md) | real | `allenai`, **`molmoact2`** | Franka household and tabletop demonstrations (original and MolmoAct2 exports) |
| [Bimanual YAM](families/bimanual-yam.md) | real | **`molmoact2`** | 32K bimanual YAM teleoperation episodes |
| [SO-100/101 community datasets](families/so100.md) | real | **`molmoact2`** | Community LeRobot repositories listed by MolmoAct2, each pinned |
| [Open X-Embodiment](families/oxe.md) | real | **`molmoact2`** | BC-Z, RT-1 and BridgeData V2 as exported for MolmoAct2 |
| [RoboCOIN](families/robocoin.md) | real | `official-agilex` | 160 AgileX Cobot Magic task repositories with per-frame annotations |
| [AgiBot World](families/agibot.md) | real | `official-2026` | Multi-track real recordings with depth and skill annotations |
| [UnifoLM-WBT](families/unifolm-wbt.md) | real | `unitree` | Unitree G1 whole-body teleoperation with dexterous hands, one repository per task |
| [HIW-500 (Humanoids In-the-Wild)](families/hiw-500.md) | real | `bitrobot`, `bitrobot-lerobot` | Unitree G1 whole-body teleoperation in homes: ROS 2 MCAP recordings and their LeRobot conversion |

#### Simulation

Recorded in simulation, by people or by planners and policies.

| Family | Domain | Releases | Data |
| --- | --- | --- | --- |
| [MolmoBot-Data](families/molmobot.md) | sim | `allenai` | Simulated Franka FR3 and Rainbow RB-Y1 manipulation by scripted experts in MolmoSpaces scenes |
| [InternData-A1](families/interndata-a1.md) | sim | `griffinlabs`, `official-v21-archives`, `official-v30-archives` | 1,488 task datasets over four robots (extracted LeRobot v3.0) |

### Annotations

Labels over other datasets' episodes.

| Family | Domain | Releases | Data |
| --- | --- | --- | --- |
| [Cortex](families/cortex.md) | sim + real | `official` | Subgoal and memory records for six data families |
<!-- /generated:catalog -->

## Releases

Every release with its evidence level, from `Release.evidence` and `Release.checks` (`catalog/evidence.py`). Each
family page lists its checks in full; [reports](../reports/README.md) says what the cited reports are.

<!-- generated:evidence -->
| Release | Evidence | Checks | Reports | Maintained |
| --- | --- | --- | --- | --- |
| [libero/nvidia](families/libero.md#checks) | sampled | 2 | [libero-nvidia-video-scan](../reports/libero-nvidia-video-scan.json), [local-smoke](../reports/local-smoke.json) | — |
| [libero/ipec-no-noops](families/libero.md#checks) | sampled | 2 | [libero-frames](../reports/libero-frames.json) | — |
| [libero/epishelf](families/libero.md#checks) | sampled | 2 | [brcd-releases](../reports/brcd-releases.json), [libero-frames](../reports/libero-frames.json) | yes |
| [libero/lerobot-video](families/libero.md#checks) | reader | 0 | — | — |
| [libero/huggingfacevla-images](families/libero.md#checks) | reader | 0 | — | — |
| [libero/molmoact2](families/libero.md#checks) | sampled | 1 | [molmoact2-sources](../reports/molmoact2-sources.json) | — |
| [libero/official](families/libero.md#checks) | reference only | 0 | — | — |
| [libero-plus/official](families/libero-plus.md#checks) | sampled | 1 | [real-and-plus-sources](../reports/real-and-plus-sources.json) | — |
| [libero-plus/lerobot](families/libero-plus.md#checks) | sampled | 1 | [real-and-plus-sources](../reports/real-and-plus-sources.json) | — |
| [calvin/official](families/calvin.md#checks) | sampled | 1 | [calvin-complete-recording](../reports/calvin-complete-recording.json) | yes |
| [robotwin2/official](families/robotwin2.md#checks) | sampled | 2 | [robotwin-task-selectors](../reports/robotwin-task-selectors.json) | — |
| [robotwin2/lerobot-unified](families/robotwin2.md#checks) | reader | 0 | — | — |
| [robotwin2/starvla-clean](families/robotwin2.md#checks) | sampled | 2 | [robotwin-starvla-clean](../reports/robotwin-starvla-clean.json), [vlact-sources](../reports/vlact-sources.json) | — |
| [robotwin2/epishelf](families/robotwin2.md#checks) | sampled | 1 | [brcd-releases](../reports/brcd-releases.json) | yes |
| [robotwin2/starvla-all](families/robotwin2.md#checks) | sampled | 1 | [vlact-sources](../reports/vlact-sources.json) | — |
| [domino/official](families/domino.md#checks) | sampled | 1 | [vlact-sources](../reports/vlact-sources.json) | — |
| [robodojo/official-joint-v30](families/robodojo.md#checks) | sampled | 1 | [robodojo-prepared](../reports/robodojo-prepared.json) | — |
| [robodojo/official-joint-v21](families/robodojo.md#checks) | sampled | 1 | [robodojo-prepared](../reports/robodojo-prepared.json) | — |
| [robodojo/epishelf](families/robodojo.md#checks) | sampled | 1 | [brcd-releases](../reports/brcd-releases.json) | yes |
| [robodojo/official-ee](families/robodojo.md#checks) | sampled | 1 | [robodojo-prepared](../reports/robodojo-prepared.json) | — |
| [robodojo/official-hdf5](families/robodojo.md#checks) | reference only | 0 | — | — |
| [robodojo/official-depth](families/robodojo.md#checks) | reference only | 0 | — | — |
| [robodojo/official-real](families/robodojo.md#checks) | reference only | 0 | — | — |
| [robocasa/davian-h50](families/robocasa.md#checks) | sampled | 1 | [profile-regression](../reports/profile-regression.json) | yes |
| [robocasa/davian-mg3000](families/robocasa.md#checks) | sampled | 1 | [robocasa-repair-smoke](../reports/robocasa-repair-smoke.json) | — |
| [robocasa365/ember](families/robocasa365.md#checks) | sampled | 1 | [local-smoke](../reports/local-smoke.json) | yes |
| [robocasa365/official](families/robocasa365.md#checks) | reference only | 0 | — | — |
| [robocasa-gr1/nvidia](families/robocasa-gr1.md#checks) | sampled | 1 | [vlact-sources](../reports/vlact-sources.json) | yes |
| [vla-arena/official-openpi](families/vla-arena.md#checks) | sampled | 1 | [vlact-sources](../reports/vlact-sources.json) | — |
| [vla-arena/official-rlds](families/vla-arena.md#checks) | reference only | 0 | — | — |
| [behavior/official-2026](families/behavior.md#checks) | sampled | 1 | [profile-regression](../reports/profile-regression.json) | yes |
| [robocerebra/official](families/robocerebra.md#checks) | sampled | 1 | [preparation-lifecycle](../reports/preparation-lifecycle.json) | — |
| [robochallenge/table30](families/robochallenge.md#checks) | sampled | 1 | [robochallenge-sources](../reports/robochallenge-sources.json) | — |
| [robochallenge/table30v2](families/robochallenge.md#checks) | sampled | 1 | [robochallenge-sources](../reports/robochallenge-sources.json) | — |
| [robomme/epishelf](families/robomme.md#checks) | sampled | 1 | — | — |
| [robomme/official-lerobot](families/robomme.md#checks) | reader | 0 | — | — |
| [robomme/official-h5](families/robomme.md#checks) | reference only | 0 | — | — |
| [maniskill/official](families/maniskill.md#checks) | sampled | 1 | [profile-regression](../reports/profile-regression.json) | — |
| [rlbench/daixianjie](families/rlbench.md#checks) | sampled | 1 | [remaining-smoke](../reports/remaining-smoke.json) | — |
| [pusht/lerobot](families/pusht.md#checks) | sampled | 1 | [pusht-prepared](../reports/pusht-prepared.json) | yes |
| [abc130k/lerobot](families/abc130k.md#checks) | sampled | 1 | [real-and-plus-sources](../reports/real-and-plus-sources.json) | — |
| [abc130k/official](families/abc130k.md#checks) | reference only | 0 | — | — |
| [droid/official-rlds](families/droid.md#checks) | reference only | 0 | — | — |
| [droid/cadene-1.0.0](families/droid.md#checks) | sampled | 2 | [droid-rlds](../reports/droid-rlds.json), [real-and-plus-sources](../reports/real-and-plus-sources.json) | — |
| [droid/cadene-1.0.1](families/droid.md#checks) | sampled | 1 | [vlact-sources](../reports/vlact-sources.json) | — |
| [droid/lerobot-1.0.1](families/droid.md#checks) | sampled | 1 | [vlact-sources](../reports/vlact-sources.json) | — |
| [droid/robointer](families/droid.md#checks) | sampled | 1 | [vlact-sources](../reports/vlact-sources.json) | — |
| [droid/molmoact2](families/droid.md#checks) | sampled | 1 | [molmoact2-sources](../reports/molmoact2-sources.json) | yes |
| [molmoact/allenai](families/molmoact.md#checks) | sampled | 1 | [vlact-sources](../reports/vlact-sources.json) | — |
| [molmoact/molmoact2](families/molmoact.md#checks) | sampled | 1 | [molmoact2-sources](../reports/molmoact2-sources.json) | yes |
| [molmobot/allenai](families/molmobot.md#checks) | sampled | 1 | [molmobot-sources](../reports/molmobot-sources.json) | — |
| [bimanual-yam/molmoact2](families/bimanual-yam.md#checks) | sampled | 1 | [molmoact2-sources](../reports/molmoact2-sources.json) | yes |
| [so100/molmoact2](families/so100.md#checks) | sampled | 1 | [molmoact2-sources](../reports/molmoact2-sources.json) | yes |
| [oxe/molmoact2](families/oxe.md#checks) | sampled | 1 | [molmoact2-sources](../reports/molmoact2-sources.json) | yes |
| [interndata-a1/griffinlabs](families/interndata-a1.md#checks) | sampled | 1 | [vlact-sources](../reports/vlact-sources.json) | — |
| [interndata-a1/official-v21-archives](families/interndata-a1.md#checks) | reference only | 0 | — | — |
| [interndata-a1/official-v30-archives](families/interndata-a1.md#checks) | reference only | 0 | — | — |
| [robocoin/official-agilex](families/robocoin.md#checks) | sampled | 1 | [vlact-sources](../reports/vlact-sources.json) | — |
| [egosuite/lightwheel-egostandard](families/egosuite.md#checks) | reference only | 0 | — | — |
| [egocentric-100k/builddotai](families/egocentric-100k.md#checks) | reference only | 0 | — | — |
| [realomin/official](families/realomin.md#checks) | reference only | 0 | — | — |
| [hifi-umi-2k/simpleai](families/hifi-umi-2k.md#checks) | sampled | 1 | [humanoid-umi-ego-sources](../reports/humanoid-umi-ego-sources.json) | — |
| [hy-embodied/tencent](families/hy-embodied.md#checks) | reference only | 0 | — | — |
| [agibot/official-2026](families/agibot.md#checks) | sampled | 1 | [real-and-plus-sources](../reports/real-and-plus-sources.json) | — |
| [unifolm-wbt/unitree](families/unifolm-wbt.md#checks) | sampled | 1 | [humanoid-umi-ego-sources](../reports/humanoid-umi-ego-sources.json) | — |
| [hiw-500/bitrobot](families/hiw-500.md#checks) | reference only | 0 | — | — |
| [hiw-500/bitrobot-lerobot](families/hiw-500.md#checks) | sampled | 1 | [humanoid-umi-ego-sources](../reports/humanoid-umi-ego-sources.json) | — |
| [cortex/official](families/cortex.md#checks) | sampled | 4 | [cortex-behavior-smoke](../reports/cortex-behavior-smoke.json), [cortex-beta-prepared](../reports/cortex-beta-prepared.json), [cortex-galaxea-prepared](../reports/cortex-galaxea-prepared.json), [cortex-robotwin-demo-smoke](../reports/cortex-robotwin-demo-smoke.json) | — |
<!-- /generated:evidence -->

## Published training recipes

Multi-dataset training recipes and the releases their inputs correspond to (`epishelf.recipes`). They record where the
data came from; each page ends with the mixture rebuilt from those releases.

<!-- generated:recipes -->
| Recipe | Stages | Inputs | Releases | Maintained |
| --- | --- | --- | --- | --- |
| [VLAct (Qwen3-VL-4B continued pre-training)](recipes/vlact.md) | 9 | 14 | 15 | — |
| [MolmoAct2 (Molmo2-ER backbone, flow-matching action expert)](recipes/molmoact2.md) | 4 | 8 | 6 | Pre- and post-training |
| [MolmoBot (Molmo2-4B, flow-matching action head, zero-shot sim-to-real)](recipes/molmobot.md) | 2 | 9 | 8 | — |
<!-- /generated:recipes -->

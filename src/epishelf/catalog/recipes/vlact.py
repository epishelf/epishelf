from __future__ import annotations

from ..model import Recipe, Stage, Use

_CODE = "https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919"
_PAPER = "https://arxiv.org/html/2608.27550v1"
_OFT = "OFT head"


def _finetune(name: str, title: str, use: Use, evaluation: str, result: str | None) -> Stage:
    return Stage(
        name, title, "One benchmark's training data, fine-tuning a fresh action head.", evaluation, result, (use,)
    )


RECIPE = Recipe(
    "vlact",
    "VLAct (Qwen3-VL-4B continued pre-training)",
    _PAPER,
    "https://github.com/starVLA/VLAct/tree/4c41b666228b70d8ae166bb65ac8f6b392ea7919",
    "Continues pre-training Qwen3-VL-4B on open robot trajectories mixed with image-text data, then fine-tunes a fresh "
    "action head per benchmark. The paper names datasets and the code names repositories; neither pins a revision, "
    "and several inputs are the authors' own conversions.",
    (
        Stage(
            "pretrain",
            "Continued pre-training",
            "`agilex_franka_5data_manualvel_balance_50` "
            f"([mixtures]({_CODE}/starVLA/dataloader/gr00t_lerobot/mixtures.py)): AgileX bimanual data from "
            "InternData-A1 and RoboCOIN and Franka data from DROID and MolmoAct, each dataset sampled by its step count "
            "with the Franka side scaled to twice the AgileX mass, mixed with image-text data. Every input is a LeRobot v2.1 directory the authors "
            f"prepared ([guide]({_CODE}/scripts/run_scripts/Pretrain/README.md)).",
            "Downstream fine-tunes: LIBERO-Plus, VLA-Arena, RoboTwin 2.0, DOMINO",
            "Pre-training source; downstream scores (82.6% LIBERO-Plus, 92.5% RoboTwin 2.0) do not isolate it",
            (
                Use(
                    "droid-1.0.0",
                    "DROID 1.0.0 (Appendix H)",
                    "`DROID`: the authors' LeRobot v2.1 conversion, cameras `exterior_1`/`exterior_2`/`wrist`, 8-D joint "
                    "state, 7-D delta end-effector action",
                    ("droid/cadene-1.0.0",),
                    "Family",
                    "the conversion and its revision are unpublished; the public exports keep DROID's own fields instead "
                    "of a delta end-effector action",
                    f"{_CODE}/examples/DROID/compute_stats_gr00t_mp.py",
                ),
                Use(
                    "droid-1.0.1",
                    "DROID 1.0.1 (Appendix H)",
                    "`DROID`: the authors' LeRobot v2.1 conversion of 1.0.1, as for 1.0.0",
                    ("droid/cadene-1.0.1", "droid/lerobot-1.0.1"),
                    "Family",
                    "the conversion and its revision are unpublished",
                    f"{_CODE}/examples/DROID/compute_stats_gr00t_mp.py",
                ),
                Use(
                    "droid-robointer",
                    "(DROID)",
                    "`DROID_100`: a link to RoboInter-Data's `lerobot_droid_anno` with a new modality file",
                    ("droid/robointer",),
                    "Source",
                    "revision not reported",
                    f"{_CODE}/examples/DROID/prepare_droid_100.py",
                ),
                Use(
                    "molmoact",
                    "MolmoAct",
                    "`allenai/MolmoAct-Dataset` household and tabletop, re-encoded by the authors to MP4 with renamed keys",
                    ("molmoact/allenai",),
                    "Source",
                    "the re-encoding is local; revision not reported",
                    f"{_CODE}/examples/MolmoAct/convert_molmoact_to_lerobot_v21.py",
                ),
                Use(
                    "interndata-a1",
                    "InternData-A1",
                    "split_aloha tasks of the official `sim_updated` LeRobot v2.1 archives, from an unpublished "
                    "`split_aloha_tasks.txt`",
                    ("interndata-a1/griffinlabs",),
                    "Family",
                    "the official v2.1 archives versus this third-party extraction of the v3.0 ones; the task list is "
                    "unknown",
                    f"{_CODE}/scripts/run_scripts/Pretrain/README.md",
                ),
                Use(
                    "robocoin",
                    "RoboCOIN",
                    "local folders named `Cobot_Magic_*` or `Split_aloha_*`",
                    ("robocoin/official-agilex",),
                    "Source",
                    "which of the 160 pinned AgileX repositories the authors used is not listed",
                    f"{_CODE}/examples/RoboCoin/compute_stats_gr00t.py",
                ),
            ),
        ),
        Stage(
            "realomin-ablation",
            "RealOmin ablation (Appendix G)",
            "20K RealOmin trajectories added to the pre-training mixture.",
            "LIBERO-Plus after LIBERO fine-tuning",
            "83.7% versus 82.6% without it (paper Table 11)",
            (
                Use(
                    "realomin",
                    "10Kh-RealOmin-OpenData",
                    "20K trajectories filtered for continuity and replayability, converted to delta end-effector actions",
                    ("realomin/official",),
                    "Source",
                    "selection, revision and conversion unpublished; MCAP has no reader here",
                    f"{_PAPER}#A7",
                ),
            ),
        ),
        _finetune(
            "libero-plus",
            "LIBERO-Plus (Table 1)",
            Use(
                "libero-plus",
                "LIBERO",
                "the four IPEC no-op LIBERO repositories (`libero_all`)",
                ("libero/ipec-no-noops",),
                "Source",
                "exact dataset revisions not reported",
                f"{_CODE}/examples/LIBERO/data_preparation.sh",
            ),
            "LIBERO-Plus robustness evaluation after standard LIBERO fine-tuning",
            f"82.6% total success (paper Table 1, {_OFT}); released checkpoint uses a PI head",
        ),
        _finetune(
            "vla-arena",
            "VLA-Arena (Table 4)",
            Use(
                "vla-arena",
                "VLA-Arena L0 Large",
                "`VLA-Arena/VLA_Arena_L0_L_lerobot_openpi` (data_mix `vla_arena_L0_L`)",
                ("vla-arena/official-openpi/l0-l",),
                "Source",
                "revision not reported",
                f"{_CODE}/examples/VLA-Arena/data_preparation.sh",
            ),
            "VLA-Arena, 11 suites, levels L0-L2",
            f"54.8% average success (paper Table 4, {_OFT}); released checkpoint uses a PI head",
        ),
        _finetune(
            "robotwin-base",
            "RoboTwin 2.0 Base (Table 2)",
            Use(
                "robotwin-base",
                "RoboTwin 2.0 clean",
                "50 clean aloha-agilex demonstrations per task, StarVLA's conversion (`Clean/<task>`)",
                ("robotwin2/starvla-clean",),
                "Source",
                "StarVLA's own published conversion; revision not reported",
                f"{_PAPER}#S4.SS2",
            ),
            "RoboTwin 2.0, 50 tasks x 100 episodes, Clean and Random",
            f"80.5% Clean / 41.5% Random (paper Table 2, {_OFT})",
        ),
        _finetune(
            "robotwin-data-scaling",
            "RoboTwin 2.0 Data Scaling (Table 2)",
            Use(
                "robotwin-data-scaling",
                "RoboTwin 2.0 clean and randomized",
                "`Clean/<task>` and `Randomized/<task>` of StarVLA's conversion (`robotwin_all_wrap_32`)",
                ("robotwin2/starvla-all",),
                "Source",
                "StarVLA's own published conversion; revision not reported",
                f"{_PAPER}#S4.SS2",
            ),
            "RoboTwin 2.0, 50 tasks x 100 episodes, Clean and Random",
            f"92.5% Clean / 90.8% Random (paper Table 2, {_OFT})",
        ),
        _finetune(
            "domino",
            "DOMINO (Table 5)",
            Use(
                "domino",
                "DOMINO clean",
                "`Clean_Dynamic` of the authors' LeRobot conversion of DOMINO clean archives (`domino_clean_wrap`)",
                ("domino/official",),
                "Family",
                "the conversion is unpublished; embodiment and levels not stated",
                f"{_CODE}/examples/DOMINO/README.md",
            ),
            "DOMINO, 35 dynamic tasks, clean setting",
            f"18.50 SR / 34.20 MS (paper Table 5, {_OFT})",
        ),
        _finetune(
            "robocasa-gr1",
            "RoboCasa-GR1 (Fig. 5(d))",
            Use(
                "robocasa-gr1",
                "GR00T simulation data, GR-1",
                "the 24 `gr1_unified.*_1000` folders (`fourier_gr1_unified_1000`), 20%, 50% or all trajectories",
                ("robocasa-gr1/nvidia",),
                "Source",
                "folders named in the authors' download script; revision not reported (repository head)",
                f"{_CODE}/examples/Robocasa_tabletop/train_files/download_gr00t_ft_data.py",
            ),
            "RoboCasa-GR1 tabletop evaluation",
            f"54.0% (all data), 51.0% (50%), 49.5% (20%) (paper Fig. 5(d), {_OFT})",
        ),
        _finetune(
            "robodojo",
            "RoboDojo (Table 3)",
            Use(
                "robodojo",
                "RoboDojo",
                "the 35-task RoboDojo LeRobot v2.1 mixture (`robodojo_v21_all_h50_q99`)",
                ("robodojo/official-joint-v21",),
                "Source",
                "export named; revision not reported",
                "https://huggingface.co/StarVLA/VLAct-Qwen3VL4B-OFT-RoboDojo/blob/"
                "9b6579c93836bdd46e90f4d6d42c02adafb73c49/README.md",
            ),
            "Official RoboDojo cloud evaluation",
            "10.66 score / 7.60% success (paper Table 3, leaderboard snapshot 2026-08-24)",
        ),
    ),
    outside=(
        "Image-text co-training data (LLaVA-ReCap-CC3M; ShareGPT4V COCO captions from `StarVLA/LLaVA-OneVision-COCO`; "
        "in the Appendix D ablation RefCOCO, COCO-ReM, PixMo-Points, RoboPoint, SenseNova-SI-800K and "
        "Nemotron-SFT-Instruction-Following-Chat-v2): image and text corpora, not recorded episodes.",
        "Real Franka tasks (Section 4.3): 50 or 100 GELLO demonstrations per task collected by the authors, not "
        "released.",
    ),
)

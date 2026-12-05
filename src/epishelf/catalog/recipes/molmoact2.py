from ..model import Recipe, Stage, Use

_CODE = "https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7"
_PAPER = "https://arxiv.org/html/2605.02881v1"
_MIXTURE = f"{_CODE}/experiments/launch_scripts/data_mixtures.py"
_LOADER = f"{_CODE}/experiments/olmo/data/data_loader.py#L295-L328"
_INTERNAL = "the training code reads internal copies under other names; revision not reported"

RECIPE = Recipe(
    "molmoact2",
    "MolmoAct2 (Molmo2-ER backbone, flow-matching action expert)",
    _PAPER,
    "https://github.com/allenai/molmoact2/tree/6070080a20321b4f498ab30f28e1d09ac465edb7",
    "Turns the Molmo2-ER vision-language model into a robot policy in three stages: discrete-token pre-training on "
    "robot trajectories mixed with multimodal data, post-training that adds a flow-matching action expert, and "
    "embodiment-specific fine-tuning. Ai2 publishes every robot dataset of the pre- and post-training mixture as a "
    "LeRobot v3.0 export; the exports' re-annotated instructions (`language_annotations/`) are not read here.",
    (
        Stage(
            "pre-post-train",
            "Pre- and post-training",
            f"`build_molmoact2_pre_post_train` ([data_mixtures.py]({_MIXTURE})): 90% robot trajectories and 10% "
            "multimodal data (paper Section 4.1.2); of the robot share, BimanualYAM, SO-100/101 and DROID 30% each, "
            "MolmoAct 2.5%, BC-Z, RT-1 and BridgeData V2 2.5% each; within a group, each dataset in proportion to the "
            f"square root of its frame count ([data_loader.py]({_LOADER})).",
            "MolmoAct2 pre-/post-training",
            "Pre- and post-training source; scores after embodiment fine-tuning do not isolate it",
            (
                Use(
                    "bimanual-yam",
                    "MolmoAct2-BimanualYAM",
                    "`yam_dual_molmoact2`, 30% of robot sampling; absolute joint actions, 30-step chunks",
                    ("bimanual-yam/molmoact2",),
                    "Source",
                    f"{_INTERNAL}; the code lists 737 per-session repositories, the Hub export merges them into one",
                    _MIXTURE,
                ),
                Use(
                    "so100-pretrain",
                    "MolmoAct2-SO100/101",
                    "`so100_so101_molmoact2`, 30% of robot sampling",
                    ("so100/molmoact2",),
                    "Source",
                    "community repositories pinned at their current heads; the revisions MolmoAct2 read are unknown",
                    _MIXTURE,
                ),
                Use(
                    "droid-pretrain",
                    "MolmoAct2-DROID",
                    "`franka_droid`, 30% of robot sampling",
                    ("droid/molmoact2",),
                    "Source",
                    _INTERNAL,
                    _MIXTURE,
                ),
                Use(
                    "molmoact",
                    "MolmoAct Dataset (tabletop, household)",
                    "`franka_molmoact`, 2.5% of robot sampling; `action.del_ee_action` as the delta end-effector target",
                    ("molmoact/molmoact2",),
                    "Source",
                    f"a re-export of the MolmoAct Dataset, not the `allenai` files; {_INTERNAL}",
                    _MIXTURE,
                ),
                Use(
                    "oxe",
                    "BC-Z, RT-1 (Fractal), BridgeData V2",
                    "`google_robot_bc_z`, `google_robot_fractal` and `widowx_bridge`, 2.5% of robot sampling each",
                    ("oxe/molmoact2",),
                    "Source",
                    _INTERNAL,
                    _MIXTURE,
                ),
            ),
        ),
        Stage(
            "droid",
            "Franka fine-tune (Tables 4-6)",
            "MolmoAct2-DROID alone.",
            "MolmoSpaces and MolmoBot (zero-shot simulation); five real Franka tasks, 15 trials each",
            "37.7% MolmoSpaces, 20.6% MolmoBot, 87.1% real-world average (paper Tables 4-6)",
            (
                Use(
                    "droid",
                    "MolmoAct2-DROID",
                    "`build_molmoact2_droid`: absolute joint actions, 15-step chunks, original instructions",
                    ("droid/molmoact2",),
                    "Source",
                    _INTERNAL,
                    f"{_PAPER}#S6.SS2",
                ),
            ),
        ),
        Stage(
            "so100",
            "SO-100 fine-tune (Table 7)",
            "MolmoAct2-SO100/101 alone.",
            "Five real SO-100 pick-and-place tasks with random camera poses, 15 trials each",
            "56.7% average score (paper Table 7)",
            (
                Use(
                    "so100",
                    "MolmoAct2-SO100/101",
                    "`build_molmoact2_so100_so101`: absolute joint actions, 30-step chunks, annotated instructions",
                    ("so100/molmoact2",),
                    "Source",
                    "community repositories pinned at their current heads; the revisions MolmoAct2 read are unknown",
                    f"{_PAPER}#S6.SS2",
                ),
            ),
        ),
        Stage(
            "libero",
            "LIBERO fine-tune (Table 8)",
            "The four suites jointly.",
            "LIBERO four suites",
            "97.2% average success; 98.1% for MolmoAct2-Think (paper Table 8)",
            (
                Use(
                    "libero",
                    "MolmoAct2-LIBERO",
                    "`build_molmoact2_libero`: four suites jointly, front then wrist camera, original instructions",
                    ("libero/molmoact2",),
                    "Source",
                    _INTERNAL,
                    f"{_PAPER}#S6.SS3",
                ),
            ),
        ),
    ),
    outside=(
        "The multimodal share (Molmo2 and Molmo2-ER image and video corpora, Tulu text; Section 3.5) and "
        "MolmoAct2-Think's monocular depth tokens (Section 5.1): not recorded episodes.",
        "RoboEval (Fig. 6) bimanual Panda demonstrations and the real bimanual YAM evaluation tasks (Fig. 7): not "
        "released as training data.",
    ),
)

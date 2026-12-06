from ..model import Recipe, Stage, Use

_CODE = "https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da/MolmoBot"
_PAPER = "https://arxiv.org/html/2603.16861v3"
_COMMAND = f"{_CODE}/README.md#L84-L136"
_READS = (
    "cameras `randomized_zed2_analogue_1` and `wrist_camera_zed_mini` (the farther ZED 2 instead with probability "
    "0.5); `actions/joint_pos` arm (7) and gripper (1), 16 actions from step + 1; `obs/agent/qpos` arm and the first "
    "gripper value"
)
_REVISION = "bulk_download.py fetches the repository's main branch; the revision trained on is not reported"
_RBY1 = (
    "the code's only RB-Y1 command trains on RBY1OpenDataGenConfig/part0 alone, as an example; no command or config "
    "gives Table 6's mixture, its parts or splits; matched by task name"
)


def _franka(id_: str, config: str, part: int, rate: float, label: str, gap: str) -> Use:
    return Use(
        id_,
        label,
        f"`{config}/part{part}/train`, sample rate {rate}; {_READS}",
        (f"molmobot/allenai/{config}/train",),
        "Source",
        f"part {part} of the collection (`where(part={part})`); {gap}{_REVISION}",
        _COMMAND,
    )


def _rby1(id_: str, config: str, label: str, share: str) -> Use:
    return Use(
        id_,
        label,
        f"Table 6: {share} of MolmoBot Multitask; `--action_preset RBY1_multitask`: base, arms and torso joint "
        "targets from `actions/joint_pos_rel` and `joint_pos`, grippers from `joint_pos`; cameras `wrist_camera_r`, "
        "`head_camera`, `wrist_camera_l`",
        (f"molmobot/allenai/{config}/train",),
        "Family",
        _RBY1,
        f"{_CODE}/olmo/data/synthmanip_presets.py#L27-L101",
    )


RECIPE = Recipe(
    "molmobot",
    "MolmoBot (Molmo2-4B, flow-matching action head, zero-shot sim-to-real)",
    _PAPER,
    "https://github.com/allenai/MolmoBot/tree/be82891b50437fb081589fe3be353567241053da",
    "Trains manipulation policies only on simulated, procedurally generated MolmoBot-Data and evaluates them "
    "zero-shot on real Franka (DROID) and RB-Y1 robots. Frames are sampled non-uniformly (paper Section 4.1: retries "
    "x3, successful grasps x2, task completion x2); the code's weighting has more terms. Normalization statistics, "
    "prompt templates and image augmentation are the trainer's.",
    (
        Stage(
            "franka",
            "Franka multitask (Table 5)",
            "Table 5: Pick 20%, pick-and-place fixed height 10%, random height 35%, next-to 20%, colour 15%. The "
            f"[README command that replicates MolmoBot-DROID]({_COMMAND}) samples `--data_paths` at "
            "`--dataset_sample_rates 0.35 0.2 0.1 0.2 0.15`: FrankaPickAndPlaceOmniCamConfig part 1, "
            "FrankaPickOmniCamConfig part 0, FrankaPickAndPlaceOmniCamConfig part 0, "
            "FrankaPickAndPlaceNextToOmniCamConfig part 2, FrankaPickAndPlaceColorOmniCamConfig part 0, train splits "
            "only. 200,000 steps at global batch 1024; per-trajectory then weighted per-frame sampling "
            f"([train_init_utils.py]({_CODE}/olmo/train_init_utils.py#L196-L207): final grasp floor 2, failed grasp "
            "x0.5, release after a failed grasp floor 3, going home floor 2).",
            "held-out MolmoSpaces simulation (Table 1, oracle success) and 120 real DROID pick-and-place trials in "
            "four environments (Table 11)",
            "MolmoBot (H=1) 64.1% average simulation success; 79.2% real-world success against 39.2% for "
            "pi0.5-DROID. Table 1's caption says 1,000 episodes per task, Table 10 lists 200 for all but Pick v1",
            (
                _franka(
                    "franka-pnp-random-height",
                    "FrankaPickAndPlaceOmniCamConfig",
                    1,
                    0.35,
                    "Pick-and-place, random height",
                    "random height only because part 1 takes Table 5's random-height share (0.35) in the README "
                    "command; neither the code nor the data labels heights; ",
                ),
                _franka("franka-pick", "FrankaPickOmniCamConfig", 0, 0.2, "Pick", ""),
                _franka(
                    "franka-pnp-fixed-height",
                    "FrankaPickAndPlaceOmniCamConfig",
                    0,
                    0.1,
                    "Pick-and-place, fixed height",
                    "fixed height only because part 0 takes Table 5's fixed-height share (0.1) in the README command; ",
                ),
                _franka(
                    "franka-next-to",
                    "FrankaPickAndPlaceNextToOmniCamConfig",
                    2,
                    0.2,
                    "Pick-and-place next-to",
                    "parts 0 and 1 are not read; ",
                ),
                _franka("franka-color", "FrankaPickAndPlaceColorOmniCamConfig", 0, 0.15, "Pick-and-place colour", ""),
            ),
        ),
        Stage(
            "rby1",
            "RB-Y1 multitask (Table 6)",
            "Table 6, MolmoBot Multitask: Open 20%, Door-open 20%, Pick 30%, Pick-and-place 30%; 100,000 steps at "
            f"global batch 256 ([README]({_CODE}/README.md#L214-L242)). Table 6 also lists a door specialist (door "
            "100%) and MolmoBot-SPOC mixtures.",
            "real RB-Y1 door opening (Section 5.1.2)",
            "Door handle grasped in 4 of 9 trials, door opened in 2",
            (
                _rby1("rby1-open", "RBY1OpenDataGenConfig", "Open (cabinets and drawers)", "20%"),
                _rby1("rby1-door", "DoorOpeningDataGenConfig", "Door-open", "20%"),
                _rby1("rby1-pick", "RBY1PickDataGenConfig", "Pick", "30%"),
                _rby1("rby1-pick-and-place", "RBY1PickAndPlaceDataGenConfig", "Pick-and-place", "30%"),
            ),
        ),
    ),
    outside=(
        "FrankaPickAndPlaceOmniCamConfig_ObjectBackfill: published, but 'not used to train any of our shared "
        "models' (dataset card).",
    ),
)

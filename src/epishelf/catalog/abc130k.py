from .model import Family, Release, Source, Transformation

_SPLITS = {
    "train": ("lerobot/abc_130k_v3_train", "68651e4929d9fb00f798937b2d62617cab5c771d"),
    "smoke": ("lerobot/abc_130k_v3_smoke", "b342a0ff262195d49bae3eece6e3f40c6e1dbe15"),
    "validation": ("lerobot/abc_130k_v3_val", "46ca817c39d3df08115a75c31b3cd3867e3d875a"),
}

FAMILY = Family(
    "abc130k",
    "corpus",
    "ABC-130k",
    "real",
    "Bimanual recordings with structured language",
    (
        Release(
            "lerobot",
            "lerobot-v3.0",
            "LeRobot's v3.0 export: 224px AV1 cameras and native structured language columns. Not the original MCAP "
            "recording.",
            "https://huggingface.co/datasets/lerobot/abc_130k_v3_train",
            {split: Source("lerobot", *repo) for split, repo in _SPLITS.items()},
            transforms=(Transformation("224px_av1_video_export", "lossy"),),
            omissions=("Original MCAP calibration and channel equivalence are not verified.",),
        ),
        Release(
            "official",
            "mcap",
            "Native MCAP trajectories and separate annotation files.",
            "https://huggingface.co/datasets/XDOF/ABC-130k",
            coverage="No MCAP reader here.",
        ),
    ),
    capture="teleop",
)

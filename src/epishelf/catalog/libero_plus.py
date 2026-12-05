from .model import Family, Release, Source, Transformation

FAMILY = Family(
    "libero-plus",
    "benchmark",
    "LIBERO-Plus",
    "sim",
    "Additional LIBERO-Plus training corpus",
    (
        Release(
            "official",
            "lerobot-v2.1",
            "Additional training demonstrations published by the LIBERO-Plus authors; separate from vanilla LIBERO "
            "and from the evaluation assets.",
            "https://github.com/sylvestf/LIBERO-plus",
            {"all": Source("lerobot", "Sylvest/libero_plus_lerobot", "22c57433fef692b5b9ecc0795344daac7fa867a5")},
            coverage="Suite membership remains source-native. Not the benchmark's standard training data: its "
            "reported rows are LIBERO-trained checkpoints, and this corpus is the authors' post-training experiment.",
        ),
        Release(
            "lerobot",
            "lerobot-v3.0",
            "LeRobot's v3.0 export of LIBERO-Plus; equivalence to the authors' export is not verified.",
            "https://huggingface.co/datasets/lerobot/libero_plus",
            {"all": Source("lerobot", "lerobot/libero_plus", "f3f49f426d75030177b18778374005bc12ccd588")},
            transforms=(Transformation("lerobot_v3_export", "unknown"),),
        ),
    ),
    capture="teleop",
)

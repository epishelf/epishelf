from ._papers import hub
from .model import Family, Release, Source

FAMILY = Family(
    "behavior",
    "benchmark",
    "BEHAVIOR",
    "sim",
    "2026 challenge demonstrations with RGB and depth",
    (
        Release(
            "official-2026",
            "lerobot-v3.0",
            "The BEHAVIOR 2026 challenge demonstrations in LeRobot v3.0. Not the 2025 export that Cortex annotates; "
            "depth and segmentation decoding need a source-specific profile.",
            hub("behavior-1k/2026-challenge-demos", "4f50b44796641a4d526a19d9aeadc8aa51e2f2c2"),
            {"all": Source("lerobot", "behavior-1k/2026-challenge-demos", "4f50b44796641a4d526a19d9aeadc8aa51e2f2c2")},
        ),
    ),
    capture="teleop",
)

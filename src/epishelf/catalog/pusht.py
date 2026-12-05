from ._papers import LEROBOT
from .model import Family, Release, Source

FAMILY = Family(
    "pusht",
    "benchmark",
    "Push-T",
    "sim",
    "Image/state/action demonstrations",
    (
        Release(
            "lerobot",
            "lerobot-v3.0",
            "LeRobot's Push-T demonstrations.",
            f"{LEROBOT}/README.md",
            {"all": Source("lerobot", "lerobot/pusht", "7628202a2180972f291ba1bc6723834921e72c19")},
        ),
    ),
    capture="teleop",
)

from ._papers import hub
from .model import Family, Release, Source

FAMILY = Family(
    "rlbench",
    "benchmark",
    "RLBench",
    "sim",
    "Named LeRobot training export",
    (
        Release(
            "daixianjie",
            "lerobot-v2.0",
            "A third-party LeRobot conversion of RLBench training demonstrations; not the original pickled demos.",
            hub("daixianjie/rlbench_lerobot_train", "91b64b9f13bd5fca57672154c319d6a736a1efaf"),
            {
                "train": Source(
                    "lerobot", "daixianjie/rlbench_lerobot_train", "91b64b9f13bd5fca57672154c319d6a736a1efaf"
                )
            },
        ),
    ),
    capture="scripted",
)

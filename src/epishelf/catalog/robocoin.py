from .model import Family, Release, Source, manifest

MANIFEST = manifest("robocoin")

FAMILY = Family(
    "robocoin",
    "corpus",
    "RoboCOIN",
    "real",
    "160 AgileX Cobot Magic task repositories with per-frame annotations",
    (
        Release(
            "official-agilex",
            "lerobot-v2.1",
            "RoboCOIN's AgileX Cobot Magic task repositories (Cobot_Magic_*, Agilex_Cobot_Magic_*), LeRobot v2.1: "
            "three cameras, 26-D state/action and per-frame RoboCOIN annotation features. The gated repositories "
            "need accepted terms.",
            "https://huggingface.co/RoboCOIN",
            {repo.split("/")[1]: Source("lerobot", repo, revision) for repo, revision in MANIFEST["repos"].items()},
            coverage="160 task repositories, each pinned; other RoboCOIN robots are not cataloged.",
            omissions=(
                "The 26-D state/action layout is not described in info.json, and action means the current state in "
                "some repositories and the next state in others (reports/vlact-sources.json); annotations/ files "
                "are not prepared.",
            ),
        ),
    ),
    capture="teleop",
)

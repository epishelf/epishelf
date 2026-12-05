from .model import Family, Release, Source, manifest

MANIFEST = manifest("so100")

FAMILY = Family(
    "so100",
    "corpus",
    "SO-100/101 community datasets",
    "real",
    "Community LeRobot repositories listed by MolmoAct2, each pinned",
    (
        Release(
            "molmoact2",
            "lerobot-mixed",
            "Community SO-100/101 LeRobot repositories listed by MolmoAct2, each pinned at its head when cataloged; "
            "LeRobot versions, cameras and joint conventions vary by repository.",
            "https://huggingface.co/datasets/allenai/MolmoAct2-SO100_101-Dataset",
            {repo: Source("lerobot", repo, revision) for repo, revision in MANIFEST["repos"].items()},
            coverage=f"{len(MANIFEST['repos'])} of the {len(MANIFEST['repos']) + len(MANIFEST['unavailable'])} "
            "listed repositories; the rest were unreachable.",
            omissions=(
                "MolmoAct2 does not publish which revision of each repository it read.",
                "Per-repository re-annotated instructions (language_annotations/) are not read.",
            ),
        ),
    ),
    capture="teleop",
)

from .model import Family, Release, Source, manifest

MANIFEST = manifest("agibot")

FAMILY = Family(
    "agibot",
    "corpus",
    "AgiBot World",
    "real",
    "Multi-track real recordings with depth and skill annotations",
    (
        Release(
            "official-2026",
            "lerobot-v2.1-archives",
            "Official real-world LeRobot v2.1 archives of AgiBot World 2026. Prepare explicit archive-local episode "
            "IDs before opening. Skill segments and dual key frames read as record streams; original IDs, single key "
            "frames, calibration and takeover data stay in source metadata.",
            f"https://huggingface.co/datasets/{MANIFEST['repo']}/blob/{MANIFEST['revision']}/README.md",
            {
                path.removesuffix(".tar.gz"): Source("agibot2026", MANIFEST["repo"], MANIFEST["revision"], path)
                for path in MANIFEST["archives"]
            },
            coverage="37 real task directories across imitation, reinforcement and rich-interaction tracks; "
            "simulation archives and World Beta are separate.",
        ),
    ),
    capture="teleop",
)

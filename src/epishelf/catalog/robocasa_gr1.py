from .model import Family, Release, Source

TASKS = (  # folder `gr1_unified.<task>_GR1ArmsAndWaistFourierHands_1000` of the GR00T simulation data
    "PnPBottleToCabinetClose", "PnPCanToDrawerClose", "PnPCupToDrawerClose", "PnPMilkToMicrowaveClose",
    "PnPPotatoToMicrowaveClose", "PnPWineToCabinetClose",
    *(
        f"PosttrainPnPNovelFrom{pair}SplitA"
        for pair in (
            "CuttingboardToBasket", "CuttingboardToCardboardbox", "CuttingboardToPan", "CuttingboardToPot",
            "CuttingboardToTieredbasket", "PlacematToBasket", "PlacematToBowl", "PlacematToPlate",
            "PlacematToTieredshelf", "PlateToBowl", "PlateToCardboardbox", "PlateToPan", "PlateToPlate",
            "TrayToCardboardbox", "TrayToPlate", "TrayToPot", "TrayToTieredbasket", "TrayToTieredshelf",
        )
    ),
)  # fmt: skip

_REPO = ("nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim", "ea7ac0b68f87da62f1e726771bba0fe74300802f")

FAMILY = Family(
    "robocasa-gr1",
    "benchmark",
    "RoboCasa-GR1 tabletop",
    "sim",
    "24 GR-1 humanoid tabletop tasks from the GR00T simulation data",
    (
        Release(
            "nvidia",
            "lerobot-v2.0",
            "NVIDIA's GR00T simulation data: per task, 1,000 simulated GR-1 (arms, waist, Fourier hands) "
            "demonstrations of one RoboCasa tabletop task, a 256x256 ego view at 20 fps, and 44-D state and action "
            "laid out by the folder's meta/modality.json.",
            f"https://huggingface.co/datasets/{_REPO[0]}",
            {
                task: Source("lerobot", *_REPO, f"gr1_unified.{task}_GR1ArmsAndWaistFourierHands_1000")
                for task in TASKS
            },
            coverage="24 RoboCasa tabletop tasks x 1,000 demonstrations.",
        ),
    ),
    capture="scripted",
)

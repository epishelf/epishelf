from .model import Family, Release, ReportedResult

_REPO = ("tencent/Hy-Embodied-0.5-VLA-Data", "80cb414b241823a9a276fe3bb67831cd088cb1c5")

FAMILY = Family(
    "hy-embodied",
    "corpus",
    "Hy-Embodied-0.5-VLA-Data",
    "real",
    "Bimanual fingertip-UMI demonstrations with motion capture, in Lance tables; reference-only",
    (
        Release(
            "tencent",
            "lance",
            "Tencent's release: 22 Lance tables, each with LeRobot v3.0 metadata (meta/info.json, episodes, tasks, "
            "stats); per frame three JPEG images (head and both wrists, 240x424), a 16-D state (per hand position, "
            "quaternion x, y, z, w and gripper) and a 2-D action, at 30 fps.",
            f"https://huggingface.co/datasets/{_REPO[0]}/blob/{_REPO[1]}/README.md",
            coverage="No Lance reader here.",
            reports=(
                ReportedResult(
                    "hy-vla-robotwin2",
                    "Hy-Embodied-0.5-VLA, Section 6.1, Table 1: RoboTwin 2.0",
                    "https://arxiv.org/html/2606.14409#S6.SS1",
                    "Pre-training on the full UMI corpus (about 10,000 h), of which this release is a part; fine-tuning "
                    "on RoboTwin 2.0 Aloha-AgileX demonstrations",
                    "Family",
                    "RoboTwin 2.0, Clean and Randomized",
                    "90.9% Clean, 90.1% Randomized; without the memory encoder 88.8% / 88.6%, and without it and the "
                    "UMI pre-training 88.1% / 87.9%",
                ),
            ),
        ),
    ),
    capture="umi",
)

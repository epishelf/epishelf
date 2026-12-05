from .model import Family, Release

FAMILY = Family(
    "realomin",
    "corpus",
    "RealOmin",
    "real",
    "Handheld gripper recordings in MCAP; reference-only",
    (
        Release(
            "official",
            "mcap",
            "Handheld dual-gripper (UMI-style) recordings in MCAP with protobuf topics and H.264 fisheye video, about "
            "95 TB.",
            "https://huggingface.co/datasets/genrobot2025/10Kh-RealOmin-OpenData",
            coverage="No MCAP reader here.",
        ),
    ),
    capture="umi",
)

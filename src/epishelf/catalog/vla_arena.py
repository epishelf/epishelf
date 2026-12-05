from .model import Family, Release, Source

_LEVEL0 = {
    "s": "d195a5f5aabcbb67ac070abaec6844d1e2c9286c",
    "m": "4fd411eb48e05bfc02736e94e69483485a0a69a4",
    "l": "8c6cdcac185c7c97582a78f8ad8c2ef3757ce2c7",
}

FAMILY = Family(
    "vla-arena",
    "benchmark",
    "VLA-Arena",
    "sim",
    "Level-0 Small/Medium/Large demonstrations (openpi LeRobot export)",
    (
        Release(
            "official-openpi",
            "lerobot-v2.1",
            "Official level-0 training demonstrations in openpi's LeRobot v2.1 layout: 256x256 agent and wrist images "
            "stored in Parquet, 8-D state, 7-D action, 10 fps.",
            "https://github.com/PKU-Alignment/VLA-Arena",
            {
                f"l0-{size}": Source("lerobot", f"VLA-Arena/VLA_Arena_L0_{size.upper()}_lerobot_openpi", revision)
                for size, revision in _LEVEL0.items()
            },
            coverage="Small, Medium and Large; the sizes are nested (L contains M contains S) but are separate "
            "repositories here.",
        ),
        Release(
            "official-rlds",
            "rlds",
            "RLDS and HDF5 copies of the same demonstrations (VLA_Arena_<level>_<size>_rlds / _hdf5).",
            "https://huggingface.co/VLA-Arena",
            coverage="No RLDS reader here.",
        ),
    ),
    capture="teleop",
)

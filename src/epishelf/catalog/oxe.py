from ._papers import MOLMOACT2_NOTE, MOLMOACT2_OMISSION, molmoact2_export
from .model import Family, Release, Source

_DOC = "https://huggingface.co/datasets/allenai/MolmoAct2-BC-Z-Dataset"

FAMILY = Family(
    "oxe",
    "corpus",
    "Open X-Embodiment",
    "real",
    "BC-Z, RT-1 and BridgeData V2 as exported for MolmoAct2",
    (
        Release(
            "molmoact2",
            "lerobot-v3.0",
            "Three Open X-Embodiment datasets as used by MolmoAct2, with delta end-effector actions: BC-Z and "
            "RT-1/Fractal (Google Robot; one camera, 8-D state, 7-D action at 10 and 3 fps) and BridgeData V2 "
            f"(WidowX; four cameras, 5 fps). {MOLMOACT2_NOTE}",
            _DOC,
            {
                "bc-z": Source(
                    "lerobot", "allenai/MolmoAct2-BC-Z-Dataset", "cc12f4f4567edd1ecbf2d0ce72e806d6cbbfe22d"
                ),
                "rt-1": Source(
                    "lerobot", "allenai/MolmoAct2-RT-1-Dataset", "56f8834c03a6d92820a6d0a0731cf2f85b5689a7"
                ),
                "bridge": Source(
                    "lerobot", "allenai/MolmoAct2-Bridge-Dataset", "6d5664ef3879f734c7270840dd7b099c07913ace"
                ),
            },
            transforms=(molmoact2_export(_DOC),),
            coverage="BC-Z (39,350 episodes), RT-1/Fractal (87,212), BridgeData V2 (53,192).",
            omissions=(
                MOLMOACT2_OMISSION,
                "The original OXE RLDS releases and their other datasets are not cataloged.",
            ),
        ),
    ),
    capture="teleop",
)

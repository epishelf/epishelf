from ._papers import MOLMOACT2_NOTE, MOLMOACT2_OMISSION, molmoact2_export
from .model import Family, Release, Source

_DOC = "https://huggingface.co/datasets/allenai/MolmoAct2-BimanualYAM-Dataset"

FAMILY = Family(
    "bimanual-yam",
    "corpus",
    "Bimanual YAM",
    "real",
    "32K bimanual YAM teleoperation episodes",
    (
        Release(
            "molmoact2",
            "lerobot-v3.0",
            "Teleoperated bimanual YAM demonstrations at 30 fps: top, left and right 360x640 cameras, 14-D absolute "
            f"joint state and action. {MOLMOACT2_NOTE}",
            _DOC,
            {
                "all": Source(
                    "lerobot", "allenai/MolmoAct2-BimanualYAM-Dataset", "e9f21ae15074330839f2ac25ed4b49d76dfa1f9c"
                )
            },
            transforms=(molmoact2_export(_DOC),),
            coverage="One repository of 32,246 episodes over more than 28 tasks; the code lists 737 per-session "
            "repositories (data_constants.py) that are not separately cataloged.",
            omissions=(MOLMOACT2_OMISSION,),
        ),
    ),
    capture="teleop",
)

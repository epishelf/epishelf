from ._papers import MOLMOACT2_NOTE, MOLMOACT2_OMISSION, molmoact2_export
from .model import Family, Release, Source

_MOLMOACT2_DOC = "https://huggingface.co/datasets/allenai/MolmoAct2-MolmoAct-Dataset-Tabletop"

FAMILY = Family(
    "molmoact",
    "corpus",
    "MolmoAct Dataset",
    "real",
    "Franka household and tabletop demonstrations (original and MolmoAct2 exports)",
    (
        Release(
            "allenai",
            "lerobot-v2.1",
            "Franka demonstrations in LeRobot v2.1 at 10 fps with images stored in Parquet (two external views and a "
            "wrist view, 480x640); 7-D state and 7-D action whose frames and conventions the release does not state.",
            "https://huggingface.co/datasets/allenai/MolmoAct-Dataset",
            {
                subset: Source(
                    "lerobot",
                    "allenai/MolmoAct-Dataset",
                    "857e34c4d81fba3a3a45aa4982deec7fd11a5d3c",
                    f"molmoact_dataset_{subset}/train",
                )
                for subset in ("household", "tabletop")
            },
            coverage="Training splits of the household (5,936 episodes) and tabletop (1,966) subsets.",
            omissions=("State/action frames, rotation convention and gripper units are not stated by the release.",),
        ),
        Release(
            "molmoact2",
            "lerobot-v3.0",
            "The MolmoAct Dataset subsets re-exported with video: three 480x640 cameras, 7-D state, absolute and delta "
            f"end-effector actions (`action.abs_ee_action`, `action.del_ee_action`). {MOLMOACT2_NOTE}",
            _MOLMOACT2_DOC,
            {
                "tabletop": Source(
                    "lerobot",
                    "allenai/MolmoAct2-MolmoAct-Dataset-Tabletop",
                    "fe932b71549b3f01fc5b89ef8be452ca8f51de68",
                ),
                "household": Source(
                    "lerobot",
                    "allenai/MolmoAct2-MolmoAct-Dataset-Household",
                    "13ac3afd9bb26b0811f493f5c7c825a6582cda3b",
                ),
            },
            transforms=(molmoact2_export(_MOLMOACT2_DOC),),
            coverage="Tabletop (2,959 episodes, 20 fps) and household (7,529, 15 fps); more episodes than allenai's "
            "train splits.",
            omissions=(MOLMOACT2_OMISSION,),
        ),
    ),
    capture="teleop",
)

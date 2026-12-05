from ._papers import (
    MOLMOACT2_NOTE,
    MOLMOACT2_OMISSION,
    molmoact2_export,
)
from .model import Family, Release, Source, Transformation

_ROBOINTER = ("InternRobotics/RoboInter-Data", "0208b79c34eca4d214cdb5d07f5ae0f7cc634340")
_ROBOINTER_PATH = "Annotation_with_action_lerobotv21/lerobot_droid_anno"
_MOLMOACT2_DOC = "https://huggingface.co/datasets/allenai/MolmoAct2-DROID-Dataset"


FAMILY = Family(
    "droid",
    "corpus",
    "DROID",
    "real",
    "1.0.0 and 1.0.1 LeRobot conversions; MolmoAct2's filtered subset; RoboInter's annotated subset",
    (
        Release(
            "official-rlds",
            "rlds",
            "The official RLDS releases 1.0.0 and 1.0.1 in Google Cloud Storage.",
            "https://droid-dataset.github.io/",
            coverage="No RLDS reader here.",
        ),
        Release(
            "cadene-1.0.0",
            "lerobot-v2.1",
            "A 15 Hz LeRobot v2.1 conversion of the 92,233-episode DROID 1.0.0 RLDS release.",
            "https://huggingface.co/datasets/cadene/droid",
            {"all": Source("lerobot", "cadene/droid", "c8fbc029c9786fd4377ea20d9535e86d88199c0f")},
            transforms=(Transformation("rlds_to_lerobot_video_export", "lossy"),),
            omissions=(
                "The exterior cameras are swapped in some episodes: in 5 of 6 sampled episodes "
                "observation.images.exterior_image_1_left matches RLDS 1.0.0's exterior_image_2_left and _2_ its _1_; "
                "episode 46,116 is not swapped (reports/droid-rlds.json). The source's names are kept; no rule for "
                "which episodes are swapped is known.",
            ),
        ),
        Release(
            "cadene-1.0.1",
            "lerobot-v2.1",
            "A LeRobot v2.1 conversion of the DROID 1.0.1 RLDS release: every RLDS action/state field, camera "
            "extrinsics, three language instructions and success flags as separate features; 180x320 video.",
            "https://huggingface.co/datasets/cadene/droid_1.0.1",
            {"all": Source("lerobot", "cadene/droid_1.0.1", "56b622ac23335c2bb5909e1e3c72416033c65acf")},
            transforms=(Transformation("rlds_to_lerobot_video_export", "lossy"),),
            coverage="95,600 episodes of DROID 1.0.1.",
            omissions=(
                "Sampled episodes repeat the collector ID as `date` and the building as `task_category` "
                "(reports/vlact-sources.json); the source values are kept.",
            ),
        ),
        Release(
            "lerobot-1.0.1",
            "lerobot-v3.0",
            "LeRobot's v3.0 export of DROID 1.0.1 with the same features as cadene-1.0.1; per-episode correspondence "
            "between the two exports is not established.",
            "https://huggingface.co/datasets/lerobot/droid_1.0.1",
            {"all": Source("lerobot", "lerobot/droid_1.0.1", "0eabc778f959c54b8c5aa3626cc1128d2d2e54d4")},
            transforms=(Transformation("rlds_to_lerobot_v3_video_export", "lossy"),),
            coverage="95,658 episodes, 58 more than cadene-1.0.1, unexplained.",
        ),
        Release(
            "robointer",
            "lerobot-v2.1",
            "RoboInter's DROID episodes with actions, in LeRobot v2.1 at 10 fps: primary and wrist cameras, DROID "
            "proprioception under other_information.*, per-frame RoboInter annotations as JSON strings.",
            f"https://huggingface.co/datasets/{_ROBOINTER[0]}/blob/{_ROBOINTER[1]}/"
            "Annotation_with_action_lerobotv21/README.md",
            {"all": Source("lerobot", *_ROBOINTER, _ROBOINTER_PATH)},
            transforms=(
                Transformation(
                    "robointer_annotated_lerobot_export",
                    "unknown",
                    rule="10 fps; one exterior camera per episode as `primary` (named by `camera_view`) plus the wrist",
                ),
            ),
            coverage="152,986 DROID episodes; data and video chunks are published as uncompressed tars, so preparing "
            "one episode downloads its two chunk tars (about 1.1 GB).",
        ),
        Release(
            "molmoact2",
            "lerobot-v3.0",
            "Successful DROID 1.0.1 episodes with a valid instruction and idle frames removed; DROID fields as in "
            f"lerobot-1.0.1. {MOLMOACT2_NOTE}",
            _MOLMOACT2_DOC,
            {"all": Source("lerobot", "allenai/MolmoAct2-DROID-Dataset", "e44d3138c64cfeb1c24fbbce087b475fb1233728")},
            transforms=(molmoact2_export(_MOLMOACT2_DOC),),
            coverage="74,604 successful DROID 1.0.1 episodes with at least one instruction, idle frames removed (paper "
            "Section 3.3).",
            omissions=(MOLMOACT2_OMISSION,),
        ),
    ),
    capture="teleop",
)

from __future__ import annotations

from ._papers import hub
from .model import Family, MediaPreparation, Release, Source

_REPO = ("Steinate/Cortex", "1b561c78c94e931b56eb1464158ead5c9445abc5")
_CAMERAS = {
    "agibot": ("head", "hand_left", "hand_right"),
    "agibot26": ("head", "hand_left", "hand_right"),
    "galaxea": ("head_rgb", "left_wrist_rgb", "right_wrist_rgb"),
    "behavior": ("rgb.head", "rgb.left_wrist", "rgb.right_wrist"),
    "robotwin": ("cam_high", "cam_left_wrist", "cam_right_wrist"),
}
_MEDIA = {  # the cataloged mirror holding the annotated media, passed as this reader option
    "robocerebra": ("media_root", "robocerebra/official/all"),
    "robotwin": ("robotwin_root", "robotwin2/official/all"),
}
_PREPARED_MEDIA = {  # where the annotated media is prepared from (include_media=True)
    "agibot": MediaPreparation(
        "agibot-beta-tars", "agibot-world/AgiBotWorld-Beta", "2252b3fdc88dc67fa5d5e4b771e1b86f5e71c278"
    ),
    "galaxea": MediaPreparation("task-tars", "OpenGalaxea/Galaxea-Open-World-Dataset", None, "lerobot"),
    "behavior": MediaPreparation(
        "hub-files", "behavior-1k/2025-challenge-demos", "33639692425296185f245aaa648530178c7b3d2b"
    ),
}


def _source(name: str, split: str) -> Source:
    return Source(
        "cortex",
        *_REPO,
        f"{name}_norm_mem{'' if name == 'robocerebra' else '_' + split}.jsonl",
        options={"video_keys": tuple("observation.images." + k for k in _CAMERAS[name])} if name in _CAMERAS else {},
        media=_MEDIA.get(name),
        media_preparation=_PREPARED_MEDIA.get(name),
    )


FAMILY = Family(
    "cortex",
    "annotations",
    "Cortex",
    "sim + real",
    "Subgoal and memory records for six data families",
    (
        Release(
            "official",
            "jsonl",
            "Subgoal and memory annotations over other datasets' episodes; the referenced media is resolved "
            "separately. Empty validation files stay empty.",
            hub(*_REPO),
            {
                f"{name}/{split}": _source(name, split)
                for name in ("agibot", "agibot26", "galaxea", "behavior", "robotwin", "robocerebra")
                for split in (("train",) if name == "robocerebra" else ("train", "val"))
            },
            coverage="Annotations only; media availability and alignment vary by family.",
        ),
    ),
)

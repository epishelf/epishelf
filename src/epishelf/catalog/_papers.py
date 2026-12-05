"""Pinned documents shared by several families."""

from __future__ import annotations

from .model import Transformation

STARVLA = "https://github.com/starVLA/starVLA/blob/4507931a625c844404c4a76128fb116536d8ca7c"
LEROBOT = "https://github.com/huggingface/lerobot/blob/73ab890324b303424a8a5f07272f22c36be5d269"
ROBOCASA = "https://github.com/robocasa/robocasa/blob/4f8a2980def75a55dff96b990745b83540425f09"
VLACT = "https://github.com/starVLA/VLAct/blob/4c41b666228b70d8ae166bb65ac8f6b392ea7919"


def hub(repo: str, revision: str, path: str = "") -> str:
    """A pinned Hub dataset page."""
    return f"https://huggingface.co/datasets/{repo}/tree/{revision}" + (f"/{path}" if path else "")


MOLMOACT2_NOTE = (
    "Ai2's MolmoAct2 training export, LeRobot v3.0; language_annotations/ (re-annotated instructions) is not read."
)
MOLMOACT2_OMISSION = (
    "Per-episode re-annotated instructions in language_annotations/ are not read; tasks are the source's."
)


def molmoact2_export(document: str) -> Transformation:
    return Transformation("molmoact2_lerobot_v3_export", "unknown", evidence=document)

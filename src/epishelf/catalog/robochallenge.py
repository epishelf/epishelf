"""RoboChallenge's extracted UR5 demonstrations from nine pinned task repositories."""

from __future__ import annotations

from .model import Family, Release, Source

_REVISIONS = {
    "table30": {
        "arrange_fruits_in_basket": "30692f92ffcfff76765759740db6b9bb73cabe98",
        "hang_toothbrush_cup": "5afac59b5a833e9b9c20594bd5c4fb9e40608b09",
        "set_the_plates": "748b167db85a0ee32cec8a8e014aaf9d48c2b73a",
        "shred_scrap_paper": "80f15b55f8510f5732e3214dd7b8753d514b471e",
        "sort_books": "3c6e0b2d1c00f80c933c02cf8fa61edde2c87afe",
        "stack_color_blocks": "d64d2864e7788d29303d28b2659d4ea0e7232fa0",
    },
    "table30v2": {
        "arrange_fruits": "4a51e1b8441b0da20c46caf30917c309db8dff77",
        "item_classification": "4e86cd9e9d0737b9708b11a92e6077debde029f5",
        "shred_paper": "ad2685ab74d459d039faf2e2083eadfcb38e5164",
    },
}


def _sources(release: str) -> dict[str, Source]:
    return {
        f"ur5/{task}": Source(
            "robochallenge",
            f"RoboChallenge/task_{release}_{task}",
            revision,
            note="Local extracted UR5 episodes; split-tar acquisition/preparation is not implemented.",
            options={"release": release, "repo": f"RoboChallenge/task_{release}_{task}"},
        )
        for task, revision in _REVISIONS[release].items()
    }


FAMILY = Family(
    "robochallenge",
    "benchmark",
    "RoboChallenge",
    "real",
    "UR5 demonstrations from six Table30 and three Table30v2 task repositories",
    (
        Release(
            "table30",
            "jsonl",
            "UR5 states and two RGB MP4s per episode; raw integer gripper, task instructions and timed labels.",
            "https://huggingface.co/datasets/RoboChallenge/Table30/blob/d5efc192f7efa5a2d55bdab4b5d74afea49c7afc/README.md",
            _sources("table30"),
            coverage="Six extracted UR5 task repositories. No archive preparation or other-embodiment reader.",
        ),
        Release(
            "table30v2",
            "jsonl",
            "UR5 states and two RGB MP4s per episode; measured gripper_width in metres.",
            "https://huggingface.co/datasets/RoboChallenge/Table30v2/blob/c4034ca5565cfd46cf724fc48cebaf97e331d89f/README.md",
            _sources("table30v2"),
            coverage="Three extracted UR5 task repositories. No archive preparation or other-embodiment reader.",
        ),
    ),
    capture="teleop",
)

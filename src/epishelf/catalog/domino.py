"""DOMINO: dynamic manipulation tasks in RoboTwin's native layout."""

from .model import Family, Release, Source, Unpack

_DOMINO = ("H-EmbodVis/DOMINO", "8da54aa2e08b5b4d691ba79822c92f669144de83")
FAMILY = Family(
    "domino",
    "benchmark",
    "DOMINO",
    "sim",
    "Dynamic-object task/config demonstrations in RoboTwin's native layout",
    (
        Release(
            "official",
            "robotwin-native",
            "Dynamic manipulation tasks in RoboTwin's native layout: "
            "`<task>/<embodiment>_<clean|randomized>_level<k>_<count>.zip` (35 tasks, five embodiments, levels 1-3), "
            "unpacked by `download` into `<task>/<archive name>/`.",
            "https://github.com/H-EmbodVis/DOMINO",
            {"all": Source("robotwin-files", *_DOMINO, "dataset", unpack=Unpack("zip-files", "dataset"))},
            coverage="Opens the task/configuration directories present locally; include= selects some, and a "
            "downloaded selection takes exactly one.",
        ),
    ),
    capture="scripted",
)

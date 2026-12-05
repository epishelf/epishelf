"""The maintained set: the short list of catalog data kept working going forward. Breakage is fixed before a release,
and when the publisher revises the data the pin is moved and re-checked. Everything else is recorded as it was when
added: read the same way where a reader exists, not followed. Separate from `Release.evidence`, which says how far a
release was checked.

Entries are grouped by what the data is for (`FINE_TUNING`, `PRE_TRAINING`). In either group an entry is a release
(`family/release`) or a mixture, a recipe's stage (`recipe:<recipe>/<stage>`); the releases a mixture's inputs
correspond to are maintained with it and never listed here. Every maintained release is sampled against its source.

Entries change only by maintainers' decision; a removed entry keeps its address and page.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import Recipe, Release, Stage

FINE_TUNING = (
    "libero/ipec-no-noops",
    "libero-plus/official",
    "calvin/official",
    "robotwin2/official",
    "robocasa/davian-h50",
    "robocasa365/ember",
    "robocasa-gr1/nvidia",
    "robodojo/official-joint-v21",
    "behavior/official-2026",
    "pusht/lerobot",
)
PRE_TRAINING = ("recipe:molmoact2/pre-post-train",)
PURPOSES = ("fine-tuning", "pre-training")
_MIXTURE = "recipe:"


def _entries(purpose: str) -> tuple[str, ...]:
    if purpose not in PURPOSES:
        raise KeyError(f"Unknown purpose {purpose!r}; one of {PURPOSES}")
    return FINE_TUNING if purpose == "fine-tuning" else PRE_TRAINING


def releases(purpose: str) -> tuple[Release, ...]:
    """The Releases listed directly for a purpose, in list order."""
    from . import release

    return tuple(release(e) for e in _entries(purpose) if not e.startswith(_MIXTURE))


def mixtures(purpose: str) -> tuple[tuple[Recipe, Stage], ...]:
    """The (Recipe, Stage) pairs listed for a purpose, in list order."""
    from .recipes import recipes

    pairs = []
    for entry in _entries(purpose):
        if not entry.startswith(_MIXTURE):
            continue
        key, _, stage = entry.removeprefix(_MIXTURE).partition("/")
        if key not in recipes:
            raise KeyError(f"Unknown recipe {key!r} in the maintained set")
        pairs.append((recipes[key], recipes[key].stage(stage)))
    return tuple(pairs)


def release_address(address: str) -> str:
    """`family/release` of a release or collection address."""
    return "/".join(address.split("/")[:2])


def mixture_releases(stage: Stage) -> tuple[str, ...]:
    """The release addresses a stage's inputs correspond to, in order, once each."""
    return tuple(dict.fromkeys(release_address(a) for use in stage.uses for a in use.releases))


@cache
def reasons() -> Mapping[str, tuple[str, ...]]:
    """Read-only {release address: why it is maintained}: the purpose (`"fine-tuning"`, `"pre-training"`) when listed
    directly, `"<purpose>: <recipe>/<stage>"` for each maintained mixture that uses it."""
    out: dict[str, list[str]] = {}
    for purpose in PURPOSES:
        for release in releases(purpose):
            out.setdefault(release.address, []).append(purpose)
        for recipe, stage in mixtures(purpose):
            for address in mixture_releases(stage):
                why = f"{purpose}: {recipe.key}/{stage.name}"
                if why not in out.setdefault(address, []):
                    out[address].append(why)
    return MappingProxyType({address: tuple(why) for address, why in out.items()})

"""Every cataloged family: `families["libero"].release("nvidia").load("spatial")`, or by address,
`load("libero/nvidia/spatial")`; and the published recipes that mix them, `recipes["vlact"]`. See model.py
for the data model, docs/families/ for each family and docs/recipes/ for each recipe."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from . import (
    abc130k,
    agibot,
    behavior,
    bimanual_yam,
    calvin,
    cortex,
    domino,
    droid,
    egocentric100k,
    egosuite,
    hifi_umi_2k,
    hiw500,
    hy_embodied,
    interndata_a1,
    libero,
    libero_plus,
    maintained,
    maniskill,
    molmoact,
    oxe,
    pusht,
    realomin,
    rlbench,
    robocasa,
    robocasa365,
    robocasa_gr1,
    robocerebra,
    robochallenge,
    robocoin,
    robodojo,
    robotwin2,
    so100,
    unifolm_wbt,
    vla_arena,
)
from .evidence import CHECKS
from .model import (
    Check,
    Families,
    Family,
    MediaPreparation,
    Recipe,
    Release,
    ReportedResult,
    Source,
    Stage,
    Transformation,
    Use,
    default_root,
)
from .recipes import recipes

if TYPE_CHECKING:
    from pathlib import Path

    from .._typing import JSON, Option, PathLike
    from ..collections import Collection
    from ..dataset import RobotDataset


def _with_evidence(family: Family) -> Family:
    """The family with its releases' sampled evidence (evidence.py) and the recipes that use them attached."""
    uses = [(address, report) for recipe in recipes.values() for address, report in recipe.reports()]
    releases = [
        replace(
            r,
            checks=CHECKS.get(r.address, ()),
            reports=r.reports + tuple(report for address, report in uses if address == r.address),
        )
        for r in family.releases.values()
    ]
    return replace(family, releases=tuple(releases))


families = Families(
    [
        _with_evidence(module.FAMILY)
        for module in (
            libero,
            libero_plus,
            calvin,
            robotwin2,
            domino,
            robodojo,
            robocasa,
            robocasa365,
            robocasa_gr1,
            vla_arena,
            behavior,
            robocerebra,
            robochallenge,
            maniskill,
            rlbench,
            pusht,
            abc130k,
            droid,
            molmoact,
            bimanual_yam,
            so100,
            oxe,
            interndata_a1,
            robocoin,
            egosuite,
            egocentric100k,
            realomin,
            hifi_umi_2k,
            hy_embodied,
            agibot,
            unifolm_wbt,
            hiw500,
            cortex,
        )
    ]
)


def resolve(address: str) -> tuple[Family, str | None, str | None]:
    """(family, release name or None, collection name or None) of an address."""
    key, _, rest = address.strip("/").partition("/")
    family = families[key]
    if not rest:
        return family, None, None
    release, _, collection = rest.partition("/")
    family.release(release)
    if collection:
        family.releases[release].collection_names([collection])
    return family, release, collection or None


def release(address: str) -> Release:
    """The Release at `family/release`."""
    family, name, _ = resolve(address)
    if name is None:
        raise ValueError(f"{address!r} names a family; add a release")
    return family.releases[name]


def sources() -> Iterator[tuple[str, Source]]:
    """Every (address, Source)."""
    for family in families.values():
        for r in family.releases.values():
            for label, source in r.sources.items():
                yield f"{r.address}/{label}", source


def _collection(address: str) -> tuple[Release, str]:
    """(Release, collection name) of an address naming one collection."""
    family, name, collection = resolve(address)
    if name is None or collection is None or collection not in family.releases[name].sources:
        raise ValueError(f"{address!r} does not name one collection")
    return family.releases[name], collection


def load(address: str, **options: Option) -> RobotDataset:
    """The collection at `family/release/collection` as a RobotDataset (see Release.load)."""
    found, collection = _collection(address)
    return found.load(collection, **options)


def prepare(address: str, destination: PathLike, **options: Option) -> Path:
    """Prepare selected episodes of the collection at `family/release/collection` (see Release.prepare)."""
    found, collection = _collection(address)
    return found.prepare(collection, destination, **options)


def mirror(address: str, **options: Option) -> dict[str, JSON]:
    """Mirror the pinned Hub files of `family/release` (every collection) or of the collections a
    `family/release/collection` address selects (a parent name selects its children); see Release.mirror."""
    family, name, collection = resolve(address)
    if name is None:
        raise ValueError(f"{address!r} names a family; add a release")
    return family.releases[name].mirror(None if collection is None else [collection], **options)


def select(
    addresses: Iterable[str],
    *,
    root: PathLike | None = None,
    paths: Mapping[str, PathLike] | None = None,
    revision: str | None = None,
    **options: Option,
) -> dict[str, Collection]:
    """{address: Collection} for collection addresses across families and releases (a parent name selects its
    children), from local mirrors or `paths` ({address: path}): the components a trainer mixes."""
    addresses, paths = list(addresses), dict(paths or {})
    if set(paths) - set(addresses):
        raise ValueError("paths names addresses outside the selection")
    out = {}
    for address in addresses:
        family, name, collection = resolve(address)
        if name is None or collection is None:  # a collection address names its release too
            raise ValueError(f"{address!r} does not name a collection")
        r = family.releases[name]
        local = {collection: paths[address]} if address in paths else {}
        out[address] = r.select([collection], root=root, paths=local, revision=revision, **options)[collection]
    return out


__all__ = [
    "Check",
    "Families",
    "Family",
    "MediaPreparation",
    "Recipe",
    "Release",
    "ReportedResult",
    "Source",
    "Stage",
    "Transformation",
    "Use",
    "default_root",
    "families",
    "load",
    "maintained",
    "mirror",
    "prepare",
    "recipes",
    "release",
    "resolve",
    "select",
    "sources",
]

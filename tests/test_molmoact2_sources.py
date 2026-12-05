import re

import pytest

from epishelf import families
from epishelf.catalog import resolve
from epishelf.catalog.so100 import MANIFEST as SO100


def test_molmoact2_exports_are_pinned_releases():
    exports = {
        "droid/molmoact2/all": "allenai/MolmoAct2-DROID-Dataset",
        "molmoact/molmoact2/tabletop": "allenai/MolmoAct2-MolmoAct-Dataset-Tabletop",
        "molmoact/molmoact2/household": "allenai/MolmoAct2-MolmoAct-Dataset-Household",
        "bimanual-yam/molmoact2/all": "allenai/MolmoAct2-BimanualYAM-Dataset",
        "oxe/molmoact2/bc-z": "allenai/MolmoAct2-BC-Z-Dataset",
        "oxe/molmoact2/rt-1": "allenai/MolmoAct2-RT-1-Dataset",
        "oxe/molmoact2/bridge": "allenai/MolmoAct2-Bridge-Dataset",
        "libero/molmoact2/all": "allenai/MolmoAct2-LIBERO-Dataset",
    }
    for address, repo in exports.items():
        family, release, collection = resolve(address)
        release = family.release(release)
        source = release.source(collection)
        assert source.repo == repo and source.backend == "lerobot" and release.format == "lerobot-v3.0"
        assert "language_annotations" in release.omissions[0]


def test_so100_manifest_pins_every_reachable_listed_repository():
    release = families["so100"].release("molmoact2")
    assert not set(SO100["repos"]) & set(SO100["unavailable"])
    assert release.collections == tuple(SO100["repos"])
    assert all(re.fullmatch(r"[^/]+/[^/]+", repo) for repo in SO100["repos"])
    assert all(release.source(repo).revision == revision for repo, revision in SO100["repos"].items())
    assert str(len(SO100["repos"])) in release.coverage


def test_old_release_names_suggest_the_new_ones():
    with pytest.raises(KeyError, match="did you mean 'molmoact2'"):
        families["so100"].release("molmoact2-v3")

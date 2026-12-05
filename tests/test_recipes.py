import re

import numpy as np
import pytest
from builders import lerobot_v3

import epishelf
from epishelf import Collection, Mixture, recipes, select
from epishelf.catalog import resolve
from epishelf.catalog.model import MATCHES

PINNED = re.compile(r"/(blob|tree)/[0-9a-f]{12,40}(/|$)|arxiv\.org/html/\d{4}\.\d{5}v\d")


@pytest.mark.parametrize("recipe", list(recipes.values()), ids=list(recipes))
def test_recipes_name_existing_releases_and_pinned_evidence(recipe):
    assert PINNED.search(recipe.paper) and PINNED.search(recipe.code)
    for stage in recipe.stages:
        for use in stage.uses:
            assert use.match in MATCHES and use.gap and PINNED.search(use.evidence), use.id
            for address in use.releases:
                family, release, collection = resolve(address)
                assert release is not None, address
    assert recipe.stage(recipe.stages[0].name) is recipe.stages[0]
    with pytest.raises(KeyError, match="Unknown stage"):
        recipe.stage("no-such-stage")


def test_releases_list_the_recipes_that_use_them():
    """A recipe's inputs appear among the reported results of every release they correspond to, once each."""
    for recipe in recipes.values():
        for address, report in recipe.reports():
            reports = epishelf.release(address).reported_results()
            assert [r.id for r in reports].count(report.id) == 1 and report in reports
    yam = epishelf.release("bimanual-yam/molmoact2").reported_results()
    assert [r.id for r in yam] == ["molmoact2-bimanual-yam"] and yam[0].match.startswith("Source; ")


def test_a_trainer_mixes_releases_and_the_manifest_names_their_sources(tmp_path):
    release = epishelf.release("libero/nvidia")
    for suite in ("spatial", "goal"):
        lerobot_v3(release.source(suite).local_path(tmp_path), lengths=(3, 2), rate=10)
    parts = select(iter(["libero/nvidia/spatial", "libero/nvidia/goal"]), root=tmp_path)
    assert list(parts) == ["libero/nvidia/spatial", "libero/nvidia/goal"] and len(parts["libero/nvidia/goal"]) == 2
    mixture = Mixture(parts, weights={"libero/nvidia/spatial": 3, "libero/nvidia/goal": 1}, unit="episode")
    components = {c["name"]: c for c in mixture.manifest()["components"]}
    goal = components["libero/nvidia/goal"]
    assert goal["sources"] == [{"source": release.source("goal").key, "revision": release.source("goal").revision}]
    assert goal["excluded"] == [] and goal["weight"] == 1
    with pytest.raises(TypeError, match="collection.dataset"):  # a collection is drawn from, not read
        mixture.read(("libero/nvidia/goal", 0))
    view = parts["libero/nvidia/spatial"].dataset().view(anchor="index", offsets={"index": [0]})
    component = Mixture({"v": view}, weights={"v": 1}).manifest()["components"][0]
    assert component["sources"][0]["revision"] == release.source("spatial").revision
    assert component["population_id"] == parts["libero/nvidia/spatial"].population_id
    assert np.isfinite(len(view))
    with pytest.raises(ValueError, match="does not name a collection"):
        select(["libero/nvidia"], root=tmp_path)


def test_select_returns_collections_by_address(tmp_path):
    release = epishelf.release("libero/nvidia")
    lerobot_v3(release.source("spatial").local_path(tmp_path), lengths=(3, 2), rate=10)
    parts = epishelf.select(["libero/nvidia/spatial"], root=tmp_path)
    assert list(parts) == ["libero/nvidia/spatial"] and isinstance(parts["libero/nvidia/spatial"], Collection)


def test_a_catalog_dataset_knows_its_collection_identity(tmp_path):
    release = epishelf.release("libero/nvidia")
    lerobot_v3(release.source("spatial").local_path(tmp_path), lengths=(3, 2), rate=10)
    dataset = epishelf.load("libero/nvidia/spatial", root=tmp_path)
    assert dataset.address == "libero/nvidia/spatial" and dataset.coverage == "unverified"
    selected = release.select(["spatial"], root=tmp_path)["spatial"]
    own = dataset.collection()
    assert own.keys == selected.keys and own.population_id == selected.population_id
    assert own.keys[0].source == release.source("spatial").key
    with pytest.raises(ValueError, match="cannot be overridden"):
        dataset.collection(revision="other")
    with pytest.raises(ValueError, match="with revision="):
        dataset.collection(source="mine")
    plain = epishelf.RobotDataset.open(release.source("spatial").local_path(tmp_path))
    assert plain.address is None
    with pytest.raises(ValueError, match="never inferred from a path"):
        plain.collection()
    assert plain.collection(source="mine", revision="1").keys[0].source == "mine"


def test_an_http_catalog_dataset_needs_its_local_revision():
    address = "calvin/official/debug/training"
    source = epishelf.release("calvin/official").source("debug/training")
    episodes = [epishelf.Episode("0", {}, {})]
    dataset = epishelf.RobotDataset(episodes, spec={"address": address, "source": source.identity})
    with pytest.raises(ValueError, match="ETag"):
        dataset.collection(metadata=[{"id": "0"}])
    assert dataset.collection(revision="etag-1", metadata=[{"id": "0"}]).keys[0] == epishelf.EpisodeKey(
        source.key, "etag-1", "0"
    )
    elsewhere = {**source.identity, "repo": "https://example.com/other.zip"}
    with pytest.raises(epishelf.DataError, match="not inside"):
        epishelf.RobotDataset(episodes, spec={"address": address, "source": elsewhere}).collection(revision="e")


def test_a_release_outside_the_catalog_selects_its_own_sources(tmp_path):
    from dataclasses import replace

    release = replace(epishelf.release("libero/nvidia"), family="mine")
    lerobot_v3(tmp_path / "spatial", lengths=(3,), rate=10)
    selected = release.select(["spatial"], path=tmp_path / "spatial")["spatial"]
    assert selected.keys[0].source == release.source("spatial").key

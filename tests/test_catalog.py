import json
from pathlib import Path

import pytest
from builders import prepared

import epishelf
from epishelf import DataError, RobotDataset, families, load
from epishelf.catalog import default_root, resolve, sources


def _lerobot_fixture(path, *, task):
    meta = path / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "fps": 20,
                "features": {},
                "data_path": "data/{episode_index}.parquet",
            }
        )
    )
    (meta / "episodes.jsonl").write_text(
        json.dumps(
            {
                "episode_index": 0,
                "length": 2,
                "tasks": [task],
            }
        )
        + "\n"
    )
    (meta / "tasks.jsonl").write_text(
        json.dumps(
            {
                "task_index": 0,
                "task": task,
            }
        )
        + "\n"
    )


def test_release_comparison_is_offline_and_truthful():
    libero = families["libero"]
    rows = {row["release"]: row for row in libero.table().to_pylist()}
    assert libero.release("nvidia").collections == ("spatial", "object", "goal", "90", "10")
    assert libero.release("ipec-no-noops").collections == ("spatial", "object", "goal", "10")
    assert rows["official"]["readable"] is False
    release = libero.release("nvidia").inspect()
    assert release["published_task_ids"]["90"] == 73
    assert release["benchmark_task_counts"]["90"] == 90
    assert release["collections"][3]["revision"] == libero.release("nvidia").source("90").revision
    processed = libero.release("ipec-no-noops")
    assert processed.inspect()["transforms"][0]["rule"] is None
    assert processed.reported_results()[0].match.endswith("not reported")
    assert libero.release("nvidia").reported_results() == ()
    assert "subtask" in families["robocasa365"].release("ember").omissions[0]


def test_choose_release_then_suites_without_cross_release_duplicates(tmp_path):
    spatial, goal = tmp_path / "spatial", tmp_path / "goal"
    _lerobot_fixture(spatial, task="put the mug on the plate")
    _lerobot_fixture(goal, task="open the cabinet")
    release = families["libero"].release("ipec-no-noops")
    selected = release.select(["spatial", "goal"], paths={"spatial": spatial, "goal": goal})
    assert selected.table().column("name").to_pylist() == ["spatial", "goal"]
    assert len(selected["spatial"] | selected["goal"]) == 2
    assert selected["spatial"].contains("tasks", "put the mug on the plate").dataset()[0].id == "0"
    assert selected["spatial"].keys[0].source == release.source("spatial").key != selected["goal"].keys[0].source
    with pytest.raises(KeyError):
        selected["90"]


def test_missing_and_unsupported_sources_are_explicit(tmp_path):
    release = families["libero"].release("ipec-no-noops")
    with pytest.raises(FileNotFoundError, match="download"):
        release.select(["spatial"], path=tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="hf/IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot"):
        release.load("spatial", root=tmp_path)
    with pytest.raises(KeyError, match="did you mean '10'"):
        release.select(["90"])
    with pytest.raises(ValueError, match="one collection"):
        release.select(["spatial", "goal"], path=tmp_path)
    with pytest.raises(ValueError, match="cannot be overridden"):
        _lerobot_fixture(tmp_path / "spatial", task="a")
        release.select(["spatial"], path=tmp_path / "spatial", revision="other")
    with pytest.raises(DataError, match="no implemented reader"):
        families["libero"].release("official").select()


def test_downloading_episodes_uses_the_selected_release_source(monkeypatch, tmp_path):
    calls = []

    from epishelf import preparation as module

    def fake_prepare(source, address, **kwargs):
        calls.append((source, address, kwargs))
        (tmp_path / "epishelf-prepared.json").write_text(json.dumps({"file_sizes": {"a": 2, "b": 3}}))
        return tmp_path / "prepared"

    monkeypatch.setattr(module, "prepare", fake_prepare)
    release = families["libero"].release("ipec-no-noops")
    plan = release.download(["spatial"], episodes=[0], local_dir=tmp_path, max_bytes=123)
    assert plan["collections"][0]["local"] == str(tmp_path / "prepared") and (plan["files"], plan["bytes"]) == (2, 5)
    assert [(source, address, kwargs["episodes"], kwargs["max_bytes"]) for source, address, kwargs in calls] == [
        (release.source("spatial"), "libero/ipec-no-noops/spatial", [0], 123)
    ]
    with pytest.raises(KeyError, match="Unknown collection"):
        release.download(["90"], episodes=[0], local_dir=tmp_path)
    with pytest.raises(DataError, match="no implemented reader"):
        families["libero"].release("official").download(["spatial"], episodes=[0], local_dir=tmp_path)


def test_nested_release_collections_have_valid_parents(tmp_path):
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text(json.dumps({"episode_index": 0, "length": 2, "action_config": []}) + "\n")
    val.write_text(json.dumps({"episode_index": 1, "length": 2, "action_config": []}) + "\n")
    release = families["cortex"].release("official")
    selected = release.select(["agibot"], paths={"agibot/train": train, "agibot/val": val})
    assert len(selected["agibot"]) == 2
    assert selected.children("agibot") == ("agibot/train", "agibot/val")
    assert len(selected["agibot/train"]) == 1


def test_release_counts_read_pinned_info_lazily(tmp_path, monkeypatch):
    import huggingface_hub

    from epishelf import preparation as prepare

    calls = []

    def download(repo_id, filename, *, repo_type, revision, local_files_only):
        calls.append((repo_id, filename, revision, local_files_only))
        path = tmp_path / f"{len(calls)}.json"
        path.write_text(json.dumps({"total_episodes": 432, "total_frames": 52970}))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    import functools

    monkeypatch.setattr(prepare, "_source_totals", functools.cache(prepare._source_totals.__wrapped__))
    release = families["libero"].release("nvidia")
    assert release.counts("spatial") == {"spatial": {"episodes": 432, "frames": 52970}}
    release.counts("spatial")["spatial"]["episodes"] = 0
    assert release.counts("spatial") == {"spatial": {"episodes": 432, "frames": 52970}}
    source = release.source("spatial")
    assert calls == [(source.repo, "libero_spatial/meta/info.json", source.revision, False)]
    assert release.counts("spatial", local_files_only=True)["spatial"]["episodes"] == 432
    assert calls[-1][-1] is True
    with pytest.raises(KeyError, match="Unknown collection"):
        release.counts("missing")
    with pytest.raises(DataError, match="no implemented reader"):
        families["libero"].release("official").counts()


@pytest.mark.parametrize(
    "totals",
    [
        {},
        {"total_episodes": True, "total_frames": 2},
        {"total_episodes": 1, "total_frames": -1},
        {"total_episodes": 1.5, "total_frames": 2},
    ],
)
def test_release_counts_reject_invalid_totals(tmp_path, monkeypatch, totals):
    import huggingface_hub

    from epishelf import preparation as prepare

    path = tmp_path / "info.json"
    path.write_text(json.dumps(totals))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: str(path))
    monkeypatch.setattr(prepare, "_source_totals", prepare._source_totals.__wrapped__)
    with pytest.raises(DataError, match="totals"):
        families["libero"].release("nvidia").counts("spatial")


def test_robodojo_releases_pin_one_hub_folder_each():
    robodojo = families["robodojo"]
    readable = {name for name, release in robodojo.releases.items() if release.readable}
    assert readable == {"official-joint-v30", "official-ee", "official-joint-v21", "epishelf"}
    assert (
        robodojo.release("epishelf").derived_from
        == "robodojo/official-joint-v21@7289160159f99f9a65d3dc56921b053e14676326"
    )
    for name, folder in {
        "official-joint-v30": "RoboDojo_lerobot_v30_video",
        "official-ee": "RoboDojo_ee_lerobot_v30_video",
        "official-joint-v21": "RoboDojo_lerobot_v21_video",
    }.items():
        source = robodojo.release(name).source("all")
        assert source.path == f"data/{folder}" and source.revision.startswith("72891601")
        inspected = robodojo.release(name).inspect()
        assert any("Open tasks" in omission for omission in inspected["omissions"])
        assert inspected["published_task_ids"] == {"all": 35}
    assert "converter is not published" in " ".join(robodojo.release("official-ee").omissions)
    assert all(r.match for r in robodojo.release("official-joint-v30").reported_results())


def test_preparation_reads_a_release_inside_its_hub_folder(tmp_path, monkeypatch):
    """A LeRobot v2.1 release in a repository subfolder: only its selected episode files are fetched, under the
    folder, and the prepared root is that folder."""
    from types import SimpleNamespace

    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq

    from epishelf import preparation as module

    release_source = families["robodojo"].release("official-joint-v21").source("all")
    prefix = release_source.prefix
    upstream = tmp_path / "upstream"
    info = {
        "codebase_version": "v2.1",
        "fps": 25,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": {"action": {"dtype": "float32", "shape": [2]}, "timestamp": {"dtype": "float32", "shape": [1]}},
    }
    files = {prefix + "meta/info.json": json.dumps(info).encode()}
    files[prefix + "meta/episodes.jsonl"] = b"".join(
        json.dumps({"episode_index": e, "tasks": [f"task {e // 2}"], "length": 2}).encode() + b"\n" for e in range(4)
    )
    for e in range(4):
        path = upstream / prefix / f"data/chunk-000/episode_{e:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({"action": [[e, 0.0], [e, 1.0]], "timestamp": pa.array([0.0, 0.04], pa.float32())}), path
        )
        files[str(path.relative_to(upstream))] = path.read_bytes()
    entries = [SimpleNamespace(path=name, size=len(data), blob_id="") for name, data in files.items()]
    asked = []

    def paths_info(repo, paths, **kwargs):
        asked.extend(paths)
        return [entry for entry in entries if entry.path in paths]

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(get_paths_info=paths_info))
    fetched = []

    def download(repo, revision, names, destination, **kwargs):
        for name in names:
            fetched.append(name)
            (destination / name).parent.mkdir(parents=True, exist_ok=True)
            (destination / name).write_bytes(files[name])

    monkeypatch.setattr(module, "download_files", download)
    path = prepared("robodojo/official-joint-v21/all", tmp_path / "prepared", episodes=[2], max_bytes=1 << 20)
    assert path == tmp_path / "prepared" / prefix.rstrip("/")
    assert sorted(set(fetched)) == sorted(
        [prefix + "meta/info.json", prefix + "meta/episodes.jsonl", prefix + "data/chunk-000/episode_000002.parquet"]
    )
    dataset = RobotDataset.open(path)
    assert len(dataset) == 1 and dataset[0]["annotation.tasks"].records[0].payload == {"tasks": ["task 1"]}
    origin = {"address": "robodojo/official-joint-v21/all", "source": release_source.identity}
    assert {k: dataset.spec[k] for k in origin} == origin  # opened by path, the preparation still names its source
    dataset.convert(tmp_path / "brcd", streams=["action"])
    assert RobotDataset.open(tmp_path / "brcd").spec["derived_from"] == origin
    assert (
        not set(asked)
        - set(fetched)
        - {prefix + "meta/" + n for n in ("tasks.parquet", "tasks.jsonl", "stats.json", "modality.json")}
    )


def test_every_source_follows_the_location_rules():
    revisions = {}
    for address, source in sources():
        family, release, collection = resolve(address)
        assert epishelf.release(f"{family.key}/{release}").source(collection) is source
        if not source.http:  # one mirror per repository: every source of it pins the same commit
            assert revisions.setdefault(source.repo, source.revision) == source.revision, source.repo
            local = source.unpack.path if source.unpack else source.path  # an unpacked source's own layout
            assert source.location == "/".join(p for p in ("hf", source.repo, local) if p)
        if source.media is not None:
            option, media = source.media
            family, release, collection = resolve(media)
            assert collection in family.release(release).sources, address
    locations = [(source.location, sorted(source.options.items())) for _, source in sources()]
    assert len({(location, str(options)) for location, options in locations}) == len(locations)


def test_releases_name_publishers_and_state_their_format():
    for family in families.values():
        for release in family.releases.values():
            assert release.source_document.startswith("https://"), release.address
            assert release.readable or not release.sources
            for source in release.sources.values():
                if release.format.startswith("lerobot") and not release.format.endswith("archives"):
                    assert source.backend == "lerobot", release.address


def test_manifest_backed_releases_cover_their_manifests():
    from epishelf.catalog import agibot, hifi_umi_2k, interndata_a1, robocoin, so100, unifolm_wbt

    assert epishelf.release("interndata-a1/griffinlabs").collections == tuple(interndata_a1.MANIFEST["datasets"])
    assert len(epishelf.release("robocoin/official-agilex").sources) == len(robocoin.MANIFEST["repos"])
    assert len(epishelf.release("so100/molmoact2").sources) == len(so100.MANIFEST["repos"])
    assert len(epishelf.release("agibot/official-2026").sources) == len(agibot.MANIFEST["archives"])
    assert len(epishelf.release("unifolm-wbt/unitree").sources) == len(unifolm_wbt.MANIFEST["repos"])
    assert [s.path for s in epishelf.release("hifi-umi-2k/simpleai").sources.values()] == hifi_umi_2k.MANIFEST[
        "datasets"
    ]


def test_families_is_only_a_mapping():
    for removed in ("load", "download", "release", "open", "resolve", "sources"):
        assert not hasattr(families, removed), removed
    with pytest.raises(KeyError, match="did you mean .libero."):
        families["liberoo"]


def test_addresses_resolve_with_slashed_collections():
    family, release, collection = resolve("so100/molmoact2/00ri/so100_battery")
    assert (family.key, release, collection) == ("so100", "molmoact2", "00ri/so100_battery")
    assert resolve("robotwin2/starvla-all/clean")[2] == "clean"  # a parent of collections
    with pytest.raises(KeyError, match="did you mean"):
        resolve("robotwin2/starvla-all/clen")
    with pytest.raises(ValueError, match="one collection"):
        load("robotwin2/starvla-all/clean")


def test_evidence_names_releases_and_existing_reports():
    from pathlib import Path

    from epishelf.catalog.evidence import CHECKS

    releases = {r.address: r for f in families.values() for r in f.releases.values()}
    assert set(CHECKS) <= set(releases)
    root = Path(__file__).resolve().parents[1]
    for address, checks in CHECKS.items():
        assert releases[address].readable and releases[address].checks == checks
        for check in checks:
            assert check.report is None or (root / check.report).is_file(), check.report
    assert {r.evidence for r in releases.values()} == {"reference", "reader", "sampled"}


def test_capture_says_who_produced_the_actions():
    from epishelf.catalog import Family, Release
    from epishelf.catalog.model import CAPTURES

    assert CAPTURES == ("ego", "umi", "teleop", "scripted")
    for family in families.values():
        assert family.capture in (None, *CAPTURES) and (family.kind != "corpus" or family.capture), family.key
        assert all(r.capture in CAPTURES for r in family.releases.values() if family.capture), family.key
    with pytest.raises(ValueError, match="capture"):
        Family("x", "corpus", "X", "real", "x", ())  # a corpus needs one
    with pytest.raises(ValueError, match="capture"):
        Family("x", "benchmark", "X", "sim", "x", (), capture="sim")  # sim or real is the domain
    with pytest.raises(ValueError, match="capture"):
        Release("r", "hdf5", "note", "https://x", capture="sim")


def test_a_release_overrides_its_family_capture():
    from epishelf.catalog import Family, Release

    family = Family(
        "x",
        "benchmark",
        "X",
        "sim",
        "x",
        (
            Release("human", "hdf5", "n", "https://x"),
            Release("generated", "hdf5", "n", "https://x", capture="scripted"),
        ),
        capture="teleop",
    )
    assert {n: r.capture for n, r in family.releases.items()} == {"human": "teleop", "generated": "scripted"}
    assert epishelf.release("robocasa/davian-mg3000").capture == "scripted"
    assert epishelf.release("robocasa/davian-h50").capture == "teleop"
    assert epishelf.release("robodojo/official-real").capture == "teleop"


def test_domain_says_sim_or_real():
    from epishelf.catalog import Family, Release
    from epishelf.catalog.model import DOMAINS

    assert DOMAINS == ("sim", "real", "sim + real")
    for family in families.values():
        assert family.domain in DOMAINS, family.key
        assert all(r.domain in DOMAINS for r in family.releases.values()), family.key
    with pytest.raises(ValueError, match="x: domain"):
        Family("x", "benchmark", "X", "simulation", "x", ())
    with pytest.raises(ValueError, match="r: domain"):
        Release("r", "hdf5", "note", "https://x", domain="real robot")


def test_a_release_overrides_its_family_domain():
    from epishelf.catalog import Family, Release

    family = Family(
        "x",
        "benchmark",
        "X",
        "sim",
        "x",
        (Release("simulated", "hdf5", "n", "https://x"), Release("robot", "hdf5", "n", "https://x", domain="real")),
    )
    assert {n: r.domain for n, r in family.releases.items()} == {"simulated": "sim", "robot": "real"}
    assert epishelf.release("robodojo/official-real").inspect()["domain"] == "real"
    assert families["robodojo"].domain == "sim"
    assert epishelf.release("robodojo/official-hdf5").domain == "sim"


def test_training_corpora_groups():
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    path = Path(__file__).resolve().parents[1] / "scripts/maintenance/render_docs.py"
    spec = importlib.util.spec_from_file_location("render_docs", path)
    render = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(render)
    group = render.corpus_group
    assert [group(families[k]) for k in ("egosuite", "realomin", "droid", "interndata-a1")] == [
        "ego",
        "umi",
        "teleop",
        "sim",
    ]
    assert group(SimpleNamespace(key="x", capture="teleop", domain="sim")) == "sim"  # whatever the capture
    with pytest.raises(ValueError, match="no Training corpora group"):
        group(SimpleNamespace(key="x", capture="scripted", domain="real"))  # no group for it yet
    assert list(render.CORPUS_GROUPS) == ["ego", "umi", "teleop", "sim"]


def test_the_maintained_set_resolves_and_is_sampled():
    from epishelf import recipes
    from epishelf.catalog import maintained

    listed, staged = set(), set()
    for purpose in maintained.PURPOSES:
        listed |= {r.address for r in maintained.releases(purpose)}
        staged |= {a for _, stage in maintained.mixtures(purpose) for a in maintained.mixture_releases(stage)}
    reasons = maintained.reasons()
    assert set(reasons) == listed | staged  # a mixture's releases come with its stage only
    assert all(epishelf.release(a).evidence == "sampled" for a in reasons)
    assert recipes["molmoact2"].maintained_stages == ("pre-post-train",) and recipes["vlact"].maintained_stages == ()
    assert "droid/molmoact2" in staged and not epishelf.release("libero/molmoact2").maintained  # a fine-tune stage
    assert epishelf.release("droid/molmoact2").inspect()["maintained"] == ["pre-training: molmoact2/pre-post-train"]
    assert epishelf.release("libero/epishelf").inspect()["maintained"] == ["fine-tuning"]
    assert epishelf.release("libero/nvidia").inspect()["maintained"] == []


def test_either_purpose_takes_releases_and_mixtures(monkeypatch):
    from epishelf.catalog import maintained

    monkeypatch.setattr(maintained, "FINE_TUNING", ("oxe/molmoact2", "recipe:molmoact2/libero"))
    monkeypatch.setattr(maintained, "PRE_TRAINING", ("droid/lerobot-1.0.1", "recipe:molmoact2/pre-post-train"))
    maintained.reasons.cache_clear()
    try:
        reasons = maintained.reasons()
        assert reasons["libero/molmoact2"] == ("fine-tuning: molmoact2/libero",)
        assert reasons["droid/lerobot-1.0.1"] == ("pre-training",)
        assert reasons["oxe/molmoact2"] == ("fine-tuning", "pre-training: molmoact2/pre-post-train")
        assert [s.name for _, s in maintained.mixtures("fine-tuning")] == ["libero"]
    finally:
        monkeypatch.undo()
        maintained.reasons.cache_clear()
    monkeypatch.setattr(maintained, "PRE_TRAINING", ("recipe:molmoact2/no-such-stage",))
    with pytest.raises(KeyError, match="Unknown stage"):
        maintained.mixtures("pre-training")


def test_top_level_exports_are_deliberate():
    import epishelf.catalog as catalog

    assert sorted(epishelf.__all__) == sorted(
        [
            *("RobotDataset", "Reader", "load", "download", "release", "select", "families", "recipes"),
            *("Collection", "Collections", "EpisodeKey", "Mixture", "EpochSampler", "collate_samples", "resize"),
            *("Layer", "write_layer", "Episode", "Stream", "StreamSpec", "Record", "RecordStream", "Sample"),
            *("EvidenceRef", "DataError", "MissingSourceError", "Alignment", "ClockMap", "TimeIndex"),
            *("ResourceLimits", "configure_resources", "resource_stats"),
        ]
    )
    assert all(hasattr(epishelf, name) for name in epishelf.__all__)
    for name in ("Family", "Release", "Recipe", "Source", "Transformation", "ReportedResult"):
        assert not hasattr(epishelf, name) and name in catalog.__all__
    expected = {"Check", "Stage", "Use", "families", "recipes", "maintained", "resolve", "release", "load"}
    assert expected | {"download", "select", "sources"} <= set(catalog.__all__)
    assert all(hasattr(catalog, name) for name in catalog.__all__)


def test_transformation_fidelity_is_validated():
    from epishelf.catalog import Transformation
    from epishelf.catalog.model import FIDELITIES

    assert {t.fidelity for f in families.values() for r in f.releases.values() for t in r.transforms} <= set(
        FIDELITIES
    )
    with pytest.raises(ValueError, match="fidelity must be one of"):
        Transformation("re-encode", "mostly lossless")


def test_default_root_is_the_environment_or_data(monkeypatch):
    monkeypatch.delenv("EPISHELF_DATA_ROOT", raising=False)
    assert default_root() == Path("data")
    monkeypatch.setenv("EPISHELF_DATA_ROOT", "/current")
    assert default_root() == Path("/current")

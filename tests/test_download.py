"""`download`: a whole release or collection into the local mirror, or one collection's episodes into a
local directory, against a fake Hub. Source-specific preparation is tested beside each source."""

import json

import pyarrow as pa
import pytest
from builders import fake_hub, lerobot_v2, lerobot_v3

import epishelf
from epishelf import DataError, RobotDataset, families
from epishelf.catalog import Release, Source
from epishelf.cli import main

REVISION = "a" * 40


def _upstream(root, prefix=""):
    """{repo path: bytes} of every file under `root`, placed under `prefix` in the repository."""
    return {prefix + str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _release(**sources):
    return Release("test", "lerobot-v3.0", "A synthetic release.", "https://example.org", sources, family="fixture")


def test_a_downloaded_collection_loads_with_no_further_argument(tmp_path, monkeypatch):
    source = families["libero"].release("nvidia").source("goal")
    files = _upstream(lerobot_v3(tmp_path / "upstream", lengths=[3, 2], rate=10), source.prefix)
    files["README.md"] = b"outside the collection"
    _, listed, fetched = fake_hub(monkeypatch, files)
    monkeypatch.setenv("EPISHELF_DATA_ROOT", str(tmp_path / "data"))
    plan = epishelf.download("libero/nvidia/goal", max_bytes=1 << 20)
    assert sorted(fetched) == sorted(n for n in files if n != "README.md") and listed == ["libero_goal"]
    assert plan["release"] == "libero/nvidia" and plan["download_bytes"] == plan["bytes"] > 0
    assert plan["collections"] == [
        {
            "collection": "goal",
            **source.identity,
            "local": str(tmp_path / "data/hf/nvidia/LIBERO_LeRobot_v3/libero_goal"),
            "files": len(files) - 1,
            "bytes": plan["bytes"],
        }
    ]
    dataset = epishelf.load("libero/nvidia/goal")
    assert len(dataset) == 2 and dataset.spec["source"] == source.identity
    assert dataset[0]["cam"][2].shape == (10, 14, 3)
    assert len(families["libero"].release("nvidia").select(["goal"])["goal"]) == 2


def test_a_release_downloads_its_shared_repository_once(tmp_path, monkeypatch):
    release = _release(
        all=Source("lerobot", "org/repo", REVISION, "", companions=("info.json",)),
        a=Source("lerobot", "org/repo", REVISION, "a", companions=("info.json",)),
    )
    files = {"info.json": b"{}", "a/x.parquet": b"x" * 10, "b/y.parquet": b"y" * 20}
    _, listed, fetched = fake_hub(monkeypatch, files)
    plan = release.download(root=tmp_path, max_bytes=1 << 20)
    assert sorted(fetched) == sorted(files) and sorted(listed) == ["", "a"]
    assert [(c["collection"], c["files"], c["bytes"]) for c in plan["collections"]] == [("all", 3, 32), ("a", 2, 12)]
    assert (plan["files"], plan["bytes"]) == (3, 32)
    assert all((tmp_path / "hf/org/repo" / name).read_bytes() == data for name, data in files.items())


def test_include_and_exclude_narrow_a_file_set_and_keep_companions(tmp_path, monkeypatch):
    release = _release(all=Source("robotwin-files", "org/repo", REVISION, "dataset", companions=("README.md",)))
    files = {
        "README.md": b"readme",
        "dataset/t1/aloha-agilex_clean_50.zip": b"1" * 5,
        "dataset/t1/aloha-agilex_randomized_500.zip": b"2" * 50,
        "dataset/t2/aloha-agilex_clean_50.zip": b"3" * 5,
    }
    _, _, fetched = fake_hub(monkeypatch, files)
    plan = release.download(root=tmp_path, max_bytes=100, include=["*/aloha-agilex_clean_50.zip"])
    assert sorted(fetched) == [
        "README.md",
        "dataset/t1/aloha-agilex_clean_50.zip",
        "dataset/t2/aloha-agilex_clean_50.zip",
    ]
    assert plan["bytes"] == 16 and plan["mode"] == "whole"
    plan = release.download(root=tmp_path, exclude=["*/*randomized*"], dry_run=True)
    assert (plan["files"], plan["bytes"], plan["present_files"]) == (3, 16, 3)
    with pytest.raises(ValueError, match="No file matches"):
        release.download(root=tmp_path, max_bytes=100, include=["*/missing.zip"])
    with pytest.raises(TypeError, match="list of glob"):
        release.download(root=tmp_path, max_bytes=100, include="*.zip")


def test_a_single_file_source_downloads_that_file_and_its_companions(tmp_path, monkeypatch):
    source = families["maniskill"].release("official").source("pickcube-motionplanning")
    files = {source.path: b"h5", source.companions[0]: b"{}", source.path + ".other": b"not this"}
    _, listed, fetched = fake_hub(monkeypatch, files)
    plan = epishelf.download("maniskill/official", root=tmp_path, max_bytes=100)
    assert sorted(fetched) == sorted([source.path, *source.companions]) and listed == []
    assert plan["collections"][0]["local"] == str(source.local_path(tmp_path))
    assert source.local_path(tmp_path).read_bytes() == b"h5"


def test_budget_and_dry_run_download_nothing_and_no_budget_is_no_limit(tmp_path, monkeypatch):
    release = _release(all=Source("lerobot", "org/repo", REVISION, ""))
    _, _, fetched = fake_hub(monkeypatch, {"a": b"x" * 600, "b": b"y" * 600})
    with pytest.raises(DataError, match="needs 1200 more bytes"):
        release.download(root=tmp_path, max_bytes=1000)
    plan = release.download(root=tmp_path, dry_run=True)
    assert (plan["download_files"], plan["download_bytes"], plan["present_bytes"]) == (2, 1200, 0)
    assert fetched == [] and not (tmp_path / "hf").exists()
    assert release.download(root=tmp_path)["download_bytes"] == 1200 and sorted(fetched) == ["a", "b"]


def test_a_rerun_resumes_and_a_resized_file_is_an_error(tmp_path, monkeypatch):
    release = _release(all=Source("lerobot", "org/repo", REVISION, ""))
    _, _, fetched = fake_hub(monkeypatch, {"a": b"x" * 600, "b": b"y" * 600})
    (tmp_path / "hf/org/repo").mkdir(parents=True)
    (tmp_path / "hf/org/repo/a").write_bytes(b"x" * 600)
    plan = release.download(root=tmp_path, max_bytes=600)
    assert fetched == ["b"] and (plan["present_bytes"], plan["download_bytes"]) == (600, 600)
    assert release.download(root=tmp_path, max_bytes=1)["download_files"] == 0 and fetched == ["b"]
    (tmp_path / "hf/org/repo/b").write_bytes(b"short")
    with pytest.raises(DataError, match=r"hf/org/repo/b exists but is not the pinned 600-byte file"):
        release.download(root=tmp_path, max_bytes=1 << 20, dry_run=True)
    assert fetched == ["b"]


def test_a_moved_pin_does_not_pass_a_same_size_file_as_present(tmp_path, monkeypatch):
    fake_hub(monkeypatch, {"a": b"x" * 600})
    _release(all=Source("lerobot", "org/repo", REVISION, "")).download(root=tmp_path, max_bytes=600)
    fake_hub(monkeypatch, {"a": b"y" * 600})  # the same path and size at another commit
    moved = _release(all=Source("lerobot", "org/repo", "b" * 40, ""))
    with pytest.raises(DataError, match="mirrored from another revision"):
        moved.download(root=tmp_path, max_bytes=600, dry_run=True)


def test_downloads_are_checked_against_the_hub_hash(tmp_path, monkeypatch):
    import huggingface_hub

    release = _release(all=Source("lerobot", "org/repo", REVISION, ""))
    fake_hub(monkeypatch, {"a": b"x" * 6})

    def tampered(repo, name, *, local_dir, **kwargs):
        (local_dir / name).write_bytes(b"z" * 6)
        return str(local_dir / name)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", tampered)
    with pytest.raises(DataError, match="Integrity check failed: a"):
        release.download(root=tmp_path, max_bytes=100)
    assert not (tmp_path / "hf/org/repo/a").exists()  # a rerun downloads it again


def test_http_sources_are_refused_before_any_hub_access(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: pytest.fail("no Hub access"))
    url = families["calvin"].release("official").sources["debug/training"].repo
    with pytest.raises(ValueError, match=f"{url} is an HTTP archive.*give episodes and local_dir"):
        epishelf.download("calvin/official", root=tmp_path, max_bytes=1 << 30)
    mixed = _release(hub=Source("lerobot", "org/repo", REVISION, ""), http=Source("calvin", url, None, "x"))
    with pytest.raises(ValueError, match="HTTP archive"):
        mixed.download(root=tmp_path, max_bytes=1 << 30)
    with pytest.raises(DataError, match="no implemented reader"):
        epishelf.download("libero/official", root=tmp_path, max_bytes=1)
    with pytest.raises(ValueError, match="names a family"):
        epishelf.download("libero")


def _run(capsys, *argv):
    try:
        main(list(argv))
        code = 0
    except SystemExit as exit:
        code = exit.code
    out = capsys.readouterr()
    return code, out.out, out.err


def test_cli_download_passes_its_options(capsys, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("epishelf.cli.download", lambda address, **kw: calls.append((address, kw)) or {"ok": True})
    code, out, _ = _run(capsys, "download", "libero/nvidia", "--dry-run")
    assert code == 0 and json.loads(out) == {"ok": True}
    assert calls[-1][0] == "libero/nvidia"
    assert {k: v for k, v in calls[-1][1].items() if v not in (None, False)} == {
        "dry_run": True,
        "max_workers": 8,
        "max_source_read_bytes": 8 * 1024**3,
    }
    argv = ["download", "robotwin2/official/all", "--max-bytes", "2GiB", "--root", str(tmp_path), "--max-workers", "2"]
    code, _, _ = _run(capsys, *argv, "--include", "*/a.zip", "--include", "*/b.zip", "--exclude", "x*")
    assert code == 0
    assert {k: calls[-1][1][k] for k in ("root", "max_bytes", "include", "exclude", "max_workers")} == {
        "root": tmp_path,
        "max_bytes": 2 * 1024**3,
        "include": ["*/a.zip", "*/b.zip"],
        "exclude": ["x*"],
        "max_workers": 2,
    }
    code, _, _ = _run(capsys, "download", "libero/nvidia/goal", "--episodes", "0:3,7", "--local-dir", str(tmp_path))
    assert code == 0 and calls[-1][1]["episodes"] == [0, 1, 2, 7] and calls[-1][1]["local_dir"] == tmp_path


def test_removed_verbs_are_gone(capsys):
    import epishelf.catalog as catalog

    for name in ("prepare", "mirror"):
        assert not hasattr(epishelf, name) and not hasattr(catalog, name)
        assert not hasattr(families["libero"].release("nvidia"), name)
    for command in ("prepare", "mirror", "fetch"):
        code, _, err = _run(capsys, command, "libero/nvidia/goal")
        assert code == 2 and "invalid choice" in err


def test_several_files_download_at_once_with_the_same_result(tmp_path, monkeypatch):
    release = _release(all=Source("lerobot", "org/repo", REVISION, ""))
    fake_hub(monkeypatch, {f"d/{i:02d}.bin": bytes([i]) * (i + 1) for i in range(20)})
    plans = [release.download(root=tmp_path / str(n), max_workers=n) for n in (1, 6)]
    for plan in plans:
        plan.pop("root"), plan["collections"][0].pop("local")
    assert plans[0]["download_files"] == 20 and plans[0] == plans[1]
    receipts = [(tmp_path / str(n) / "hf/org/repo/.epishelf-mirror.json").read_text() for n in (1, 6)]
    assert receipts[0] == receipts[1] and len(json.loads(receipts[0])) == 20
    with pytest.raises(ValueError, match="max_workers"):
        release.download(root=tmp_path, max_workers=0)


def _lerobot_hub(tmp_path, monkeypatch, address, episodes=3):
    """A fake Hub holding a LeRobot v2.1 source of `episodes` episodes at the collection's path."""
    family, name, label = address.split("/", 2)
    prefix = families[family].release(name).source(label).prefix
    upstream = lerobot_v2(
        tmp_path / "upstream",
        {"action": {"dtype": "float64", "shape": [1]}, "timestamp": {"dtype": "float32", "shape": [1]}},
        {"action": [1.0, 2.0], "timestamp": pa.array([0.0, 0.1], pa.float32())},
        episodes=episodes,
    )
    return fake_hub(monkeypatch, _upstream(upstream, prefix)), prefix


def test_local_dir_prepares_episodes_or_the_whole_collection(tmp_path, monkeypatch):
    address = "robodojo/official-joint-v21/all"
    (_, _, fetched), prefix = _lerobot_hub(tmp_path, monkeypatch, address)
    plan = epishelf.download(address, episodes=[1], local_dir=tmp_path / "one")
    assert plan["mode"] == "episodes" and plan["episodes"] == [1]
    assert plan["collections"][0]["local"] == str((tmp_path / "one" / prefix).resolve())
    assert plan["files"] == 4 and len(RobotDataset.open(tmp_path / "one")) == 1  # 2 metadata, episode, selection

    fetched.clear()
    plan = epishelf.download(address, local_dir=tmp_path / "all", dry_run=True)
    assert plan["episodes"] == "all" and plan["dry_run"] and plan["files"] == 5  # 2 metadata files and 3 episodes
    assert sorted(fetched) == [prefix + "meta/episodes.jsonl", prefix + "meta/info.json"]  # planning metadata only
    assert not (tmp_path / "all").exists()
    plan = epishelf.download(address, local_dir=tmp_path / "all")
    dataset = epishelf.load(address, path=tmp_path / "all")
    assert [e.id for e in dataset] == ["0", "1", "2"] and plan["files"] == 6
    assert epishelf.download(address, local_dir=tmp_path / "all") == plan  # reused, verified
    with pytest.raises(DataError, match="different selection"):
        epishelf.download(address, episodes=[0], local_dir=tmp_path / "all")


def test_episodes_and_local_dir_take_one_collection(tmp_path):
    with pytest.raises(ValueError, match="episodes needs local_dir"):
        epishelf.download("libero/nvidia/goal", episodes=[0])
    for options in ({"episodes": [0], "local_dir": tmp_path}, {"local_dir": tmp_path}):
        with pytest.raises(ValueError, match="take one collection; the selection has 5"):
            epishelf.download("libero/nvidia", **options)
    with pytest.raises(ValueError, match="one source; include and exclude select files of a file set"):
        epishelf.download("libero/nvidia/goal", local_dir=tmp_path, include=["*"])
    with pytest.raises(ValueError, match="include_media"):
        epishelf.download("cortex/official/agibot/val", include_media=True)


def test_include_selects_the_one_archive_of_a_file_set(tmp_path, monkeypatch):
    from epishelf import preparation

    prefix = families["robotwin2"].release("official").source("all").prefix
    names = ["t1/aloha-agilex_clean_50.zip", "t1/aloha-agilex_randomized_500.zip", "t2/aloha-agilex_clean_50.zip"]
    fake_hub(monkeypatch, {prefix + n: b"zip" for n in names})
    planned = []
    monkeypatch.setattr(
        preparation,
        "plan",
        lambda source, *a, **kw: planned.append(source) or {"local": "x", "files": [], "bytes": 0, "read_bytes": 0},
    )
    address = "robotwin2/official/all"
    with pytest.raises(ValueError, match="one archive with include"):
        epishelf.download(address, episodes=[0], local_dir=tmp_path)
    with pytest.raises(ValueError, match=r"selects 2: t1/aloha-agilex_clean_50.zip, t2/aloha-agilex_clean_50.zip"):
        epishelf.download(address, episodes=[0], local_dir=tmp_path, include=["*/aloha-agilex_clean_50.zip"])
    epishelf.download(
        address, episodes=[0], local_dir=tmp_path, include=["t1/*"], exclude=["*randomized*"], dry_run=True
    )
    epishelf.download(address, local_dir=tmp_path, include=["t2/aloha-agilex_clean_50.zip"], dry_run=True)
    assert [(s.backend, s.path) for s in planned] == [
        ("robotwin", "dataset/t1/aloha-agilex_clean_50.zip"),
        ("robotwin", "dataset/t2/aloha-agilex_clean_50.zip"),
    ]


def test_a_file_source_plans_from_its_pinned_sizes(tmp_path, monkeypatch):
    source = families["maniskill"].release("official").source("pickcube-motionplanning")
    _, _, fetched = fake_hub(monkeypatch, {source.path: b"h5" * 5, source.companions[0]: b"{}"})
    plan = epishelf.download("maniskill/official/pickcube-motionplanning", local_dir=tmp_path / "x", dry_run=True)
    assert (plan["files"], plan["bytes"], plan["episodes"]) == (2, 12, "all") and fetched == []


def test_download_files_keeps_its_receipt(tmp_path, monkeypatch):
    from epishelf.acquire import ACQUISITION, download_files

    fake_hub(monkeypatch, {"a.json": b"{}", "b.zip": b"zip"})
    receipt = download_files("org/repo", REVISION, ["a.json", "b.zip"], tmp_path, max_bytes=10)
    assert set(receipt) == {"repo_id", "revision", "files", "coverage", "selected_bytes"}
    assert receipt["selected_bytes"] == 5 and receipt["coverage"] == "partial" and len(receipt["files"]) == 2
    assert json.loads((tmp_path / ACQUISITION).read_text()) == receipt

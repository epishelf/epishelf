"""`mirror`: a whole pinned release or collection into the local mirror, against a fake Hub."""

import json

import pytest
from builders import fake_hub, lerobot_v3

import epishelf
from epishelf import DataError, families
from epishelf.catalog import Release, Source
from epishelf.cli import main

REVISION = "a" * 40


def _upstream(root, prefix=""):
    """{repo path: bytes} of every file under `root`, placed under `prefix` in the repository."""
    return {prefix + str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _release(**sources):
    return Release("test", "lerobot-v3.0", "A synthetic release.", "https://example.org", sources, family="fixture")


def test_a_mirrored_collection_loads_with_no_further_argument(tmp_path, monkeypatch):
    source = families["libero"].release("nvidia").source("goal")
    files = _upstream(lerobot_v3(tmp_path / "upstream", lengths=[3, 2], rate=10), source.prefix)
    files["README.md"] = b"outside the collection"
    _, listed, fetched = fake_hub(monkeypatch, files)
    monkeypatch.setenv("EPISHELF_DATA_ROOT", str(tmp_path / "data"))
    plan = epishelf.mirror("libero/nvidia/goal", max_bytes=1 << 20)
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


def test_a_release_mirrors_its_shared_repository_once(tmp_path, monkeypatch):
    release = _release(
        all=Source("lerobot", "org/repo", REVISION, "", companions=("info.json",)),
        a=Source("lerobot", "org/repo", REVISION, "a", companions=("info.json",)),
    )
    files = {"info.json": b"{}", "a/x.parquet": b"x" * 10, "b/y.parquet": b"y" * 20}
    _, listed, fetched = fake_hub(monkeypatch, files)
    plan = release.mirror(root=tmp_path, max_bytes=1 << 20)
    assert sorted(fetched) == sorted(files) and sorted(listed) == ["", "a"]
    assert [(c["collection"], c["files"], c["bytes"]) for c in plan["collections"]] == [("all", 3, 32), ("a", 2, 12)]
    assert (plan["files"], plan["bytes"]) == (3, 32)
    assert all((tmp_path / "hf/org/repo" / name).read_bytes() == data for name, data in files.items())


def test_file_globs_narrow_a_file_set_and_keep_companions(tmp_path, monkeypatch):
    release = _release(all=Source("robotwin-files", "org/repo", REVISION, "dataset", companions=("README.md",)))
    files = {
        "README.md": b"readme",
        "dataset/t1/aloha-agilex_clean_50.zip": b"1" * 5,
        "dataset/t1/aloha-agilex_randomized_500.zip": b"2" * 50,
        "dataset/t2/aloha-agilex_clean_50.zip": b"3" * 5,
    }
    _, _, fetched = fake_hub(monkeypatch, files)
    plan = release.mirror(root=tmp_path, max_bytes=100, files=["*/aloha-agilex_clean_50.zip"])
    assert sorted(fetched) == [
        "README.md",
        "dataset/t1/aloha-agilex_clean_50.zip",
        "dataset/t2/aloha-agilex_clean_50.zip",
    ]
    assert plan["bytes"] == 16
    with pytest.raises(ValueError, match="No file matches"):
        release.mirror(root=tmp_path, max_bytes=100, files=["*/missing.zip"])
    with pytest.raises(TypeError, match="list of glob"):
        release.mirror(root=tmp_path, max_bytes=100, files="*.zip")


def test_a_single_file_source_mirrors_that_file_and_its_companions(tmp_path, monkeypatch):
    source = families["maniskill"].release("official").source("pickcube-motionplanning")
    files = {source.path: b"h5", source.companions[0]: b"{}", source.path + ".other": b"not this"}
    _, listed, fetched = fake_hub(monkeypatch, files)
    plan = epishelf.mirror("maniskill/official", root=tmp_path, max_bytes=100)
    assert sorted(fetched) == sorted([source.path, *source.companions]) and listed == []
    assert plan["collections"][0]["local"] == str(source.local_path(tmp_path))
    assert source.local_path(tmp_path).read_bytes() == b"h5"


def test_budget_and_dry_run_download_nothing(tmp_path, monkeypatch):
    release = _release(all=Source("lerobot", "org/repo", REVISION, ""))
    _, _, fetched = fake_hub(monkeypatch, {"a": b"x" * 600, "b": b"y" * 600})
    with pytest.raises(DataError, match="needs 1200 more bytes"):
        release.mirror(root=tmp_path, max_bytes=1000)
    plan = release.mirror(root=tmp_path, max_bytes=None, dry_run=True)
    assert (plan["download_files"], plan["download_bytes"], plan["present_bytes"]) == (2, 1200, 0)
    with pytest.raises(ValueError, match="max_bytes is required"):
        release.mirror(root=tmp_path, max_bytes=None)
    assert fetched == [] and not (tmp_path / "hf").exists()


def test_a_rerun_resumes_and_a_resized_file_is_an_error(tmp_path, monkeypatch):
    release = _release(all=Source("lerobot", "org/repo", REVISION, ""))
    _, _, fetched = fake_hub(monkeypatch, {"a": b"x" * 600, "b": b"y" * 600})
    (tmp_path / "hf/org/repo").mkdir(parents=True)
    (tmp_path / "hf/org/repo/a").write_bytes(b"x" * 600)
    plan = release.mirror(root=tmp_path, max_bytes=600)
    assert fetched == ["b"] and (plan["present_bytes"], plan["download_bytes"]) == (600, 600)
    assert release.mirror(root=tmp_path, max_bytes=1)["download_files"] == 0 and fetched == ["b"]
    (tmp_path / "hf/org/repo/b").write_bytes(b"short")
    with pytest.raises(DataError, match=r"hf/org/repo/b exists but is not the pinned 600-byte file"):
        release.mirror(root=tmp_path, max_bytes=1 << 20, dry_run=True)
    assert fetched == ["b"]


def test_a_moved_pin_does_not_pass_a_same_size_file_as_present(tmp_path, monkeypatch):
    fake_hub(monkeypatch, {"a": b"x" * 600})
    _release(all=Source("lerobot", "org/repo", REVISION, "")).mirror(root=tmp_path, max_bytes=600)
    fake_hub(monkeypatch, {"a": b"y" * 600})  # the same path and size at another commit
    moved = _release(all=Source("lerobot", "org/repo", "b" * 40, ""))
    with pytest.raises(DataError, match="mirrored from another revision"):
        moved.mirror(root=tmp_path, max_bytes=600, dry_run=True)


def test_downloads_are_checked_against_the_hub_hash(tmp_path, monkeypatch):
    import huggingface_hub

    release = _release(all=Source("lerobot", "org/repo", REVISION, ""))
    fake_hub(monkeypatch, {"a": b"x" * 6})

    def tampered(repo, name, *, local_dir, **kwargs):
        (local_dir / name).write_bytes(b"z" * 6)
        return str(local_dir / name)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", tampered)
    with pytest.raises(DataError, match="Integrity check failed: a"):
        release.mirror(root=tmp_path, max_bytes=100)
    assert not (tmp_path / "hf/org/repo/a").exists()  # a rerun downloads it again


def test_http_sources_are_refused_before_any_hub_access(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: pytest.fail("no Hub access"))
    url = families["calvin"].release("official").sources["debug/training"].repo
    with pytest.raises(ValueError, match=f"{url} is an HTTP archive.*use prepare"):
        epishelf.mirror("calvin/official", root=tmp_path, max_bytes=1 << 30)
    mixed = _release(hub=Source("lerobot", "org/repo", REVISION, ""), http=Source("calvin", url, None, "x"))
    with pytest.raises(ValueError, match="HTTP archive"):
        mixed.mirror(root=tmp_path, max_bytes=1 << 30)
    with pytest.raises(DataError, match="no implemented reader"):
        epishelf.mirror("libero/official", root=tmp_path, max_bytes=1)
    with pytest.raises(ValueError, match="names a family"):
        epishelf.mirror("libero", max_bytes=1)


def _run(capsys, *argv):
    try:
        main(list(argv))
        code = 0
    except SystemExit as exit:
        code = exit.code
    out = capsys.readouterr()
    return code, out.out, out.err


def test_cli_mirror_needs_a_budget_unless_dry_run(capsys, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("epishelf.cli.mirror", lambda address, **kw: calls.append((address, kw)) or {"ok": True})
    code, _, err = _run(capsys, "mirror", "libero/nvidia/goal")
    assert code == 2 and "--max-bytes is required" in err and calls == []
    code, out, _ = _run(capsys, "mirror", "libero/nvidia", "--dry-run")
    assert code == 0 and json.loads(out) == {"ok": True}
    assert calls[-1] == ("libero/nvidia", {"root": None, "max_bytes": None, "files": None, "dry_run": True})
    argv = ["mirror", "robotwin2/official/all", "--max-bytes", "2GiB", "--root", str(tmp_path)]
    code, _, _ = _run(capsys, *argv, "--file", "*/a.zip", "--file", "*/b.zip")
    assert code == 0 and calls[-1][1] == {
        "root": tmp_path,
        "max_bytes": 2 * 1024**3,
        "files": ["*/a.zip", "*/b.zip"],
        "dry_run": False,
    }


def test_fetch_keeps_its_receipt(tmp_path, monkeypatch):
    from epishelf.acquire import ACQUISITION, download_files

    fake_hub(monkeypatch, {"a.json": b"{}", "b.zip": b"zip"})
    receipt = download_files("org/repo", REVISION, ["a.json", "b.zip"], tmp_path, max_bytes=10)
    assert set(receipt) == {"repo_id", "revision", "files", "coverage", "selected_bytes"}
    assert receipt["selected_bytes"] == 5 and receipt["coverage"] == "partial" and len(receipt["files"]) == 2
    assert json.loads((tmp_path / ACQUISITION).read_text()) == receipt

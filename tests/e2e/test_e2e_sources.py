"""End to end on real, pinned Hub data: download a few episodes of each kind of source, read them back through the
CLI and the API, convert, and reopen offline. Run with `make e2e` (pytest tests/e2e --e2e). Downloads a few hundred MB
into $EPISHELF_E2E_DIR (default artifacts/e2e), reused by later runs, which then also check offline reuse."""

import json
import os
from pathlib import Path

import pytest

import epishelf
from epishelf import RobotDataset, release
from epishelf.cli import main

pytestmark = pytest.mark.e2e
ROOT = Path(os.environ.get("EPISHELF_E2E_DIR", Path(__file__).resolve().parents[2] / "artifacts/e2e"))
MiB = 1024**2


def _download(address, local_dir, *, archive=None, **options):
    """The prepared path of `epishelf.download` with `local_dir` (`archive`: a file set's one archive)."""
    plan = epishelf.download(address, local_dir=local_dir, include=None if archive is None else [archive], **options)
    return Path(plan["collections"][0]["local"])


def _prepare(address, name, **options):
    path = _download(address, ROOT / name, **options)
    marker = json.loads((ROOT / name / "epishelf-prepared.json").read_text())
    assert marker["address"] == address and marker["request"]["episodes"] == options["episodes"]
    return path


def _check(path, capsys):
    try:
        main(["check", str(path), "--json"])
        code = 0
    except SystemExit as exit:
        code = exit.code
    return code, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    "address, name, budget",
    [
        ("libero/ipec-no-noops/spatial", "ipec", 128 * MiB),  # LeRobot v2.1, whole repository
        ("pusht/lerobot/all", "pusht", 128 * MiB),  # LeRobot v3.0
        ("robodojo/official-joint-v21/all", "robodojo", 256 * MiB),  # a folder of a repository
    ],
)
def test_lerobot_releases_prepare_within_budget_and_read(address, name, budget, capsys):
    path = _prepare(address, name, episodes=[0], max_bytes=budget)
    selection = json.loads((path / "epishelf-selection.json").read_text())
    assert 0 < selection["download_bytes"] <= budget
    code, report = _check(path, capsys)
    assert code == 0 and report["evidence"] == "sampled"
    dataset = epishelf.load(address, path=path)
    assert dataset.spec["address"] == address and dataset[0].id == "0"


def test_robotwin_archive_is_range_read_and_keeps_the_mirror_ids(capsys):
    file = "dump_bin_bigbin/aloha-agilex_clean_50"  # the directory its archive unpacks to
    path = _prepare("robotwin2/official/all", "robotwin", episodes=[0], archive=file, max_bytes=256 * MiB)
    assert _check(path, capsys)[0] == 0
    (key,) = release("robotwin2/official").select(path=path)["all"].keys
    assert key.episode == f"{file}::aloha-agilex_clean_50/0"
    assert RobotDataset.open(path).spec["source"]["path"] == f"dataset/{file}"


def test_annotations_read_and_media_is_a_separate_step(capsys):
    path = _prepare("cortex/official/agibot/val", "cortex", episodes=[0])
    code, report = _check(path, capsys)
    streams = report["results"][0]["streams"]
    assert streams["annotation.subgoals"]["status"] == "annotation_pass"
    assert code == 1 and "media_root" in streams["observation.images.head"]["error"]  # no media without include_media


def test_hdf5_with_its_companion_file_reads_with_its_profile(capsys):
    path = _prepare("maniskill/official/pickcube-motionplanning", "maniskill", episodes=[0], max_bytes=128 * MiB)
    assert _check(path, capsys)[0] == 0
    actions = RobotDataset.open(path)[0]["actions"]
    assert actions.spec.semantics["profile"] == "maniskill/pickcube-motionplanning@1"


def test_conversion_records_its_catalog_source(tmp_path, capsys):
    path = _prepare("libero/ipec-no-noops/spatial", "ipec", episodes=[0], max_bytes=128 * MiB)
    main(["convert", str(path), str(tmp_path / "brcd"), "--encoding", "copy", "--quiet"])
    capsys.readouterr()
    converted = RobotDataset.open(tmp_path / "brcd")
    assert converted.spec["derived_from"]["address"] == "libero/ipec-no-noops/spatial"
    assert _check(tmp_path / "brcd", capsys)[0] == 0


def test_prepared_selections_reopen_offline(monkeypatch):
    path = _prepare("pusht/lerobot/all", "pusht", episodes=[0], max_bytes=128 * MiB)
    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: pytest.fail("reuse must not reach the Hub"))
    assert _download("pusht/lerobot/all", ROOT / "pusht", episodes=[0], max_bytes=128 * MiB) == path


def test_counts_read_pinned_metadata():
    counts = release("libero/nvidia").counts("goal")["goal"]
    assert counts["episodes"] == 428 and counts["frames"] > 0

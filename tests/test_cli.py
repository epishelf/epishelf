import json

import pytest

from epishelf import Episode, RobotDataset, Stream, StreamSpec, families
from epishelf.cli import main, parse_bytes, parse_episodes


def _run(capsys, *argv):
    try:
        main(list(argv))
        code = 0
    except SystemExit as exit:
        code = exit.code
    out = capsys.readouterr()
    return code, out.out, out.err


def test_list_and_show_are_offline(monkeypatch, capsys):
    monkeypatch.setattr(RobotDataset, "open", lambda *a, **kw: pytest.fail("No data read"))
    code, out, _ = _run(capsys, "list", "--all")  # without --all the table stops at 25 rows
    assert code == 0 and out.splitlines()[0].split()[:2] == ["family", "kind"]
    assert len(out.splitlines()) == len(families) + 1
    assert "maintained" in out.splitlines()[0].split()
    code, out, _ = _run(capsys, "list", "libero", "--json")
    assert {row["release"] for row in json.loads(out)} == set(families["libero"].releases)
    assert [row["release"] for row in json.loads(out) if row["maintained"]] == ["ipec-no-noops"]
    code, out, _ = _run(capsys, "list", "--maintained", "--json")
    rows = {row["family"]: row["maintained"] for row in json.loads(out)}
    assert len(rows) == 15 and sum(rows.values()) == 15 and "vla-arena" not in rows
    code, out, _ = _run(capsys, "list", "droid", "--maintained")
    assert [line.split()[0] for line in out.splitlines()[1:]] == ["molmoact2"]
    code, out, _ = _run(capsys, "list", "--format", "lerobot-v2.1", "--maintained", "--json")
    assert {row["release"] for row in json.loads(out)} == {
        "libero/ipec-no-noops",
        "libero-plus/official",
        "robodojo/official-joint-v21",
    }
    code, _, err = _run(capsys, "list", "droid/molmoact2", "--maintained")
    assert code == 2 and "not collections" in err
    code, out, _ = _run(capsys, "list", "robotwin2/starvla-all/clean")
    assert out.splitlines()[-1] == "... 25 more (--all)"
    code, out, _ = _run(capsys, "list", "--format", "lerobot-v2.0", "--json")
    assert {row["release"] for row in json.loads(out)} == {
        r.address for f in families.values() for r in f.releases.values() if r.format == "lerobot-v2.0"
    }
    code, out, _ = _run(capsys, "show", "libero/ipec-no-noops")
    details = json.loads(out)
    assert details["collections"][0]["repo"] == "IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot"
    assert details["reported_results"][0]["id"] == "starvla-libero-4in1"
    assert details["maintained"] == ["fine-tuning"]
    code, out, _ = _run(capsys, "show", "libero/nvidia/goal", "--root", "/nowhere")
    assert json.loads(out)["local"] == "/nowhere/hf/nvidia/LIBERO_LeRobot_v3/libero_goal"


def test_unknown_names_suggest_and_exit_2(capsys):
    code, _, err = _run(capsys, "show", "libero/nvidia-v3")
    assert code == 2 and "did you mean 'nvidia'" in err


def test_prepare_passes_the_selection(monkeypatch, capsys, tmp_path):
    calls = []
    monkeypatch.setattr(
        "epishelf.cli.prepare", lambda address, destination, **kw: calls.append((address, kw)) or "out"
    )
    code, out, _ = _run(
        capsys, "prepare", "libero/nvidia/goal", str(tmp_path), "--episodes", "0:3,7", "--max-bytes", "1MiB"
    )
    assert code == 0 and out.strip() == "out"
    assert calls[0][0] == "libero/nvidia/goal"
    assert calls[0][1]["episodes"] == [0, 1, 2, 7] and calls[0][1]["max_bytes"] == 1024**2


def _dataset(read):
    stream = Stream(StreamSpec("x", "source", "float32", ()), 2, read)
    return RobotDataset([Episode("e", {"x": stream})], spec={"path": "fixture", "backend": "memory"})


@pytest.mark.parametrize(
    "dataset,code",
    [
        (_dataset(lambda i: 1.0), 0),
        (_dataset(lambda i: 1 / 0), 1),
        (RobotDataset([], spec={"path": "empty", "backend": "memory"}), 3),
    ],
)
def test_check_exit_codes(monkeypatch, capsys, dataset, code):
    monkeypatch.setattr("epishelf.cli.load", lambda address, **kw: dataset)
    assert _run(capsys, "check", "libero/nvidia/goal")[0] == code


def test_check_refuses_a_backend_for_an_address(capsys):
    code, _, err = _run(capsys, "check", "libero/nvidia/goal", "--backend", "hdf5")
    assert code == 2 and "--backend is for local paths" in err


def test_sizes_and_episode_lists_parse():
    assert parse_bytes("512MiB") == 512 * 1024**2 and parse_bytes("2GB") == 2 * 1000**3 and parse_bytes("7") == 7
    assert parse_episodes("0:3,10") == [0, 1, 2, 10]
    for bad in ("x", "1:", "-1"):
        with pytest.raises(Exception):
            parse_episodes(bad)

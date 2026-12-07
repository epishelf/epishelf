"""Sampled real-data checks behind the reports that the catalog's evidence cites, one per report:

    uv run python scripts/checks/samples.py <check> [<check> ...]

Checks read local mirrors under $EPISHELF_DATA_ROOT and earlier preparations under artifacts/ (prepared by the
checks themselves, in the order listed: calvin before semantics, pusht/beta/galaxea before profiles). Each writes
reports/<report>.json and fails when a stream fails to read.
"""

import argparse
import hashlib
import json
import multiprocessing
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from common import header, prepared

from epishelf import Alignment, RobotDataset, collate_samples, load, release
from epishelf.dataset import SELECTION
from epishelf.semantics import CALVIN_OFFICIAL, check_calvin_action_pair
from epishelf.validation import smoke

PROJECT = Path(__file__).resolve().parents[2]
ARTIFACTS = PROJECT / "artifacts"
MiB = 1024**2
ROBOTWIN = release("robotwin2/official")
DUMP_BIN = "dump_bin_bigbin/aloha-agilex_clean_50"
SELECTED = (  # cataloged collections read from their local mirrors
    "libero/nvidia/spatial",
    "robocasa/davian-h50/all",
    "robocasa365/ember/target-atomic",
    "behavior/official-2026/all",
)


def _failures(report):
    return [
        (r.get("episode_id"), key)
        for r in report["results"]
        for key, s in r.get("streams", {}).items()
        if s["status"] == "failed"
    ] + [r["error"] for r in report["results"] if "error" in r]


def _checked(dataset, episodes=(0,)):
    report = smoke(dataset, episode_indices=list(episodes))
    assert not _failures(report), _failures(report)
    return report


def _robotwin_config(file):
    """One unpacked task/config directory of the RoboTwin mirror."""
    return ROBOTWIN.source("all").local_path() / file


def calvin():
    """reports/calvin-complete-recording.json: one complete official CALVIN debug recording, not the archive."""
    start = time.perf_counter()
    path = prepared(
        "calvin/official/debug/validation", ARTIFACTS / "calvin-debug-validation", episodes=[0], max_bytes=768 * MiB
    )
    dataset = RobotDataset.open(path)
    report = _checked(dataset)
    report["preparation"] = json.loads((path / SELECTION).read_text())
    report["elapsed_seconds"] = time.perf_counter() - start
    view = dataset.view(anchor="rel_actions", offsets={"rel_actions": list(range(8)), "rgb_static": [-1, 0]})
    samples = view.__getitems__([0, len(view) // 2, len(view) - 1])
    assert all(len(s.values["rel_actions"]) == 8 for s in samples)
    report["training_window_checks"] = len(samples)
    return "calvin-complete-recording", report


def pusht():
    """reports/pusht-prepared.json: a bounded pinned Push-T preparation, read offline."""
    path = prepared("pusht/lerobot/all", ARTIFACTS / "pusht-prepared", episodes=[0], max_bytes=64 * MiB)
    return "pusht-prepared", _checked(RobotDataset.open(path))


def beta():
    """reports/cortex-beta-prepared.json: Cortex AgiBot labels with three cameras by the official sorted-ID mapping."""
    path = prepared(
        "cortex/official/agibot/train",
        ARTIFACTS / "cortex-beta-prepared",
        episodes=[0],
        include_media=True,
        max_bytes=384 * MiB,
        max_source_read_bytes=512 * MiB,
    )
    return "cortex-beta-prepared", _checked(RobotDataset.open(path))


def galaxea():
    """reports/cortex-galaxea-prepared.json: Cortex Galaxea labels with the exact archive cameras."""
    path = prepared(
        "cortex/official/galaxea/train",
        ARTIFACTS / "cortex-galaxea-prepared",
        episodes=[0],
        include_media=True,
        max_bytes=128 * MiB,
        max_source_read_bytes=8 * 1024**3,
    )
    return "cortex-galaxea-prepared", _checked(RobotDataset.open(path))


def lifecycle():
    """reports/preparation-lifecycle.json: pinned annotation preparation, offline reuse, local file collections."""
    destination = ARTIFACTS / "cortex-prepared-agibot-val"
    address = "cortex/official/agibot/val"
    entry = prepared(address, destination, episodes=[0], max_bytes=128 * MiB)
    with patch("huggingface_hub.HfApi", side_effect=AssertionError("Offline reopen accessed network")):
        assert prepared(address, destination, episodes=[0], max_bytes=128 * MiB) == entry
        dataset = load(address, path=destination)
        assert len(dataset) == 1 and len(dataset[0]["annotation.subgoals"]) > 0
    reports = {
        "cortex": {
            "annotation_only": True,
            "offline_reuse": True,
            "episode_id": dataset[0].id,
            "preparation": json.loads((destination / "epishelf-prepared.json").read_text()),
        }
    }
    for address, files in (
        ("robotwin2/official/all", ["adjust_bottle/aloha-agilex_clean_50", DUMP_BIN]),
        ("robocerebra/official/all", ["coffee_table/case1/demo.hdf5", "kitchen_table/case1/demo.hdf5"]),
    ):
        dataset = load(address, include=files)
        reports[address] = _checked(dataset, [0, dataset.reader.counts[1]])
    return "preparation-lifecycle", reports


def robotwin():
    """reports/robotwin-task-selectors.json: two native task/config directories read, selection equal to reads."""
    reports = {}
    for task in ("adjust_bottle", "dump_bin_bigbin"):
        file = f"{task}/aloha-agilex_clean_50"
        dataset = RobotDataset.open(_robotwin_config(file), backend="robotwin", episodes=[0])
        report = _checked(dataset)
        episode = dataset[0]
        key = next(k for k, stream in episode.streams.items() if stream.spec.kind == "action")
        view = dataset.view(anchor=key, offsets={key: [0]})
        selections = view.select_many([len(view) - 1, 0, 0])
        for sample, selection in zip(view.read_many(selections), selections):
            np.testing.assert_array_equal(sample.values[key][0], episode[key][selection.anchor])
        report["selection_read_equality"] = True
        reports[file] = report
    return "robotwin-task-selectors", reports


def semantics():
    """reports/semantic-time-preparation.json: CALVIN action derivation, a LIBERO physical-time view, a prepared
    RoboTwin selection against its directory, and Cortex BEHAVIOR media preparation."""
    result = {}
    dataset = RobotDataset.open(ARTIFACTS / "calvin-debug-validation", profile=CALVIN_OFFICIAL)
    episode = dataset[0]
    start, stop = episode.metadata["source_bounds_inclusive"]
    checks = []
    for frame in range(start, stop + 1):
        with np.load(Path(episode.metadata["source_root"]) / f"episode_{frame:07d}.npz", allow_pickle=False) as raw:
            checks.append(check_calvin_action_pair(raw["actions"], raw["rel_actions"], raw["robot_obs"]))
    result["calvin_actions"] = {
        "source_frames": len(checks),
        "max_error": max(x["max_error"] for x in checks),
        "clipped_dimensions": sum(x["clipped_dimensions"] for x in checks),
        "profile": episode["actions"].spec.semantics,
    }
    dataset = load("libero/nvidia/spatial", episodes=[0])
    view = dataset.time_view(
        anchor="action",
        offsets_ns={"action": [0], "observation.images.image": [0]},
        alignment={"observation.images.image": Alignment("exact")},
    )
    episode = dataset[0]
    for i in (0, len(view) // 2, len(view) - 1):
        sample = view[i]
        np.testing.assert_array_equal(sample.values["action"][0], episode["action"][sample.anchor])
        np.testing.assert_array_equal(
            sample.values["observation.images.image"][0], episode["observation.images.image"][sample.anchor]
        )
    result["libero_time_view"] = {
        "anchors": len(view),
        "checked": 3,
        "clock": "episode/time",
        "timestamp_provenance": episode["action"].time_index.provenance,
    }
    path = prepared(
        f"{ROBOTWIN.address}/all", ARTIFACTS / "robotwin-selected", episodes=[0], archive=DUMP_BIN, max_bytes=128 * MiB
    )
    selected = RobotDataset.open(path)
    native = RobotDataset.open(_robotwin_config(DUMP_BIN), backend="robotwin", episodes=[0])
    assert selected[0].id == native[0].id
    for key in selected[0].streams:
        for i in (0, len(selected[0][key]) - 1):
            np.testing.assert_array_equal(selected[0][key][i], native[0][key][i])
    result["robotwin_prepared"] = _checked(selected)
    path = prepared(
        "cortex/official/behavior/train",
        ARTIFACTS / "cortex-behavior-prepared",
        episodes=[0],
        include_media=True,
        max_bytes=128 * MiB,
    )
    result["cortex_behavior_prepared"] = _checked(RobotDataset.open(path))
    return "semantic-time-preparation", result


def profiles():
    """reports/profile-regression.json: ManiSkill's pinned profile and batch alignment, selected LeRobot sources
    with a physical-time batch, and earlier preparations reopened."""
    result = {}
    dataset = load(
        "maniskill/official/pickcube-motionplanning",
        path=ARTIFACTS / "maniskill-sample/demos/PickCube-v1/motionplanning/trajectory.h5",
        episodes=[0],
    )
    episode = dataset[0]
    view = dataset.view(
        anchor="actions", offsets={"actions": [0, 1], "env_states/actors/cube": [0, 1, 2], "success": [0, 1]}
    )
    indices = [0, len(view) // 2, len(view) - 1, 0]
    for sample, index in zip(view.__getitems__(indices), indices):
        for key in sample.values:
            np.testing.assert_array_equal(sample.values[key], view[index].values[key])
    result["maniskill"] = _checked(dataset)
    result["maniskill"]["batch_alignment"] = {
        "checked": indices,
        "terminal_state_index": len(episode["actions"]),
        "profile": episode["actions"].spec.semantics,
    }
    for address in SELECTED:
        dataset = load(address, episodes=[0])
        episode = dataset[0]
        result[address] = _checked(dataset)
        result[address]["field_inventory"] = episode.metadata["field_inventory"]
        result[address]["task_catalog_size"] = len(episode.metadata["task_catalog"])
        if address == "libero/nvidia/spatial":
            timed = dataset.time_view(anchor="action", offsets_ns={"action": [0], "observation.images.image": [0]})
            selected = [len(timed) - 1, 0, 3, 0]
            for sample, i in zip(timed.__getitems__(selected), selected):
                assert sample.source_indices == timed[i].source_indices
                for key in sample.values:
                    np.testing.assert_array_equal(sample.values[key], timed[i].values[key])
            result[address]["time_batch_equality"] = selected
    for name in ("pusht-prepared", "cortex-beta-prepared", "cortex-galaxea-prepared", "cortex-behavior-prepared"):
        result[name] = _checked(RobotDataset.open(ARTIFACTS / name))
    return "profile-regression", result


def _fingerprint(sample):
    digest = hashlib.sha256()
    for key in sorted(sample.values):
        for value in sample.values[key]:
            digest.update(np.asarray(value).tobytes())
        digest.update(sample.masks[key].tobytes())
    return sample.episode_id, sample.anchor, digest.hexdigest()


def _worker(payload):
    view, indices = payload
    return [_fingerprint(sample) for sample in view.__getitems__(indices)]


def batches():
    """reports/batch-equivalence.json: scalar, batched and spawned-worker reads give the same samples."""
    reports = []
    for address in (*SELECTED, "pusht/lerobot/all"):
        start = time.perf_counter()
        dataset = load(address, episodes=[0, 1])
        episode = dataset[0]
        action = next(k for k, s in episode.streams.items() if s.spec.kind == "action")
        cameras = [k for k, s in episode.streams.items() if s.spec.kind == "image"][:2]
        offsets = {action: list(range(8)), **{key: [-1, 0] for key in cameras}}
        view = dataset.view(anchor=action, offsets=offsets)
        indices = np.random.default_rng(0).integers(0, len(view), size=16).tolist()
        expected = [_fingerprint(view[i]) for i in indices]
        latency, actual = [], []
        for step in range(0, len(indices), 4):
            before = time.perf_counter()
            samples = view.__getitems__(indices[step : step + 4])
            assert collate_samples(samples)["values"][action].shape[:2] == (4, 8)
            latency.append(time.perf_counter() - before)
            actual.extend(map(_fingerprint, samples))
        assert actual == expected
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
            outputs = list(pool.map(_worker, [(view, indices[:8]), (view, indices[8:])]))
        assert outputs[0] + outputs[1] == expected
        reports.append(
            {
                "address": address,
                "scalar_batch_worker_equal": True,
                "samples": 16,
                "batch_size": 4,
                "offsets": offsets,
                "worker_processes": 2,
                "single_process_samples_per_s": 16 / sum(latency),
                "batch_p95_ms": float(np.percentile(latency, 95) * 1000),
                "elapsed_seconds": time.perf_counter() - start,
            }
        )
    return "batch-equivalence", {
        "results": reports,
        "cache": "warm after scalar reads; not cold-disk evidence",
        "peak_parent_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }


CHECKS = {f.__name__: f for f in (calvin, pusht, beta, galaxea, lifecycle, robotwin, semantics, profiles, batches)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", nargs="+", choices=tuple(CHECKS))
    for name in parser.parse_args().check:
        report, result = CHECKS[name]()
        (PROJECT / "reports" / f"{report}.json").write_text(
            json.dumps({**header(__file__), **result}, indent=2, default=str) + "\n"
        )
        print(name, "passed", flush=True)


if __name__ == "__main__":
    main()

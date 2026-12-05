"""Bounded checks of pinned real-world releases and LIBERO-Plus."""

import argparse
import json
import sys
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from common import prepared

import epishelf
from epishelf import RobotDataset, load
from epishelf.validation import smoke

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from performance import Budgets, benchmark  # noqa: E402


def check(name, dataset):
    evidence = smoke(dataset, episode_indices=[0])
    failures = [
        key
        for result in evidence["results"]
        for key, value in result.get("streams", {}).items()
        if value["status"] == "failed"
    ]
    assert not failures and all("error" not in r for r in evidence["results"]), evidence
    episode, reader = dataset[0], dataset.reader
    row, info = reader.rows[0], reader.info
    args = (
        {"chunk_index": row["data/chunk_index"], "file_index": row["data/file_index"]}
        if reader.v3
        else {
            "episode_chunk": row["episode_index"] // info["chunks_size"],
            "episode_index": row["episode_index"],
        }
    )
    data_path = reader.root / info["data_path"].format(**args)
    table = pq.ParquetFile(data_path).read(use_threads=False)
    offset = int(row["dataset_from_index"] - table["index"][0].as_py()) if reader.v3 else 0
    expected = table.slice(offset, 1).to_pylist()[0]
    comparisons = []
    for key, feature in info["features"].items():
        if feature["dtype"] == "video":
            continue
        actual = episode[key][0]
        if feature["dtype"] == "language":
            assert actual == expected[key]
        else:
            np.testing.assert_array_equal(actual, np.asarray(expected[key], dtype=feature["dtype"]))
        comparisons.append(key)
    cameras = [key for key, stream in episode.streams.items() if stream.spec.kind == "image"]
    native_depth = [
        key for key, stream in episode.streams.items() if stream.spec.kind == "depth" and stream.spec.dtype == "uint16"
    ]
    for key in native_depth:
        with av.open(str(reader._path(row, key))) as video:
            first = next(video.decode(video=0)).to_ndarray()
        np.testing.assert_array_equal(episode[key][0][..., 0], first)
        comparisons.append(key)
    records = {key: False for key in ("annotation.instructions", "annotation.keyframes") if key in episode.streams}
    view = dataset.view(
        anchor="action",
        offsets={"action": [0, 1, 2], **{key: [0] for key in cameras}},
        records=records,
    )
    order = [7, 0, 3, 7]
    for actual, i in zip(view.__getitems__(order), order):
        expected_sample = view[i]
        assert actual.source_indices == expected_sample.source_indices
        assert actual.records == expected_sample.records
        for key in actual.values:
            for left, right in zip(actual.values[key], expected_sample.values[key]):
                np.testing.assert_array_equal(left, right)
    paths = {data_path} | {reader._path(row, key) for key in cameras + native_depth}
    evidence["independent_value_checks"] = comparisons
    evidence["batch_order_duplicates_and_records"] = order
    evidence["performance"] = benchmark(
        view,
        list(range(0, 48, 4)),
        batch_size=4,
        repeats=3,
        budgets=Budgets(
            min_samples_per_s=1,
            max_batch_wait_p95_ms=4000,
            max_peak_rss_bytes=2 * 1024**3,
            max_resident_disk_bytes=4 * 1024**3,
            max_preparation_disk_bytes=2 * 1024**3,
            max_read_bytes_per_sample=128 * 1024**2,
        ),
        cache_state="uncontrolled; source reads above have warmed caches",
        resident_paths=paths,
    )
    evidence["performance"]["selected_streams"] = list(view.offsets)
    print(name, "all streams and batch equality checked", flush=True)
    return evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="Read-only canonical dataset root")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    result = {}
    for split in ("train", "smoke", "validation"):
        address = f"abc130k/lerobot/{split}"
        result[address] = check(address, load(address, root=args.root, episodes=[0]))
    for address in ("droid/cadene-1.0.0/all", "libero-plus/official/all", "libero-plus/lerobot/all"):
        path = prepared(address, project / "artifacts/real-expansion" / address, episodes=[0], max_bytes=768 * 1024**2)
        result[address] = check(address, RobotDataset.open(path))
    release = epishelf.release("agibot/official-2026")
    collection = "RichInteraction/CommercialSpaces/task_4439/458713_458713"
    path = prepared(
        f"{release.address}/{collection}",
        project / "artifacts/agibot2026-real",
        episodes=[0],
        root=args.root,
        max_bytes=512 * 1024**2,
        max_source_read_bytes=512 * 1024**2,
    )
    address = f"{release.address}/{collection}"
    result[address] = check(address, RobotDataset.open(path))
    opened = release.select([collection], path=path)
    assert len(opened["RichInteraction"]) == 1
    result[address]["nested_collection"] = opened.table().to_pylist()
    result[address]["source_document"] = release.source_document
    report = project / "reports/real-and-plus-sources.json"
    report.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()

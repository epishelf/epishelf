"""Decode every packet of nvidia's pinned LIBERO LeRobot v3 videos; locate undecodable ones by episode and step.

    uv run python scripts/checks/libero_video.py --destination artifacts/libero-video \
        --report reports/libero-nvidia-video-scan.json spatial object goal 10

Every video file of each suite at the pinned revision (about 30-210 MB each), including any that no episode refers to,
is downloaded, scanned and deleted; episodes come from all of the suite's episode-metadata shards. Demuxing reads every
packet with PyAV; each keyframe group is then decoded with a fresh single-threaded libdav1d decoder, so an error
names its own packet rather than a later one. A packet that fails is mapped to the episode whose time range holds it
and, for episodes the catalog excludes, the same steps are read through Epishelf's reader (TensorCodec).
"""

import argparse
import json
import platform
import shutil
import time
from importlib.metadata import version
from pathlib import Path

import av
import pyarrow.parquet as pq
from common import prepared
from huggingface_hub import hf_hub_download, list_repo_files

from epishelf import RobotDataset, release
from epishelf.core import DataError

RELEASE = release("libero/nvidia")


def _scan(path):
    container = av.open(str(path))
    stream = container.streams.video[0]
    base, extradata, codec = stream.time_base, stream.codec_context.extradata, stream.codec_context.name
    packets = [(p.pts, bytes(p), p.is_keyframe) for p in container.demux(stream) if p.pts is not None]
    container.close()
    bad, frames = [], 0
    for start, (_, _, key) in enumerate(packets):
        if not key:
            continue
        stop = start + 1
        while stop < len(packets) and not packets[stop][2]:
            stop += 1
        decoder = av.codec.CodecContext.create("libdav1d", "r")
        decoder.extradata, decoder.thread_count = extradata, 1
        for pts, data, _ in packets[start:stop]:
            packet = av.Packet(data)
            packet.pts = packet.dts = pts
            packet.time_base = base
            try:
                frames += len(decoder.decode(packet))
            except av.error.InvalidDataError as exc:
                bad.append({"pts_s": float(pts * base), "packet_bytes": len(data), "error": str(exc)})
        frames += len(decoder.decode(None))
    return {"codec": codec, "packets": len(packets), "frames": frames, "bad": bad}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suites", nargs="+", choices=("spatial", "object", "goal", "90", "10"))
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    report = {
        "check": "every packet of the selected suites' videos decoded with libdav1d, keyframe group by group",
        "software": {
            name: version(name) for name in ("epishelf", "av", "tensorcodec", "mediaref", "pyarrow", "numpy")
        },
        "python": platform.python_version(),
        "files": [],
        "undecodable": [],
    }
    for suite in args.suites:
        source = RELEASE.source(suite)
        report.setdefault("source", {"repo": source.repo, "revision": source.revision})

        def fetch(name, source=source):
            return Path(
                hf_hub_download(
                    source.repo,
                    source.prefix + name,
                    repo_type="dataset",
                    revision=source.revision,
                    local_dir=args.destination,
                )
            )

        listing = [
            name.removeprefix(source.prefix)
            for name in list_repo_files(source.repo, repo_type="dataset", revision=source.revision)
            if name.startswith(source.prefix)
        ]
        shards = sorted(n for n in listing if n.startswith("meta/episodes/") and n.endswith(".parquet"))
        episodes = [row for shard in shards for row in pq.read_table(fetch(shard)).to_pylist()]
        excluded = {str(episode) for episode, _ in source.exclusions}
        for name in sorted(n for n in listing if n.startswith("videos/") and n.endswith(".mp4")):
            camera = name.split("/")[1].removeprefix("observation.images.")
            key = f"videos/observation.images.{camera}/"
            chunk, file = (int(part.split("-")[1].removesuffix(".mp4")) for part in name.split("/")[2:4])
            path = fetch(name)
            result = _scan(path)
            owners = [r for r in episodes if (r[key + "chunk_index"], r[key + "file_index"]) == (chunk, file)]
            report["files"].append(
                {
                    "suite": suite,
                    "file": source.prefix + name,
                    "episodes": len(owners),  # episodes whose frames it holds; 0: no episode refers to it
                    "episode_frames": sum(int(r["length"]) for r in owners),
                    **{k: v for k, v in result.items() if k != "bad"},
                }
            )
            for bad in result["bad"]:
                if not any(r[key + "from_timestamp"] - 1e-6 <= bad["pts_s"] < r[key + "to_timestamp"] for r in owners):
                    report["undecodable"].append(
                        {"suite": suite, "camera": camera, "file": source.prefix + name, **bad}
                    )
                for row in owners:
                    if row[key + "from_timestamp"] - 1e-6 <= bad["pts_s"] < row[key + "to_timestamp"]:
                        step = round((bad["pts_s"] - row[key + "from_timestamp"]) * 20)
                        entry = {"suite": suite, "camera": camera, "file": source.prefix + name, **bad}
                        entry.update(episode=row["episode_index"], step=step, length=row["length"])
                        entry["declared_exclusion"] = str(row["episode_index"]) in excluded
                        report["undecodable"].append(entry)
            path.unlink()
        for entry in [e for e in report["undecodable"] if e["suite"] == suite and "episode" in e]:
            # The same episode through Epishelf's reader: a bounded preparation of just that episode.
            target = args.destination / f"prepared-{suite}-{entry['episode']}"
            root = prepared(f"{RELEASE.address}/{suite}", target, episodes=[entry["episode"]], max_bytes=1 << 30)
            stream = RobotDataset.open(root)[0][f"observation.images.{entry['camera']}"]
            failures = []
            for step in range(len(stream)):
                try:
                    stream[step]
                except DataError as exc:
                    failures.append({"step": step, "error": str(exc).replace(str(target.absolute()), "<DESTINATION>")})
            entry["epishelf_read"] = {"steps": len(stream), "failed": failures}
            shutil.rmtree(target)
    report["seconds"] = round(time.perf_counter() - started, 1)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["undecodable"], indent=2))


if __name__ == "__main__":
    main()

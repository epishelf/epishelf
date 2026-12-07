# /// script
# requires-python = ">=3.11"
# dependencies = ["epishelf", "mcap", "mcap-protobuf-support", "av", "numpy"]
#
# [tool.uv.sources]
# epishelf = { path = "../..", editable = true }
# ///
"""EgoSuite MCAP episodes converted by examples/convert/egosuite.py against the same files read with the mcap library
and PyAV alone.

    uv run scripts/checks/egosuite.py --root DATA_ROOT --collection EgoStandard/mcap
        --collection EgoStandard-body/mcap [--episode UUID ...]

Each collection directory under DATA_ROOT holds local copies of one sub-SKU's files. Without --episode the check
takes, among the first --scan files by uuid of each, one episode under a minute per kind (frame rate, with or without
body poses). They are converted with the documented command at 20 Hz and 364x480 with H.264 (crf 20, a keyframe every
10 frames), and the result, opened with the BRCD reader, is compared with an independent pass over each file: the ticks
and the frame each takes, recomputed with a loop; every converted pose, calibration and flag against the message at
that frame; the converted frames against the frames PyAV decodes and resizes itself (PSNR, the encoding being lossy).
What the files say about the streams the family page describes is measured on the way, and whether asking for every
topic at a frame selects other frames than asking for the head camera, the head, both hands and the hand flag only.
"""

import argparse
import json
import resource
import shutil
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import av
import numpy as np
from common import PROJECT, header
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory

from epishelf import RobotDataset
from epishelf.convert import RECEIPT

CONVERT = PROJECT / "examples/convert/egosuite.py"
VIDEO = "/sensor/camera/head_left/video"
RATE, SIZE, ENCODING = 20, (364, 480), "mp4/h264:crf=20:gop=10"
BAD = "/annotation/bad_frame/pose/hand"


def independent(path):
    """Every message of the file but the right camera's video, decoded with mcap and mcap-protobuf-support only."""
    topics, equal_times = {}, True
    with path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, channel, message, decoded in reader.iter_decoded_messages():
            if channel.topic == "/sensor/camera/head_right/video":
                continue
            equal_times &= message.log_time == message.publish_time
            if hasattr(decoded, "header"):
                equal_times &= decoded.header.ts == message.log_time
            topics.setdefault(channel.topic, {})[message.log_time] = decoded
    return topics, bool(equal_times)


def pose(message):
    return np.array([(t.pos.x, t.pos.y, t.pos.z, t.quat.w, t.quat.x, t.quat.y, t.quat.z) for t in message.transforms])


def matrices(poses):
    """(n, 7) x, y, z, qw, qx, qy, qz -> (n, 4, 4)."""
    w, x, y, z = poses[:, 3], poses[:, 4], poses[:, 5], poses[:, 6]
    out = np.tile(np.eye(4), (len(poses), 1, 1))
    out[:, :3, :3] = np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )
    out[:, :3, 3] = poses[:, :3]
    return out


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else round(float(10 * np.log10(255**2 / mse)), 2)


def check_episode(converted, e, path):
    episode = converted[e]
    raw, equal_times = independent(path)
    per_frame = [t for t in raw if t not in ("/session/metadata", "/annotation/semantic_segments")]
    frame_times = sorted(raw[VIDEO])
    candidates = [t for t in frame_times if all(t in raw[topic] for topic in per_frame)]
    ticks, chosen, tick = [], [], candidates[0]
    while tick <= candidates[-1]:  # the profile, by a loop: the latest candidate at or before each tick
        ticks.append(tick)
        chosen.append(max(c for c in candidates if c <= tick))
        tick += int(1e9 / RATE)
    n = len(ticks)
    out = {"id": episode.id, "bytes": path.stat().st_size, "source_frames": len(frame_times), "ticks": n}
    out["log_time_equals_publish_time_and_header_ts"] = equal_times
    out["frames_with_every_topic"] = len(candidates)
    out["converted_length_equals_ticks"] = len(episode["pose.headcam"]) == n
    source_time = np.asarray(episode["resampling.source_time_ns"].read_many(range(n)))
    out["source_frames_equal_independent_selection"] = bool(np.array_equal(source_time, chosen))
    values = {}
    for topic in sorted(t for t in per_frame if t.startswith("/pose/")):
        mine = np.asarray(episode[topic.strip("/").replace("/", ".")].read_many(range(n)))
        theirs = np.stack([pose(raw[topic][t]) for t in chosen])
        values[topic] = bool(np.array_equal(mine.reshape(theirs.shape), theirs))
    topic = "/sensor/camera/head_left/intrinsic"
    mine = np.asarray(episode["sensor.camera.head_left.intrinsic"].read_many(range(n)))
    values[topic] = bool(np.array_equal(mine, np.array([raw[topic][t].K for t in chosen]).reshape(-1, 3, 3)))
    topic = "/sensor/camera/head_left/extrinsic"
    theirs = np.array(
        [
            (x.translation.x, x.translation.y, x.translation.z, x.rotation.w, x.rotation.x, x.rotation.y, x.rotation.z)
            for x in (raw[topic][t].transforms[0] for t in chosen)
        ]
    )
    mine = np.asarray(episode["sensor.camera.head_left.extrinsic"].read_many(range(n)))
    values[topic] = bool(np.array_equal(mine, theirs))
    flags = np.asarray(episode["annotation.bad_frame.pose.hand"].read_many(range(n)))
    values[BAD] = bool(np.array_equal(flags, [raw[BAD][t].is_bad for t in chosen]))
    out["values_equal_independent_read"] = values
    problems = episode["annotation.bad_frame.pose.hand.problems"].records
    out["bad_hand"] = {
        "flagged_source_frames": int(sum(m.is_bad for m in raw[BAD].values())),
        "flagged_ticks": int(flags.sum()),
        "records": len(problems),
        "problem_types": sorted({p for m in raw[BAD].values() for p in m.problem_type}),
    }
    # the converted video against frames decoded and resized here
    decoder, wanted, position, expected = av.CodecContext.create("h264", "r"), set(chosen), 0, {}
    packets = [raw[VIDEO][t].data for t in frame_times]
    for packet in (*packets, None):
        for frame in decoder.decode(av.Packet(packet) if packet is not None else None):
            if frame_times[position] in wanted:
                expected[frame_times[position]] = frame.to_ndarray(
                    format="rgb24", width=SIZE[1], height=SIZE[0], interpolation="AREA"
                )
            position += 1
    video = np.asarray(episode["sensor.camera.head_left.video"].read_many(range(n)))
    scores = [psnr(video[i], expected[t]) for i, t in enumerate(chosen)]
    neighbours = [psnr(video[i], expected[chosen[i - 1]]) for i in range(1, n) if chosen[i] != chosen[i - 1]]
    out["video"] = {
        "packets": len(packets),
        "frames_decoded": position,
        "converted_shape": list(video.shape),
        "psnr_db_against_the_selected_frame": [min(scores), round(float(np.median(scores)), 2)],
        "psnr_db_against_the_previous_tick_frame_median": round(float(np.median(neighbours)), 2),
        "ticks_closest_to_their_own_frame": int(
            sum(scores[i] > psnr(video[i], expected[chosen[i - 1]]) for i in range(1, n) if chosen[i] != chosen[i - 1])
        ),
        "ticks_compared_with_a_neighbour": len(neighbours),
    }
    # what the files say about the streams the page describes
    headcam = np.stack([pose(raw["/pose/headcam"][t])[0] for t in candidates])
    head = np.stack([pose(raw["/pose/head"][t])[0] for t in candidates])
    offset = np.linalg.inv(matrices(headcam)) @ matrices(head)
    out["head_relative_to_headcam_max_deviation"] = float(np.abs(offset - offset[0]).max())
    eye = np.stack([pose(raw["/pose/right_eye_cam"][t])[0] for t in candidates])
    between = (np.linalg.inv(matrices(headcam)) @ matrices(eye))[:, :3, 3]
    out["right_eye_in_headcam_m"] = [round(float(v), 5) for v in between.mean(0)]
    if "/pose/body" in raw:
        whole = np.stack([pose(m) for m in raw["/pose/body"].values()])
        parts = [np.stack([pose(m) for m in raw[t].values()]) for t in ("/pose/upper_body", "/pose/lower_body")]
        out["body_is_upper_then_lower"] = bool(np.array_equal(whole, np.concatenate(parts, 1)))
    spans = np.diff(frame_times)
    out["rate"] = {
        "measured_fps": round(float(1e9 / spans.mean()), 4),
        "interval_ns": [int(spans.min()), int(spans.max())],
    }
    segments = list(raw.get("/annotation/semantic_segments", {}).items())
    out["segments"] = {
        "messages": len(segments),
        "records": len(episode["annotation.semantic_segments"]) if segments else 0,
        "logged_at_first_frame_plus_start_time": all(
            abs((t - frame_times[0]) / 1e9 - m.segment.start_time) < 1e-6 for t, m in segments
        ),
    }
    # the selection of an extraction that asks only for the head camera, the head, both hands and the hand flag
    five = ("/pose/headcam", "/pose/head", "/pose/left_hand", "/pose/right_hand", BAD)
    common = np.array([t for t in frame_times if all(t in raw[topic] for topic in five)])
    other = np.arange(common[0], common[-1] + 1, int(1e9 / RATE))
    out["selection_equals_the_five_topic_rule"] = bool(
        np.array_equal(other, ticks)
        and np.array_equal(common[np.searchsorted(common, other, side="right") - 1], chosen)
    )
    return out


def choose(ids, files, scan):
    """Episodes under a minute of different kinds among the first `scan` by uuid, from the files' summaries."""
    picked = {}
    for uuid in ids[:scan]:
        path = files[uuid]
        with path.open("rb") as stream:
            summary = make_reader(stream).get_summary()
        counts = {summary.channels[c].topic: n for c, n in summary.statistics.channel_message_counts.items()}
        frames = counts.get(VIDEO, 0)
        if not 2 <= frames <= 1500:
            continue
        seconds = (summary.statistics.message_end_time - summary.statistics.message_start_time) / 1e9
        kind = f"{round((frames - 1) / seconds)} fps, {'body' if '/pose/body' in counts else 'hands only'}"
        picked.setdefault(kind, uuid)
    return picked


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", required=True, type=Path, help="holds the collections' directories")
    parser.add_argument("--collection", action="append", default=[], help="a sub-SKU's directory under the root")
    parser.add_argument("--episode", action="append", default=[])
    parser.add_argument("--scan", type=int, default=300)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", type=Path, default=PROJECT / "reports/egosuite-sources.json")
    args = parser.parse_args()
    private = {args.root.resolve(): "<DATA_ROOT>"}
    report = header(__file__)
    report["argv"] = [private.get(Path(a).resolve(), a) if "/" in a else a for a in report["argv"]]
    report["environment"].update({p: version(p) for p in ("mcap", "mcap-protobuf-support", "protobuf")})
    report["conversion"] = {"rate": RATE, "size": list(SIZE), "encoding": ENCODING}
    report["collections"] = []
    work = PROJECT / "artifacts/egosuite-check"
    shutil.rmtree(work / "converted", ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    for prefix in args.collection:
        root = (args.root / prefix).resolve()
        files, copies = {}, 0
        for path in sorted(root.rglob("*.mcap")):  # a copy made over time holds an episode under old and new names
            copies += path.stem in files
            files.setdefault(path.stem, path)
        ids = sorted(files)
        chosen = {u: u for u in args.episode if u in files} if args.episode else choose(ids, files, args.scan)
        uuids = sorted(set(chosen.values()))
        (work / "uuids.txt").write_text("\n".join(uuids) + "\n")
        target = work / "converted" / prefix.replace("/", "-")
        command = ["uv", "run", str(CONVERT), str(root), str(target), "--rate", str(RATE), "--size", *map(str, SIZE)]
        command += ["--encoding", ENCODING, "--uuids", str(work / "uuids.txt"), "--threads", "2"]
        command += ["--workers", str(min(args.workers, len(uuids)))]
        started = time.perf_counter()
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        seconds = time.perf_counter() - started
        converted = RobotDataset.open(target)  # the BRCD reader
        mapping = json.loads((target / "mapping.json").read_text())
        receipt = json.loads((target / RECEIPT).read_text())
        report["collections"].append(
            {
                "prefix": prefix,
                "episodes_under_root": len(files),
                "episodes_held_twice": copies,
                "chosen": chosen,
                "convert_seconds": round(seconds, 1),  # with starting the script's environment
                "converted_bytes": sum(f.stat().st_size for f in target.rglob("*") if f.is_file()),
                "source_bytes": sum(files[u].stat().st_size for u in uuids),
                "verification": receipt.get("verification"),
                "recorded_converter": receipt["source"]["converter"],
                "recorded_profile": mapping["streams"]["pose.headcam"]["semantics"]["resampling"],
                "episode_counts": [
                    {
                        k: row[k]
                        for k in ("id", "source_frames", "ticks", "frames_repeated", "frames_skipped", "max_lag_ns")
                    }
                    for row in converted.reader.episode_metadata()
                ],
                "episodes": [check_episode(converted, e, files[converted[e].id]) for e in range(len(converted))],
            }
        )
    report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    args.report.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1)[:3000])


if __name__ == "__main__":
    main()

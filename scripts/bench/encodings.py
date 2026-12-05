"""Rate-distortion, encode cost and random-access read time of the lossy encodings, from near-lossless sources.

    uv run --with scipy python scripts/bench/encodings.py --scratch artifacts/encodings --report reports/encodings.json

Sources, range-read from the Hub at pinned revisions: episode 0 of two RoboDojo tasks (native HDF5: three 640x480
cameras stored as JPEG, so the reference is the decoded JPEG) and two demos of two official LIBERO tasks (128x128 raw
RGB, two cameras). Every spec is encoded by `encode_video` at the source's step rate; quality is measured on every
decoded frame against the reference (PSNR over RGB and over BT.601 luma, SSIM on luma for every fourth frame). For
RoboDojo the published LeRobot v2.1 AV1 of the same episode (`copy`) is measured too. Reads go through the reader's
decoder (MediaRef's TensorCodec adapter, timestamp seeks) with decoders kept open and the page cache warm.
"""

import argparse
import io
import json
import os
import platform
import random
import statistics
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

RD_REV = "35efbc7dedfdbeeb6e95fb749bd885d73d483e41"
RD = {"arrange_largest_number": 0, "build_tower": 100}  # task -> LeRobot v2.1 episode of its HDF5 episode 0
RD_CAMS = {"cam_head": "cam_high", "cam_left_wrist": "cam_left_wrist", "cam_right_wrist": "cam_right_wrist"}
LB_REPO = "yifengzhu-hf/LIBERO-datasets"
LB = [
    "libero_spatial/pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate_demo.hdf5",
    "libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo.hdf5",
]
LB_CAMS = ("agentview_rgb", "eye_in_hand_rgb")
SPECS = (
    [f"h264:crf={q}" for q in (12, 15, 18, 23, 28)]
    + [f"av1:crf={q}" for q in (15, 18, 20, 23, 30, 35, 40)]
    + [f"av1@10:crf={q}" for q in (23, 30, 35)]
    + [f"av1@12:crf={q}" for q in (23, 30, 35)]
)  # av1@P: SVT-AV1 preset P instead of the pinned one
READ_SPECS = ["h264:crf=12", "h264:crf=18", "h264:crf=23", "h264:crf=28", "av1:crf=18", "av1:crf=23", "av1:crf=30",
              "av1:crf=35", "av1:crf=40", "av1@12:crf=30"]  # fmt: skip


def fetch(scratch):
    """Reference frames to `scratch/src` (RoboDojo as JPEG bytes, LIBERO as raw arrays), once."""
    import pickle

    import h5py
    from huggingface_hub import HfFileSystem

    fs, src = HfFileSystem(), scratch / "src"
    src.mkdir(parents=True, exist_ok=True)
    for task in RD:
        out = src / f"rd_{task}.pkl"
        if not out.exists():
            path = (
                f"datasets/RoboDojo-Benchmark/RoboDojo@{RD_REV}/data/RoboDojo/{task}/arx_x5/data/episode_0000000.hdf5"
            )
            with h5py.File(fs.open(path, "rb", block_size=8 << 20), "r") as f:
                data = {c: [bytes(b) for b in f[f"vision/{c}/colors"][:]] for c in RD_CAMS}
            pickle.dump(data, open(out, "wb"))
        for cam, name in RD_CAMS.items():
            index = RD[task]
            video = f"data/RoboDojo_lerobot_v21_video/videos/chunk-{index // 1000:03d}/observation.images.{name}/episode_{index:06d}.mp4"
            target = src / f"rd_{task}_{cam}.copy.mp4"
            if not target.exists():
                fs.get_file(f"datasets/RoboDojo-Benchmark/RoboDojo@{RD_REV}/{video}", str(target))
    for i, name in enumerate(LB):
        for demo in (0, 1):
            out = src / f"lb_{i}_{demo}.npz"
            if not out.exists():
                with h5py.File(fs.open(f"datasets/{LB_REPO}/{name}", "rb", block_size=8 << 20), "r") as f:
                    np.savez(out, **{c: f[f"data/demo_{demo}/obs/{c}"][:] for c in LB_CAMS})


def clips():
    out = [(f"rd_{t}_{c}", 25, f"rd_{t}") for t in RD for c in RD_CAMS]
    return out + [(f"lb_{i}_{d}_{c}", 20, f"lb_{i}_{d}") for i in range(len(LB)) for d in (0, 1) for c in LB_CAMS]


def frames(scratch, clip):
    import pickle

    from PIL import Image

    if clip.startswith("rd_"):
        task = next(t for t in RD if clip.startswith(f"rd_{t}_"))
        out = []
        for data in pickle.load(open(scratch / "src" / f"rd_{task}.pkl", "rb"))[clip[len(f"rd_{task}_") :]]:
            image = Image.open(io.BytesIO(data))
            pixels = np.asarray(image.convert("RGB"))  # XPolicyLab's marker says whether the JPEG holds RGB or BGR
            out.append(pixels if image.info.get("comment") == b"XPL-RGB1" else np.ascontiguousarray(pixels[..., ::-1]))
        return out
    stem, cam = clip.split("_", 3)[:3], clip.split("_", 3)[3]
    return list(np.load(scratch / "src" / f"{'_'.join(stem)}.npz")[cam])


def encode(spec, frames, path, rate, threads=1):
    from epishelf.media import encode as enc

    codec, _, options = spec.partition(":")
    codec, _, preset = codec.partition("@")
    pinned = enc.AV1_PRESET
    enc.AV1_PRESET = int(preset) if preset else pinned
    try:
        enc.encode_video(enc.parse(f"mp4/{codec}:{options}"), frames, path, rate, threads=threads)
    finally:
        enc.AV1_PRESET = pinned


def _luma(rgb):
    rgb = rgb.astype(np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _ssim(a, b):
    from scipy.ndimage import gaussian_filter

    x, y = _luma(a), _luma(b)
    g = lambda z: gaussian_filter(z, 1.5, truncate=3.5)  # noqa: E731
    mx, my = g(x), g(y)
    sxx, syy, sxy = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float((((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))).mean())


def quality(ref, path):
    from tensorcodec.decoders import VideoDecoder

    mse, ymse, ssim = [], [], []
    with VideoDecoder(str(path), dimension_order="NHWC") as decoder:
        n = decoder.metadata.num_frames
        assert n == len(ref), (path, n, len(ref))
        for start in range(0, n, 64):
            batch = np.asarray(decoder.get_frames_at(list(range(start, min(n, start + 64)))).data)
            for i, d in enumerate(batch, start):
                mse.append(np.mean((ref[i].astype(np.int32) - d) ** 2))
                ymse.append(np.mean((_luma(ref[i]) - _luma(d)) ** 2))
                if i % 4 == 0:
                    ssim.append(_ssim(ref[i], d))
    db = lambda m: float(10 * np.log10(255**2 / np.mean(m)))  # noqa: E731
    return {"psnr": db(mse), "psnr_y": db(ymse), "psnr_min": float(min(map(db, mse))), "ssim": float(np.mean(ssim))}


def rd_job(args):
    scratch, clip, rate = args
    ref, rows = frames(scratch, clip), []
    for spec in SPECS + (["copy"] if clip.startswith("rd_") else []):
        path = scratch / "videos" / clip / f"{spec}.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        cpu = None
        if spec == "copy":
            path = scratch / "src" / f"{clip}.copy.mp4"
        else:
            started = time.process_time()
            encode(spec, ref, path, rate)
            cpu = time.process_time() - started
        rows.append({"clip": clip, "spec": spec, "frames": len(ref), "bytes": os.path.getsize(path),
                     "encode_cpu_s_in_parallel_run": cpu, **quality(ref, path)})  # fmt: skip
    return rows


def summarize(rd):
    """Per source and spec: bytes per camera frame and frame-weighted quality."""
    groups = {}
    for r in rd:
        groups.setdefault((r["clip"][:2], r["spec"]), []).append(r)
    out = {}
    for (source, spec), rows in sorted(groups.items()):
        n = sum(r["frames"] for r in rows)
        out.setdefault({"rd": "robodojo", "lb": "libero"}[source], {})[spec] = {
            "camera_frames": n,
            "kb_per_camera_frame": round(sum(r["bytes"] for r in rows) / n / 1e3, 3),
            **{k: round(sum(r[k] * r["frames"] for r in rows) / n, 4) for k in ("psnr", "psnr_y", "ssim")},
            "psnr_min": round(min(r["psnr_min"] for r in rows), 2),
        }
    return out


def encode_time(scratch):
    """Encode CPU per frame, one process: the first 250 frames of a RoboDojo head camera and a LIBERO agent view."""
    rows = []
    for clip, rate in (("rd_arrange_largest_number_cam_head", 25), ("lb_1_0_agentview_rgb", 20)):
        ref = frames(scratch, clip)[:250]
        runs = [(s, 1) for s in SPECS if s.split(":")[1] in ("crf=18", "crf=23", "crf=30", "crf=35")]
        runs += [(s, t) for s in ("h264:crf=18", "h264:crf=23") for t in (2, 4)]
        for spec, threads in runs:
            best = None
            for _ in range(2):
                cpu, wall = time.process_time(), time.perf_counter()
                encode(spec, ref, scratch / "encode-time.mp4", rate, threads=threads)
                cpu, wall = time.process_time() - cpu, time.perf_counter() - wall
                best = min(best or (cpu, wall), (cpu, wall))
            rows.append({"clip": clip, "spec": spec, "threads": threads,
                         "cpu_ms_per_frame": round(best[0] / len(ref) * 1e3, 2),
                         "wall_ms_per_frame": round(best[1] / len(ref) * 1e3, 2)})  # fmt: skip
            print(json.dumps(rows[-1]), flush=True)
    return rows


def read_time(scratch, trials):
    """Median read time per workload, decoders open, for 1, 4 and automatic (0) decoder threads. Every trial runs the
    same reads on every spec in a shuffled order, so the specs share the machine's state."""
    from epishelf.media.decode import Decoder
    from epishelf.media.encode import stored_pts

    rows = []
    episodes = [(f"rd_{t}", [f"rd_{t}_{c}" for c in RD_CAMS]) for t in RD]
    episodes += [(f"lb_{i}_0", [f"lb_{i}_0_{c}" for c in LB_CAMS]) for i in range(len(LB))]
    for threads in (1, 4, 0):
        for episode, cams in episodes:
            specs = READ_SPECS + (["copy"] if episode.startswith("rd_") else [])
            opened = {}
            for spec in specs:
                paths = [
                    str(scratch / "src" / f"{c}.copy.mp4")
                    if spec == "copy"
                    else str(scratch / "videos" / c / f"{spec}.mp4")
                    for c in cams
                ]
                opened[spec] = ([stored_pts(p) for p in paths], [Decoder(p, threads=threads) for p in paths])
            n = min(len(p) for pts, _ in opened.values() for p in pts)
            rng = random.Random(0)
            workloads = {  # camera -> frame indices, drawn once per trial for every spec
                "keyframe": lambda: {0: [rng.randrange(n // 2) * 2]},
                "second_frame": lambda: {0: [rng.randrange(n // 2) * 2 + 1]},
                "random_8": lambda: {0: [rng.randrange(n) for _ in range(8)]},
                "chunk_8": lambda: (lambda s: {0: list(range(s, s + 8))})(rng.randrange(n - 8)),
                "window": lambda: (lambda i: {c: [i] for c in range(len(cams))})(rng.randrange(n)),
                # + 20 head-camera frames at stride 25, clamped at the episode start
                "window_history_20": lambda: (
                    lambda i: {
                        **{c: [i] for c in range(len(cams))},
                        "h": sorted({max(0, i - 25 * j) for j in range(1, 21)}),
                    }
                )(rng.randrange(n)),
            }
            times = {(spec, w): [] for spec in specs for w in workloads}
            for name, draw in workloads.items():
                for trial in range(trials + 5):
                    reads = draw()
                    for spec in rng.sample(specs, len(specs)):
                        pts, decoders = opened[spec]
                        started = time.perf_counter()
                        for c, frames in reads.items():
                            c = 0 if c == "h" else c
                            decoders[c].played_at([pts[c][i] for i in frames])
                        if trial >= 5:
                            times[(spec, name)].append(time.perf_counter() - started)
            for spec in specs:
                row = {"episode": episode, "spec": spec, "threads": threads, "cameras": len(cams)}
                row.update({f"{w}_ms": round(statistics.median(times[(spec, w)]) * 1e3, 3) for w in workloads})
                rows.append(row)
                print(json.dumps(row), flush=True)
            for _, decoders in opened.values():
                for d in decoders:
                    d.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3, help="processes for the rate-distortion pass")
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--reads-only", action="store_true", help="redo only the read times of an existing report")
    args = parser.parse_args()
    import av
    import tensorcodec

    import epishelf

    if args.reads_only:
        report = json.loads(args.report.read_text())
        report["read_time"] = read_time(args.scratch, args.trials)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        return
    fetch(args.scratch)
    rd = []
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for rows in pool.imap_unordered(rd_job, [(args.scratch, c, r) for c, r, _ in clips()]):
            rd.extend(rows)
            print(rows[0]["clip"], "done", flush=True)
    report = {
        "workload": {
            "sources": {
                "robodojo": f"RoboDojo-Benchmark/RoboDojo@{RD_REV}: HDF5 episode 0 of {sorted(RD)}, three 640x480 "
                "cameras, 25 Hz; reference: the decoded JPEGs; copy: the LeRobot v2.1 AV1 of the same episodes",
                "libero": f"{LB_REPO}: demos 0 and 1 of {LB}, 128x128 agentview and eye-in-hand RGB, 20 Hz; reference: raw",
            },
            "specs": "mp4/<codec>:crf=Q (gop 2); av1@P is preset P in place of the pinned one",
            "quality": "PSNR over all frames (RGB and BT.601 luma), worst frame PSNR, luma SSIM (11x11 Gaussian, "
            "sigma 1.5) on every fourth frame",
            "reads": "epishelf's Decoder (MediaRef TensorCodec adapter, timestamp seeks), decoders open, warm page "
            "cache, median of the trials",
        },
        "environment": {
            "cpus_available": len(os.sched_getaffinity(0)),
            "cpu": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "epishelf": epishelf.__version__ if hasattr(epishelf, "__version__") else "checkout",
            "pyav": av.__version__,
            "tensorcodec": tensorcodec.__version__,
            "platform": platform.platform(terse=True),
        },
        "summary": summarize(rd),
        "rate_distortion": sorted(rd, key=lambda r: (r["clip"], r["spec"])),
        "encode_time": encode_time(args.scratch),
        "read_time": read_time(args.scratch, args.trials),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

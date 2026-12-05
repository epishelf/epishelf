"""A camera read at two sizes in one window: current frames at native size, a long history at a small size.

    uv run python scripts/bench/stream_sizes.py artifacts/stream-sizes --report reports/stream-sizes.json

Builds a synthetic BRCD dataset like a RoboDojo store (three 640x480 cameras, AV1 at gop 2, 30 Hz, a 14-dim
action) and reads clamped windows: three current frames plus a 30-step action chunk, then the same with 20 head
frames of history at stride 25, read three ways: as more offsets of the head camera at native size (before), the
same then resized to 128x128 with OpenCV INTER_AREA (before, as a trainer would), and as a derived stream
`resize("cam_head", (128, 128))` decoded at 128x128 (after). Every workload runs in its own process on a warm page cache; reported times are medians per batch. The per-frame rows
separate dav1d decoding from RGB conversion and resizing (sequential decode of 240 frames).
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

H, W, RATE, STEPS, EPISODES = 480, 640, 30, 900, 3
CAMERAS = ("cam_head", "cam_left", "cam_right")
HISTORY, SMALL = range(-500, 0, 25), (128, 128)
ENCODING = "mp4/av1:gop=2"


class _Synthetic:
    """Smooth gradients with moving blocks and mild noise: camera-like content, not noise a codec cannot compress."""

    def __len__(self):
        return EPISODES

    def __getitem__(self, e):
        from epishelf import Episode, Stream, StreamSpec

        yy, xx = np.mgrid[0:H, 0:W]
        background = np.stack([xx * 255 // W, yy * 255 // H, (xx + yy) * 255 // (H + W)], -1).astype(np.int16)

        def frame(camera, i):
            rng = np.random.default_rng((e, camera, i))
            f = background.copy()
            for k in range(4):
                cx = int(W / 2 + 220 * np.sin(i / 40 + k + camera)) + 30
                cy = int(H / 2 + 160 * np.cos(i / 50 + 2 * k + e)) + 40
                f[max(cy - 50, 0) : cy + 50, max(cx - 40, 0) : cx + 40] = (60 * k, 255 - 60 * k, 128)
            return np.clip(f + rng.integers(-4, 5, f.shape), 0, 255).astype(np.uint8)

        def camera_stream(c, name):
            spec = StreamSpec(name, "image", "uint8", (H, W, 3))
            return Stream(spec, STEPS, lambda i: frame(c, i))

        action = np.random.default_rng(e).normal(size=(STEPS, 14)).astype(np.float32)
        streams = {name: camera_stream(c, name) for c, name in enumerate(CAMERAS)}
        streams["action"] = Stream(StreamSpec("action", "action", "float32", (14,)), STEPS, lambda i: action[i])
        return Episode(f"ep{e}", streams)


def _build(root):
    from epishelf import RobotDataset

    if not (root / "mapping.json").is_file():
        RobotDataset(_Synthetic(), spec={"backend": "synthetic"}).convert(
            root, rate=RATE, encoding=ENCODING, workers=EPISODES, threads=1
        )


def _one(args):
    import cv2

    from epishelf import RobotDataset, resize

    root = Path(args.root)
    current = {name: [0] for name in CAMERAS} | {"action": range(30)}
    derived, offsets, post, key = {}, dict(current), None, "cam_head"
    if args.workload.startswith("history_native"):  # today: the history is more offsets of the camera itself
        offsets["cam_head"] = [*HISTORY, 0]
        post = SMALL if args.workload == "history_native_then_resize" else None
    elif args.workload == "history_decoder_resize":
        offsets["cam_head_history"], key = HISTORY, "cam_head_history"
        derived["cam_head_history"] = resize("cam_head", SMALL)
    dataset = RobotDataset.open(root, backend="brcd", mapping=root / "mapping.json").with_streams(derived)
    view = dataset.view(anchor="action", offsets=offsets, boundary="clamp")
    rng = np.random.default_rng(0)
    reads, resizes, history_bytes = [], [], 0
    for _ in range(args.batches + 1):  # the first batch opens decoders and is left out
        indices = rng.integers(0, len(view), args.batch).tolist()
        started = time.perf_counter()
        batch = view.__getitems__(indices)
        reads.append(time.perf_counter() - started)
        started = time.perf_counter()
        if post is not None:  # the history frames, as a trainer would resize them
            for sample in batch:
                frames = sample.values["cam_head"]
                frames[: len(HISTORY)] = [
                    cv2.resize(f, post[::-1], interpolation=cv2.INTER_AREA) for f in frames[: len(HISTORY)]
                ]
        resizes.append(time.perf_counter() - started)
        if args.workload != "current":
            history_bytes = sum(f.nbytes for f in batch[0].values[key][: len(HISTORY)])
    out = {
        "workload": args.workload,
        "batch": args.batch,
        "batches": args.batches,
        "read_ms": round(1e3 * float(np.median(reads[1:])), 2),
        "post_resize_ms": round(1e3 * float(np.median(resizes[1:])), 2),
        "history_bytes_per_sample_as_read": history_bytes,
    }
    out["total_ms"] = round(out["read_ms"] + out["post_resize_ms"], 2)
    print(json.dumps(out))


def _per_frame(root):
    """Sequential decode of the first 240 head frames: dav1d alone (PyAV, no conversion) and TensorCodec's RGB
    output at native size and resized in the decoder."""
    import av

    from epishelf import RobotDataset

    dataset = RobotDataset.open(root, backend="brcd", mapping=root / "mapping.json")
    media = dataset[0]["cam_head"].encoded[0]
    with dataset.reader.video.open_media(media) as handle, av.open(handle) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        started, n = time.perf_counter(), 0
        for _ in zip(range(240), container.decode(stream)):
            n += 1
        out = {"decoder": stream.codec_context.name, "dav1d_decode_only_ms": 1e3 * (time.perf_counter() - started) / n}
    head = dataset[0]["cam_head"]
    for label, size in (("tensorcodec_rgb_native_ms", None), ("tensorcodec_rgb_128_ms", SMALL)):
        head.read_many([0], size=size)
        started = time.perf_counter()
        head.read_many(range(240), size=size)
        out[label] = 1e3 * (time.perf_counter() - started) / 240
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root")
    parser.add_argument("--batches", type=int, default=30)
    parser.add_argument("--report")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    parser.add_argument("--batch", type=int, default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        args.workload = args.one
        return _one(args)
    root = Path(args.root)
    _build(root)
    runs = []
    workloads = ("current", "history_native", "history_native_then_resize", "history_decoder_resize")
    for batch in (1, 16):
        for workload in workloads:
            command = [sys.executable, __file__, str(root), "--one", workload, "--batch", str(batch)]
            command += ["--batches", str(args.batches if batch == 1 else max(args.batches // 3, 3))]
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            runs.append(json.loads(result.stdout.splitlines()[-1]))
            print(json.dumps(runs[-1]), flush=True)
    per_frame = _per_frame(root)
    print(json.dumps(per_frame))
    if args.report:
        import av
        import tensorcodec

        report = {
            "source": "synthetic BRCD dataset built by the script (no corpus data)",
            "workload": {
                "episodes": EPISODES,
                "steps_per_episode": STEPS,
                "rate_hz": RATE,
                "cameras": f"{len(CAMERAS)} x {W}x{H} RGB, {ENCODING} (SVT-AV1 crf 30), decoded by dav1d",
                "window": "clamped; every camera at offset 0 and action offsets 0..29",
                "history": f"cam_head at offsets {HISTORY.start}..{HISTORY.stop + HISTORY.step} step {HISTORY.step} "
                f"({len(HISTORY)} frames)",
                "small_size": list(SMALL),
                "post_resize": "OpenCV cv2.resize INTER_AREA per frame, after the read",
                "timing": "median per batch of random anchors, warm page cache, one process per workload, "
                "decoders opened by a first batch that is not counted",
            },
            "environment": {
                "cpus": os.cpu_count(),
                "platform": platform.platform(terse=True),
                "python": platform.python_version(),
                "tensorcodec": tensorcodec.__version__,
                "pyav": av.__version__,
                "ffmpeg_threads_per_decoder": 1,
            },
            "script": "scripts/bench/stream_sizes.py",
            "runs": runs,
            "per_frame_sequential": per_frame,
        }
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

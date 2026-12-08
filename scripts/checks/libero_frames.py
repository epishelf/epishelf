"""Every frame of every camera of every episode of the four LIBERO suites decoded, in ipec-no-noops and its BRCD
conversion libero/epishelf, with catalog exclusions kept (keep_excluded) so the excluded episodes are decoded too.

    uv run python scripts/checks/libero_frames.py --ipec-root ROOT --epishelf-root ROOT --report reports/libero-frames.json

Per release and suite: episodes, frames per camera decoded, and every (episode, camera, step) that fails."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from common import header

import epishelf

CAMERAS = ("observation.images.image", "observation.images.wrist_image")


def episode(args):
    address, root, e = args
    dataset = epishelf.release(address.rsplit("/", 1)[0]).load(
        address.rsplit("/", 1)[1], root=root, keep_excluded=True
    )
    ep, failed, frames = dataset[e], [], 0
    for camera in CAMERAS:
        stream = ep[camera]
        for start in range(0, len(stream), 16):
            steps = range(start, min(start + 16, len(stream)))
            try:
                stream.read_many(steps)
                frames += len(steps)
            except Exception:
                for i in steps:  # the failing steps one by one
                    try:
                        stream.read_many([i])
                        frames += 1
                    except Exception as error:
                        failed.append({"episode": ep.id, "camera": camera, "step": i, "error": str(error)[-160:]})
    return frames, failed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ipec-root", required=True)
    p.add_argument("--epishelf-root", required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--report")
    args = p.parse_args()
    results = []
    for release, root in (("libero/ipec-no-noops", args.ipec_root), ("libero/epishelf", args.epishelf_root)):
        for suite in ("spatial", "object", "goal", "10"):
            n = len(epishelf.release(release).load(suite, root=root, keep_excluded=True))
            with ProcessPoolExecutor(args.workers) as pool:
                done = list(pool.map(episode, [(f"{release}/{suite}", root, e) for e in range(n)], chunksize=4))
            row = {
                "release": release,
                "suite": suite,
                "episodes": n,
                "frames_decoded": sum(f for f, _ in done),
                "failed": [x for _, failed in done for x in failed],
            }
            results.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "failed"}), len(row["failed"]), flush=True)
    report = {
        **header(__file__),
        "purpose": "Whether every frame of the LIBERO no-noops exports decodes: IPEC's LeRobot export and its BRCD copy",
        "results": results,
    }
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()

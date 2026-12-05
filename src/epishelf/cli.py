"""epishelf: browse the catalog, mirror or prepare and check data, convert it to BRCD.

Datasets are catalog addresses (`family/release/collection`, see `epishelf list`) or local paths."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from . import RobotDataset, __version__, families
from .catalog import load, mirror, prepare, resolve
from .catalog.model import KINDS
from .convert import UNIT_EPISODES
from .media import encode
from .preparation import MAX_BYTES, MAX_SOURCE_READ_BYTES

if TYPE_CHECKING:
    from ._typing import JSON

_UNITS = {"": 1, "k": 1000, "m": 1000**2, "g": 1000**3, "t": 1000**4, "ki": 1024, "mi": 1024**2, "gi": 1024**3}
_UNITS["ti"] = 1024**4


def parse_bytes(text: str) -> int:
    """`512MiB`, `2GB`, `1048576`."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kmgt]i?)?b?\s*", text.lower())
    if match is None:
        raise argparse.ArgumentTypeError(f"not a size: {text!r}")
    return int(float(match[1]) * _UNITS[match[2] or ""])


def parse_episodes(text: str) -> list[int]:
    """`0:10,42` -> [0, 1, ..., 9, 42] (ranges are half-open)."""
    episodes = []
    for part in text.split(","):
        start, colon, stop = part.strip().partition(":")
        if not start.isdigit() or (colon and not stop.isdigit()):
            raise argparse.ArgumentTypeError(f"not an episode list: {text!r}")
        episodes.extend(range(int(start), int(stop)) if colon else [int(start)])
    return episodes


def _table(rows: Sequence[Mapping[str, JSON]], columns: Sequence[str], *, limit: int | None) -> str:
    """Rows as aligned text, at most `limit` of them (None: all)."""
    shown = rows if limit is None else rows[:limit]
    cells = [[str(row.get(c, "")) for c in columns] for row in shown]
    widths = [max(len(c), *(len(r[i]) for r in cells)) if cells else len(c) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths)).rstrip()]
    lines += ["  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip() for row in cells]
    if len(shown) < len(rows):
        lines.append(f"... {len(rows) - len(shown)} more (--all)")
    return "\n".join(lines)


def _emit(
    args: argparse.Namespace,
    value: JSON,
    rows: Sequence[Mapping[str, JSON]] | None = None,
    columns: Sequence[str] | None = None,
) -> None:
    if args.json or rows is None or columns is None:  # rows come with their columns
        print(json.dumps(value, indent=2, default=str))
    else:
        print(_table(rows, columns, limit=None if args.all else 25))


def cmd_list(args: argparse.Namespace) -> None:
    if args.address is None:
        rows = [
            {
                "family": f.key,
                "kind": f.kind,
                "title": f.title,
                "releases": len(f.releases),
                "readable": sum(r.readable for r in f.releases.values()),
                "maintained": sum(r.maintained for r in f.releases.values()),
                "formats": ",".join(sorted({r.format for r in f.releases.values()})),
            }
            for f in families.values()
            if args.kind in (None, f.kind)
        ]
        rows = [row for row in rows if row["maintained"] or not args.maintained]
        if args.format:
            rows = [
                {"release": r.address, "format": r.format, "collections": len(r.sources)}
                for f in families.values()
                for r in f.releases.values()
                if r.format == args.format and args.kind in (None, f.kind) and (r.maintained or not args.maintained)
            ]
            return _emit(args, rows, rows, ["release", "format", "collections"])
        return _emit(args, rows, rows, ["family", "kind", "title", "releases", "readable", "maintained", "formats"])
    family, release, collection = resolve(args.address)
    if release is None:
        rows = [
            {**row, "address": f"{family.key}/{row['release']}"}
            for row in family.table().to_pylist()
            if args.format in (None, row["format"]) and (row["maintained"] or not args.maintained)
        ]
        return _emit(args, rows, rows, ["release", "format", "collections", "readable", "reports", "maintained"])
    if args.maintained:
        raise ValueError("--maintained selects families and releases, not collections")
    found = family.releases[release]
    names = found.collection_names(None if collection is None else [collection])
    rows = [
        {"collection": n, "backend": found.sources[n].backend, "location": found.sources[n].location} for n in names
    ]
    return _emit(args, rows, rows, ["collection", "backend", "location"])


def cmd_show(args: argparse.Namespace) -> None:
    family, release, collection = resolve(args.address)
    value: dict[str, JSON]
    if release is None:
        value = {"family": family.key, "kind": family.kind, "title": family.title, "releases": list(family.releases)}
    elif collection is None or collection not in family.releases[release].sources:
        value = family.releases[release].inspect()
        if collection is not None:
            value["collections"] = [c for c in value["collections"] if c["collection"].startswith(collection + "/")]
    else:
        source = family.releases[release].sources[collection]
        local = source.local_path(args.root)
        value = {
            "address": f"{family.key}/{release}/{collection}",
            "backend": source.backend,
            **source.identity,
            "url": source.url,
            "local": str(local),
            "local_exists": local.exists(),
            **({"note": source.note} if source.note else {}),
            **({"options": source.options} if source.options else {}),
        }
    print(json.dumps(value, indent=2, default=str))


def cmd_prepare(args: argparse.Namespace) -> None:
    path = prepare(
        args.address,
        args.destination,
        episodes=args.episodes,
        file=args.file,
        max_bytes=args.max_bytes,
        include_media=args.include_media,
        root=args.root,
        max_source_read_bytes=args.max_source_read_bytes,
    )
    print(path)


def cmd_mirror(args: argparse.Namespace) -> None:
    if args.max_bytes is None and not args.dry_run:
        raise ValueError("--max-bytes is required (or --dry-run to see the plan)")
    plan = mirror(args.address, root=args.root, max_bytes=args.max_bytes, files=args.file, dry_run=args.dry_run)
    print(json.dumps(plan, indent=2))


def _open(args: argparse.Namespace) -> RobotDataset:
    """A local path, or a catalog address read from its local mirror."""
    options = {}
    if getattr(args, "mapping", None):
        options["mapping"] = args.mapping
    if getattr(args, "file", None):
        options["files"] = args.file
    if Path(args.dataset).exists():
        return RobotDataset.open(args.dataset, backend=args.backend, **options)
    if args.backend != "auto":
        raise ValueError("--backend is for local paths; a catalog address names its backend")
    return load(args.dataset, root=args.root, **options)


def cmd_check(args: argparse.Namespace) -> int:
    from .validation import smoke

    dataset = _open(args)
    result = smoke(dataset, episode_indices=args.episodes)
    failed = [
        r
        for r in result["results"]
        if "error" in r or r.get("issues") or any(s["status"] == "failed" for s in r.get("streams", {}).values())
    ]
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(f"{dataset.address or dataset.spec['path']}: {len(dataset)} episodes, backend "
              f"{dataset.spec.get('backend', 'n/a')}")  # fmt: skip
        for r in result["results"]:
            if "error" in r:
                print(f"  episode {r['episode_index']}: {r['error']}")
                continue
            statuses: dict[str, list[str]] = {}
            for name, s in r["streams"].items():
                statuses.setdefault(s["status"], []).append(name)
            summary = "; ".join(f"{k} {len(v)}" for k, v in sorted(statuses.items()))
            print(f"  episode {r['episode_index']} ({r['episode_id']}): {summary}")
            for name in statuses.get("failed", []):
                print(f"    {name}: {r['streams'][name]['error']}")
            for issue in r.get("issues", []):
                print(f"    issue: {issue}")
    if not result["results"]:
        return 3  # empty data is not read evidence
    return 1 if failed else 0


def cmd_convert(args: argparse.Namespace) -> None:
    dataset = _open(args)
    receipt = dataset.convert(
        args.destination,
        streams=args.stream,
        rate=args.rate,
        encoding=args.encoding,
        verify=not args.no_verify,
        workers=args.workers,
        threads=args.threads,
        unit_episodes=args.unit_episodes,
        progress=None if args.quiet else _progress,
    )
    if args.json:
        print(json.dumps(receipt, indent=2))
    else:
        print(f"{args.destination}: {receipt['episodes']} episodes, {receipt['steps']} steps, streams "
              f"{', '.join(receipt['streams'])}")  # fmt: skip


def cmd_fetch(args: argparse.Namespace) -> None:
    from .acquire import download_files

    print(
        json.dumps(
            download_files(args.repo_id, args.revision, args.file, args.destination, max_bytes=args.max_bytes),
            indent=2,
        )
    )


def _progress(event: Mapping[str, JSON]) -> None:
    done, total, seconds = event["episodes"], event["episodes_total"], event["seconds"]
    converted = done - event["episodes_resumed"]  # in this run: resumed units took no time
    eta = f", about {seconds * (total - done) / converted:.0f} s left" if converted > 0 else ""
    print(
        f"convert: {event['units']}/{event['units_total']} units, {done}/{total} episodes, {event['steps']} steps, "
        f"{seconds:.0f} s{eta}",
        file=sys.stderr,
        flush=True,
    )


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="epishelf", description=__doc__)
    root.add_argument("--version", action="version", version=__version__)
    sub = root.add_subparsers(dest="command", required=True)
    output = argparse.ArgumentParser(add_help=False)
    output.add_argument("--json", action="store_true", help="machine-readable output")
    data_root = argparse.ArgumentParser(add_help=False)
    data_root.add_argument(
        "--root", type=Path, help="data root of local mirrors (default: $EPISHELF_DATA_ROOT or ./data)"
    )
    opening = argparse.ArgumentParser(add_help=False, parents=[data_root])
    opening.add_argument("dataset", help="a catalog address or a local path")
    opening.add_argument("--backend", default="auto", help="for a local path: the reader (default: detected)")
    opening.add_argument("--mapping", help="for a BRCD path: a mapping other than its mapping.json")
    opening.add_argument(
        "--file",
        action="append",
        help="a file set (RoboTwin ZIPs, HDF5 cases): a file or glob relative to the dataset (repeat)",
    )

    cmd = sub.add_parser("list", parents=[output], help="families, a family's releases, or a release's collections")
    cmd.add_argument("address", nargs="?")
    cmd.add_argument("--kind", choices=KINDS)
    cmd.add_argument("--format", help="only releases of this format (e.g. brcd, lerobot-v3.0)")
    cmd.add_argument("--maintained", action="store_true", help="only maintained releases and their families")
    cmd.add_argument("--all", action="store_true", help="every row")
    cmd.set_defaults(run=cmd_list)

    cmd = sub.add_parser("show", parents=[data_root], help="a family, release or collection in full (offline)")
    cmd.add_argument("address")
    cmd.set_defaults(run=cmd_show)

    cmd = sub.add_parser(
        "mirror", parents=[data_root], help="download a release's or collection's pinned files into the local mirror"
    )
    cmd.add_argument("address", help="family/release, or family/release/collection (a parent selects its children)")
    cmd.add_argument("--max-bytes", type=parse_bytes, help="download budget; required unless --dry-run")
    cmd.add_argument(
        "--file", action="append", help="only files matching this glob, relative to the source path (repeat)"
    )
    cmd.add_argument("--dry-run", action="store_true", help="print the plan; download nothing")
    cmd.set_defaults(run=cmd_mirror)

    cmd = sub.add_parser("prepare", parents=[data_root], help="download and verify selected episodes of a collection")
    cmd.add_argument("address", help="family/release/collection")
    cmd.add_argument("destination", help="a directory for this selection")
    cmd.add_argument("--episodes", type=parse_episodes, required=True, help="source episode IDs: 0:10,42")
    cmd.add_argument("--file", help="a file-set source: the one archive to prepare from")
    cmd.add_argument("--max-bytes", type=parse_bytes, default=MAX_BYTES, help="download budget (default 512MiB)")
    cmd.add_argument(
        "--max-source-read-bytes", type=parse_bytes, default=MAX_SOURCE_READ_BYTES, help="archive scan budget"
    )
    cmd.add_argument("--include-media", action="store_true", help="Cortex: also the annotated media")
    cmd.set_defaults(run=cmd_prepare)

    cmd = sub.add_parser("check", parents=[opening, output], help="open a dataset and read sampled steps")
    cmd.add_argument("--episodes", type=parse_episodes, help="episode indices (default: first, middle, last)")
    cmd.set_defaults(run=cmd_check)

    cmd = sub.add_parser("convert", parents=[opening, output], help="convert a dataset into a BRCD dataset")
    cmd.add_argument("destination", help="a new directory")
    cmd.add_argument("--stream", action="append", help="a stream to convert (repeat; default: all)")
    cmd.add_argument("--rate", type=float, help="steps per second, stated in the mapping as a time index")
    cmd.add_argument(
        "--encoding",
        default=encode.DEFAULT,
        help="image streams: <container>/<codec>[:key=value...] or copy (docs/formats.md)",
    )
    cmd.add_argument("--no-verify", action="store_true", help="skip reading back first/middle/last steps")
    cmd.add_argument("--workers", type=int, default=1, help="processes converting episode units at once")
    cmd.add_argument("--threads", type=int, help="encoder threads per worker (default: the CPUs divided among them)")
    cmd.add_argument("--unit-episodes", type=int, default=UNIT_EPISODES, help="episodes per work unit")
    cmd.add_argument("--quiet", action="store_true", help="no progress lines on stderr")
    cmd.set_defaults(run=cmd_convert)

    cmd = sub.add_parser("fetch", help="download named files of a Hub dataset repository at a commit")
    cmd.add_argument("repo_id")
    cmd.add_argument("destination")
    cmd.add_argument("--revision", required=True)
    cmd.add_argument("--file", action="append", required=True)
    cmd.add_argument("--max-bytes", type=parse_bytes, required=True)
    cmd.set_defaults(run=cmd_fetch)
    return root


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    try:
        code = args.run(args)
    except (ValueError, KeyError, OSError) as exc:  # DataError is a ValueError
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"epishelf {args.command}: {type(exc).__name__}: {message}", file=sys.stderr)
        raise SystemExit(2) from None
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()

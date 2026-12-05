"""Prepare episodes of a cataloged source into a destination (`download` with `local_dir`): verified files and a
marker that `RobotDataset.open` and `Release.load` read."""

from __future__ import annotations

import functools
import json
import operator
import sys
import tarfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from importlib import import_module
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, SupportsIndex

import pyarrow.parquet as pq

from .acquire import ACQUISITION, download_files, hub_files, hub_folder
from .archive import materialize_tar
from .core import DataError
from .dataset import PENDING, PREPARED, SELECTION, open_reader
from .fsio import atomic_json, safe_target, sha256_file

if TYPE_CHECKING:
    from huggingface_hub.hf_api import RepoFile

    from ._typing import JSON, PathLike, Row
    from .catalog.model import Source

UNLIMITED = sys.maxsize  # the budget when none is given
MAX_SOURCE_READ_BYTES = 8 * 1024**3  # default budget of archive bytes scanned to select from


def prepare(
    source: Source,
    address: str,
    *,
    destination: PathLike,
    episodes: Iterable[SupportsIndex] | None,
    max_bytes: int | None = None,
    include_media: bool = False,
    root: PathLike | None = None,
    max_source_read_bytes: int = MAX_SOURCE_READ_BYTES,
) -> Path:
    """Resume a selection of `source` (cataloged at `address`): explicit episodes, or None for every episode its
    metadata lists; publish a reusable, immutable marker. `max_bytes` None sets no budget.

    A destination belongs to one source and episode selection. Use another destination for a different selection;
    this keeps existing reader handles valid. `root` is the data root holding local mirrors that preparation may read
    instead of downloading (RoboTwin ZIPs, AgiBot archives, Cortex media)."""
    selected, budget, destination, request = _request(source, address, destination, episodes, max_bytes, include_media)
    destination.mkdir(parents=True, exist_ok=True)
    published, pending = destination / PREPARED, destination / PENDING
    import fcntl  # POSIX only; importing the CLI or the catalog must not need it

    with (destination / ".epishelf-prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise DataError(f"Preparation already running at {destination}; retry later") from error
        for marker in (published, pending):
            if marker.exists() and json.loads(marker.read_text())["request"] != request:
                raise DataError("Destination belongs to a different selection; use a new destination")
        if published.exists():
            saved = json.loads(published.read_text())
            for name, size in saved["file_sizes"].items():
                file = safe_target(destination, name)
                if not file.is_file() or file.stat().st_size != size:
                    raise DataError(f"Published artifact missing or resized: {file}")
                if sha256_file(file) != saved["file_sha256"][name]:
                    raise DataError(f"Published artifact content changed: {file}")
            return safe_target(destination, saved["entrypoint"])
        atomic_json(pending, {"request": request})
        result = _prepare(
            source,
            destination=destination,
            episodes=selected,
            max_bytes=budget,
            root=root,
            max_source_read_bytes=max_source_read_bytes,
        )
        media = None
        if include_media:
            from .preparers import prepare_cortex_media

            used = sum(p.stat().st_size for p in destination.glob("*.jsonl"))
            media = prepare_cortex_media(
                source,
                result,
                destination,
                selected,
                max_bytes=budget - used,
                root=root,
                max_source_read_bytes=max_source_read_bytes,
            )
        if result.is_dir():
            selected = json.loads((result / SELECTION).read_text())
            files = selected["files"] + [str((result / SELECTION).relative_to(destination))]
        else:
            files = list(json.loads((destination / ACQUISITION).read_text())["files"])
        if media:
            files += [
                str(path.relative_to(destination))
                for path in media.rglob("*")
                if path.is_file() and ".cache" not in path.relative_to(media).parts
            ]
        options = {k: list(v) if isinstance(v, tuple) else v for k, v in source.options.items()}
        if media:
            options["media_root"] = str(media.relative_to(destination))
        atomic_json(
            published,
            {
                "schema": "epishelf/prepared@1",
                "address": address,
                "source": source.identity,
                "request": request,
                "entrypoint": str(result.relative_to(destination)),
                "backend": source.backend,
                "coverage": "partial",
                "reader_options": options,
                "file_sizes": {n: (destination / n).stat().st_size for n in files},
                "file_sha256": {n: sha256_file(destination / n) for n in files},
            },
        )
        pending.unlink()
        return result


def _request(
    source: Source,
    address: str,
    destination: PathLike,
    episodes: Iterable[SupportsIndex] | None,
    max_bytes: int | None,
    include_media: bool,
) -> tuple[list[int] | None, int, Path, dict[str, JSON]]:
    """(episodes, budget, destination, the request a marker records) of a selection, checked."""
    selected = None if episodes is None else sorted(set(operator.index(i) for i in episodes))
    if (selected is not None and (not selected or any(i < 0 for i in selected))) or (
        max_bytes is not None and max_bytes <= 0
    ):
        raise ValueError("Explicit nonnegative episodes and a positive budget are required")
    request: dict[str, JSON] = {"source": source.identity, "episodes": "all" if selected is None else selected}
    if include_media:
        if source.media_preparation is None:
            raise DataError(f"{address}: no verified exact-media preparation")
        request["include_media"] = True
    return selected, UNLIMITED if max_bytes is None else max_bytes, Path(destination).resolve(), request


def plan(
    source: Source,
    address: str,
    *,
    destination: PathLike,
    episodes: Iterable[SupportsIndex] | None,
    max_bytes: int | None = None,
    include_media: bool = False,
    root: PathLike | None = None,
    max_source_read_bytes: int = MAX_SOURCE_READ_BYTES,
) -> dict[str, JSON]:
    """What `prepare` would download, without downloading payloads or touching `destination`: {"local": the
    entrypoint, "files": [repository or archive paths], "bytes": their size, "read_bytes": source bytes read to select
    them}; None where it cannot be known without reading the source, or with include_media, whose media is not
    planned. A LeRobot source's metadata, within `max_bytes`, is downloaded into a temporary directory to plan from."""
    from tempfile import TemporaryDirectory

    selected, budget, destination, _ = _request(source, address, destination, episodes, max_bytes, include_media)
    if source.backend not in PREPARERS:
        raise DataError(f"{source.key}: no pinned Hub episode preparation")
    found: dict[str, JSON] = {}
    module, name = PREPARERS[source.backend]
    preparer = getattr(import_module(f".{module}", __package__), name)
    with TemporaryDirectory(prefix="epishelf-plan-") as staging:
        local = preparer(
            source, Path(staging), selected, budget, root=root, max_source_read_bytes=max_source_read_bytes, plan=found
        )
        local = destination / Path(local).relative_to(staging)
    if include_media:
        found.update(files=None, bytes=None)
    return {"local": str(local), **found}


def source_counts(source: Source, *, local_files_only: bool = False) -> dict[str, int]:
    """Upstream episode and frame totals from a pinned LeRobot Hub source's meta/info.json.

    Lazy: the first call downloads only that file into the Hub cache."""
    if source.backend != "lerobot" or source.revision is None:
        raise DataError(f"{source.key}: counts need a pinned LeRobot Hub source")
    episodes, frames = _source_totals(source.repo, source.revision, source.prefix + "meta/info.json", local_files_only)
    return {"episodes": episodes, "frames": frames}


@functools.cache
def _source_totals(repo: str, revision: str, filename: str, local_files_only: bool) -> tuple[int, int]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision, local_files_only=local_files_only)
    try:
        info = json.loads(Path(path).read_text())
        totals = (info["total_episodes"], info["total_frames"])
    except (ValueError, KeyError, TypeError) as error:
        raise DataError(f"{repo}@{revision}/{filename}: invalid source totals") from error
    if any(type(value) is not int or value < 0 for value in totals):
        raise DataError(f"{repo}@{revision}/{filename}: totals must be nonnegative integers")
    return totals


def _published_tars(
    lookup: Callable[[Iterable[str]], None], entries: Mapping[str, RepoFile], prefix: str, absent: Iterable[str]
) -> dict[str, list[str]]:
    """Selected files that a release publishes inside an uncompressed tar of one of their directories (RoboInter's
    `data/chunk-000.tar` holds `chunk-000/episode_000000.parquet`): {tar: [file]}. Files without one stay absent."""
    archives: dict[str, list[str]] = {}
    for name in absent:
        candidates = [
            f"{parent}.tar"
            for parent in PurePosixPath(name).parents
            if str(parent) != "." and str(parent).startswith(prefix) and str(parent) != prefix.rstrip("/")
        ]
        lookup(candidates)
        found = [c for c in candidates if c in entries and entries[c].lfs is not None]
        if found:
            archives.setdefault(found[0], []).append(name)
    return archives


PREPARERS = {  # backend -> (module, function) preparing selected episodes of a source, imported when used
    "agibot2026": ("preparers", "prepare_agibot2026"),
    "calvin": ("preparers", "prepare_calvin"),
    "cortex": ("preparation", "prepare_file"),
    "hdf5": ("preparation", "prepare_file"),
    "lerobot": ("preparation", "prepare_lerobot"),
    "robotwin": ("preparers", "prepare_robotwin"),
}


def _prepare(
    source: Source,
    *,
    destination: Path,
    episodes: list[int] | None,
    max_bytes: int,
    root: PathLike | None = None,
    max_source_read_bytes: int = MAX_SOURCE_READ_BYTES,
) -> Path:
    """The prepared entrypoint, from the preparer of the source's backend (`PREPARERS`). Each takes (source,
    destination, episodes (None: every episode), max_bytes, root=, max_source_read_bytes=, plan=) and returns the
    path to open; given a `plan` dict, it fills that with what it would download (see `plan`) and stops before."""
    if source.backend not in PREPARERS:
        raise DataError(f"{source.key}: no pinned Hub episode preparation")
    module, name = PREPARERS[source.backend]
    preparer = getattr(import_module(f".{module}", __package__), name)
    return preparer(source, destination, episodes, max_bytes, root=root, max_source_read_bytes=max_source_read_bytes)


def prepare_file(
    source: Source,
    destination: Path,
    episodes: Sequence[int] | None,
    max_bytes: int,
    *,
    root: PathLike | None = None,
    max_source_read_bytes: int | None = None,
    plan: dict[str, JSON] | None = None,
) -> Path:
    """The source's file itself (and its companions), checked to hold the episodes."""
    if source.revision is None:
        raise DataError(f"{source.key}: no pinned Hub episode preparation")
    if plan is not None:
        names = [source.path, *source.companions]
        entries = hub_files(source.repo, source.revision, names)
        if set(names) - entries.keys():
            raise FileNotFoundError(sorted(set(names) - entries.keys()))
        plan.update(files=names, bytes=sum(entries[n].size or 0 for n in names), read_bytes=0)
        return destination / source.path
    download_files(source.repo, source.revision, [source.path, *source.companions], destination, max_bytes=max_bytes)
    open_reader(destination / source.path, source.backend, episodes=episodes, **source.options)
    return destination / source.path


def prepare_lerobot(
    source: Source,
    destination: Path,
    episodes: Sequence[int] | None,
    max_bytes: int,
    *,
    root: PathLike | None = None,
    max_source_read_bytes: int | None = None,
    plan: dict[str, JSON] | None = None,
) -> Path:
    """Selected episodes' files (None: every episode the metadata lists) of a pinned LeRobot Hub source: metadata,
    data and videos (from published tars of their directories where the files are only there). Planning downloads
    the metadata only."""
    if source.revision is None:
        raise DataError(f"{source.key}: no pinned Hub episode preparation")
    prefix = source.prefix
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    dataset_root = destination / prefix
    revision = source.revision
    entries: dict[str, RepoFile] = {}  # pinned size and hash of each file asked about, looked up per path, not listed
    selected: list[str] = []

    def lookup(names: Iterable[str]) -> None:
        entries.update(hub_files(source.repo, revision, [n for n in names if n not in entries]))

    def fetch(names: Sequence[str]) -> None:
        proposed = list(dict.fromkeys(selected + list(names)))
        lookup(proposed)
        if any(n not in entries or entries[n].size is None for n in proposed):
            raise DataError("Pinned metadata references an absent or unknown-size file")
        if sum(entries[n].size for n in proposed) > max_bytes:
            raise DataError("Episode selection exceeds the acquisition budget; downloaded files remain reusable")
        download_files(source.repo, revision, names, destination, max_bytes=max_bytes)
        selected[:] = proposed

    fetch([prefix + "meta/info.json"])
    info = json.loads((dataset_root / "meta/info.json").read_text())
    rows: list[Row] = []
    if info["codebase_version"].startswith("v3."):
        entries.update(hub_folder(source.repo, revision, prefix + "meta/episodes"))
        for name_ in sorted(n for n in entries if n.startswith(prefix + "meta/episodes/") and n.endswith(".parquet")):
            fetch([name_])
            table = pq.read_table(destination / name_)
            rows.extend(row for row in table.to_pylist() if episodes is None or row["episode_index"] in episodes)
            if episodes is not None and set(episodes) == {r["episode_index"] for r in rows}:
                break
    else:
        fetch([prefix + "meta/episodes.jsonl"])
        with (dataset_root / "meta/episodes.jsonl").open() as f:
            rows = [
                row
                for line in f
                if line.strip()
                for row in [json.loads(line)]
                if episodes is None or row["episode_index"] in episodes
            ]
    if episodes is None:
        episodes = sorted({r["episode_index"] for r in rows})
    if not episodes or set(episodes) != {r["episode_index"] for r in rows}:
        raise DataError("Selected episodes are absent from the pinned metadata")
    payloads = []
    for row in rows:
        if info["codebase_version"].startswith("v3."):
            args = {"chunk_index": row["data/chunk_index"], "file_index": row["data/file_index"]}
        else:
            args = {
                "episode_index": row["episode_index"],
                "episode_chunk": row["episode_index"] // info.get("chunks_size", 1000),
            }
        payloads.append(prefix + info["data_path"].format(**args))
        for key, feature in info["features"].items():
            if feature["dtype"] != "video":
                continue
            if info["codebase_version"].startswith("v3."):
                args = {
                    "chunk_index": row[f"videos/{key}/chunk_index"],
                    "file_index": row[f"videos/{key}/file_index"],
                }
            payloads.append(prefix + info["video_path"].format(video_key=key, **args))
    payloads = list(dict.fromkeys(payloads))
    metadata = ("meta/tasks.parquet", "meta/tasks.jsonl", "meta/stats.json", "meta/modality.json")
    lookup(payloads + [prefix + n for n in metadata])
    optional = [prefix + n for n in metadata if prefix + n in entries]
    archives = _published_tars(lookup, entries, prefix, [n for n in payloads if n not in entries])
    archived = {member for members in archives.values() for member in members}
    payload_files = [n for n in payloads if n not in archived] + optional + list(archives)
    if plan is not None:
        lookup(payload_files)
        if any(n not in entries or entries[n].size is None for n in payload_files):
            raise DataError("Pinned metadata references an absent or unknown-size file")
        names = list(dict.fromkeys(selected + payload_files))
        plan.update(files=names, bytes=sum(entries[n].size for n in names), read_bytes=0)
        return dataset_root
    fetch(payload_files)
    download_bytes = sum(entries[n].size for n in selected)
    receipts: dict[str, JSON] = {}
    for tar, members in archives.items():
        parent = PurePosixPath(tar).parent
        materialize_tar(
            destination / tar,
            destination / parent,
            [str(PurePosixPath(m).relative_to(parent)) for m in members],
            max_output_bytes=max_bytes,
            max_read_bytes=entries[tar].size + tarfile.RECORDSIZE,  # the reader asks for whole records
        )
        lfs = entries[tar].lfs
        assert lfs is not None  # _published_tars takes LFS tars only
        receipts[tar] = {"size": entries[tar].size, "sha256": lfs.sha256, "members": members}
        (destination / tar).unlink()
        selected[:] = [n for n in selected if n != tar] + members
    # Publish selection only after every selected artifact has passed integrity checks.
    manifest = {
        "source": source.identity,
        "episodes": episodes,
        "files": selected,
        "coverage": "partial",
        "download_bytes": download_bytes,
        **({"archives": receipts} if receipts else {}),
    }
    atomic_json(dataset_root / SELECTION, manifest)
    return dataset_root

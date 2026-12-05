"""Explicit bounded acquisition; never called by sample access."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, TypeGuard

from .core import DataError
from .fsio import atomic_json, safe_target

if TYPE_CHECKING:
    from huggingface_hub.hf_api import RepoFile, RepoFolder

    from ._typing import JSON
    from .catalog.model import Source

ACQUISITION = "epishelf-acquisition.json"  # the files fetched by download_files, with their hashes
MIRROR = ".epishelf-mirror.json"  # at a mirrored repository's root: {path: content hash} of the files mirror wrote


def _is_file(item: RepoFile | RepoFolder) -> TypeGuard[RepoFile]:
    """A file, not a folder: only files have a size and a blob ID (checked by attribute, not class)."""
    return hasattr(item, "size") and hasattr(item, "blob_id")


def hub_files(repo_id: str, revision: str, names: Iterable[str]) -> dict[str, RepoFile]:
    """Size and content-hash entries of named files at a pinned Hub revision, keyed by path; absent files are left
    out. Asks for exactly these paths: a repository listing (`repo_info().siblings`) stops at 100,000 files."""
    from huggingface_hub import HfApi

    names = list(dict.fromkeys(names))
    entries = {}
    for start in range(0, len(names), 500):
        for item in HfApi().get_paths_info(
            repo_id, names[start : start + 500], repo_type="dataset", revision=revision
        ):
            if _is_file(item):
                entries[item.path] = item
    return entries


def hub_folder(repo_id: str, revision: str, folder: str) -> dict[str, RepoFile]:
    """Every file under a folder at a pinned Hub revision, keyed by path (a recursive listing of that folder)."""
    from huggingface_hub import HfApi

    return {
        item.path: item
        for item in HfApi().list_repo_tree(
            repo_id, path_in_repo=folder.rstrip("/"), recursive=True, repo_type="dataset", revision=revision
        )
        if _is_file(item)
    }


def _download_verified(repo_id: str, revision: str, entry: RepoFile, destination: Path) -> str:
    """Download one file to `destination / entry.path`; its digest, checked against the pinned size and Hub content
    hash (SHA-256 for LFS files, the Git blob ID otherwise)."""
    from huggingface_hub import hf_hub_download

    name = entry.path
    path = Path(hf_hub_download(repo_id, name, repo_type="dataset", revision=revision, local_dir=destination))
    digest = hashlib.sha256() if entry.lfs else hashlib.sha1()
    if not entry.lfs:
        digest.update(f"blob {entry.size}\0".encode())
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    expected = entry.lfs.sha256 if entry.lfs else entry.blob_id
    if path.stat().st_size != entry.size or digest.hexdigest() != expected:
        raise DataError(f"Integrity check failed: {name}")
    return digest.hexdigest()


def download_files(
    repo_id: str, revision: str, files: Iterable[str], destination: Path, *, max_bytes: int
) -> dict[str, JSON]:
    """Download an explicit pinned file set, verified by Hub's content hash."""
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Use an immutable 40-character Hub commit")
    files = tuple(dict.fromkeys(files))
    if not files or max_bytes <= 0:
        raise ValueError("Explicit files and positive max_bytes are required")
    for name in files:
        safe_target(destination, name)
    entries = hub_files(repo_id, revision, files)
    if set(files) - entries.keys():
        raise FileNotFoundError(sorted(set(files) - entries.keys()))
    sizes = [entries[n].size for n in files]
    if any(s is None for s in sizes):
        raise DataError("Upstream file sizes are unknown")
    if sum(sizes) > max_bytes:
        raise DataError(f"Selection is {sum(sizes)} bytes, exceeding {max_bytes}")
    hashes = {name: _download_verified(repo_id, revision, entries[name], destination) for name in files}
    manifest = {
        "repo_id": repo_id,
        "revision": revision,
        "files": hashes,
        "coverage": "partial",
        "selected_bytes": sum(sizes),
    }
    atomic_json(Path(destination) / ACQUISITION, manifest)
    return manifest


def _source_files(
    source: Source, label: str, listings: dict[tuple[str, str, str], dict[str, RepoFile]]
) -> tuple[dict[str, RepoFile], str]:
    """({path: entry} of the files a Hub source names at its commit, the prefix that file paths are relative to): the
    file `path` names, or every file under it. `listings` caches folder listings by (repo, revision, folder)."""
    assert source.revision is not None  # Hub sources only
    if source.path:
        single = hub_files(source.repo, source.revision, [source.path])
        if source.path in single:  # one file: globs see its name
            parent = PurePosixPath(source.path).parent
            return single, "" if parent == PurePosixPath(".") else f"{parent}/"
    key = (source.repo, source.revision, source.prefix)
    if key not in listings:
        listings[key] = hub_folder(source.repo, source.revision, source.prefix)
    if not listings[key]:
        raise DataError(f"{label}: no files at {source.url}")
    return listings[key], source.prefix


def mirror(
    sources: Mapping[str, Source],
    root: Path,
    *,
    max_bytes: int | None = None,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    dry_run: bool = False,
    max_workers: int = 8,
) -> dict[str, JSON]:
    """Plan, then download, the pinned Hub files of `sources` ({collection: Source}) to their repository paths under
    `root/hf/<org>/<repo>/`, where `Source.local_path(root)` finds them. `include` and `exclude` (fnmatch globs on
    paths relative to a source's path) narrow each source's files; companions are always kept. A file present with its
    pinned size is kept; one with another size, or one an earlier run mirrored with other content (a moved pin), is an
    error. Nothing downloads if the bytes still missing exceed `max_bytes` (None: no limit). `max_workers` files
    download at once."""
    if max_bytes is not None and max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    if max_workers < 1:
        raise ValueError("max_workers must be positive")
    for name, globs in (("include", include), ("exclude", exclude)):
        if isinstance(globs, str):
            raise TypeError(f"{name} is a list of glob patterns")
    if include is not None and not include:
        raise ValueError("include needs at least one glob pattern")
    for label, source in sources.items():
        if source.http:
            raise ValueError(
                f"{label}: {source.repo} is an HTTP archive, which is not downloaded whole; give episodes and local_dir"
            )
    listings: dict[tuple[str, str, str], dict[str, RepoFile]] = {}
    planned: dict[tuple[str, str], tuple[Source, RepoFile]] = {}  # (repo, path) -> (source, entry), each once
    matched: set[str] = set()
    collections: list[dict[str, JSON]] = []
    for label, source in sources.items():
        assert source.revision is not None  # HTTP sources were refused above
        found, prefix = _source_files(source, label, listings)
        names = [n for n in found if not any(fnmatchcase(n.removeprefix(prefix), g) for g in exclude or ())]
        if include is not None:
            hits = {n: {g for g in include if fnmatchcase(n.removeprefix(prefix), g)} for n in names}
            names = [n for n in names if hits[n]]
            matched.update(*hits.values())
        companions = hub_files(source.repo, source.revision, source.companions)
        if set(source.companions) - companions.keys():
            raise DataError(
                f"{label}: companions absent at {source.revision}: {sorted(set(source.companions) - companions.keys())}"
            )
        entries = {**{n: found[n] for n in names}, **companions}
        for name, entry in entries.items():
            if entry.size is None:
                raise DataError(f"{label}: upstream size of {name} is unknown")
            earlier = planned.setdefault((source.repo, name), (source, entry))
            if _content(earlier[1]) != _content(entry):
                raise DataError(f"{source.repo}/{name} differs between revisions {earlier[0].revision} and "
                                f"{source.revision}; download those collections separately")  # fmt: skip
        collections.append(
            {
                "collection": label,
                **source.identity,
                "local": str(source.local_path(root)),
                "files": len(entries),
                "bytes": sum(e.size or 0 for e in entries.values()),
            }
        )
    if include is not None and set(include) - matched:
        raise ValueError(f"No file matches {sorted(set(include) - matched)}")
    missing: list[tuple[Source, RepoFile, Path]] = []
    present_bytes = 0
    receipts: dict[Path, dict[str, str]] = {}  # per repository root: what earlier runs wrote
    for (repo, name), (source, entry) in planned.items():
        repo_root = replace(source, path="").local_path(root)
        if repo_root not in receipts:
            receipts[repo_root] = _read_receipt(repo_root)
        target = safe_target(repo_root, name)
        if not target.exists():
            missing.append((source, entry, repo_root))
        elif not target.is_file() or target.stat().st_size != entry.size:
            raise DataError(f"{target} exists but is not the pinned {entry.size}-byte file; remove it to mirror it")
        elif receipts[repo_root].get(name, _content(entry)[1]) != _content(entry)[1]:  # same size, another commit's
            raise DataError(f"{target} was mirrored from another revision than {source.revision}; remove it")
        else:
            present_bytes += entry.size or 0
    total = sum(e.size or 0 for _, e in planned.values())
    download = total - present_bytes
    plan: dict[str, JSON] = {
        "root": str(root),
        "collections": collections,
        "files": len(planned),
        "bytes": total,
        "present_files": len(planned) - len(missing),
        "present_bytes": present_bytes,
        "download_files": len(missing),
        "download_bytes": download,
        "max_bytes": max_bytes,
        "dry_run": dry_run,
    }
    if dry_run:
        return plan
    if max_bytes is not None and download > max_bytes:
        raise DataError(f"Downloading needs {download} more bytes ({total} selected, {present_bytes} present), "
                        f"exceeding max_bytes {max_bytes}; nothing was downloaded")  # fmt: skip
    written: set[Path] = set()
    lock = threading.Lock()

    def fetch(source: Source, entry: RepoFile, repo_root: Path) -> None:
        assert source.revision is not None  # HTTP sources were refused above
        try:
            _download_verified(source.repo, source.revision, entry, repo_root)
        except DataError:  # a rejected file must not pass as present, by its size, on a rerun
            (repo_root / entry.path).unlink(missing_ok=True)
            raise
        with lock:
            receipts[repo_root][entry.path] = _content(entry)[1]
            written.add(repo_root)

    for repo_root in {repo_root for _, _, repo_root in missing}:
        repo_root.mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(max_workers)
    try:
        for future in as_completed([pool.submit(fetch, *item) for item in missing]):
            future.result()  # the first failure to finish cancels what has not started
    finally:  # an interrupted run keeps the record of what it did write
        pool.shutdown(wait=True, cancel_futures=True)
        for repo_root in written:
            atomic_json(repo_root / MIRROR, dict(sorted(receipts[repo_root].items())))
    return plan


def _read_receipt(repo_root: Path) -> dict[str, str]:
    import json

    path = repo_root / MIRROR
    return json.loads(path.read_text()) if path.is_file() else {}


def _content(entry: RepoFile) -> tuple[int | None, str]:
    """What identifies a file's content: its size and Hub content hash."""
    return entry.size, entry.lfs.sha256 if entry.lfs else entry.blob_id

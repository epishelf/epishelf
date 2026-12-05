"""Explicit bounded acquisition; never called by sample access."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, TypeGuard

from .core import DataError
from .fsio import atomic_json, safe_target

if TYPE_CHECKING:
    from huggingface_hub.hf_api import RepoFile, RepoFolder

    from ._typing import JSON

ACQUISITION = "epishelf-acquisition.json"  # the files fetched by download_files, with their hashes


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


def download_files(
    repo_id: str, revision: str, files: Iterable[str], destination: Path, *, max_bytes: int
) -> dict[str, JSON]:
    """Download an explicit pinned file set, verified by Hub's content hash."""
    from huggingface_hub import hf_hub_download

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
    hashes = {}
    for name in files:
        path = Path(hf_hub_download(repo_id, name, repo_type="dataset", revision=revision, local_dir=destination))
        entry = entries[name]
        digest = hashlib.sha256() if entry.lfs else hashlib.sha1()
        if not entry.lfs:
            digest.update(f"blob {entry.size}\0".encode())
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        expected = entry.lfs.sha256 if entry.lfs else entry.blob_id
        if path.stat().st_size != entry.size or digest.hexdigest() != expected:
            raise DataError(f"Integrity check failed: {name}")
        hashes[name] = digest.hexdigest()
    manifest = {
        "repo_id": repo_id,
        "revision": revision,
        "files": hashes,
        "coverage": "partial",
        "selected_bytes": sum(sizes),
    }
    atomic_json(Path(destination) / ACQUISITION, manifest)
    return manifest

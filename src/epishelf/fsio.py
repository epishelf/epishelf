"""File helpers shared by preparation, conversion and layers."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import pyarrow as pa

from .core import DataError

if TYPE_CHECKING:
    from ._typing import JSON, PathLike


def safe_name(name: str) -> str:
    """Reject a member name that is absolute, climbs with `..` or holds a backslash, before any path is built."""
    part = PurePosixPath(name)
    if part.is_absolute() or ".." in part.parts or "\\" in name:
        raise DataError(f"Unsafe member path: {name}")
    return name


def resolve_within(root: PathLike, relative: PathLike, message: str) -> Path:
    """`root / relative` resolved (symlinks followed), which must lie inside resolved `root`, else DataError(message)."""
    root = Path(root).resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise DataError(message)
    return target


def safe_target(root: PathLike, name: str) -> Path:
    """Where member `name` lands under `root`: a safe name (`safe_name`) that resolves inside the root."""
    return resolve_within(root, safe_name(name), f"Path escapes target: {name}")


def sha256_file(path: PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: PathLike, value: JSON) -> None:
    """Write `value` as JSON to `path` through a synced temporary file: readers see the old file or the new one."""
    path = Path(path)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            json.dump(value, out, indent=2)
            out.flush()
            os.fsync(out.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def publish_file(target: PathLike, blocks: Iterable[bytes], *, differs: str) -> tuple[str, int]:
    """Stream `blocks` (bytes) into a synced temporary file beside `target`, then hard-link it to `target`: a crash
    leaves no partial file there. An existing `target` must hold the same bytes (size and SHA-256), else
    DataError(differs). An error raised by `blocks` leaves `target` untouched. -> (SHA-256 hex digest, size)."""
    target = Path(target)
    digest, size = hashlib.sha256(), 0
    with NamedTemporaryFile(dir=target.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            for block in blocks:
                size += len(block)
                digest.update(block)
                out.write(block)
            out.flush()
            os.fsync(out.fileno())
            if target.exists():
                if target.stat().st_size != size or sha256_file(target) != digest.hexdigest():
                    raise DataError(differs)
            else:
                os.link(temp, target)
        finally:
            temp.unlink(missing_ok=True)
    return digest.hexdigest(), size


def write_arrow(path: PathLike, table: pa.Table, rows: int | None = None) -> None:
    """`table` as an Arrow IPC stream file. With `rows`, as record batches of that many rows, each combined from the
    table's chunks on its own: memory stays bounded and the bytes do not depend on how the table was chunked."""
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        if rows is None:
            writer.write_table(table)
            return
        for start in range(0, max(len(table), 1), rows):
            writer.write_table(table.slice(start, rows).combine_chunks())

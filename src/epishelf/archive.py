"""Resumable, bounded archive materialization; source archives remain read-only."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tarfile
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, BinaryIO

from .core import DataError
from .fsio import atomic_json, publish_file, safe_name, safe_target, sha256_file

if TYPE_CHECKING:
    from ._typing import JSON, PathLike
    from .rangeio import HTTPRangeFile


class ReadBudget:
    def __init__(self, source: BinaryIO, limit: int) -> None:
        self.source, self.limit, self.bytes_read = source, limit, 0

    def read(self, size: int = -1) -> bytes:
        remaining = self.limit - self.bytes_read
        if size < 0 or size > remaining:
            raise DataError("Archive compressed-input budget exceeded")
        data = self.source.read(size)
        self.bytes_read += len(data)
        return data

    def tell(self) -> int:
        return self.source.tell()

    def seek(self, offset: int, whence: int = 0) -> int:
        return self.source.seek(offset, whence)


def index_tar_videos(path: PathLike, *, max_read_bytes: int) -> tuple[dict[str, dict[str, int]], int]:
    """Index only video members of an uncompressed tar using header seeks."""
    result = {}
    with Path(path).open("rb") as raw:
        limited = ReadBudget(raw, max_read_bytes)
        with tarfile.open(fileobj=limited, mode="r:") as archive:  # ty: ignore[no-matching-overload]  # typeshed's tar fileobj also needs write and close; reading needs neither
            for info in archive:
                if info.isfile() and info.name.endswith(".mp4"):
                    safe_name(info.name)
                    if info.name in result:
                        raise DataError("Duplicate source tar video member")
                    result[info.name] = {"offset": info.offset_data, "size": info.size}
                archive.members.clear()
        return result, limited.bytes_read


def copy_tar_video(path: PathLike, entry: dict[str, int], target: PathLike, *, max_bytes: int) -> dict[str, str | int]:
    """Copy a member located by the current source index, with bounded payload I/O."""
    if entry["size"] > max_bytes:
        raise DataError("Selected tar video exceeds output/read budget")
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)

    def blocks(source: BinaryIO) -> Iterator[bytes]:
        source.seek(entry["offset"])
        remaining = entry["size"]
        while remaining:
            block = source.read(min(1024**2, remaining))
            if not block:
                raise DataError("Truncated tar payload")
            remaining -= len(block)
            yield block

    with Path(path).open("rb") as source:
        sha256, _ = publish_file(target, blocks(source), differs="Existing tar video differs from the source")
    return {"sha256": sha256, "size": entry["size"]}


def materialize_zip(
    source: PathLike | HTTPRangeFile, destination: PathLike, members: Iterable[str], *, max_output_bytes: int
) -> dict[str, JSON]:
    """Extract selected ZIP members without retaining another archive copy.

    ``source`` may be a local path or a budgeted seekable HTTP range object.
    Each completed file gets a hash receipt, allowing interrupted work to resume.
    The caller owns dataset-level locking and completion publication.
    """
    with zipfile.ZipFile(source) as archive:
        names = list(dict.fromkeys(members))
        infos = [archive.getinfo(name) for name in names]
        if sum(info.file_size for info in infos) > max_output_bytes:
            raise DataError("Selected ZIP members exceed the output budget")
        if any(info.is_dir() or stat.S_ISLNK(info.external_attr >> 16) for info in infos):
            raise DataError("Only regular ZIP files may be materialized")
        result = {}
        for info in sorted(infos, key=lambda item: item.header_offset):
            target = safe_target(destination, info.filename)
            receipt = safe_target(
                destination,
                ".epishelf-receipts/" + hashlib.sha256(info.filename.encode()).hexdigest() + ".json",
            )
            identity = {"member": info.filename, "size": info.file_size, "crc32": info.CRC}
            if target.exists():
                saved = json.loads(receipt.read_text()) if receipt.is_file() else None
                if (
                    saved is None
                    or saved["identity"] != identity
                    or target.stat().st_size != info.file_size
                    or sha256_file(target) != saved["sha256"]
                ):
                    raise DataError(f"Existing archive member has no valid receipt: {target}")
                result[info.filename] = saved
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            receipt.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with NamedTemporaryFile(dir=target.parent, delete=False) as out:
                temp = Path(out.name)
                try:
                    with archive.open(info) as opened:
                        count = 0
                        for block in iter(lambda: opened.read(1024**2), b""):
                            count += len(block)
                            if count > info.file_size:
                                raise DataError("ZIP member exceeds declared size")
                            digest.update(block)
                            out.write(block)
                    if count != info.file_size:
                        raise DataError("Truncated ZIP member")
                    out.flush()
                    os.fsync(out.fileno())
                    saved = {"identity": identity, "sha256": digest.hexdigest()}
                    # Receipt first: a crash leaves either reusable content or a
                    # harmless receipt whose target still needs acquisition.
                    atomic_json(receipt, saved)
                    os.link(temp, target)
                    result[info.filename] = saved
                finally:
                    temp.unlink(missing_ok=True)
        return result


def materialize_tar(
    source: PathLike, destination: PathLike, members: Iterable[str], *, max_output_bytes: int, max_read_bytes: int
) -> dict[str, JSON]:
    """One bounded forward scan of a compressed local tar; no full extraction."""
    requested = set(members)
    if not requested or min(max_output_bytes, max_read_bytes) <= 0:
        raise ValueError("Explicit members and positive budgets are required")
    for name in requested:
        safe_target(destination, name)
    result, written = {}, 0
    with Path(source).open("rb") as raw:
        limited = ReadBudget(raw, max_read_bytes)
        with tarfile.open(fileobj=limited, mode="r|*") as archive:  # ty: ignore[no-matching-overload]  # typeshed's tar fileobj also needs write and close; reading needs neither
            for info in archive:
                if info.name not in requested:
                    continue
                if not info.isfile() or written + info.size > max_output_bytes:
                    raise DataError("Tar member is not regular or exceeds output budget")
                target = safe_target(destination, info.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(info) as opened:
                    sha256, _ = publish_file(
                        target,
                        iter(lambda: opened.read(1024**2), b""),
                        differs=f"Existing tar member disagrees with source: {target}",
                    )
                result[info.name] = {"size": info.size, "sha256": sha256}
                written += info.size
                requested.remove(info.name)
                if not requested:
                    break
        if requested:
            raise DataError(f"Missing selected tar members: {sorted(requested)}")
        return {
            "files": result,
            "compressed_read_bytes": limited.bytes_read,
            "output_bytes": written,
        }

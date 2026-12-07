"""Unpackers of whole downloads (`UNPACKERS` in acquire.py): sources shipped inside packaging are unpacked into the
publisher's own file layout, which readers then read. MolmoBot-Data ships per-house tars compressed with zstd, packed
into shard tars; they are unpacked as the publisher's bulk_download.py does, into `<config>/part<N>/<split>/`. A
directory of ZIP archives (RoboTwin 2.0, DOMINO) becomes a directory per archive."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import threading
import zipfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq

from .acquire import _download_verified, _hash, glob_match, hub_files, hub_folder
from .core import DataError
from .fsio import safe_name, safe_target
from .rangeio import range_stream

if TYPE_CHECKING:
    from http.client import HTTPResponse

    from ._typing import JSON
    from .catalog.model import Source

RECEIPTS = ".epishelf-unpack"  # in an unpacked mirror: per source, `<split>.jsonl`, the packages unpacked there
_PACKAGE = re.compile(r".+_(house_\d+|valid_trajectory_index\.json|aggregated_stats\.json)\.tar\.zst")
_UNPROCESSED = (
    "the publisher did not post-process this part (no valid_trajectory_index.json): its files have no valid mask and "
    "name no videos"
)
_BLOCK = 1 << 20


def _fetch(repo: str, revision: str, name: str, start: int, stop: int) -> AbstractContextManager[HTTPResponse]:
    """Bytes [start, stop) of a file at a pinned Hub revision, streamed in one request."""
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    url = hf_hub_url(repo, name, repo_type="dataset", revision=revision)
    return range_stream(url, start, stop, build_hf_headers())  # the user's token, as every other Hub request


@dataclass
class _Run:
    """One request: bytes [start, stop) of a shard holding `packages` (index rows, by offset); `sha256` when the run
    is the whole shard, whose Hub hash is then checked."""

    shard: str
    start: int
    stop: int
    packages: list[dict[str, Any]]
    sha256: str | None = None


@dataclass
class _Receipt:
    """The packages of one source unpacked into a mirror, as JSON lines: the source identity, then one line per
    package ({key: "part<N>/<package>", shard, offset, size, part, files}) appended and synced once it is in place. A
    torn last line (an interrupted append) is ignored."""

    path: Path
    identity: dict[str, Any]
    packages: dict[str, Any] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    index: tuple[Path, bytes] | None = None  # where the verified package index goes in the mirror, and its bytes

    def save(self, key: str, entry: dict[str, Any]) -> None:
        with self.lock:
            lines = [] if self.path.is_file() else [self.identity]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as out:
                out.write("".join(json.dumps(line) + "\n" for line in [*lines, {"key": key, **entry}]))
                out.flush()
                os.fsync(out.fileno())
            self.packages[key] = entry


def unpack_molmobot(
    sources: Mapping[str, Source],
    root: Path,
    *,
    max_bytes: int | None,
    include: Sequence[str] | None,
    exclude: Sequence[str] | None,
    dry_run: bool,
    max_workers: int,
) -> dict[str, JSON]:
    """Plan, then unpack, the selected house packages of MolmoBot-Data splits. `include` / `exclude` are globs on
    `part<N>/<split>/house_<N>` (relative to the configuration's directory); a part's trajectory index and statistics
    packages come with any house of it. Parts without a trajectory index are skipped (the publisher did not
    post-process them). Each request covers a run of adjacent selected packages of a shard, a whole shard when all of
    its packages are selected; `max_bytes` bounds the bytes requested."""
    matched: set[str] = set()
    collections: list[dict[str, JSON]] = []
    work: list[tuple[Source, Path, str, _Receipt, _Run]] = []
    receipts: list[_Receipt] = []
    for label, source in sources.items():
        row, runs, receipt, local, split = _plan(label, source, root, include, exclude, matched)
        receipts.append(receipt)
        collections.append(row)
        work += [(source, local, split, receipt, run) for run in runs]
    if include is not None and set(include) - matched:
        raise ValueError(f"No package matches {sorted(set(include) - matched)}")
    download = sum(run.stop - run.start for *_, run in work)
    plan: dict[str, JSON] = {
        "root": str(root),
        "collections": collections,
        "packages": sum(c["packages"] for c in collections),
        "bytes": sum(c["bytes"] for c in collections),
        "inflated_bytes": sum(c["inflated_bytes"] for c in collections),
        "present_packages": sum(c["present_packages"] for c in collections),
        "download_packages": sum(len(run.packages) for *_, run in work),
        "download_requests": len(work),
        "download_bytes": download,
        "max_bytes": max_bytes,
        "dry_run": dry_run,
    }
    if dry_run:
        return plan
    if max_bytes is not None and download > max_bytes:
        raise DataError(f"Unpacking needs {download} bytes requested, exceeding max_bytes {max_bytes}; nothing was "
                        "downloaded")  # fmt: skip
    for path, data in (r.index for r in receipts if r.index):
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_name(path.name + ".partial")
        staged.write_bytes(data)
        os.replace(staged, path)
    pool = ThreadPoolExecutor(max_workers)
    try:
        for future in as_completed([pool.submit(_unpack_run, *item) for item in work]):
            future.result()  # the first failure to finish cancels what has not started
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return plan


def _plan(
    label: str, source: Source, root: Path, include: Sequence[str] | None, exclude: Sequence[str] | None, matched: set
) -> tuple[dict[str, JSON], list[_Run], _Receipt, Path, str]:
    """One source's plan row, its requests still to make, its receipt, its unpacked directory and split."""
    assert source.revision is not None  # a Hub source
    split = source.options["split"]
    local = source.local_path(root)
    (index_name,) = source.companions
    entries = hub_files(source.repo, source.revision, [index_name])
    if index_name not in entries:
        raise DataError(f"{label}: {index_name} absent at {source.revision}")
    with tempfile.TemporaryDirectory() as temporary:  # fetched and verified for planning; installed when unpacking
        _download_verified(source.repo, source.revision, entries[index_name], Path(temporary))
        index = (Path(temporary) / index_name).read_bytes()
    rows = pq.read_table(pa.BufferReader(index)).to_pylist()
    for r in rows:
        found = _PACKAGE.fullmatch(r["path"])
        r["member"], r["shard"] = (found[1] if found else None), f"{source.path}/{r['shard_id']:05d}.tar"
        r["key"] = f"part{r['part']}/{r['path']}"
    processed = {r["part"] for r in rows if r["member"] == "valid_trajectory_index.json"}
    houses = []
    for r in rows:
        if r["member"] is None or not r["member"].startswith("house_"):
            continue
        name = f"part{r['part']}/{split}/{r['member']}"
        hits = {g for g in include if glob_match(name, g)} if include is not None else {""}
        matched |= hits - {""}
        if hits and not any(glob_match(name, g) for g in exclude or ()):
            houses.append(r)
    skipped: dict[int, int] = {}
    for r in houses:
        if r["part"] not in processed:
            skipped[r["part"]] = skipped.get(r["part"], 0) + 1
    houses = [r for r in houses if r["part"] in processed]
    if not houses and skipped:
        raise DataError(f"{label}: the selection holds only parts {sorted(skipped)}, which {_UNPROCESSED}")
    parts = {r["part"] for r in houses}
    selected = houses + [
        r for r in rows if r["part"] in parts and r["member"] and not r["member"].startswith("house_")
    ]
    receipt = _receipt(local, split, source)
    present = {r["key"] for r in selected if _present(receipt, r, local)}
    missing = sorted((r for r in selected if r["key"] not in present), key=lambda r: (r["shard_id"], r["offset"]))
    runs = _runs(source, rows, missing)
    row: dict[str, JSON] = {
        "collection": label,
        **source.identity,
        "local": str(local),
        "index_bytes": len(index),  # fetched to plan, whatever the budget
        "packages": len(selected),
        "bytes": sum(r["size"] for r in selected),
        "inflated_bytes": sum(r["inflated_size"] for r in selected),  # as indexed
        "present_packages": len(present),
        "skipped": [{"part": p, "packages": n, "reason": _UNPROCESSED} for p, n in sorted(skipped.items())],
    }
    receipt.index = (replace(source, path="", unpack=None).local_path(root) / index_name, index)
    return row, runs, receipt, local, split


def _receipt(local: Path, split: str, source: Source) -> _Receipt:
    path = local / RECEIPTS / f"{split}.jsonl"
    identity = {"schema": "epishelf/unpack@1", **source.identity}
    receipt = _Receipt(path, identity)
    if not path.is_file():
        return receipt
    lines = path.read_text().split("\n")
    saved = json.loads(lines[0])
    if saved != identity:
        raise DataError(f"{path}: unpacked from {saved.get('revision')}, not {source.revision}; remove {local}")
    for i, line in enumerate(lines[1:], 1):
        try:
            entry = json.loads(line)
        except ValueError:
            if i < len(lines) - 1:
                raise DataError(f"{path}: line {i + 1} is damaged") from None
            continue  # an interrupted append
        receipt.packages[entry.pop("key")] = entry
    return receipt


def _present(receipt: _Receipt, row: dict[str, Any], local: Path) -> bool:
    """Whether the receipt records the package, from the same shard place, with every file at its size."""
    entry = receipt.packages.get(row["key"])
    if entry is None or (entry["shard"], entry["offset"], entry["size"]) != (row["shard"], row["offset"], row["size"]):
        return False
    return all((local / f).is_file() and (local / f).stat().st_size == n for f, n in entry["files"].items())


def _runs(source: Source, rows: list[dict[str, Any]], missing: list[dict[str, Any]]) -> list[_Run]:
    """The requests fetching `missing`: per shard, each run of packages adjacent in the shard, or the whole shard
    (hash checked) when every package of it is missing."""
    assert source.revision is not None  # a Hub source
    wanted = {id(r) for r in missing}
    by_shard: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_shard.setdefault(r["shard"], []).append(r)
    runs: list[_Run] = []
    whole: list[_Run] = []
    for shard in sorted({r["shard"] for r in missing}):
        members = sorted(by_shard[shard], key=lambda r: r["offset"])
        packages = [r for r in members if r["member"]]
        if all(id(r) in wanted for r in packages):
            whole.append(_Run(shard, 0, 0, packages))
            continue
        previous = None  # the run of the member before, if it is being fetched
        for r in members:
            if id(r) not in wanted:
                previous = None
            elif previous is not None:
                previous.packages.append(r)
                previous.stop = r["offset"] + r["size"]
            else:
                previous = _Run(shard, r["offset"] - tarfile.BLOCKSIZE, r["offset"] + r["size"], [r])
                runs.append(previous)
    if whole:
        entries = hub_files(source.repo, source.revision, [run.shard for run in whole])
        for run in whole:
            entry = entries[run.shard]
            if entry.lfs is None or entry.size is None:
                raise DataError(f"{run.shard}: no LFS hash at {source.revision}")
            run.stop, run.sha256 = entry.size, entry.lfs.sha256
    return runs + whole


class _Stream(io.RawIOBase):
    """A response read from byte `position` of its file: bytes counted, and hashed when a hasher is given."""

    def __init__(self, raw: HTTPResponse, position: int, hasher: Any) -> None:
        self.raw, self.position, self.hasher = raw, position, hasher

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        count = self.raw.readinto(buffer)
        if self.hasher is not None:
            self.hasher.update(memoryview(buffer)[:count])
        self.position += count
        return count

    def exact(self, size: int) -> bytes:
        data = bytearray()
        while len(data) < size:
            chunk = self.read(min(_BLOCK, size - len(data)))
            if not chunk:
                raise DataError(f"The response ended {size - len(data)} bytes early")
            data += chunk
        return bytes(data)

    def skip_to(self, position: int) -> None:
        while self.position < position:
            self.exact(min(_BLOCK, position - self.position))


class _Limit(io.RawIOBase):
    """The next `left` bytes of a stream."""

    def __init__(self, stream: _Stream, left: int) -> None:
        self.stream, self.left = stream, left

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer)[: self.left]
        count = self.stream.readinto(view) if len(view) else 0
        if len(view) and not count:
            raise DataError(f"The response ended {self.left} bytes before the end of a package")
        self.left -= count
        return count


def _unpack_run(source: Source, local: Path, split: str, receipt: _Receipt, run: _Run) -> None:
    """Fetch one run and unpack its packages: each into a temporary directory, checked (outer tar header, size,
    zstd decoding, inner tar), then renamed into place and recorded. A whole shard's packages are published only once
    the shard's SHA-256 matches its Hub hash."""
    assert source.revision is not None  # a Hub source
    pending = []
    with _fetch(source.repo, source.revision, run.shard, run.start, run.stop) as response:
        stream = _Stream(response, run.start, hashlib.sha256() if run.sha256 else None)
        for row in run.packages:
            stream.skip_to(row["offset"] - tarfile.BLOCKSIZE)
            try:
                header = tarfile.TarInfo.frombuf(stream.exact(tarfile.BLOCKSIZE), "utf-8", "surrogateescape")
            except tarfile.HeaderError as error:
                raise DataError(
                    f"{run.shard}@{row['offset']}: the tar header of {row['path']} is damaged ({error})"
                ) from error
            if header.size != row["size"] or not header.name or not row["path"].startswith(header.name):
                raise DataError(
                    f"{run.shard}@{row['offset']}: holds {header.name} ({header.size} bytes), not {row['path']}"
                )
            staged = local / RECEIPTS / "partial" / split / row["key"]
            pending.append((row, staged, _extract(_Limit(stream, row["size"]), staged, row)))
            if run.sha256 is None:
                _publish(receipt, local, split, *pending.pop())
        stream.skip_to(run.stop)
    if run.sha256 is not None:
        digest = stream.hasher.hexdigest()
        if digest != run.sha256:
            for _, staged, _ in pending:
                shutil.rmtree(staged, ignore_errors=True)
            raise DataError(f"{run.shard}: SHA-256 {digest}, the Hub says {run.sha256}")
        for item in pending:
            _publish(receipt, local, split, *item)


def _extract(package: _Limit, staged: Path, row: dict[str, Any]) -> dict[str, int]:
    """One zstd-compressed tar package, streamed into `staged` (replacing any earlier attempt): {member: size}."""
    shutil.rmtree(staged, ignore_errors=True)
    staged.mkdir(parents=True)
    files: dict[str, int] = {}
    try:
        stream = pa.CompressedInputStream(pa.PythonFile(package, mode="r"), "zstd")
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for info in archive:
                safe_name(info.name)
                if info.isdir():
                    continue
                if not info.isfile():
                    raise DataError(f"{row['path']}: {info.name} is not a regular file")
                target = safe_target(staged, info.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                opened = archive.extractfile(info)
                assert opened is not None  # a regular file
                with target.open("wb") as out:
                    shutil.copyfileobj(opened, out, _BLOCK)
                files[info.name] = info.size
        while stream.read(_BLOCK):  # the tar's trailing blocks
            pass
        if package.left:
            raise DataError(f"{row['path']}: {package.left} compressed bytes after the end of its tar")
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    if not files:
        raise DataError(f"{row['path']}: no files")
    return files


def _publish(
    receipt: _Receipt, local: Path, split: str, row: dict[str, Any], staged: Path, files: dict[str, int]
) -> None:
    """Rename a staged package's top-level entries into `part<N>/<split>/` (replacing what an unrecorded earlier
    attempt left), then record it."""
    destination = local / f"part{row['part']}" / split
    destination.mkdir(parents=True, exist_ok=True)
    for entry in sorted(staged.iterdir()):
        target = destination / entry.name
        if target.is_dir():
            shutil.rmtree(target)
        os.replace(entry, target)
    shutil.rmtree(staged)
    prefix = f"part{row['part']}/{split}"
    receipt.save(
        row["key"],
        {
            "shard": row["shard"],
            "offset": row["offset"],
            "size": row["size"],
            "part": row["part"],
            "files": {f"{prefix}/{name}": size for name, size in sorted(files.items())},
        },
    )


def unpack_zip_files(
    sources: Mapping[str, Source],
    root: Path,
    *,
    max_bytes: int | None,
    include: Sequence[str] | None,
    exclude: Sequence[str] | None,
    dry_run: bool,
    max_workers: int,
) -> dict[str, JSON]:
    """Plan, then unpack, the ZIP archives under each source's path: `<a>/<b>.zip` becomes the directory `<a>/<b>/`,
    holding the archive's single top-level directory's files (whatever that directory is called) or, without one, its
    members. `include` / `exclude` are globs on `<a>/<b>`. Each archive is downloaded whole, checked against its Hub
    hash and its members' CRCs, unpacked beside the mirror and renamed into place; `max_bytes` bounds the bytes
    downloaded."""
    matched: set[str] = set()
    collections: list[dict[str, JSON]] = []
    work: list[tuple[Source, Path, _Receipt, str, Any]] = []
    for label, source in sources.items():
        assert source.revision is not None  # a Hub source
        local = source.local_path(root)
        receipt = _receipt(local, "zip", source)
        selected = []
        for name, entry in sorted(hub_folder(source.repo, source.revision, source.prefix).items()):
            if not name.endswith(".zip"):
                continue
            key = name.removeprefix(source.prefix).removesuffix(".zip")
            hits = {g for g in include if glob_match(key, g)} if include is not None else {""}
            matched |= hits - {""}
            if hits and not any(glob_match(key, g) for g in exclude or ()):
                if entry.size is None:
                    raise DataError(f"{label}: upstream size of {name} is unknown")
                selected.append((key, entry))
        present = [key for key, entry in selected if _zip_present(receipt, key, entry, local)]
        for key, _ in selected:
            if key not in present and key not in receipt.packages and (local / key).exists():
                raise DataError(f"{local / key} exists but download did not unpack it; remove it to download it")
        work += [(source, local, receipt, key, entry) for key, entry in selected if key not in present]
        collections.append(
            {
                "collection": label,
                **source.identity,
                "local": str(local),
                "files": len(selected),
                "bytes": sum(entry.size for _, entry in selected),
                "present_files": len(present),
            }
        )
    if include is not None and set(include) - matched:
        raise ValueError(f"No archive matches {sorted(set(include) - matched)}")
    if not sum(c["files"] for c in collections):
        raise DataError("No ZIP archive in the selection")
    download = sum(entry.size for *_, entry in work)
    plan: dict[str, JSON] = {
        "root": str(root),
        "collections": collections,
        "files": sum(c["files"] for c in collections),
        "bytes": sum(c["bytes"] for c in collections),
        "present_files": sum(c["present_files"] for c in collections),
        "download_files": len(work),
        "download_bytes": download,
        "max_bytes": max_bytes,
        "dry_run": dry_run,
    }
    if dry_run:
        return plan
    if max_bytes is not None and download > max_bytes:
        raise DataError(f"Unpacking needs {download} bytes downloaded, exceeding max_bytes {max_bytes}; nothing was "
                        "downloaded")  # fmt: skip
    stage = f"zip-{os.getpid()}-{threading.get_ident()}"  # this call's own staging, beside other downloads'
    pool = ThreadPoolExecutor(max_workers)
    try:
        for future in as_completed([pool.submit(_unpack_zip, *item, stage) for item in work]):
            future.result()  # the first failure to finish cancels what has not started
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        for local in {item[1] for item in work}:
            shutil.rmtree(local / RECEIPTS / "partial" / stage, ignore_errors=True)
    return plan


def _zip_present(receipt: _Receipt, key: str, entry: Any, local: Path) -> bool:
    """Whether the receipt records this archive (by its Hub hash) with every unpacked file at its size."""
    found = receipt.packages.get(key)
    if found is None or found["hash"] != _hash(entry):
        return False
    return all(
        (local / key / f).is_file() and (local / key / f).stat().st_size == n for f, n in found["files"].items()
    )


def _unpack_zip(source: Source, local: Path, receipt: _Receipt, key: str, entry: Any, stage: str) -> None:
    """Download one archive (hash checked), unpack it into a temporary directory (CRCs checked as members are read),
    rename that to `local/key` (replacing a recorded earlier copy that lost files) and record it."""
    assert source.revision is not None  # a Hub source
    staged = local / RECEIPTS / "partial" / stage / key
    shutil.rmtree(staged, ignore_errors=True)
    try:
        _download_verified(source.repo, source.revision, entry, staged / "archive")
        files: dict[str, int] = {}
        with zipfile.ZipFile(staged / "archive" / entry.path) as archive:
            members = [i for i in archive.infolist() if not i.is_dir()]
            tops = {i.filename.split("/", 1)[0] for i in members}
            nested = len(tops) == 1 and all("/" in i.filename for i in members)
            for info in members:
                name = info.filename.split("/", 1)[1] if nested else info.filename
                target = safe_target(staged / "files", name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as opened, target.open("wb") as out:
                    shutil.copyfileobj(opened, out, _BLOCK)
                files[name] = info.file_size
        if not files:
            raise DataError(f"{entry.path}: no files")
        target = local / key
        shutil.rmtree(target, ignore_errors=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staged / "files", target)
    finally:
        shutil.rmtree(staged, ignore_errors=True)
    receipt.save(key, {"archive": entry.path, "hash": _hash(entry), "size": entry.size, "files": files})

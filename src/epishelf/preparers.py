"""Source-specific bounded preparation steps (RoboTwin ZIPs, AgiBot World 2026 archives, CALVIN archives, Cortex
media), each a `PREPARERS` entry in preparation.py except Cortex media, which follows a source's `media_preparation`."""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
import zipfile
from collections.abc import Iterator, Sequence
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import IO, TYPE_CHECKING, Protocol
from urllib.request import Request, urlopen

import numpy as np

from .acquire import download_files
from .archive import copy_tar_video, index_tar_videos, materialize_tar, materialize_zip
from .core import DataError
from .dataset import SELECTION
from .fsio import atomic_json, publish_file, safe_target
from .rangeio import HTTPRangeFile

if TYPE_CHECKING:
    from ._typing import JSON, PathLike, Row
    from .catalog.model import MediaPreparation, Source

    class _MediaPreparer(Protocol):
        def __call__(
            self,
            preparation: MediaPreparation,
            rows: Sequence[Row],
            cameras: Sequence[str],
            media: Path,
            /,
            *,
            max_bytes: int,
            root: PathLike | None,
            max_source_read_bytes: int,
        ) -> None: ...


MEDIA = "epishelf-media.json"  # how prepared Cortex media was obtained


def prepare_robotwin(
    source: Source,
    destination: Path,
    episodes: Sequence[int],
    max_bytes: int,
    *,
    root: PathLike | None = None,
    max_source_read_bytes: int | None = None,
) -> Path:
    """Selected episodes of one RoboTwin task/config (`source.path`, the directory its archive `<path>.zip` unpacks
    to): copied from the local mirror when it holds that directory, else read from the archive by HTTP range
    requests."""
    from huggingface_hub import hf_hub_url

    native, local = destination / "native", source.local_path(root)
    config = PurePosixPath(source.path).name
    selection: dict[str, JSON] = {
        "source": source.identity,
        "episodes": episodes,
        "coverage": "partial",
        "projection": "selected native HDF5 fields and episode instructions; other archive assets not materialized",
        "source_archive_stem": config,
    }
    if local.is_dir():
        members = []
        for eid in episodes:
            if not (local / f"data/episode{eid}.hdf5").is_file():
                raise DataError(f"Unknown RoboTwin episode {eid}")
            members += [f"data/episode{eid}.hdf5", f"instructions/episode{eid}.json"]
        members = [n for n in members if (local / n).is_file()]
        if sum((local / n).stat().st_size for n in members) > max_bytes:
            raise DataError("Selected RoboTwin episodes exceed the byte budget")
        hashes = {}
        for name in members:
            target = safe_target(native / config, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with (local / name).open("rb") as opened:
                blocks = iter(lambda opened=opened: opened.read(1024**2), b"")
                digest, _ = publish_file(target, blocks, differs=f"{target} differs from the mirror")
            hashes[f"{config}/{name}"] = digest
        selection.update(
            files=[f"native/{config}/{n}" for n in members],
            source_directory=str(local),
            download_bytes=0,
            integrity="copied from the unpacked local mirror, per-member SHA256",
            member_hashes=hashes,
        )
    else:
        zipped = HTTPRangeFile(
            hf_hub_url(source.repo, source.path + ".zip", repo_type="dataset", revision=source.revision),
            max_read_bytes=max_bytes,
            read_ahead_bytes=1024**2,
        )
        with zipfile.ZipFile(zipped) as archive:
            names = archive.namelist()
            members = []
            for eid in episodes:
                found = [n for n in names if re.search(rf"(^|/)data/episode{eid}\.hdf5$", n)]
                if len(found) != 1:
                    raise DataError(f"Unknown or ambiguous RoboTwin episode {eid}")
                members.extend(found)
                instruction = str(PurePosixPath(found[0]).parent.parent / "instructions" / f"episode{eid}.json")
                if instruction in names:
                    members.append(instruction)
        receipts = materialize_zip(zipped, native, members, max_output_bytes=max_bytes)
        selection.update(
            files=["native/" + n for n in members],
            source_archive=zipped.url,
            download_bytes=zipped.bytes_read,
            integrity="ZIP CRC plus per-member SHA256; not a full-archive upstream hash verification",
            member_hashes={n: r["sha256"] for n, r in receipts.items()},
        )
    atomic_json(native / SELECTION, selection)
    return native


class _ArchiveReader:
    def __init__(self, source: IO[bytes], size: int, limit: int) -> None:
        self.source, self.size, self.limit = source, size, limit
        self.bytes_read = 0
        self.digest = hashlib.sha256()

    def read(self, size: int) -> bytes:
        count = min(size, self.size - self.bytes_read)
        if self.bytes_read + count > self.limit:
            raise DataError("AgiBot compressed-input budget exceeded")
        if count <= 0:
            return b""
        data = self.source.read(count)
        if not data:
            raise DataError("Truncated source archive")
        self.bytes_read += len(data)
        self.digest.update(data)
        return data


def _whole(opened: IO[bytes], size: int) -> Iterator[bytes]:
    """The blocks of an archive member, which must hold its declared `size` bytes."""
    count = 0
    for block in iter(lambda: opened.read(1024**2), b""):
        count += len(block)
        yield block
    if count != size:
        raise DataError("Truncated selected archive member")


def prepare_agibot2026(
    source: Source,
    destination: Path,
    episodes: Sequence[int],
    max_bytes: int,
    *,
    root: PathLike | None = None,
    max_source_read_bytes: int,
) -> Path:
    """Select archive-local episodes in one checked forward pass; never unpack the corpus."""
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    from .agibot import Agibot2026Reader
    from .catalog.agibot import MANIFEST

    archive_name = source.path
    entry = MANIFEST["archives"][archive_name]
    if entry["size"] > max_source_read_bytes:
        raise DataError("Selected archive exceeds compressed-input budget; increase it explicitly")
    path = source.local_path(root)  # the local mirror's copy when it has one, else the Hub
    if path.is_file():
        if path.stat().st_size != entry["size"]:
            raise DataError("Local AgiBot archive size differs from the pinned source")
        stream = path.open("rb")
    else:
        url = hf_hub_url(source.repo, archive_name, repo_type="dataset", revision=source.revision)
        stream = urlopen(Request(url, headers=build_hf_headers()), timeout=60)

    destination, requested = Path(destination), set(episodes)
    files: list[str] = []
    roots: set[str] = set()
    written = 0
    pattern = re.compile(r"^(.*?)(?:data/chunk-[0-9]+/|videos/chunk-[0-9]+/[^/]+/)episode_([0-9]+)\.[^/]+$")
    with stream:
        reader = _ArchiveReader(stream, entry["size"], max_source_read_bytes)
        with tarfile.open(fileobj=reader, mode="r|gz") as archive:  # ty: ignore[no-matching-overload]  # typeshed's tar fileobj also needs write and close; reading needs neither
            for member in archive:
                name = member.name.removeprefix("./")
                meta = re.fullmatch(r"(.*?)meta/[^/]+", name)
                payload = pattern.fullmatch(name)
                if not meta and not (payload and int(payload[2]) in requested):
                    archive.members.clear()
                    continue
                if not member.isfile():
                    raise DataError(f"Not a regular archive member: {name}")
                match = meta or payload
                assert match is not None  # a member that is neither was skipped above
                roots.add(match[1])
                if len(roots) != 1:
                    raise DataError("Archive contains multiple dataset roots")
                if name in files or written + member.size > max_bytes:
                    raise DataError("Duplicate member or selected output exceeds preparation budget")
                target = safe_target(destination, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as opened:
                    _, count = publish_file(
                        target,
                        _whole(opened, member.size),
                        differs="Existing archive selection differs from pinned source",
                    )
                files.append(name)
                written += count
                archive.members.clear()
        while reader.read(1024**2):
            pass
        if reader.digest.hexdigest() != entry["sha256"]:
            raise DataError("AgiBot archive SHA256 differs from the pinned source")
    if not roots:
        raise DataError("No LeRobot data in selected archive")
    dataset_root = safe_target(destination, roots.pop() or ".")
    dataset = Agibot2026Reader(dataset_root, episodes=episodes)
    for row in dataset.rows:
        for key, feature in dataset.info["features"].items():
            path = dataset._path(row, key if feature["dtype"] == "video" else None)
            if not path.is_file():
                raise DataError(f"Selected archive is missing {path.relative_to(destination)}")
    atomic_json(
        dataset_root / SELECTION,
        {
            "source": source.identity,
            "episodes": episodes,
            "files": files,
            "coverage": "partial",
            "archive": archive_name,
            "archive_sha256": entry["sha256"],
            "compressed_read_bytes": reader.bytes_read,
            "selected_bytes": written,
        },
    )
    return dataset_root


def prepare_cortex_media(
    source: Source,
    labels: Path,
    destination: Path,
    episodes: Sequence[int],
    *,
    max_bytes: int,
    root: PathLike | None,
    max_source_read_bytes: int,
) -> Path:
    """The exact media that selected Cortex annotation rows reference, as the source's `media_preparation` says."""
    from .cortex import CortexReader

    preparation = source.media_preparation
    assert preparation is not None  # prepare(include_media=True) requires one
    cameras = list(source.options.get("video_keys", ()))
    reader = CortexReader(labels, episodes=episodes, video_keys=cameras)
    rows = [reader[i].metadata["source_row"] for i in range(len(reader))]
    media = destination / "media"
    if preparation.kind not in _MEDIA:
        raise DataError(
            f"{preparation.kind}: automatic exact-media preparation is unavailable; a published conversion mapping is required, not episode-ID guessing"
        )
    _MEDIA[preparation.kind](
        preparation, rows, cameras, media, max_bytes=max_bytes, root=root, max_source_read_bytes=max_source_read_bytes
    )
    # Exercise both temporal endpoints; do not publish an apparently ready overlay
    # whose last labelled frame cannot be read from its claimed base.
    validated = CortexReader(labels, episodes=episodes, video_keys=cameras, media_root=media)
    for i in range(len(validated)):
        ep = validated[i]
        for key in cameras:
            ep[key][0]
            ep[key][-1]
    return media


def _hub_files(
    preparation: MediaPreparation,
    rows: Sequence[Row],
    cameras: Sequence[str],
    media: Path,
    *,
    max_bytes: int,
    root: PathLike | None,
    max_source_read_bytes: int,
) -> None:
    """The referenced files, downloaded from the pinned Hub repository."""
    if preparation.revision is None:
        raise DataError(f"{preparation.repo}: hub-files media needs a pinned revision")
    files = sorted({row["video_path"].format(video_key=key) for row in rows for key in cameras})
    download_files(preparation.repo, preparation.revision, files, media, max_bytes=max_bytes)


def _agibot_beta_tars(
    preparation: MediaPreparation,
    rows: Sequence[Row],
    cameras: Sequence[str],
    media: Path,
    *,
    max_bytes: int,
    root: PathLike | None,
    max_source_read_bytes: int,
) -> None:
    """AgiBot World Beta raw videos from a complete local mirror of each task's tars, the Cortex episode index
    taken as the position in the official sorted episode order, checked against frame count and rate."""
    import av
    from huggingface_hub import HfApi

    beta = preparation.local_path(root)
    tree = HfApi().dataset_info(preparation.repo, revision=preparation.revision, files_metadata=True)
    grouped: dict[str, list[Row]] = {}
    for row in rows:
        grouped.setdefault(row["task_id"], []).append(row)
    used = scanned = 0
    mappings: list[dict[str, JSON]] = []
    camera_files = {
        "head": "head_color.mp4",
        "hand_left": "hand_left_color.mp4",
        "hand_right": "hand_right_color.mp4",
    }
    for task, selected_rows in grouped.items():
        if not re.fullmatch(r"task_\d+", task):
            raise DataError("Invalid AgiBot task identity")
        source_task = beta / "observations" / task.removeprefix("task_")
        prefix = "observations/" + task.removeprefix("task_") + "/"
        expected = {
            item.rfilename: item.size
            for item in tree.siblings or ()
            if item.rfilename.startswith(prefix) and item.rfilename.endswith(".tar")
        }
        local = {str(path.relative_to(beta)): path.stat().st_size for path in source_task.glob("*.tar")}
        if not expected or local != expected:
            raise DataError(
                "Official-sorted AgiBot mapping requires the complete size-verified pinned task archive set"
            )
        videos: dict[tuple[str, str], tuple[Path, str, dict[str, int]]] = {}
        for archive in sorted(source_task.glob("*.tar")):
            entries, read = index_tar_videos(archive, max_read_bytes=max_source_read_bytes - scanned)
            scanned += read
            for member, entry in entries.items():
                parts = Path(member).parts
                if len(parts) != 3 or not parts[0].isdigit() or parts[1] != "videos":
                    raise DataError(f"Unexpected AgiBot raw video layout: {member}")
                if (parts[0], parts[2]) in videos:
                    raise DataError("Ambiguous duplicated AgiBot raw episode")
                videos[parts[0], parts[2]] = (archive, member, entry)
        identities = sorted({eid for eid, _ in videos})
        if not identities:
            raise DataError(f"No local AgiBot videos for {task}")
        for row in selected_rows:
            eid = row["episode_index"]
            if not 0 <= eid < len(identities):
                raise DataError("Cortex AgiBot episode outside official sorted source order")
            raw_id = identities[eid]
            for camera, filename in camera_files.items():
                key = "observation.images." + camera
                if (raw_id, filename) not in videos:
                    raise DataError(f"Missing exact raw AgiBot camera {raw_id}/{filename}")
                archive, member, entry = videos[raw_id, filename]
                target = safe_target(media, row["video_path"].format(video_key=key))
                receipt = copy_tar_video(
                    archive,
                    entry,
                    target,
                    max_bytes=min(max_bytes - used, max_source_read_bytes - scanned),
                )
                used += entry["size"]
                scanned += entry["size"]
                with av.open(str(target)) as container:
                    stream = container.streams.video[0]
                    if stream.frames != row["length"] or stream.average_rate != 30:
                        raise DataError(
                            "AgiBot official-sorted candidate disagrees with Cortex frame count/rate; no remapping guessed"
                        )
                mappings.append(
                    {
                        "task": task,
                        "cortex_episode": eid,
                        "raw_episode": raw_id,
                        "camera": key,
                        "archive": str(archive),
                        "member": member,
                        **receipt,
                    }
                )
    atomic_json(
        media / MEDIA,
        {
            "profile": "agibot/official-sorted@1",
            "mappings": mappings,
            "raw_revision": preparation.revision,
            "source_read_bytes": scanned,
            "output_bytes": used,
            "evidence": "https://github.com/OpenDriveLab/AgiBot-World/blob/8185618595e9126b267a16478c6ee9a8b7376d28/scripts/convert_to_lerobot.py",
            "mapping": "official lexicographic episode-directory order; videos copied unchanged; top_head exposed as Cortex head; requires complete local task archive set",
            "scope": "source-backed conversion profile with frame/rate checks, not a checksum of an unpublished Cortex conversion",
        },
    )


def _task_tars(
    preparation: MediaPreparation,
    rows: Sequence[Row],
    cameras: Sequence[str],
    media: Path,
    *,
    max_bytes: int,
    root: PathLike | None,
    max_source_read_bytes: int,
) -> None:
    """The referenced files, extracted from the local mirror's `<task>.tar.gz`, the task being a file's first
    directory."""
    archives = preparation.local_path(root)
    tasks: dict[str, set[str]] = {}
    for row in rows:
        for key in cameras:
            name = row["video_path"].format(video_key=key)
            safe_target(media, name)
            task = Path(name).parts[0]
            tasks.setdefault(task, set()).add(name)
    written = scanned = 0
    reports: list[dict[str, JSON]] = []
    for task, files in sorted(tasks.items()):
        archive = safe_target(archives, task + ".tar.gz")
        report = materialize_tar(
            archive,
            media,
            files,
            max_output_bytes=max_bytes - written,
            max_read_bytes=max_source_read_bytes - scanned,
        )
        written += report["output_bytes"]
        scanned += report["compressed_read_bytes"]
        reports.append({"archive": str(archive), **report})
    atomic_json(
        media / MEDIA,
        {"projection": "only cameras explicitly referenced by Cortex", "sources": reports},
    )


_MEDIA: dict[str, _MediaPreparer] = {
    "hub-files": _hub_files,
    "agibot-beta-tars": _agibot_beta_tars,
    "task-tars": _task_tars,
}  # MEDIA_KINDS


def prepare_brcd(
    source: Source,
    destination: Path,
    episodes: Sequence[int],
    max_bytes: int,
    *,
    root: PathLike | None = None,
    max_source_read_bytes: int | None = None,
) -> Path:
    """Selected episodes of a pinned BRCD Hub dataset: its mapping, tables and annotation layers whole (checked against
    the Hub's content hashes), and the selected episodes' videos, range-read from the remote packs into local packs of
    the same names, so every reference in the tables stays valid. `episodes` are positions in the episode table.
    `max_bytes` bounds everything downloaded; `max_source_read_bytes`, when given, bounds what is read from packs."""
    from huggingface_hub import hf_hub_url

    from .acquire import hub_folder
    from .brcd import BRCDReader

    if source.revision is None:
        raise DataError(f"{source.key}: no pinned Hub episode preparation")
    prefix, revision = source.prefix, source.revision
    destination = Path(destination)
    dataset_root = destination / source.path if source.path else destination
    listed = hub_folder(source.repo, revision, source.path)
    if prefix + "mapping.json" not in listed:
        raise DataError(f"{source.key}: no mapping.json at the pinned revision")
    used = listed[prefix + "mapping.json"].size or 0
    if used > max_bytes:
        raise DataError("Selected BRCD episodes exceed the byte budget")
    download_files(source.repo, revision, [prefix + "mapping.json"], destination, max_bytes=max_bytes)
    mapping = json.loads((dataset_root / "mapping.json").read_text())
    if any("frames" in s for s in mapping["streams"].values()):
        raise DataError(f"{source.key}: per-step frame files are not prepared by episode; download the release")
    tables = [mapping["episodes"]["table"], *([mapping["steps"]["table"]] if mapping.get("steps") else [])]
    wanted = [prefix + t for t in tables]
    wanted += [n for n in listed if n.startswith(prefix + "layers/") or n == prefix + "epishelf-conversion.json"]
    names = [n for n in listed if any(n == w or n.startswith(w.rstrip("/") + "/") for w in wanted)]  # file or folder
    size = sum(listed[n].size or 0 for n in names)
    if used + size > max_bytes:
        raise DataError("Selected BRCD episodes exceed the byte budget")
    download_files(source.repo, revision, names, destination, max_bytes=max_bytes - used)
    used += size
    reader = BRCDReader(dataset_root)  # the tables as the reader reads them; no media is opened
    if any(not 0 <= e < len(reader) for e in episodes):
        raise DataError(f"{source.key}: episode positions outside 0..{len(reader) - 1}")
    by_pack: dict[str, list[str]] = {}
    for e in episodes:
        for name, ref in reader.video_references(e).items():
            if not ref.startswith("zip://"):
                raise DataError(f"{source.key}: episode {e}'s {name} video is not a pack member")
            member, pack = ref.removeprefix("zip://").split("::", 1)
            by_pack.setdefault(pack, []).append(member)
    allowance = max_bytes - used if max_source_read_bytes is None else min(max_bytes - used, max_source_read_bytes)
    hashes: dict[str, str] = {}
    packs: list[str] = []
    for pack, members in sorted(by_pack.items()):
        remote = HTTPRangeFile(
            hf_hub_url(source.repo, prefix + pack, repo_type="dataset", revision=revision),
            max_read_bytes=max(allowance, 0),
            read_ahead_bytes=min(1024**2, max(allowance, 0)),
        )
        target = safe_target(dataset_root, pack)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        with zipfile.ZipFile(remote) as archive, zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as out:
            infos = sorted((archive.getinfo(m) for m in dict.fromkeys(members)), key=lambda i: i.header_offset)
            if sum(i.file_size for i in infos) > allowance:
                raise DataError("Selected BRCD episodes exceed the byte budget")
            for info in infos:
                data = archive.read(info)  # its CRC is checked
                out.writestr(zipfile.ZipInfo(info.filename, info.date_time), data, zipfile.ZIP_STORED)
                hashes[f"{pack}::{info.filename}"] = hashlib.sha256(data).hexdigest()
        partial.replace(target)
        packs.append(prefix + pack)
        used += remote.bytes_read
        allowance -= remote.bytes_read
    atomic_json(
        dataset_root / SELECTION,
        {
            "source": source.identity,
            "episodes": [reader.ids[e] for e in episodes],
            "positions": list(episodes),
            "files": [prefix + "mapping.json", *names, *packs],  # relative to the destination; the receipt hashes them
            "coverage": "partial",
            "download_bytes": used,
            "integrity": "mapping and tables: the Hub's content hash; videos: ZIP CRC, range-read from the pinned packs",
            "member_hashes": hashes,
        },
    )
    return dataset_root


def prepare_calvin(
    source: Source,
    destination: Path,
    episodes: Sequence[int],
    max_bytes: int,
    *,
    root: PathLike | None = None,
    max_source_read_bytes: int | None = None,
) -> Path:
    """Selected recordings of one CALVIN split, by HTTP range reads of the upstream ZIP."""
    partition = PurePosixPath(source.path).name
    remote = HTTPRangeFile(source.repo, max_read_bytes=max_bytes, read_ahead_bytes=4 * 1024**2)
    identity = {"url": source.repo, "etag": remote.etag, "archive_bytes": remote.size}
    identity_path = destination / "epishelf-archive-source.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise DataError("CALVIN archive changed during preparation; use a new destination")
    atomic_json(identity_path, identity)
    with zipfile.ZipFile(remote) as archive:
        names = archive.namelist()
        candidates = [n for n in names if n.endswith(f"/{partition}/ep_start_end_ids.npy")]
        if len(candidates) != 1:
            raise DataError("Cannot identify a unique CALVIN split index")
        index_name = candidates[0]
        prefix = index_name.rsplit("/", 1)[0]
        bounds = np.load(BytesIO(archive.read(index_name)), allow_pickle=False)
        if any(i < 0 or i >= len(bounds) for i in episodes):
            raise DataError("Unknown CALVIN recording IDs")
        members = [index_name]
        for i in episodes:
            start, stop = map(int, bounds[i])
            members.extend(f"{prefix}/episode_{frame:07d}.npz" for frame in range(start, stop + 1))
        # Preserve split-level annotations, calibration and statistics without
        # unpickling them or substituting labels from another split.
        members.extend(
            n
            for n in names
            if n.startswith(prefix + "/")
            and not n.endswith("/")
            and not Path(n).name.startswith("episode_")
            and n != index_name
        )
        compressed = sum(archive.getinfo(n).compress_size for n in members)
        if remote.bytes_read + compressed > max_bytes:
            raise DataError(f"Selected CALVIN recordings exceed compressed-input budget: {compressed} bytes")
    receipts = materialize_zip(remote, destination, members, max_output_bytes=max_bytes)
    root = destination / prefix
    atomic_json(
        root / SELECTION,
        {
            "source": source.identity,
            "archive": identity,
            "episodes": episodes,
            "files": members,
            "coverage": "partial",
            "download_bytes": remote.bytes_read,
            "output_bytes": sum(r["identity"]["size"] for r in receipts.values()),
            "integrity": "ZIP CRC and recorded SHA256; HTTP has no authenticated upstream hash",
        },
    )
    return root

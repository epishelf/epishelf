"""Catalog model: a family holds releases; a release maps collection names to pinned sources.

An address names one of them: `family`, `family/release` or `family/release/collection` (collection names may
contain slashes). Names are labels; a source's identity is its location (repository, revision, path).
"""

from __future__ import annotations

import difflib
import json
import os
import re
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import pyarrow as pa

from ..core import DataError, MissingSourceError

if TYPE_CHECKING:
    from .._typing import JSON, Option, PathLike
    from ..collections import Collections
    from ..dataset import RobotDataset

KINDS = ("benchmark", "corpus", "annotations")
CAPTURES = (  # who or what produced the actions; sim or real is `Family.domain`
    "ego",  # a person's own hands, no robot, recorded from a head-worn camera
    "umi",  # a person, no robot, holding a device that stands in for the robot's end effector
    "teleop",  # a person drives a robot
    "scripted",  # a planner or policy drives the robot
)
DOMAINS = ("sim", "real", "sim + real")
FIDELITIES = ("lossless", "lossy", "filtered", "unknown")  # what a Transformation kept of its parent
FORMATS = (
    "lerobot",  # LeRobot, version not verified here
    "lerobot-v2.0",
    "lerobot-v2.1",
    "lerobot-v3.0",
    "lerobot-mixed",  # repositories of several LeRobot versions in one release
    "lerobot-v2.1-archives",
    "lerobot-v3.0-archives",
    "robotwin-native",
    "hdf5",
    "calvin-npz",
    "jsonl",
    "rlds",
    "mcap",
    "webdataset",
    "lance",
    "brcd",
)
MiB = 1024**2
MEDIA_KINDS = (  # how `MediaPreparation` obtains the media that annotation rows reference
    "hub-files",  # the referenced files, downloaded from the pinned Hub repository
    "agibot-beta-tars",  # AgiBot World Beta raw videos in a local mirror's task tars, by sorted episode order
    "task-tars",  # the referenced files, extracted from a local mirror's compressed `<task>.tar.gz` archives
)


def default_root() -> Path:
    """Where local mirrors live: `$EPISHELF_DATA_ROOT`, else `./data`."""
    return Path(os.environ.get("EPISHELF_DATA_ROOT", "data"))


def _hint(name: str, choices: Iterable[str], what: str) -> str:
    close = difflib.get_close_matches(name, list(choices), n=3, cutoff=0.5)
    return f"Unknown {what} {name!r}" + (f"; did you mean {', '.join(map(repr, close))}?" if close else "")


@dataclass(frozen=True)
class MediaPreparation:
    """Where and how the exact media that a source's annotation rows reference is prepared (`include_media`): `kind`
    (one of MEDIA_KINDS) from Hub repository `repo` at `revision` (None: no pinned commit; the local mirror is used
    as found), under `path`."""

    kind: str
    repo: str
    revision: str | None
    path: str = ""

    def __post_init__(self) -> None:
        if self.kind not in MEDIA_KINDS:
            raise ValueError(f"{self.repo}: media preparation kind must be one of {MEDIA_KINDS}")

    def local_path(self, root: PathLike | None = None) -> Path:
        """The local mirror under the data root: `hf/<repo>/<path>`."""
        return (Path(root) if root is not None else default_root()) / PurePosixPath("hf", self.repo, self.path)


@dataclass(frozen=True)
class Source:
    """One pinned location: a Hub dataset repository at a commit (or an HTTP archive) and a path inside it, with
    what reading and preparing it needs.

    options: reader options. companions: files fetched with `path` when preparing. media: (reader option, address)
    of the collection whose local mirror holds this source's media, passed when that mirror exists. media_preparation:
    the bounded media preparation for `include_media` (a MediaPreparation). exclusions: (episode ID, reason with pinned evidence) of
    episodes unusable as published, dropped on load.
    """

    backend: str
    repo: str
    revision: str | None
    path: str = ""
    note: str = ""
    options: dict[str, Any] = field(default_factory=dict)  # reader options; Any so the field resolves at run time
    companions: tuple[str, ...] = ()
    media: tuple[str, str] | None = None
    media_preparation: MediaPreparation | None = None
    exclusions: tuple[tuple[int, str], ...] = ()

    def __post_init__(self) -> None:
        if self.http != (self.revision is None):
            raise ValueError(f"{self.repo}: Hub sources need a commit, HTTP sources have none")
        if self.revision is not None and not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError(f"{self.repo}: revision must be a full commit hash")
        if self.path != self.path.strip("/") or ".." in PurePosixPath(self.path).parts:
            raise ValueError(f"{self.repo}: path must be relative, without surrounding slashes")

    @property
    def http(self) -> bool:
        return self.repo.startswith(("http://", "https://"))

    @property
    def file_set(self) -> bool:
        """Whether the source is a set of files (`<backend>-files`), prepared one file at a time."""
        return self.backend.endswith("-files")

    def episode_revision(self, revision: str | None, address: str) -> str:
        """The revision that identifies this source's episodes: its pinned commit, which `revision` may not
        override, or for an HTTP source `revision` (its local copy's ETag), which it needs."""
        if self.revision is not None and revision is not None:
            raise ValueError(f"{address}: a pinned revision cannot be overridden (revision= is for HTTP sources)")
        if self.revision is None and revision is None:
            raise ValueError(f"{address}: an HTTP source needs revision= (its local copy's ETag)")
        found = self.revision or revision
        assert found is not None  # one of them is set (checked above)
        return found

    @property
    def location(self) -> str:
        """The local mirror path under the data root: `hf/<org>/<repo>/<path>`, or for an HTTP archive
        `http/<host>/<archive directory>/<path>` (the archive extracted where it lies)."""
        if self.http:
            url = urlsplit(self.repo)
            return str(PurePosixPath("http", url.netloc, *PurePosixPath(url.path).parent.parts[1:], self.path))
        return str(PurePosixPath("hf", self.repo, self.path))

    def local_path(self, root: PathLike | None = None) -> Path:
        return (Path(root) if root is not None else default_root()) / self.location

    @property
    def prefix(self) -> str:
        """`path` as a directory prefix inside the repository ('' at its root)."""
        return self.path + "/" if self.path else ""

    @property
    def identity(self) -> dict[str, str | None]:
        return {"repo": self.repo, "revision": self.revision, "path": self.path}

    @property
    def key(self) -> str:
        """The episode-key source string: repository and path."""
        return f"{self.repo}::{self.path}" if self.path else self.repo

    @property
    def url(self) -> str:
        if self.http:
            return self.repo
        kind = "blob" if PurePosixPath(self.path).suffix else "tree"
        return f"https://huggingface.co/datasets/{self.repo}/{kind}/{self.revision}" + (
            f"/{self.path}" * bool(self.path)
        )

    def contains(self, identity: Mapping[str, JSON]) -> bool:
        """Whether a prepared artifact's recorded source identity lies inside this source."""
        return (
            identity.get("repo") == self.repo
            and identity.get("revision") == self.revision
            and PurePosixPath(identity.get("path", "")).is_relative_to(self.path)
        )


@dataclass(frozen=True)
class Transformation:
    """What a publisher did to produce a release from its parent."""

    operation: str
    fidelity: str  # one of FIDELITIES
    rule: str | None = None
    parent: str | None = None
    evidence: str | None = None

    def __post_init__(self) -> None:
        if self.fidelity not in FIDELITIES:
            raise ValueError(f"{self.operation}: fidelity must be one of {FIDELITIES}")


@dataclass(frozen=True)
class Check:
    """Sampled evidence for a release: what was read or compared, in which collections (empty: the release as a
    whole), and the report recording it (None: recorded only in this summary). A check covers its samples, not
    the release, nor semantics or performance beyond what it compares."""

    summary: str
    report: str | None = None
    collections: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReportedResult:
    """A published result that names this release (or its family) as training data."""

    id: str
    title: str
    url: str
    training_data: str
    match: str
    evaluation: str
    result: str | None = None


@dataclass(frozen=True)
class Release:
    """One publisher's files for a family: `sources` maps collection names to pinned sources; a release without
    sources is documented but has no reader here. `derived_from` names the release (an address with `@revision`)
    whose episodes this one republishes, when they are the same episodes."""

    name: str
    format: str
    note: str
    source_document: str
    sources: dict[str, Source] = field(default_factory=dict)
    transforms: tuple[Transformation, ...] = ()
    coverage: str = ""
    published_task_ids: dict[str, Any] = field(default_factory=dict)  # JSON values
    benchmark_task_counts: dict[str, Any] = field(default_factory=dict)  # JSON values
    omissions: tuple[str, ...] = ()
    reports: tuple[ReportedResult, ...] = ()
    checks: tuple[Check, ...] = ()
    derived_from: str | None = None
    capture: str | None = None  # one of CAPTURES where it differs from the family's; set to the family's otherwise
    family: str = ""
    domain: str | None = None  # one of DOMAINS where it differs from the family's; set to the family's otherwise

    def __post_init__(self) -> None:
        if self.capture not in (None, *CAPTURES):
            raise ValueError(f"{self.name}: capture must be one of {CAPTURES}")
        if self.domain not in (None, *DOMAINS):
            raise ValueError(f"{self.name}: domain must be one of {DOMAINS}")
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", self.name):
            raise ValueError(f"Invalid release name {self.name!r}")
        if self.format not in FORMATS:
            raise ValueError(f"{self.name}: unknown format {self.format!r}")
        if not self.note or not self.source_document:
            raise ValueError(f"{self.name}: a release needs a note and a source document")
        for check in self.checks:
            if set(check.collections) - set(self.sources):
                raise ValueError(f"{self.name}: a check names collections outside the release")
        for label in self.sources:
            parts = label.split("/")
            if not label or any(p in {"", ".", ".."} or p != p.strip() for p in parts):
                raise ValueError(f"{self.name}: invalid collection name {label!r}")

    @property
    def address(self) -> str:
        return f"{self.family}/{self.name}"

    @property
    def readable(self) -> bool:
        return bool(self.sources)

    @property
    def evidence(self) -> str:
        """reference (no reader here), reader (readable, nothing sampled) or sampled (see `checks`)."""
        return "sampled" if self.checks else "reader" if self.sources else "reference"

    @property
    def maintained(self) -> bool:
        """Whether the release is in the maintained set (catalog/maintained.py)."""
        return bool(self.maintained_because)

    @property
    def maintained_because(self) -> tuple[str, ...]:
        """Why it is maintained (see catalog/maintained.py `reasons`); empty if it is not."""
        from .maintained import reasons

        return reasons().get(self.address, ())

    @property
    def collections(self) -> tuple[str, ...]:
        return tuple(self.sources)

    def source(self, collection: str) -> Source:
        if collection not in self.sources:
            raise KeyError(_hint(collection, self.sources, f"collection of {self.address}"))
        return self.sources[collection]

    def _require_sources(self) -> None:
        if not self.sources:
            raise DataError(f"{self.address}: no implemented reader for this release")

    def collection_names(self, collections: Iterable[str] | None = None) -> tuple[str, ...]:
        """The collection names that `collections` select (default: all), each exact or a parent of several (`clean`
        selects `clean/<task>`); an unknown name raises KeyError with close matches."""
        if collections is None:
            return self.collections
        selected = []
        for name in collections:
            matched = [c for c in self.sources if c == name or c.startswith(name + "/")]
            if not matched:
                parents = {c.rsplit("/", d)[0] for c in self.sources for d in range(c.count("/") + 1)}
                raise KeyError(_hint(name, parents, f"collection of {self.address}"))
            selected.extend(c for c in matched if c not in selected)
        return tuple(selected)

    def inspect(self) -> dict[str, JSON]:
        """Offline facts and provenance; published counts are not local counts."""
        return {
            "address": self.address,
            "format": self.format,
            "capture": self.capture,
            "domain": self.domain,
            "note": self.note,
            "coverage": self.coverage,
            "source_document": self.source_document,
            "derived_from": self.derived_from,
            "collections": [
                {
                    "collection": label,
                    "backend": s.backend,
                    **s.identity,
                    "url": s.url,
                    "location": s.location,
                    **({"note": s.note} if s.note else {}),
                }
                for label, s in self.sources.items()
            ],
            "transforms": [asdict(t) for t in self.transforms],
            "published_task_ids": self.published_task_ids,
            "benchmark_task_counts": self.benchmark_task_counts,
            "omissions": list(self.omissions),
            "evidence": self.evidence,
            "maintained": list(self.maintained_because),
            "checks": [asdict(c) for c in self.checks],
            "reported_results": [asdict(r) for r in self.reports],
        }

    def counts(self, collection: str | None = None, *, local_files_only: bool = False) -> dict[str, dict[str, int]]:
        """Upstream episode/frame totals per collection from each pinned LeRobot source's meta/info.json.

        Downloads that file unless local_files_only=True. Totals are not local counts."""
        self._require_sources()
        from ..preparation import source_counts

        return {
            label: source_counts(self.sources[label], local_files_only=local_files_only)
            for label in self.collection_names(None if collection is None else [collection])
        }

    def load(
        self,
        collection: str,
        *,
        root: PathLike | None = None,
        path: PathLike | None = None,
        keep_excluded: bool = False,
        **options: Option,
    ) -> RobotDataset:
        """One collection's local mirror (or `path`, e.g. a prepared selection) as a RobotDataset."""
        self._require_sources()
        from ..dataset import prepared_marker

        source = self.source(collection)
        address = f"{self.address}/{collection}"
        local = Path(path) if path is not None else source.local_path(root)
        if not local.exists():
            raise MissingSourceError(f"{address}: missing {local}; pass path= or download it (epishelf download)")
        options = {**source.options, **options}
        if source.media and source.media[0] not in options:
            from . import resolve

            family, release, label = resolve(source.media[1])
            assert release is not None and label is not None  # a media address names a collection (tests check)
            media = family.releases[release].source(label).local_path(root)
            if media.exists():
                options[source.media[0]] = media
        marker = prepared_marker(local)
        if marker is not None and not source.contains(marker["source"]):
            raise DataError(f"{local} was prepared from {marker['source']}, not from {address}")
        dataset = self._open(local, source, marker, options)
        excluded = []
        if source.exclusions and not keep_excluded:
            rows = dataset._reader.episode_metadata()
            if rows is None:  # every reader with a catalog exclusion lists its episodes
                raise DataError(f"{address}: exclusions need the reader's episode metadata")
            ids = [row["id"] for row in rows]
            excluded = [{"address": address, "episode": e, "reason": r} for e, r in source.exclusions if str(e) in ids]
            if excluded:
                dropped = {str(x["episode"]) for x in excluded}
                options["episodes"] = [int(i) for i in ids if i not in dropped]
                dataset = self._open(local, source, marker, options)
        identity = marker["source"] if marker else source.identity  # a prepared archive names its own file
        dataset.spec.update(address=address, source=identity, **({"excluded": excluded} if excluded else {}))
        return dataset

    @staticmethod
    def _open(
        local: Path, source: Source, marker: Mapping[str, JSON] | None, options: Mapping[str, Option]
    ) -> RobotDataset:
        """A collection's dataset. One prepared file of a file set keeps the file-qualified episode IDs
        the whole collection gives it, so separately prepared files stay distinct and match the mirror."""
        from ..dataset import RobotDataset

        if marker is None:
            return RobotDataset.open(local, backend=source.backend, **options)
        dataset = RobotDataset.open(local, **options)
        prepared = PurePosixPath(marker["source"]["path"])
        if not source.file_set or prepared == PurePosixPath(source.path):
            return dataset
        from ..multifile import FileSetReader

        relative = str(prepared.relative_to(source.path))
        backend = source.backend.removesuffix("-files")
        reader = FileSetReader(local, reader_backend=backend, opened={relative: dataset._reader})
        return RobotDataset(reader, spec=dataset.spec)

    def select(
        self,
        collections: Iterable[str] | None = None,
        *,
        root: PathLike | None = None,
        paths: Mapping[str, PathLike] | None = None,
        revision: str | None = None,
        **options: Option,
    ) -> Collections:
        """Collections over the opened episodes of the selected collections (default: all), with every parent name
        (`clean` for `clean/<task>`) as the union of its children. `paths` maps collection names to local paths;
        `revision` identifies an HTTP source's local copy and never overrides a pinned commit."""
        self._require_sources()
        from ..collections import Collections

        selected = self.collection_names(collections)
        paths = dict(paths or {})
        if set(paths) - set(selected):
            raise ValueError("paths names collections outside the selection")
        if "path" in options:
            if len(selected) != 1 or paths:
                raise ValueError("path= needs one collection; use paths= for several")
            paths[selected[0]] = options.pop("path")
        opened = {}
        for label in selected:
            source = self.sources[label]
            episodes_revision = source.episode_revision(revision, f"{self.address}/{label}")
            dataset = self.load(label, root=root, path=paths.get(label), **options)
            opened[label] = dataset.collection(source=source.key, revision=episodes_revision)
        parents = {label.rsplit("/", d)[0] for label in selected for d in range(1, label.count("/") + 1)}
        for parent in sorted(parents, key=lambda name: name.count("/"), reverse=True):
            children = [c for name, c in opened.items() if name.rpartition("/")[0] == parent]
            combined = children[0]
            for child in children[1:]:
                combined = combined | child
            opened[parent] = combined
        return Collections(opened)

    def download(
        self,
        collections: Iterable[str] | None = None,
        *,
        episodes: Iterable[int] | None = None,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        local_dir: PathLike | None = None,
        root: PathLike | None = None,
        max_bytes: int | None = None,
        dry_run: bool = False,
        max_workers: int = 8,
        max_source_read_bytes: int | None = None,
        include_media: bool = False,
    ) -> dict[str, JSON]:
        """Download the selected collections (default: all) and return the plan: per collection its local path, files
        and bytes, and the totals. Nothing downloads if the bytes still missing exceed `max_bytes` (None: no limit);
        `dry_run` only plans.

        Without `episodes` or `local_dir`, every file of each pinned Hub source (narrowed by `include` / `exclude`,
        globs relative to the source's path; companions always kept) goes to its local mirror under `root`, where
        `load` and `select` read it; `max_workers` files download at once. With `local_dir`, one collection's
        `episodes` (default: all) are prepared there, verified and marked, to load with `path=local_dir`; a file set
        takes the one archive `include` selects. Planning such a selection downloads a LeRobot source's metadata."""
        self._require_sources()
        if isinstance(collections, str):
            raise TypeError("collections is a list of names")
        for name, globs in (("include", include), ("exclude", exclude)):
            if isinstance(globs, str):
                raise TypeError(f"{name} is a list of glob patterns")
        selected = self.collection_names(collections)
        if episodes is None and local_dir is None:
            from ..acquire import mirror

            if include_media:
                raise ValueError("include_media prepares the media of selected episodes; give local_dir")
            plan = mirror(
                {label: self.sources[label] for label in selected},
                Path(root) if root is not None else default_root(),
                max_bytes=max_bytes,
                include=include,
                exclude=exclude,
                dry_run=dry_run,
                max_workers=max_workers,
            )
            return {"release": self.address, "mode": "whole", **plan}
        if local_dir is None:
            raise ValueError(
                "episodes needs local_dir: a partial copy in the mirror location would pass for a full one"
            )
        if len(selected) != 1:
            raise ValueError(f"episodes and local_dir take one collection; the selection has {len(selected)}")
        return self._download_selection(
            selected[0],
            episodes,
            local_dir,
            include=include,
            exclude=exclude,
            root=root,
            max_bytes=max_bytes,
            dry_run=dry_run,
            max_source_read_bytes=max_source_read_bytes,
            include_media=include_media,
        )

    def _download_selection(
        self,
        label: str,
        episodes: Iterable[int] | None,
        local_dir: PathLike,
        *,
        include: Sequence[str] | None,
        exclude: Sequence[str] | None,
        root: PathLike | None,
        max_bytes: int | None,
        dry_run: bool,
        max_source_read_bytes: int | None,
        include_media: bool,
    ) -> dict[str, JSON]:
        """Episodes of one collection prepared into `local_dir` (see `download`)."""
        from ..dataset import PREPARED
        from ..preparation import MAX_SOURCE_READ_BYTES, plan, prepare

        address = f"{self.address}/{label}"
        episodes = None if episodes is None else list(episodes)
        source = self._archive(label, include, exclude)
        options = {
            "destination": local_dir,
            "episodes": episodes,
            "include_media": include_media,
            "root": root,
            "max_source_read_bytes": MAX_SOURCE_READ_BYTES if max_source_read_bytes is None else max_source_read_bytes,
        }
        selection: dict[str, JSON] = {"collection": label, **source.identity}
        if dry_run:
            found = plan(source, address, max_bytes=max_bytes, **options)
            names = found["files"]  # None where only reading the source would tell
            count = None if names is None else len(names)
            selection.update(local=found["local"], files=count, bytes=found["bytes"], read_bytes=found["read_bytes"])
        else:
            path = prepare(source, address, max_bytes=max_bytes, **options)
            sizes = json.loads((Path(local_dir).resolve() / PREPARED).read_text())["file_sizes"]
            selection.update(local=str(path), files=len(sizes), bytes=sum(sizes.values()))
        return {
            "release": self.address,
            "mode": "episodes",
            "episodes": "all" if episodes is None else sorted(set(episodes)),
            "local_dir": str(local_dir),
            "collections": [selection],
            **{k: selection[k] for k in ("files", "bytes", "read_bytes") if k in selection},
            "max_bytes": max_bytes,
            "dry_run": dry_run,
        }

    def _archive(self, label: str, include: Sequence[str] | None, exclude: Sequence[str] | None) -> Source:
        """The source a selection prepares from: the collection's, or for a file set its one archive that `include`
        (and `exclude`) select, as a source of its own."""
        source = self.source(label)
        address = f"{self.address}/{label}"
        if not source.file_set:
            if include or exclude:
                raise ValueError(f"{address} is one source; include and exclude select files of a file set")
            return source
        if not include:
            raise ValueError(f"{address} is a file set; choose one archive with include")
        if len(include) == 1 and not exclude and not any(c in include[0] for c in "*?["):
            candidates = list(include)  # a path, as given
        else:
            from fnmatch import fnmatchcase

            from ..acquire import hub_folder

            if source.revision is None:
                raise ValueError(f"{address}: an HTTP file set takes one path in include, not globs")
            listed = [n.removeprefix(source.prefix) for n in hub_folder(source.repo, source.revision, source.prefix)]
            candidates = [
                n
                for n in listed
                if any(fnmatchcase(n, g) for g in include) and not any(fnmatchcase(n, g) for g in exclude or ())
            ]
        if len(candidates) != 1:
            shown = ", ".join(candidates[:20]) + (" ..." if len(candidates) > 20 else "")
            raise ValueError(f"{address}: include must select one archive here; it selects {len(candidates)}: {shown}")
        file = candidates[0]
        if PurePosixPath(file).is_absolute() or ".." in PurePosixPath(file).parts:
            raise ValueError(f"Unsafe file {file!r}")
        return replace(
            source, backend=source.backend.removesuffix("-files"), path=str(PurePosixPath(source.path, file))
        )

    def reported_results(self) -> tuple[ReportedResult, ...]:
        return self.reports


@dataclass(frozen=True)
class Family:
    """A benchmark, a corpus, or an annotation set (`kind`), and the releases of it."""

    key: str
    kind: str
    title: str
    domain: str  # one of DOMAINS, the releases' unless one says otherwise
    summary: str  # what the releases hold, in a line
    releases: dict[str, Release]  # by name; given as an iterable of releases
    capture: str | None = None  # one of CAPTURES, the releases' unless one says otherwise; required for a corpus

    if TYPE_CHECKING:  # the generated __init__, taking releases as given

        def __init__(
            self,
            key: str,
            kind: str,
            title: str,
            domain: str,
            summary: str,
            releases: Collection[Release],
            capture: str | None = None,
        ) -> None: ...

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"{self.key}: kind must be one of {KINDS}")
        if self.capture not in (None, *CAPTURES) or (self.kind == "corpus" and self.capture is None):
            raise ValueError(f"{self.key}: capture must be one of {CAPTURES}, and a corpus needs one")
        if self.domain not in DOMAINS:
            raise ValueError(f"{self.key}: domain must be one of {DOMAINS}")
        given: Collection[Release] = self.__dict__["releases"]  # still the constructor's argument here
        releases = {
            r.name: replace(r, family=self.key, capture=r.capture or self.capture, domain=r.domain or self.domain)
            for r in given
        }
        if len(releases) != len(given):
            raise ValueError(f"{self.key}: duplicate release names")
        object.__setattr__(self, "releases", releases)

    def release(self, name: str) -> Release:
        if name not in self.releases:
            raise KeyError(_hint(name, self.releases, f"release of {self.key}"))
        return self.releases[name]

    def reported_results(self) -> tuple[ReportedResult, ...]:
        return tuple(r for release in self.releases.values() for r in release.reports)

    def table(self) -> pa.Table:
        """The releases side by side."""
        return pa.Table.from_pylist(
            [
                {
                    "release": r.name,
                    "format": r.format,
                    "collections": len(r.sources),
                    "readable": r.readable,
                    "transforms": [t.operation for t in r.transforms],
                    "reports": len(r.reports),
                    "maintained": r.maintained,
                }
                for r in self.releases.values()
            ],
            schema=pa.schema(
                [
                    ("release", pa.string()),
                    ("format", pa.string()),
                    ("collections", pa.int64()),
                    ("readable", pa.bool_()),
                    ("transforms", pa.list_(pa.string())),
                    ("reports", pa.int64()),
                    ("maintained", pa.bool_()),
                ]
            ),
        )


class Families(Mapping):
    """Every family by key."""

    def __init__(self, families: Sequence[Family]) -> None:
        self._families = {f.key: f for f in families}
        if len(self._families) != len(families):
            raise ValueError("Duplicate family keys")

    def __getitem__(self, key: str) -> Family:
        if key not in self._families:
            raise KeyError(_hint(key, self._families, "family"))
        return self._families[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._families)

    def __len__(self) -> int:
        return len(self._families)

    def __repr__(self) -> str:
        return f"Families({', '.join(self._families)})"


def manifest(name: str) -> JSON:
    """A pinned listing behind a family with many repositories or folders (scripts/maintenance/pin_hub_manifests.py)."""
    return json.loads((Path(__file__).parent / "manifests" / f"{name}.json").read_text())


@dataclass(frozen=True)
class Use:
    """One input of a recipe stage: what the paper calls it and the code reads, the catalog releases that correspond
    to it (`family/release`, or a collection address; none when the catalog has no counterpart), how closely
    (Exact, Source, Family, Partial, Unverified) and what is not established."""

    id: str
    input: str
    reads: str
    releases: tuple[str, ...]
    match: str
    gap: str
    evidence: str  # a pinned URL where the paper or code names this input
    result: str | None = None  # what this input alone accounts for, when the stage's result does not apply


@dataclass(frozen=True)
class Stage:
    """One training stage of a recipe: how it mixes its inputs, as the paper and code state it, and its result."""

    name: str
    title: str
    sampling: str
    evaluation: str
    result: str | None
    uses: tuple[Use, ...]


MATCHES = ("Exact", "Source", "Family", "Partial", "Unverified")


@dataclass(frozen=True)
class Recipe:
    """A published training recipe that mixes several datasets, as a record of where its data came from: which
    releases correspond to each input and how closely. It is not a runnable mixture: weights, preprocessing and
    unreleased inputs belong to the recipe's own code."""

    key: str
    title: str
    paper: str
    code: str
    summary: str
    stages: tuple[Stage, ...]
    outside: tuple[str, ...] = ()  # inputs that are not recorded episodes, or not released

    def __post_init__(self) -> None:
        names = [s.name for s in self.stages]
        ids = [u.id for s in self.stages for u in s.uses]
        if len(set(names)) != len(names) or len(set(ids)) != len(ids):
            raise ValueError(f"{self.key}: stage names and input ids must be unique")
        if any(u.match not in MATCHES for s in self.stages for u in s.uses):
            raise ValueError(f"{self.key}: match must be one of {MATCHES}")

    def stage(self, name: str) -> Stage:
        found = [s for s in self.stages if s.name == name]
        if not found:
            raise KeyError(_hint(name, [s.name for s in self.stages], f"stage of {self.key}"))
        return found[0]

    @property
    def maintained_stages(self) -> tuple[str, ...]:
        """Names of the stages in the maintained set (catalog/maintained.py); their releases are maintained too."""
        from .maintained import PURPOSES, mixtures

        kept = {stage.name for purpose in PURPOSES for recipe, stage in mixtures(purpose) if recipe.key == self.key}
        return tuple(s.name for s in self.stages if s.name in kept)

    def reports(self) -> Iterator[tuple[str, ReportedResult]]:
        """(release address, ReportedResult) for every release an input corresponds to."""
        for stage in self.stages:
            for use in stage.uses:
                report = ReportedResult(
                    f"{self.key}-{use.id}",
                    self.title,
                    use.evidence,
                    use.reads,
                    f"{use.match}; {use.gap}",
                    stage.evaluation,
                    use.result or stage.result,
                )
                for address in use.releases:
                    yield "/".join(address.split("/")[:2]), report

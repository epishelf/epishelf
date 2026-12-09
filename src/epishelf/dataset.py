"""Public dataset entry point."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from .convert import UNIT_EPISODES
from .core import DataError, ForwardingReader, Reader
from .fsio import safe_target
from .media import encode

if TYPE_CHECKING:
    import pyarrow as pa

    from ._typing import JSON, Episodes, FlatRead, Int64Array, Lengths, Option, PathLike, Row, Spec, StreamIndex
    from .collections import Collection
    from .core import Episode
    from .derived import Resize
    from .flat import FlatView
    from .layers import Layer
    from .overlays import OverlayJoin
    from .time import Alignment, ClockMap
    from .views import TimeWindowView, WindowView

PREPARED = "epishelf-prepared.json"  # a finished preparation: request, entrypoint, backend, file receipts
PENDING = "epishelf-pending.json"  # a preparation in progress
SELECTION = "epishelf-selection.json"  # the selected episodes and files of a prepared source


def _prepared(path: Path) -> tuple[Path, dict[str, JSON]] | None:
    """(directory, marker) of the preparation whose destination or entrypoint is `path`, else None."""
    for parent in (path, *path.parents):
        marker = parent / PREPARED
        if marker.is_file():
            candidate = json.loads(marker.read_text())
            if path in (parent, safe_target(parent, candidate["entrypoint"])):
                return parent, candidate
        if (parent / PENDING).is_file():
            raise DataError(f"Incomplete preparation at {parent}; retry the download with the same selection")
    return None


def prepared_marker(path: PathLike) -> dict[str, JSON] | None:
    """The preparation marker of a prepared destination or entrypoint, else None."""
    found = _prepared(Path(path).absolute())
    return None if found is None else found[1]


BACKENDS = {  # backend -> (module, Reader class), imported when opened
    "agibot2026": ("agibot", "Agibot2026Reader"),
    "brcd": ("brcd", "BRCDReader"),
    "calvin": ("calvin", "CalvinReader"),
    "cortex": ("cortex", "CortexReader"),
    "hdf5": ("hdf5", "HDF5Reader"),
    "lerobot": ("lerobot", "LeRobotReader"),
    "molmobot": ("molmobot", "MolmoBotReader"),
    "robochallenge": ("robochallenge", "RoboChallengeReader"),
    "robotwin": ("robotwin", "RoboTwinReader"),
}
FILE_SETS = {  # `<backend>-files`: a set of such files or directories, read by FileSetReader -> (those it takes by
    # default, (module, function) giving the metadata a relative path holds, imported when used, or None, whether
    # its members are directories)
    "hdf5": ("**/*.hdf5", None, False),
    "robotwin": ("[!.]*/[!.]*", ("robotwin", "layout_metadata"), True),  # `<task>/<config>/`, an unpacked archive each
}
DETECT = (  # backend="auto": the first backend whose rule matches the path
    ("lerobot", lambda path: (path / "meta/info.json").is_file()),
    ("brcd", lambda path: (path / "mapping.json").is_file()),
    ("hdf5", lambda path: path.suffix in {".h5", ".hdf5"}),
    ("calvin", lambda path: (path / "ep_start_end_ids.npy").is_file()),
    (
        "molmobot",
        lambda path: (
            (path / "valid_trajectory_index.json").is_file() or any(path.glob("part*/*/valid_trajectory_index.json"))
        ),
    ),
)


class RobotDataset:
    """Episodes from a `reader` and a JSON description of where they came from (`spec`).

    The reader is a `Reader` (see core.py for what it may answer without opening episodes) or any sequence of
    Episodes. Nonempty composed conversion requires complete indexed metadata; callers may supply authoritative rows
    through `collection(metadata=...).dataset()`.

    `spec` is written into manifests and receipts. Its keys, and what writes them:

    backend, path: `open`; the reader backend and the opened local path.
    episodes: the episode count (`open`, `slice`, `concat`, `with_overlay`); in a collection manifest, the
        [source, revision, episode] list.
    coverage: one of `COVERAGES` (collections.py). `open`: "partial" for a prepared selection, else "unverified"; `with_overlay`:
        "explicit"; `Collection.dataset()`: the collection's.
    selection: `open`; the prepared selection (its selection file, else its marker's request), or None.
        RoboChallenge: the requested positions.
    address, source: `open` of a prepared selection and `Release.load`; the catalog collection address and the
        recorded source identity (repo, revision, path).
    derived_from: `open` of a BRCD conversion; the catalog address and source it was converted from, or None.
    skipped: `open` of RoboChallenge; episodes skipped as unreadable, with reasons.
    excluded: `Release.load` and `Collection.dataset()`, only when any; episodes the catalog left out, with reasons.
    layers: `with_layer`; [{name, revision}] of the added annotation layers.
    derived_streams: `with_streams`; {name: {resize, size}}.
    parent, range: `slice`; the sliced dataset's spec and [start, stop).
    parts: `concat`; the joined datasets' specs.
    base, overlay, revision: `with_overlay`; both datasets' specs and the join revision.
    schema (with episodes, coverage): `Collection.dataset()`; the collection manifest, "epishelf/collection@1".

    `with_layer` and `with_streams` keep every other key; `slice`, `concat` and `with_overlay` nest the specs they
    start from.
    """

    def __init__(self, reader: Episodes, *, spec: Spec) -> None:
        self.reader, self.spec = reader, spec

    @property
    def address(self) -> str | None:
        """The catalog collection address this dataset was loaded or prepared from, else None."""
        return self.spec.get("address")

    @property
    def coverage(self) -> str | None:
        """How much of its source this dataset holds (one of `COVERAGES`), else None."""
        return self.spec.get("coverage")

    @property
    def _reader(self) -> Reader:
        """The reader as a Reader: where capabilities are asked."""
        return self.reader if isinstance(self.reader, Reader) else _Sequence(self.reader)

    @classmethod
    def open(
        cls,
        path: PathLike,
        *,
        backend: str = "auto",
        episodes: Iterable[str | int] | None = None,
        layers: Iterable[str] = ("source",),
        **options: Option,
    ) -> RobotDataset:
        """A local dataset: a source's native layout, a prepared selection or a BRCD dataset.

        backend: a name in `BACKENDS`, `<name>-files` for a set of files (`FILE_SETS`), or "auto": a prepared
            selection's marker names it, else the path is detected (LeRobot, BRCD, HDF5, CALVIN; `DETECT`).
        episodes: the episode IDs to open (or positions, for readers that select by position); within a prepared
            selection, a subset of its episodes.
        layers: the annotation layers stored with the dataset to add (a BRCD dataset's `layers/<name>/`; `convert`
            writes `source`); one not present is skipped.
        options: the reader's own keyword options (e.g. `mapping`, `random_access`, `profile`, `media_root`;
            docs/formats.md); a prepared selection supplies those it was prepared with. An option the reader does not
            take raises TypeError listing those it does.
        """
        path = Path(path).absolute()
        found = _prepared(path)
        preparation = None
        if found is not None:
            parent, preparation = found
            path = safe_target(parent, preparation["entrypoint"])
            for key, value in preparation.get("reader_options", {}).items():
                if key == "media_root" and not Path(value).is_absolute():
                    value = safe_target(parent, value)
                options.setdefault(key, value)
            if backend == "auto":
                backend = preparation["backend"]
            elif backend != preparation["backend"]:
                raise DataError("Backend conflicts with prepared artifact")
        selection = path / SELECTION
        selected = preparation["request"] if preparation else None
        if selection.is_file():
            selected = json.loads(selection.read_text())
        if selected is not None:
            available = selected["episodes"]
            episodes = list(available if episodes is None else episodes)
            if not {str(e) for e in episodes} <= {str(a) for a in available}:  # BRCD IDs are text, LeRobot's numbers
                raise DataError("Requested episodes exceed the published partial selection")
        if backend == "auto":
            detected = next((name for name, matches in DETECT if matches(path)), None)
            if detected is None:
                raise ValueError("Cannot identify source; specify backend explicitly")
            backend = detected
        if episodes is not None:
            options["episodes"] = episodes
        reader = open_reader(path, backend, **options)
        spec = {
            "backend": backend,
            "path": str(path),
            "episodes": len(reader),
            "coverage": "partial" if selected is not None else "unverified",
            "selection": selected,
            **({k: preparation[k] for k in ("address", "source")} if preparation else {}),
        }
        dataset = cls(reader, spec={**spec, **reader.describe()})
        for name in layers:
            stored = reader.layer_path(name)
            if stored is not None:
                dataset = dataset.with_layer(stored)
        return dataset

    def __len__(self) -> int:
        return len(self.reader)

    def __getitem__(self, index: int) -> Episode:
        return self.reader[index]

    def __getitems__(self, indices: Iterable[int]) -> list[Episode]:
        return [self[i] for i in indices]

    if TYPE_CHECKING:  # iteration goes through __getitem__ until IndexError

        def __iter__(self) -> Iterator[Episode]: ...

    def slice(self, start: int | None = None, stop: int | None = None) -> RobotDataset:
        """Episodes [start, stop), with Python slice bounds (negative, clipped or empty), preserving IDs."""
        from .composed import ComposedReader

        start, stop, _ = slice(start, stop).indices(len(self))
        stop = max(start, stop)
        reader = ComposedReader.range(self, start, stop)
        return RobotDataset(reader, spec={"parent": self.spec, "range": [start, stop], "episodes": len(reader)})

    @classmethod
    def concat(cls, datasets: Iterable[RobotDataset]) -> Self:
        """Join datasets in order, preserving IDs (including duplicates); an empty iterable gives no episodes."""
        from .composed import ComposedReader

        datasets = list(datasets)
        if any(not isinstance(dataset, RobotDataset) for dataset in datasets):
            raise TypeError("concat expects RobotDatasets")
        spans = [span for dataset in datasets for span in ComposedReader.range(dataset, 0, len(dataset)).spans]
        reader = ComposedReader(spans)
        return cls(reader, spec={"parts": [dataset.spec for dataset in datasets], "episodes": len(reader)})

    def collection(
        self,
        *,
        source: str | None = None,
        revision: str | None = None,
        metadata: Iterable[Mapping[str, JSON]] | None = None,
        schema: pa.Schema | None = None,
        scan: bool = False,
        max_episodes: int = 1_000_000,
    ) -> Collection:
        """Build a local episode index; never infer immutable identity from a path.

        source, revision: the episodes' identity. Omitted, the catalog establishes it: the dataset's `address` must
        name a catalog collection whose source contains the recorded `source`, giving that source's key and pinned
        commit; an HTTP source has no commit, so pass `revision=` (its local copy's ETag) alone.
        Rows come from the reader's episode metadata (every built-in reader has it); a plain sequence of episodes
        needs supplied `metadata=` rows or explicit `scan=True`, which opens every episode.
        This indexes the opened population, not an asserted full upstream release.
        """
        from .collections import Collection

        source, revision = self._identity(source, revision)
        if max_episodes < 0 or len(self) > max_episodes:
            raise DataError("Collection index exceeds max_episodes; raise the limit explicitly")
        if metadata is None:
            metadata = self._reader.episode_metadata()
            if metadata is None and scan:
                scanned: list[Row] = []
                for i in range(len(self)):
                    episode = self[i]
                    scanned.append({**episode.metadata, "id": episode.id})
                metadata = scanned
            if metadata is None:
                raise DataError("Reader has no metadata-only index; supply metadata or scan=True")
        return Collection.from_dataset(
            self,
            source=source,
            revision=revision,
            metadata=metadata,
            schema=schema,
            coverage="partial" if self.coverage == "partial" else "unverified",
        )

    def _identity(self, source: str | None, revision: str | None) -> tuple[str, str]:
        """(source, revision) for `collection`: as given, or from the catalog collection at `address`."""
        if source is not None:
            if revision is None:
                raise ValueError("Pass source= with revision=, or neither for a catalog dataset")
            return source, revision
        if self.address is None or not isinstance(self.spec.get("source"), dict):
            raise ValueError(
                "Explicit source and revision are required: this dataset has no catalog identity, "
                "and identity is never inferred from a path"
            )
        from .catalog import resolve

        family, release, label = resolve(self.address)
        found = family.releases[release].sources.get(label) if release is not None else None
        if found is None:
            raise ValueError(f"{self.address} does not name one catalog collection")
        if not found.contains(self.spec["source"]):
            raise DataError(f"{self.spec['source']} is not inside the catalog source of {self.address}")
        if found.file_set and self.spec["source"].get("path") != found.path:
            if not self._file_qualified():  # one file of a set: its IDs are only unique qualified by the file
                raise DataError(f"Load one prepared file of {self.address} through the catalog (epishelf.load)")
        return found.key, found.episode_revision(revision, self.address)

    def _file_qualified(self) -> bool:
        """Whether the episode IDs are qualified by their file (a FileSetReader, possibly under forwarding readers)."""
        from .multifile import FileSetReader

        reader = self.reader
        while isinstance(reader, ForwardingReader):
            reader = reader.base.reader
        return isinstance(reader, FileSetReader)

    def convert(
        self,
        destination: PathLike,
        *,
        streams: Sequence[str] | None = None,
        rate: float | None = None,
        encoding: str | encode.Encoding = encode.DEFAULT,
        verify: bool = True,
        workers: int = 1,
        threads: int | None = None,
        unit_episodes: int = UNIT_EPISODES,
        progress: Callable[[dict[str, JSON]], object] | None = None,
    ) -> dict[str, JSON]:
        """Write these episodes as a BRCD dataset (per-step rows) under `destination`, a new directory, and return
        the receipt; `RobotDataset.open(destination)` reads the result. `workers` processes
        convert episode units at once, each encoder using `threads` threads; an interrupted conversion resumes when
        run again. See the convert package."""
        from .convert import convert

        return convert(
            self,
            destination,
            streams=streams,
            rate=rate,
            encoding=encoding,
            verify=verify,
            workers=workers,
            threads=threads,
            unit_episodes=unit_episodes,
            progress=progress,
        )

    def stream_lengths(self, stream: str) -> Int64Array:
        """Each episode's length of `stream`: from the reader's index when it has one (no episode opened), else by
        opening every episode."""
        lengths = self._reader.stream_lengths(stream)
        if lengths is None:
            lengths = [len(self[e][stream]) for e in range(len(self))]
        return np.asarray(lengths, np.int64)

    def _stream_index(self, names: Sequence[str]) -> StreamIndex | None:
        """Each named stream's kind (record or not), clock and per-episode lengths, from the reader's own index
        (BRCD and LeRobot metadata) without opening an episode: {name: {"record", "clock", "lengths"}}, lengths an
        int64 array (None for record streams). None when the reader cannot tell without opening episodes."""
        index = self._reader.stream_index(list(names))
        if index is None:
            return None
        for name in names:
            entry = index[name]
            if entry["lengths"] is not None:
                entry["lengths"] = np.asarray(entry["lengths"], np.int64)
                if len(entry["lengths"]) != len(self):
                    raise DataError(f"{name}: the reader's length index does not cover every episode")
        return index

    def flat(self, stream: str, *, lengths: Lengths | None = None, max_episodes: int = 8) -> FlatView:
        """`stream` of every episode laid end to end (a lazy FlatView; flattening is a view, episodes stay)."""
        from .flat import FlatView

        return FlatView(self, stream, lengths=lengths, max_episodes=max_episodes)

    def view(
        self,
        *,
        anchor: str,
        offsets: Mapping[str, Sequence[int]],
        boundary: str = "drop",
        records: Mapping[str, bool] | None = None,
    ) -> WindowView:
        """Windows of steps around each step of stream `anchor` (a lazy WindowView; see views.py).

        offsets: {stream: step offsets from the anchor}, streams on the anchor's clock. boundary: for offsets outside
        the episode, "drop" keeps only anchors whose whole window lies inside, "pad" gives such positions no value
        (None) and "clamp" reads the first or last step; masks are False where the step read is not the one asked.
        records: {record stream: causal} adds the records covering the anchor step (causal: only those available by
        then)."""
        from .views import WindowView

        return WindowView(self, anchor, offsets, boundary=boundary, records=records)

    def with_overlay(
        self, overlay: RobotDataset, *, joins: Iterable[OverlayJoin], streams: Iterable[str], revision: str
    ) -> RobotDataset:
        """Experimental: this dataset with record `streams` of `overlay`, another opened dataset, joined in memory on
        explicit `joins` (episode IDs, anchor and evidence) under `revision`; nothing is written. Unlike `with_layer`,
        which opens a persisted, fingerprint-checked layer, the dataset has only the joined episodes."""
        from .overlays import OverlayReader

        reader = OverlayReader(self, overlay, joins, streams=streams, revision=revision)
        return RobotDataset(
            reader,
            spec={
                "base": self.spec,
                "overlay": overlay.spec,
                "revision": revision,
                "episodes": len(reader),
                "coverage": "explicit",
            },
        )

    def with_layer(self, layer: Layer | PathLike) -> RobotDataset:
        """This dataset with a persisted annotation layer's record streams (a `Layer`, or its directory): the base
        fingerprint must match, layer streams may not replace base streams, and records must lie inside their
        episodes. Episodes outside the layer's coverage get no such stream. See layers.py."""
        from .layers import Layer, LayerReader

        layer = layer if isinstance(layer, Layer) else Layer(layer)
        reader = LayerReader(self, layer)
        spec = {
            **self.spec,
            "layers": [*self.spec.get("layers", []), {k: layer.spec[k] for k in ("name", "revision")}],
        }
        return RobotDataset(reader, spec=spec)

    def with_streams(
        self, streams: Mapping[str, Resize] | Iterable[tuple[str, Resize]] = (), /, **named: Resize
    ) -> RobotDataset:
        """This dataset with streams derived from its own, for any reader: `{name: resize(stream, (height, width))}`
        reads `stream`'s frames resized in the decoder, on the same clock and with the same lengths. A derived stream
        may take a new name or replace the stream it derives from. Views build from the base's stream index;
        fingerprints are the base's. See derived.py."""
        from .derived import DerivedReader

        reader = DerivedReader(self, {**dict(streams), **named})
        derived = {name: {"resize": d.stream, "size": list(d.size)} for name, d in reader.streams.items()}
        return RobotDataset(
            reader, spec={**self.spec, "derived_streams": {**self.spec.get("derived_streams", {}), **derived}}
        )

    def time_view(
        self,
        *,
        anchor: str,
        offsets_ns: Mapping[str, Sequence[int]],
        alignment: Mapping[str, Alignment] | None = None,
        clock_maps: Sequence[ClockMap] = (),
        boundary: str = "drop",
    ) -> TimeWindowView:
        from .views import TimeWindowView

        return TimeWindowView(
            self,
            anchor=anchor,
            offsets_ns=offsets_ns,
            alignment=alignment,
            clock_maps=clock_maps,
            boundary=boundary,
        )


class _Sequence(Reader):
    """A sequence of Episodes that does not subclass Reader, answering the capabilities it defines (an attribute set
    to None is absent)."""

    def __init__(self, episodes: Episodes) -> None:
        self.episodes = episodes

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, index: int) -> Episode:
        return self.episodes[index]

    def _ask(self, name: str, *args: object) -> Any:  # whatever the sequence's own hook returns
        hook = getattr(self.episodes, name, None)
        return hook(*args) if hook is not None else None

    @property
    def ids(self) -> Sequence[str] | None:
        return getattr(self.episodes, "ids", None)

    def episode_metadata(self) -> list[Row] | None:
        return self._ask("episode_metadata")

    def stream_lengths(self, stream: str) -> Lengths | None:
        return self._ask("stream_lengths", stream)

    def stream_index(self, names: Sequence[str]) -> StreamIndex | None:
        return self._ask("stream_index", names)

    def flat_reader(self, stream: str, lengths: Lengths) -> FlatRead | None:
        return self._ask("flat_reader", stream, lengths)

    def episode_fingerprint(self, index: int) -> str | None:
        return self._ask("episode_fingerprint", index)


def _reader_class(backend: str) -> tuple[type[Reader], dict[str, str]]:
    """(Reader class, the options the backend fixes) of `backend`."""
    name = backend.removesuffix("-files")
    if name != backend and name in FILE_SETS:
        from .multifile import FileSetReader

        return FileSetReader, {"reader_backend": name}
    if name != backend or backend not in BACKENDS:
        known = [*BACKENDS, *(f"{b}-files" for b in FILE_SETS)]
        raise ValueError(f"Unsupported backend {backend!r}; known backends: {', '.join(sorted(known))}")
    module, attribute = BACKENDS[backend]
    return getattr(import_module(f".{module}", __package__), attribute), {}


def _reader_options(cls: type[Reader]) -> set[str]:
    """The keyword options `cls(path, ...)` takes, from its signature (through `**options` to its base class)."""
    names: set[str] = set()
    for klass in cls.__mro__:
        if klass is Reader:
            break
        if "__init__" in vars(klass):
            parameters = list(inspect.signature(klass.__init__).parameters.values())[2:]  # self, path
            names.update(p.name for p in parameters if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))
            if all(p.kind is not p.VAR_KEYWORD for p in parameters):
                break
    return names


def open_reader(path: Path, backend: str, **options: Option) -> Reader:
    """The reader of `backend` over `path` (no detection, no preparation markers)."""
    cls, fixed = _reader_class(backend)
    accepted = _reader_options(cls) - fixed.keys()
    if options.keys() - accepted:
        unknown = ", ".join(sorted(options.keys() - accepted))
        raise TypeError(f"The {backend} reader does not take {unknown}; it takes: {', '.join(sorted(accepted))}")
    return cls(path, **fixed, **options)  # ty: ignore[too-many-positional-arguments]  # a backend's own __init__, not Reader's

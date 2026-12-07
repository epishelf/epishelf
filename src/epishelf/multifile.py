"""Read multiple native files without flattening source episodes."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

from .core import DataError, Episode, Reader, index_of
from .dataset import FILE_SETS, open_reader
from .fsio import safe_target

if TYPE_CHECKING:
    from ._typing import JSON, PathLike, Row


class FileSetReader(Reader):
    def __init__(
        self,
        root: PathLike,
        *,
        reader_backend: str,
        include: Iterable[str] | None = None,
        max_open_readers: int = 1,
        opened: Mapping[str, Reader] | None = None,
    ) -> None:
        """Episodes of the files under `root` (`include`: paths or glob patterns), each ID qualified by its file.
        `opened` ({relative path: reader}) stands for files already read elsewhere, as a prepared archive is, so their
        episodes keep the IDs they have in the full set."""
        self.root = Path(root)
        self.opened = dict(opened or {})
        self.reader_backend = reader_backend
        if reader_backend not in FILE_SETS:
            raise ValueError(f"Unsupported file-set backend: {reader_backend}")
        if max_open_readers < 1:
            raise ValueError("max_open_readers must be positive")
        self.max_open_readers = max_open_readers
        explicit = include is not None
        if self.opened:
            include = list(self.opened)
        elif include is None:
            include = [FILE_SETS[reader_backend][0]]
        self.files: list[str] = []
        for name in include:  # a glob pattern (relative to the root) selects its matches in sorted order
            if any(c in name for c in "*?["):
                member = Path.is_dir if FILE_SETS[reader_backend][2] else Path.is_file
                found = sorted(str(p.relative_to(self.root)) for p in self.root.glob(name) if member(p))
                if not found and explicit:
                    raise DataError(f"{self.root}: no file matches {name!r}")
                self.files.extend(found)
            else:
                self.files.append(name)
        if not self.files or len(set(self.files)) != len(self.files):
            raise DataError("A file set requires a nonempty, unique file selection")
        self.counts = [0]
        self._readers: OrderedDict[int, Reader] = OrderedDict()
        for i in range(len(self.files)):
            self.counts.append(self.counts[-1] + len(self._reader(i)))
        self._readers.clear()

    def _reader(self, index: int) -> Reader:
        if self.files[index] in self.opened:
            return self.opened[self.files[index]]
        if index not in self._readers:
            reader = open_reader(safe_target(self.root, self.files[index]), self.reader_backend)
            if len(self._readers) >= self.max_open_readers:
                self._readers.popitem(last=False)
            self._readers[index] = reader
        self._readers.move_to_end(index)
        return self._readers[index]

    def __getstate__(self) -> dict[str, object]:
        return {**self.__dict__, "_readers": OrderedDict()}

    def _layout(self, relative: str) -> dict[str, JSON]:
        """What a file's relative path says about its episodes, by the file set's entry in `FILE_SETS`."""
        found = FILE_SETS[self.reader_backend][1]
        if found is None:
            return {}
        module, function = found
        return getattr(import_module(f".{module}", __package__), function)(relative)

    def __len__(self) -> int:
        return self.counts[-1]

    def episode_metadata(self) -> list[Row] | None:
        rows = []
        for index, relative in enumerate(self.files):
            native = self._reader(index).episode_metadata()
            if native is None:  # a file whose reader cannot list its episodes without opening them
                return None
            for row in native:
                rows.append(
                    {
                        **row,
                        **self._layout(relative),
                        "id": f"{relative}::{row['id']}",
                        "file": relative,
                        "native_episode_id": row["id"],
                    }
                )
        return rows

    def __getitem__(self, index: int) -> Episode:
        index = index_of(index, len(self))
        file_index = bisect_right(self.counts, index) - 1
        episode = self._reader(file_index)[index - self.counts[file_index]]
        relative = self.files[file_index]
        return Episode(
            f"{relative}::{episode.id}",
            episode.streams,
            {
                **episode.metadata,
                **self._layout(relative),
                "file": relative,
                "native_episode_id": episode.id,
            },
            batch_reader=episode.batch_reader,
        )

"""Blob Pack members with process-wide index and descriptor retention."""

from __future__ import annotations

import io
import os
import pickle
from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, NoReturn

from ..resources import _close_discarded, manager, owner_for

if TYPE_CHECKING:
    from types import TracebackType

    from blobpack import PackSet

    from ..resources import _Lease

    _ShardKey = tuple[str, str, bool]  # (absolute pack directory, shard path, random access)


@dataclass(frozen=True)
class BlobMedia:
    """A media blob in a Blob Pack: `pack_dir` holds the shards, `ref` is the `zip://member::shard` reference."""

    pack_dir: str
    ref: str

    def __str__(self) -> str:
        return f"{self.ref} ({self.pack_dir})"


@dataclass(frozen=True, eq=False)
class MemoryMedia:
    """An encoded file held in memory, such as a member of a compressed archive: `key` names its content uniquely
    (decoders are reused by it), `data` holds its bytes."""

    key: str
    data: bytes = field(repr=False)

    def __str__(self) -> str:
        return f"{self.key} (in memory)"


class _Handle(io.IOBase):
    def __init__(self, lease: _Lease[PackSet], handle: io.BufferedReader) -> None:
        self._lease, self._handle = lease, handle
        lease.entry.cleanup = handle.close

    def __del__(self) -> None:
        # The lease finalizer only marks abandonment; the pool reclaims it lazily.
        pass

    def _check(self) -> None:
        if self.closed or self._lease.entry.released or self._lease.pool.pid != os.getpid():
            raise ValueError("Media handle is closed or inherited from another process")

    def read(self, size: int = -1) -> bytes:
        self._check()
        return self._handle.read(size)

    def readinto(self, buffer: bytearray | memoryview) -> int:
        self._check()
        return self._handle.readinto(buffer)

    def seek(self, offset: int, whence: int = 0) -> int:
        self._check()
        return self._handle.seek(offset, whence)

    def tell(self) -> int:
        self._check()
        return self._handle.tell()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._lease.release(failed=exc_type is not None)
        super().close()

    def close(self) -> None:
        self._lease.release()
        super().close()

    def __getstate__(self) -> NoReturn:
        raise TypeError("Live media handles cannot be pickled")


class ShardPool:
    """Reader-owned shards under process budgets; live member handles pin indices and descriptors."""

    def __init__(self, limit: int, max_open_files: int = 16, random_access: bool = False) -> None:
        if limit < 1 or max_open_files < 1:
            raise ValueError("Invalid shard cache limits")
        self.limit, self.max_open_files, self.random_access = limit, max_open_files, random_access
        self._owner = owner_for(self)

    @property
    def shards(self) -> OrderedDict[Hashable, bytes]:
        return manager().pools["shard_indices"].values(self._owner)

    @property
    def _open(self) -> OrderedDict[Hashable, PackSet]:
        return manager().pools["shard_descriptors"].values(self._owner)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "limit": self.limit,
            "max_open_files": self.max_open_files,
            "random_access": self.random_access,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(**state)

    def key(self, media: BlobMedia) -> _ShardKey:
        from blobpack import parse_ref

        return os.path.abspath(media.pack_dir), PurePosixPath(parse_ref(media.ref)[1]).as_posix(), self.random_access

    def open(self, media: BlobMedia) -> _Handle:
        """A bounded, seekable member handle; close it to release its shard lease."""
        from blobpack import PackSet, parse_ref

        current, key = manager(), self.key(media)

        def create() -> PackSet:
            pack: PackSet | None = None

            def index() -> bytes:
                nonlocal pack
                path = PurePosixPath(parse_ref(media.ref)[1])
                pack = PackSet(
                    media.pack_dir,
                    pattern=path.name,
                    ref_base="" if path.parent.as_posix() == "." else path.parent.as_posix(),
                    random_access=self.random_access,
                )
                with pack.open(media.ref):
                    pass  # Force index validation before retaining a descriptor-free snapshot.
                return pickle.dumps(pack)

            try:
                snapshot = current.cached("shard_indices", self._owner, key, index, self.limit)
                return pack if pack is not None else pickle.loads(snapshot)
            except BaseException:
                if pack is not None:
                    _close_discarded(pack.close)
                raise

        lease = current.lease("shard_descriptors", self._owner, key, create, self.max_open_files)
        try:
            return _Handle(lease, lease.__enter__().open(media.ref))
        except BaseException:
            lease.release(failed=True)
            raise

    def close(self) -> None:
        manager().retire(self._owner)
        self._owner = owner_for(self)

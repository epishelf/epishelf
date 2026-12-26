"""VideoReader: bounded, worker-local decoders over paths and Blob Pack members; still images too."""

from __future__ import annotations

import hashlib
import math
import operator
import os
from collections import OrderedDict
from collections.abc import Hashable, Iterable, Sequence
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any, Literal, overload

from ..core import DataError
from ..resources import _close_discarded, manager, owner_for
from .blobs import BlobMedia, ShardPool
from .decode import NATIVE_FORMATS, Decoder
from .image import decode_rgb

if TYPE_CHECKING:
    from typing import TypeAlias

    import numpy as np
    import numpy.typing as npt

    from .._typing import Media, MediaFile
    from ..resources import _Lease
    from .blobs import _ShardKey

    _Decoding: TypeAlias = tuple[Decoder, ExitStack, _ShardKey | None]  # a decoder, what closes it, its shard

TOLERANCE_S = 1e-4  # how far a frame's PTS may lie from the time asked for (LeRobot's default tolerance_s)


def _name(media: Media) -> tuple[str, str] | str:
    return (os.path.abspath(media.pack_dir), media.ref) if isinstance(media, BlobMedia) else os.path.abspath(media)


class VideoReader:
    """Reader-owned decoders under process-wide budgets. Constructor limits also bound idle retention.

    `threads` is FFmpeg parallelism (default 1); `random_access` advises media descriptors for training windows.
    The default keeps readahead for sequential conversion. Complete decoder operations hold exclusive leases.
    """

    def __init__(
        self, *, max_decoders: int = 8, max_shards: int = 1024, threads: int = 1, random_access: bool = False
    ) -> None:
        if max_decoders < 1 or max_shards < 1 or threads < 0:
            raise ValueError("Invalid decoder, shard or thread limits")
        self.max_decoders, self.max_shards, self.threads = max_decoders, max_shards, threads
        self.random_access = bool(random_access)
        self._owner = owner_for(self)
        self._shards = ShardPool(max_shards, max_open_files=max(16, max_decoders + 1), random_access=random_access)

    @property
    def _decoders(self) -> OrderedDict[Hashable, _Decoding]:
        return manager().pools["decoders"].values(self._owner)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "max_decoders": self.max_decoders,
            "max_shards": self.max_shards,
            "threads": self.threads,
            "random_access": self.random_access,
            "shards": self._shards,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = dict(state)
        shards = state.pop("shards", None)
        self.__init__(**state)
        if shards is not None:
            self._shards = shards

    def close(self) -> None:
        """Release idle retention and retire active leases on return; live media handles remain valid."""
        manager().retire(self._owner)
        self._owner = owner_for(self)
        self._shards.close()

    def open_media(self, media: Media) -> MediaFile:
        """A readable binary file object for a path or a Blob Pack member (no whole-blob extraction)."""
        if isinstance(media, BlobMedia):
            return self._shards.open(media)
        # a small buffer: open() sizes it by st_blksize, which network filesystems set to megabytes, read on each seek
        handle = open(media, "rb", buffering=1 << 16)
        try:
            if self.random_access and hasattr(os, "posix_fadvise"):
                os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
            return handle
        except BaseException:
            handle.close()
            raise

    def _decoder(
        self,
        media: Media,
        pixel_format: str | None = None,
        size: tuple[int, ...] | None = None,
        frame_map: str | None = None,
    ) -> _Lease[_Decoding]:
        mapped = None if frame_map is None else hashlib.sha256(frame_map.encode()).hexdigest()
        key = (_name(media), pixel_format, size, self.threads, self.random_access, mapped)

        def create() -> _Decoding:
            resources = ExitStack()
            try:
                source = resources.enter_context(self.open_media(media))
                decoder = Decoder(source, pixel_format, self.threads, size, frame_map)
                resources.callback(decoder.close)
                shard = self._shards.key(media) if isinstance(media, BlobMedia) else None
                return decoder, resources, shard
            except BaseException:
                _close_discarded(resources.close)
                raise

        return manager().lease("decoders", self._owner, key, create, self.max_decoders)

    def _played(
        self,
        media: Media,
        seconds: Iterable[float],
        pixel_format: str | None,
        size: Sequence[int] | None = None,
        frame_map: str | None = None,
    ) -> tuple[list[np.ndarray], list[float]]:
        if pixel_format is not None and pixel_format not in NATIVE_FORMATS:
            raise ValueError("Unsupported native pixel format")
        if size is not None:
            size = tuple(int(v) for v in size)
            if pixel_format is not None or len(size) != 2 or min(size) < 1:
                raise ValueError("size is a positive (height, width) for RGB output")
        seconds = [float(t) for t in seconds]
        if not seconds:
            return [], []
        if any(not math.isfinite(t) or t < 0 for t in seconds):
            raise DataError("Video timestamps must be finite and nonnegative")
        try:
            with self._decoder(media, pixel_format, size, frame_map) as (decoder, _, _):
                return decoder.played_at(seconds)
        except DataError:
            raise
        except (ImportError, RuntimeError, ValueError, IndexError, OSError) as exc:
            raise DataError(f"{_name(media)}: decoding failed ({exc}); check timestamps and media") from exc

    # --- the frame displayed at each time ---

    @overload
    def frames_played_at(
        self,
        media: Media,
        seconds: Iterable[float],
        *,
        pixel_format: str | None = None,
        size: Sequence[int] | None = None,
        with_pts: Literal[False] = False,
        frame_map: str | None = None,
    ) -> list[np.ndarray]: ...

    @overload
    def frames_played_at(
        self,
        media: Media,
        seconds: Iterable[float],
        *,
        pixel_format: str | None = None,
        size: Sequence[int] | None = None,
        with_pts: Literal[True],
        frame_map: str | None = None,
    ) -> tuple[list[np.ndarray], list[float]]: ...

    def frames_played_at(
        self,
        media: Media,
        seconds: Iterable[float],
        *,
        pixel_format: str | None = None,
        size: Sequence[int] | None = None,
        with_pts: bool = False,
        frame_map: str | None = None,
    ) -> list[np.ndarray] | tuple[list[np.ndarray], list[float]]:
        """The frame displayed at each time (half-open display intervals; the end of the video is not a valid time):
        RGB HWC uint8 (resized in the decoder to `size`, (height, width), if given: bilinear, antialiased), or with
        `pixel_format` (gray, gray12le, gray16le, gray16be) native values HW uint16. `frame_map`: as `frames_at`."""
        frames, pts = self._played(media, seconds, pixel_format, size, frame_map)
        return (frames, pts) if with_pts else frames

    # --- the frame whose presentation time is the requested one ---

    @overload
    def frames_at(
        self,
        media: Media,
        seconds: Iterable[float],
        *,
        tolerance: float = TOLERANCE_S,
        pixel_format: str | None = None,
        size: Sequence[int] | None = None,
        with_pts: Literal[False] = False,
        frame_map: str | None = None,
    ) -> list[np.ndarray]: ...

    @overload
    def frames_at(
        self,
        media: Media,
        seconds: Iterable[float],
        *,
        tolerance: float = TOLERANCE_S,
        pixel_format: str | None = None,
        size: Sequence[int] | None = None,
        with_pts: Literal[True],
        frame_map: str | None = None,
    ) -> tuple[list[np.ndarray], list[float]]: ...

    def frames_at(
        self,
        media: Media,
        seconds: Iterable[float],
        *,
        tolerance: float = TOLERANCE_S,
        pixel_format: str | None = None,
        size: Sequence[int] | None = None,
        with_pts: bool = False,
        frame_map: str | None = None,
    ) -> list[np.ndarray] | tuple[list[np.ndarray], list[float]]:
        """The frame whose presentation time lies within `tolerance` of each time: the one displayed at t + tolerance,
        its PTS checked (a time just below a frame's PTS still selects it). No frame that close is an error.
        `frame_map`: the video's `encode.frame_map`, for exact seeking on it (same frames, less decoding)."""
        if not math.isfinite(tolerance) or tolerance < 0:
            raise DataError("Video tolerance must be finite and nonnegative")
        seconds = [float(t) for t in seconds]
        frames, pts = self._played(media, [t + tolerance for t in seconds], pixel_format, size, frame_map)
        for t, shown in zip(seconds, pts, strict=True):
            if abs(shown - t) > tolerance:
                raise DataError(f"{_name(media)}: no frame within {tolerance} s of {t:.6f} s (shown: {shown:.6f} s)")
        return (frames, pts) if with_pts else frames

    def read_indices(
        self,
        media: Media,
        indices: Iterable[int] | npt.NDArray[np.integer],
        rate: float,
        *,
        tolerance: float = TOLERANCE_S,
        size: Sequence[int] | None = None,
    ) -> list[np.ndarray]:
        """Frames of a constant-rate video by index: frame i is the one at i / rate (frames_at)."""
        indices = [operator.index(i) for i in indices]
        if (indices and min(indices) < 0) or not math.isfinite(rate) or rate <= 0:
            raise DataError(f"{_name(media)}: frame indices must be nonnegative and the rate positive")
        return self.frames_at(media, [i / rate for i in indices], tolerance=tolerance, size=size)

    def frame_count(self, media: Media, rate: float | None) -> int:
        """Frames in the video, from its container header."""
        try:
            with self._decoder(media) as (decoder, _, _):
                return decoder.frame_count(rate)
        except (ImportError, RuntimeError, ValueError, OSError) as exc:
            raise DataError(f"{_name(media)}: {exc}") from exc

    # --- still images ---

    def images(self, medias: Iterable[Media]) -> list[npt.NDArray[np.uint8]]:
        """One RGB HWC uint8 image per media (a path or a Blob Pack member holding an encoded image), in order."""
        out = []
        for media in medias:
            with self.open_media(media) as handle:
                data = handle.read()
            try:
                out.append(decode_rgb(data))
            except DataError as exc:
                raise DataError(f"{_name(media)}: {exc}") from exc
            except OSError as exc:  # Pillow: not an image it can decode
                raise DataError(f"{_name(media)}: decoding failed ({exc})") from exc
        return out

"""HTTP range access: budgeted random access for sampling uncompressed ZIP containers, and one exact range
streamed."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from http.client import HTTPResponse
from io import RawIOBase
from urllib.request import Request, urlopen

from .core import DataError


class HTTPRangeFile(RawIOBase):
    def __init__(self, url: str, *, max_read_bytes: int = 32 * 1024 * 1024, read_ahead_bytes: int = 0) -> None:
        self.url, self.max_read_bytes = url, max_read_bytes
        self.read_ahead_bytes = read_ahead_bytes
        self._cache_start, self._cache = 0, b""
        with urlopen(Request(url, method="HEAD"), timeout=30) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers.get("ETag")
        self.position = self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        position = offset + (
            0
            if whence == 0
            else self.position
            if whence == 1
            else self.size
            if whence == 2
            else -self.size - offset - 1
        )
        if position < 0:
            raise ValueError("Invalid seek")
        self.position = position
        return position

    def read(self, size: int = -1) -> bytes:
        size = max(0, min(self.size - self.position, self.size if size < 0 else size))
        if not size:
            return b""
        if getattr(self, "read_ahead_bytes", 0):
            cached = b""
            if self._cache_start <= self.position < self._cache_start + len(self._cache):
                begin = self.position - self._cache_start
                cached = self._cache[begin : begin + size]
            if len(cached) == size:
                self.position += size
                return cached
            offset = self.position + len(cached)
            need = size - len(cached)
            remaining = self.max_read_bytes - self.bytes_read
            if need > remaining:
                raise DataError("Remote ZIP exceeds the explicit read budget")
            length = min(self.size - offset, remaining, max(need, self.read_ahead_bytes))
            self._cache_start = offset
            self._cache = self._fetch(offset, length)
            data = cached + self._cache[:need]
            self.position += size
            return data
        data = self._fetch(self.position, size)
        self.position += size
        return data

    def _fetch(self, offset: int, size: int) -> bytes:
        if self.bytes_read + size > self.max_read_bytes:
            raise DataError("Remote ZIP exceeds the explicit read budget")
        headers = {"Range": f"bytes={offset}-{offset + size - 1}"}
        if self.etag:
            headers["If-Match"] = self.etag
        with urlopen(Request(self.url, headers=headers), timeout=60) as response:
            expected = f"bytes {offset}-{offset + size - 1}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise DataError("Server did not honor exact range; refusing full download")
            data = response.read(size + 1)
            if len(data) != size:
                raise DataError("Range length changed")
        self.bytes_read += size
        return data


@contextmanager
def range_stream(url: str, start: int, stop: int, headers: Mapping[str, str] | None = None) -> Generator[HTTPResponse]:
    """Bytes [start, stop) of `url` as one streamed response, refused unless the server answers that exact range."""
    request = Request(url, headers={**(headers or {}), "Range": f"bytes={start}-{stop - 1}"})
    with urlopen(request, timeout=60) as response:
        found = response.headers.get("Content-Range", "")
        if response.status != 206 or not found.startswith(f"bytes {start}-{stop - 1}/"):
            raise DataError(f"{url}: the server did not answer bytes {start}-{stop - 1} exactly ({found!r})")
        yield response

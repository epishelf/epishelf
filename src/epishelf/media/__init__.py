"""Media access: the only layer that opens, decodes or selects video frames. Readers name media (a path, a Blob
Pack member or bytes in memory) and ask for frames by one of two rules; everything else stays here. Decoding is TensorCodec's, through
MediaRef: seeking by timestamp (no upfront packet scan), one FFmpeg thread per decoder, resources freed on close.

- `VideoReader.frames_at(media, seconds, tolerance=...)`: the frame whose presentation time lies within `tolerance`
  of each time (LeRobot row timestamps; BRCD steps at i / rate, also as `read_indices`).
- `VideoReader.frames_played_at(media, seconds)`: the frame displayed at each time (playback semantics).

Both give RGB HWC uint8, or with `pixel_format` (gray, gray12le, gray16le, gray16be) native values HW uint16.
`VideoReader.images(medias)` decodes still images (one per blob) to RGB HWC uint8.
Modules: `blobs` (Blob Pack members as media, shard handles per process), `decode` (one open video), `image` (still
images), `reader` (decoder lifetimes, fork safety, the selection rules), `encode` (conversion encodings, PyAV).
"""

from .blobs import BlobMedia, MemoryMedia
from .reader import VideoReader

__all__ = ["BlobMedia", "MemoryMedia", "VideoReader"]

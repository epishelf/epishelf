"""One open video, decoded by TensorCodec through MediaRef: frames by playback time, seeking by timestamp (no upfront
packet scan; overshooting seeks retry earlier) or, given the video's frame map, exactly on that map, one FFmpeg thread unless asked (parallelism comes from DataLoader
workers). Closing frees FFmpeg resources at once."""

from __future__ import annotations

import functools
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .._typing import MediaFile

NATIVE_FORMATS = {"gray", "gray12le", "gray16le", "gray16be"}


class Decoder:
    """MediaRef's TensorCodec adapter: RGB (resized to `size`, (height, width), if given), or with `pixel_format`
    native gray values."""

    def __init__(
        self,
        source: MediaFile,
        pixel_format: str | None = None,
        threads: int = 1,
        size: Sequence[int] | None = None,
        frame_map: str | None = None,
    ) -> None:
        """`frame_map` (`encode.frame_map`'s JSON for this very video): exact seeking on that map, without the
        decoder's own packet scan or the lookahead timestamp seeking needs."""
        from mediaref.video_decoder import TensorCodecVideoDecoder

        options: dict[str, Any] = {"seek_mode": "timestamp", "dimension_order": "NHWC", "num_ffmpeg_threads": threads}
        if frame_map is not None:
            from .encode import decoder_mappings

            mappings = decoder_mappings(frame_map, arrays=_array_mappings())
            options.update(seek_mode="exact", custom_frame_mappings=mappings)
        if pixel_format is not None:
            options.update(output_format="native", expected_pixel_format=pixel_format)
        if size is not None:  # resized in the decoder: bilinear, antialiased, after RGB conversion
            from tensorcodec.transforms import Resize

            options["transforms"] = [Resize(size)]
        self.native = pixel_format
        self.decoder = TensorCodecVideoDecoder(source, **options)

    def played_at(self, seconds: Iterable[float]) -> tuple[list[np.ndarray], list[float]]:
        """-> (frames: RGB HWC uint8, or native HW uint16; their presentation times), in the order of `seconds`."""
        batch = self.decoder.get_frames_played_at(list(seconds))
        data = np.asarray(batch.data)
        # MediaRef returns NHWC as an NCHW view: transposing back (or taking the one native channel) is the
        # decoder's own contiguous array again, without a copy
        frames = data[:, 0] if self.native else data.transpose(0, 2, 3, 1)
        return list(frames), [float(t) for t in np.asarray(batch.pts_seconds)]

    def frame_count(self, rate: float | None) -> int:
        """Frames in the stream, from the container header (its frame count, else duration x rate)."""
        metadata = self.decoder.metadata
        if metadata.num_frames_from_header:
            return int(metadata.num_frames_from_header)
        if metadata.duration_seconds_from_header is None:
            raise ValueError("the container states neither a frame count nor a duration")
        return int(round(metadata.duration_seconds_from_header * rate))

    def close(self) -> None:
        self.decoder.close()


@functools.cache
def _array_mappings() -> bool:
    """Whether the installed TensorCodec takes frame mappings as arrays (else ffprobe-style JSON)."""
    from tensorcodec.decoders._decoder import VideoDecoder

    try:
        probe = {"pts": [0], "duration": [1], "key_frame": [True]}  # parsed without opening a video
        VideoDecoder._read_mappings(None, probe)  # ty: ignore[invalid-argument-type]
    except (ValueError, TypeError, AttributeError):
        return False
    return True

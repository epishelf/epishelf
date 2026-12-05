"""One open video, decoded by TensorCodec through MediaRef: frames by playback time, seeking by timestamp (no upfront
packet scan; overshooting seeks retry earlier), one FFmpeg thread unless asked (parallelism comes from DataLoader
workers). Closing frees FFmpeg resources at once."""

from __future__ import annotations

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
        self, source: MediaFile, pixel_format: str | None = None, threads: int = 1, size: Sequence[int] | None = None
    ) -> None:
        from mediaref.video_decoder import TensorCodecVideoDecoder

        options: dict[str, Any] = {"seek_mode": "timestamp", "dimension_order": "NHWC", "num_ffmpeg_threads": threads}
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

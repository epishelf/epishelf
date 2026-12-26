"""Image encodings for conversion: `<container>/<codec>[:key=value...]`, or `copy`.

    mkv/ffv1[:gop=N]                      lossless RGB video (the default: mkv/ffv1:gop=1)
    mp4|mkv/h264[:crf=Q|:lossless][:gop=N]  H.264: 4:2:0 at a constant rate factor, or lossless RGB (QP 0)
    mp4|mkv/av1[:crf=Q][:gop=N]           AV1 (SVT-AV1, preset 8), 4:2:0
    frames/png[:level=L]                  one lossless PNG per step
    copy                                  the source's own encoded media, unchanged

The pixel format follows from losslessness (RGB as given, else 4:2:0); nothing else is configurable. A spec resolves to
its full form (every default written out), which conversions record.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import zlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from ..core import DataError

if TYPE_CHECKING:
    import numpy.typing as npt
    from av.container import OutputContainer
    from av.packet import Packet

    from .._typing import MediaFile, PathLike

_CODECS = {  # codec -> containers, keys, defaults
    "ffv1": ({"mkv"}, {"gop"}, {"gop": 1}),
    "h264": ({"mp4", "mkv"}, {"gop", "crf", "lossless"}, {"gop": 2, "crf": 23}),
    "av1": ({"mp4", "mkv"}, {"gop", "crf"}, {"gop": 2, "crf": 30}),
    "png": ({"frames"}, {"level"}, {"level": 3}),
}
DEFAULT = "mkv/ffv1:gop=1"
AV1_PRESET = 8  # SVT-AV1's speed preset, pinned rather than the library's default; 10 and 12 encode faster but need
# 1.1 and 1.4 times the bytes for the same PSNR (reports/encodings.json)
REVISION = 2  # of what encode_video writes for a spec; part of a conversion's identity
ENCODER_RATE = Fraction(25)  # encoders' time base and x264's fps (its own default); the container keeps the step rate


@dataclass(frozen=True)
class Encoding:
    container: str  # mkv, mp4, frames; "" for copy
    codec: str  # ffv1, h264, av1, png, copy
    options: tuple[tuple[str, int], ...]  # sorted (key, value) pairs, defaults filled in; lossless is True

    @property
    def lossless(self) -> bool:
        return self.codec in {"ffv1", "png", "copy"} or bool(dict(self.options).get("lossless", False))

    @property
    def video(self) -> bool:
        return self.container in {"mkv", "mp4"} or self.codec == "copy"

    @property
    def frames(self) -> bool:
        return self.container == "frames"

    def __str__(self) -> str:
        if self.codec == "copy":
            return "copy"
        opts = "".join(f":{k}" if v is True else f":{k}={v}" for k, v in self.options)
        return f"{self.container}/{self.codec}{opts}"


def parse(spec: str) -> Encoding:
    """`<container>/<codec>[:key=value...]` or `copy` -> Encoding, with defaults filled in; anything else is an error."""
    spec = spec.strip()
    if spec == "copy":
        return Encoding("", "copy", ())
    head, *parts = spec.split(":")
    container, _, codec = head.partition("/")
    if codec not in _CODECS:
        raise ValueError(f"encoding {spec!r}: codec must be one of {sorted(_CODECS)} (or 'copy')")
    containers, keys, defaults = _CODECS[codec]
    if container not in containers:
        raise ValueError(f"encoding {spec!r}: {codec} goes in {sorted(containers)}, not {container!r}")
    options: dict[str, int] = {}
    for part in parts:
        key, eq, value = part.partition("=")
        if key not in keys:
            raise ValueError(f"encoding {spec!r}: {codec} takes {sorted(keys)}, not {key!r}")
        if key in options:
            raise ValueError(f"encoding {spec!r}: {key} given twice")
        if key == "lossless":
            if eq:
                raise ValueError(f"encoding {spec!r}: lossless takes no value")
            options[key] = True
        else:
            try:
                options[key] = int(value)
            except ValueError:
                raise ValueError(f"encoding {spec!r}: {key} must be an integer") from None
    if options.get("lossless") and "crf" in options:
        raise ValueError(f"encoding {spec!r}: lossless and crf exclude each other")
    if options.get("gop", 1) < 1 or not 0 <= options.get("level", 0) <= 9 or not 0 <= options.get("crf", 0) <= 63:
        raise ValueError(f"encoding {spec!r}: gop >= 1, level 0-9, crf 0-63")
    for key, value in defaults.items():
        if key == "crf" and options.get("lossless"):
            continue
        options.setdefault(key, value)
    return Encoding(container, codec, tuple(sorted(options.items())))


def encode_video(
    encoding: Encoding, frames: Iterable[npt.ArrayLike], path: PathLike, rate: float, threads: int = 1
) -> tuple[int, int]:
    """RGB HWC uint8 frames (an iterable) -> a video file at `path`, frame i at PTS i / rate; returns (height, width).

    `threads`: the encoder's thread count, never FFmpeg's automatic choice (one per core, in every process). H.264's
    output depends on it; FFV1's and SVT-AV1's do not. SVT-AV1 has no exact count: it takes only 1 (`lp=1`). The
    container is written bit-exact (no random Matroska segment UID, no muxer version), so equal inputs and options
    give equal bytes. Encoders run at a fixed nominal rate whatever `rate` is (x264's rate control reads it: the same crf
    gives about three times the bytes at 1 frame per second as at 25), so a spec means one quality at every step rate;
    packets are stamped i / rate and the container states that rate (an H.264 stream's own timing says 25)."""
    import av

    options = dict(encoding.options)
    lossless = encoding.lossless
    if encoding.codec == "ffv1":
        codec, pixel_format, codec_options = "ffv1", "bgr0", {}  # bgr0: RGB without chroma subsampling, lossless
    elif encoding.codec == "h264" and lossless:
        codec, pixel_format, codec_options = "libx264rgb", "rgb24", {"qp": "0"}
    else:
        codec = {"h264": "libx264", "av1": "libsvtav1"}[encoding.codec]
        pixel_format, codec_options = "yuv420p", {"crf": str(options["crf"])}
    codec_options["g"] = str(options["gop"])
    if codec.startswith("libx264"):
        codec_options["bf"] = "0"  # no B-frames: no reorder delay, so a frame read at a keyframe decodes one frame
        codec_options["x264-params"] = f"fps={ENCODER_RATE}"  # x264's own; the container keeps the step rate
    if codec == "libsvtav1":
        if threads != 1:
            raise DataError("SVT-AV1 takes no exact thread count; encode AV1 with threads=1")
        codec_options["preset"] = str(AV1_PRESET)
        codec_options["svtav1-params"] = "lp=1"
    time_base = Fraction(1, 1) / Fraction(rate).limit_denominator(1_000_000)
    stream = None
    container_format = {"mkv": "matroska", "mp4": "mp4"}[encoding.container]
    with av.open(str(path), "w", format=container_format, options={"fflags": "+bitexact"}) as container:
        for index, frame in enumerate(frames):
            frame = _rgb(frame)
            if stream is None:
                if pixel_format == "yuv420p" and (frame.shape[0] % 2 or frame.shape[1] % 2):
                    raise DataError(f"4:2:0 needs even frame sizes, not {frame.shape[:2]}; choose a lossless encoding")
                added = container.add_stream(codec, rate=1 / time_base)  # the container's rate: the step rate
                assert isinstance(added, av.VideoStream)  # a video codec gives a video stream
                stream = added
                context = stream.codec_context  # PyAV 19 deprecates these on the stream itself
                context.width, context.height, context.pix_fmt = frame.shape[1], frame.shape[0], pixel_format
                context.options = {**codec_options}
                context.thread_count = threads
                context.time_base = 1 / ENCODER_RATE
                stream.time_base = time_base
            elif frame.shape[:2] != (stream.codec_context.height, stream.codec_context.width):
                raise DataError("frame size changes within an episode")
            out = av.VideoFrame.from_ndarray(frame, format="rgb24")
            out.pts, out.time_base = index, 1 / ENCODER_RATE
            _mux(container, stream.encode(out), time_base)
        if stream is None:
            raise DataError("an empty image stream has no video to write")
        _mux(container, stream.encode(), time_base)
    return stream.codec_context.height, stream.codec_context.width


def _mux(container: OutputContainer, packets: Iterable[Packet], time_base: Fraction) -> None:
    for packet in packets:  # one frame each: the same frame numbers, now i / rate apart and 1 / rate long
        packet.time_base, packet.duration = time_base, 1
        container.mux(packet)


def stored_pts(source: PathLike | MediaFile) -> list[float]:
    """The presentation time (seconds) of every frame as the container stores it, in order: what a reader must ask
    for (a container may round i / rate, as Matroska does to milliseconds). `source`: a path or a binary file."""
    import av

    with av.open(source if hasattr(source, "read") else str(source), "r") as container:
        stream = container.streams.best("video")  # the stream a decoder selects (FFmpeg's choice)
        if stream is None:
            raise DataError("the file holds no video stream")
        pts = sorted(p.pts for p in container.demux(stream) if p.pts is not None)
        time_base = stream.time_base
        if time_base is None:
            raise DataError("the video stream has no time base")
        return [float(p * time_base) for p in pts]


FRAME_MAP = 5  # the frame-map format and the units' map tables; conversions record it, so units from another one are not resumed
SEEKABLE = {"mov", "mp4", "matroska", "webm"}  # containers whose index exact seeking can rely on


def _deltas(values: np.ndarray) -> str:
    """Integers as their first value and successive differences, int64 little-endian, zlib-compressed, base64: a
    constant or periodic sequence (constant-rate PTS, Matroska's 33/34 ms, key frames every GOP) takes a few bytes."""
    d = np.diff(np.asarray(values, np.int64), prepend=np.int64(0)).astype("<i8")
    return base64.b64encode(zlib.compress(d.tobytes(), 9)).decode()


def _undeltas(text: str) -> np.ndarray:
    return np.cumsum(np.frombuffer(zlib.decompress(base64.b64decode(text)), "<i8")).astype(np.int64)


def _pack(time_base: Sequence[int], pts: np.ndarray, last_duration: int, keys: np.ndarray) -> str:
    return json.dumps(
        {
            "time_base": list(time_base),
            "pts": _deltas(pts),
            "last_duration": int(last_duration),
            "keys": _deltas(keys),
        },
        separators=(",", ":"),
    )


def unpack_frame_map(frame_map: str) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
    """A stored frame map as (time base, PTS, durations, key-frame flags): each frame lasts until the next one, the
    last for its stored duration."""
    try:
        data = json.loads(frame_map)
        pts = _undeltas(data["pts"])
        durations = np.append(np.diff(pts), min(max(int(data["last_duration"]), 0), 2**62)).astype(np.int64)
        positions = _undeltas(data["keys"])
        raw_base, raw_last = data["time_base"], data["last_duration"]
        if not isinstance(raw_base, list) or not all(type(v) is int for v in raw_base) or type(raw_last) is not int:
            raise ValueError("time base and last duration must be JSON integers")
        base, last = list(raw_base), raw_last
        if len(base) != 2 or not all(0 < v < 2**62 for v in base) or not 0 < last < 2**62:
            raise ValueError("time base or last duration out of range")
        if not len(positions) or positions.min() < 0 or positions.max() >= len(pts) or positions[0] != 0:
            raise ValueError("key frames missing, outside the frames, or not first")
        if len(pts) and int(pts.max()) - int(pts.min()) >= 2**62:
            raise ValueError("frame PTS span beyond what durations can hold")
        if len(pts) > 1 and np.any(pts[1:] <= pts[:-1]):  # compared directly: a difference could wrap
            raise ValueError("frame PTS not strictly increasing")
        keys = np.zeros(len(pts), bool)
        keys[positions] = True
    except (ValueError, KeyError, TypeError, IndexError, OverflowError, zlib.error, binascii.Error) as exc:
        raise DataError(f"malformed frame map ({exc})") from exc
    return base, pts, durations, keys


def decoder_mappings(frame_map: str, arrays: bool) -> dict | str:
    """A stored frame map in the form a decoder's `custom_frame_mappings` takes: arrays, or ffprobe-style JSON."""
    _, pts, durations, keys = unpack_frame_map(frame_map)
    if arrays:
        return {"pts": pts, "duration": durations, "key_frame": keys}
    frames = [{"pts": int(p), "duration": int(d), "key_frame": int(k)} for p, d, k in zip(pts, durations, keys)]
    return json.dumps({"frames": frames}, separators=(",", ":"))


class SpanMap:
    """A video's frame map expanded once, for cutting the spans of the episodes that share the video."""

    def __init__(self, frame_map: str) -> None:
        self.base, self.pts, self.durations, keys = unpack_frame_map(frame_map)
        self.times = self.pts.astype(np.float64) * self.base[0] / self.base[1]
        self.keys = np.flatnonzero(keys)

    def nearest(self, t: float) -> int:
        i = int(np.searchsorted(self.times, t))
        if i < len(self.times) and (i == 0 or self.times[i] - t <= t - self.times[i - 1]):
            return i
        return i - 1

    def span(self, seconds: Sequence[float]) -> str | None:
        """From the key frame at or before the first time's frame through the last time's frame; none if empty."""
        if not len(seconds):
            return None
        lo, hi = self.nearest(min(seconds)), self.nearest(max(seconds))
        k = int(np.searchsorted(self.keys, lo, side="right")) - 1
        if k < 0:
            return None
        lo = int(self.keys[k])
        inside = self.keys[k : int(np.searchsorted(self.keys, hi, side="right"))] - lo
        return _pack(self.base, self.pts[lo : hi + 1], int(self.durations[hi]), inside)


def episode_map(frame_map: str | None, seconds: Sequence[float]) -> str | None:
    """The part of a video's frame map one episode reads (`SpanMap.span`; keep a `SpanMap` to cut many)."""
    return None if frame_map is None else SpanMap(frame_map).span(seconds)


def frame_map(source: PathLike | MediaFile) -> str | None:
    """The video's frame map (`timing`'s second part)."""
    return timing(source)[1]


def timing(source: PathLike | MediaFile) -> tuple[list[float], str | None]:
    """In one pass over the packets of the stream a decoder selects, without decoding: `stored_pts` (every frame's
    presentation time in seconds) and the video's frame map, as compact JSON: its time base, the frames' integer PTS
    in presentation order and the key frames' positions (each zlib-compressed differences), and the last frame's
    duration (each other frame lasts until the next); `decoder_mappings` gives TensorCodec's and TorchCodec's
    `custom_frame_mappings` from it. The map is None when none is trustworthy (a container without a seek index, a
    first frame that is not a key frame, repeated PTS, an unknown last duration): readers then seek by timestamp."""
    import av

    with av.open(source if hasattr(source, "read") else str(source), "r") as container:
        stream = container.streams.best("video")  # FFmpeg's choice, as the decoder makes it
        if stream is None or stream.time_base is None:
            raise DataError("the file holds no video stream with a time base")
        time_base = stream.time_base
        seekable = bool(set(container.format.name.split(",")) & SEEKABLE)  # e.g. not MPEG-TS
        packets = sorted((p.pts, p.duration or 0, bool(p.is_keyframe), bool(p.size) and not p.is_discard)
                         for p in container.demux(stream) if p.pts is not None)  # fmt: skip
    stored = [float(p[0] * time_base) for p in packets]
    frames = [p for p in packets if p[3]]  # what a decoder presents: no empty or discarded packets
    if not seekable or not frames or not frames[0][2]:
        return stored, None
    pts = np.array([p[0] for p in frames], np.int64)
    if np.any(np.diff(pts) <= 0) or frames[-1][1] <= 0:
        return stored, None
    keys = np.flatnonzero([p[2] for p in frames])
    return stored, _pack([time_base.numerator, time_base.denominator], pts, frames[-1][1], keys)


def match_pts(
    stored: Sequence[float] | npt.NDArray[np.floating],
    seconds: Sequence[float] | npt.NDArray[np.floating],
    tolerance: float,
) -> npt.NDArray[np.float64]:
    """For each requested time the stored PTS within `tolerance` of it (the nearest); none that close is an error."""
    stored = np.asarray(stored, np.float64)
    seconds = np.asarray(seconds, np.float64)
    if not len(stored):
        raise DataError("the video holds no frames")
    after = np.searchsorted(stored, seconds)
    left, right = np.clip(after - 1, 0, len(stored) - 1), np.clip(after, 0, len(stored) - 1)
    nearest = np.where(np.abs(stored[left] - seconds) <= np.abs(stored[right] - seconds), left, right)
    found = stored[nearest]
    far = np.abs(found - seconds) > tolerance
    if far.any():
        i = int(np.flatnonzero(far)[0])
        raise DataError(f"no frame within {tolerance} s of {seconds[i]:.6f} s (nearest: {found[i]:.6f} s)")
    return found


def encode_png(encoding: Encoding, frame: npt.ArrayLike) -> bytes:
    """One RGB HWC uint8 frame -> PNG bytes."""
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(_rgb(frame), "RGB").save(out, "PNG", compress_level=dict(encoding.options)["level"])
    return out.getvalue()


def _rgb(frame: npt.ArrayLike) -> npt.NDArray[np.uint8]:
    frame = np.asarray(frame)
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise DataError(f"only RGB HWC uint8 images convert (found {frame.dtype} {frame.shape})")
    return frame

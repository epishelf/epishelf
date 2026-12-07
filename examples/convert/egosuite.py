# /// script
# requires-python = ">=3.11"
# dependencies = ["epishelf", "mcap", "mcap-protobuf-support", "av", "numpy"]
#
# [tool.uv.sources]
# epishelf = { path = "../..", editable = true }
# ///
"""Convert EgoSuite MCAP episodes to a BRCD dataset at a stated rate and size.

    uv run examples/convert/egosuite.py MCAP_DIR OUT --rate 20 --size 364 480 --workers 8

MCAP_DIR holds one sub-SKU's `<uuid>.mcap` files in any directories (a copy made with `hf buckets cp` or
`hf buckets sync`); OUT is a new directory, read afterwards with `RobotDataset.open(OUT)`. One file is one episode:
protobuf messages and H.264 packets inside the file. An episode is read in order, once: every packet is decoded and
the frames the ticks select are kept, resized, in memory (one episode per worker). The dependencies (the MCAP
packages) are this script's own, stated above; epishelf is the checkout the script lies in.

Streams are named by topic (`/pose/left_hand` -> `pose.left_hand`). No stream is an action: the recording is of a
person. `--rate` resamples by the profile `egosuite/latest-frame@1` (see `select_ticks`), which loses frames; the
profile, this script's version and commit, the parameters and each episode's counts are written with the output
(`mapping.json`, the receipt's `source`, `episodes.arrow`). Without `--rate` every frame is kept at its own time.
"""

import argparse
import hashlib
import json
import os
import subprocess
from collections import OrderedDict
from pathlib import Path

import numpy as np

from epishelf import DataError, Episode, Record, RecordStream, RobotDataset, Stream, StreamSpec, TimeIndex
from epishelf.core import MissingSourceError, index_of

VERSION = 1  # of this script's output: raised when the same arguments would write other values

PROFILE = "egosuite/latest-frame@1"
CAMERAS = ("head_left",)
_POSE_ORDER = "x, y, z, qw, qx, qy, qz"
_WORLD = "the recording's `world` frame; its axis convention is not published"
_SESSION, _SEGMENTS = "/session/metadata", "/annotation/semantic_segments"


def _stream_name(topic):
    return topic.strip("/").replace("/", ".")


def messages(path, topics=None):
    """(topic, log time in ns, decoded protobuf message) of an EgoSuite MCAP file, in log-time order."""
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory

    with Path(path).open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, channel, message, decoded in reader.iter_decoded_messages(topics=topics):
            yield channel.topic, message.log_time, decoded


def _sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def select_ticks(frame_times, complete, rate):
    """The profile `egosuite/latest-frame@1`: (tick times, the source frame of each tick).

    Candidates are the frames at which every per-frame topic has a message (`complete`, a mask over the frames).
    Ticks start at the first candidate's time and repeat every int(1e9 / rate) ns up to the last candidate's time;
    each tick takes the latest candidate at or before it. A source slower than `rate` repeats frames, a faster one
    skips some; nothing is interpolated."""
    candidates = np.flatnonzero(complete)
    if not len(candidates):
        raise DataError("No frame has a message on every per-frame topic")
    period = int(1e9 / rate)
    if period < 1:
        raise DataError(f"A rate of {rate} Hz has no whole nanosecond period")
    times = frame_times[candidates]
    ticks = np.arange(times[0], times[-1] + 1, period, dtype=np.int64)
    return ticks, candidates[np.searchsorted(times, ticks, side="right") - 1]


class _Decoded:
    """One episode read in order: every topic but the video decoded into arrays on the first pass (video messages
    give their times only); a camera's frames on a second pass over its packets, the selected ones kept."""

    def __init__(self, path, cameras, rate, size, threads, max_bytes):
        from google.protobuf.json_format import MessageToDict

        self.path, self.size, self.threads, self.max_bytes = Path(path), size, threads, max_bytes
        videos = [f"/sensor/camera/{c}/video" for c in cameras]
        times, values, self.inventory = {}, {}, {}
        self.session, self.segments, self.formats = {}, [], {}
        for topic, log_time, message in messages(self.path):
            schema = type(message).DESCRIPTOR.full_name
            entry = self.inventory.setdefault(topic, {"schema": schema, "messages": 0})
            entry["messages"] += 1
            if topic == _SESSION:
                self.session = MessageToDict(message, preserving_proto_field_name=True)
            elif topic == _SEGMENTS:
                payload = MessageToDict(message, preserving_proto_field_name=True)
                payload.pop("header", None)
                self.segments.append((log_time, message.segment.start_time, message.segment.end_time, payload))
            elif topic in videos:
                self.formats.setdefault(topic, set()).add(message.format)
                times.setdefault(topic, []).append(log_time)
            else:
                value = self._value(topic, schema, message, cameras)
                if value is not None:
                    times.setdefault(topic, []).append(log_time)
                    values.setdefault(topic, []).append(value)
        self.videos = videos
        if not videos or any(v not in times for v in videos):
            raise DataError(f"{self.path}: no video topic for some of the cameras {tuple(cameras)}")
        self.frame_times = np.asarray(times[self.videos[0]], np.int64)
        if np.any(np.diff(self.frame_times) <= 0):
            raise DataError(f"{self.path}: video messages are not in strictly increasing log time")
        self.unmapped = sorted(t for t in self.inventory if t not in times and t not in (_SESSION, _SEGMENTS))
        self.at_frame = {}  # per topic: its message at each frame's time (-1: none)
        for topic, found in times.items():
            found = np.asarray(found, np.int64)
            if np.any(np.diff(found) <= 0):
                raise DataError(f"{self.path}: {topic} repeats a log time")
            position = np.minimum(np.searchsorted(found, self.frame_times), len(found) - 1)
            self.at_frame[topic] = np.where(found[position] == self.frame_times, position, -1)
        self.off_frames = {t: int(len(times[t]) - (a >= 0).sum()) for t, a in self.at_frame.items()}
        complete = np.all([a >= 0 for a in self.at_frame.values()], axis=0)
        self.values = values
        if rate is None:
            if not complete.all():
                raise DataError(
                    f"{self.path}: {int((~complete).sum())} frames lack a message on some topic; pass --rate to "
                    "select among the complete frames"
                )
            self.ticks, self.frames = self.frame_times, np.arange(len(self.frame_times))
        else:
            self.ticks, self.frames = select_ticks(self.frame_times, complete, rate)
        used = np.unique(self.frames)
        self.counts = {
            "source_frames": int(len(self.frame_times)),
            "complete_frames": int(complete.sum()),
            "ticks": int(len(self.ticks)),
            "frames_used": int(len(used)),
            "frames_repeated": int(len(self.frames) - len(used)),
            "frames_skipped": int(len(self.frame_times) - len(used)),
            "max_lag_ns": int((self.ticks - self.frame_times[self.frames]).max()),
        }
        self._pixels = {}

    @staticmethod
    def _value(topic, schema, m, cameras):
        """A per-frame message as arrays; None for a topic that is not exposed."""
        if topic.startswith("/sensor/camera/") and topic.split("/")[3] not in cameras:
            return None
        if schema == "foxglove.CameraCalibration":
            extra = (int(m.width), int(m.height), m.frame_id, m.distortion_model, tuple(m.D), tuple(m.R), tuple(m.P))
            return np.asarray(m.K, np.float64).reshape(3, 3), extra
        if schema == "foxglove.FrameTransforms":
            if len(m.transforms) != 1:
                raise DataError(f"{topic}: {len(m.transforms)} transforms in one message, not 1")
            t = m.transforms[0]
            pose = (t.translation.x, t.translation.y, t.translation.z, t.rotation.w, t.rotation.x, t.rotation.y)
            return np.asarray(pose + (t.rotation.z,), np.float64), (t.parent_frame_id, t.child_frame_id)
        if schema.startswith("pose.") and schema.endswith("Frame"):
            return np.asarray(
                [(t.pos.x, t.pos.y, t.pos.z, t.quat.w, t.quat.x, t.quat.y, t.quat.z) for t in m.transforms], np.float64
            )
        if schema in ("annotation.BadFrameHand", "annotation.BadFrameBody"):
            return bool(m.is_bad), list(m.problem_type)
        return None

    def take(self, topic):
        """The topic's values at the selected frames."""
        return [self.values[topic][i] for i in self.at_frame[topic][self.frames]]

    def pixels(self, topic):
        """The camera's frames at the ticks, (ticks, height, width, 3) uint8: every packet is decoded, in order
        (H.264 needs the frames before), and the selected frames are converted to RGB at `size`."""
        if topic in self._pixels:
            return self._pixels[topic]
        import av

        if self.formats.get(topic) != {"h264"}:
            raise DataError(f"{self.path}: {topic} holds {sorted(self.formats.get(topic, ()))} packets, not h264")
        # positions among this camera's own packets: a second camera may have messages the first has not
        wanted, order = np.unique(self.at_frame[topic][self.frames], return_inverse=True)
        packets, held = self.inventory[topic]["messages"], sum(a.nbytes for a in self._pixels.values())
        kwargs = {"format": "rgb24"}
        if self.size is not None:
            kwargs.update(width=self.size[1], height=self.size[0], interpolation="AREA")
        codec = av.CodecContext.create("h264", "r")
        codec.thread_count = self.threads
        kept, position, out = 0, 0, None
        first = np.searchsorted(order, np.arange(len(wanted) + 1))  # a frame's ticks are next to each other

        def keep(frames):
            nonlocal position
            for frame in frames:  # in presentation order: one frame a packet, no reordering in these files
                nonlocal kept, out
                if kept < len(wanted) and position == wanted[kept]:
                    pixel_bytes = (self.size[0] * self.size[1] if self.size else frame.width * frame.height) * 3
                    if held + pixel_bytes * len(order) > self.max_bytes:  # every tick's frame, repeats included
                        raise DataError(
                            f"{self.path}: {len(order)} frames of {pixel_bytes} bytes exceed max_episode_bytes "
                            f"({self.max_bytes}); convert at a smaller --size or --rate, or raise --max-episode-bytes"
                        )
                    pixels = frame.to_ndarray(**kwargs)
                    if out is None:  # filled in place: no second copy of the episode's frames
                        out = np.empty((len(order), *pixels.shape), np.uint8)
                    out[first[kept] : first[kept + 1]] = pixels
                    kept += 1
                position += 1

        for _, _, message in messages(self.path, [topic]):
            keep(codec.decode(av.Packet(message.data)))
        keep(codec.decode(None))
        if position != packets or kept != len(wanted):
            raise DataError(f"{self.path}: {topic} decoded {position} frames from {packets} packets")
        self._pixels[topic] = out
        return self._pixels[topic]


class EgoSuiteReader:
    """EgoSuite MCAP episodes under `root` as a conversion input (an episode's ID is its file's stem, the uuid; of
    several files of one uuid and size, as a copy made across a directory rename holds, the first path is read).

    rate: Hz of the output under the profile `egosuite/latest-frame@1` (None: every frame, at its own time).
    size: (height, width) frames are resized to when converted to RGB (swscale, area filter); None: as recorded.
    episodes: uuids, or positions among the uuids in order; None: every file.
    One episode at a time is held decoded; `max_episode_bytes` bounds its frames."""

    def __init__(
        self,
        root,
        *,
        rate=None,
        size=None,
        episodes=None,
        cameras=CAMERAS,
        threads=1,
        max_episode_bytes=8 * 1024**3,
    ):
        self.root = Path(root)
        if not self.root.is_dir():
            raise MissingSourceError(f"No EgoSuite directory at {self.root}")
        if rate is not None and not rate > 0:
            raise ValueError("rate is a positive number of Hz")
        files, self.duplicates = {}, {}
        for path in sorted(self.root.rglob("*.mcap")):
            first = files.setdefault(path.stem, path)
            if first is not path:
                if first.stat().st_size != path.stat().st_size:
                    raise DataError(
                        f"Episode {path.stem} lies in two places with different sizes: {first}, {path}; open one "
                        "sub-SKU's directory (an episode can be published in both, with other content)"
                    )
                self.duplicates.setdefault(path.stem, []).append(str(path.relative_to(self.root)))
        ids = sorted(files)
        if episodes is not None:
            ids = [e if isinstance(e, str) else ids[e] for e in episodes]
            if absent := [uuid for uuid in ids if uuid not in files]:
                raise MissingSourceError(f"EgoSuite episodes {absent[:3]} are not under {self.root}")
        for uuid in ids:  # a copy of a selected episode is skipped only when it is the same bytes
            for other in self.duplicates.get(uuid, ()):
                if _sha256(files[uuid]) != _sha256(self.root / other):
                    raise DataError(
                        f"Episode {uuid} lies in two places with different content: {files[uuid]}, {other}"
                    )
        self.duplicates = {uuid: self.duplicates[uuid] for uuid in ids if uuid in self.duplicates}
        self.ids, self.paths = ids, [files[i] for i in ids]
        self.rate, self.size = rate, None if size is None else (int(size[0]), int(size[1]))
        self.cameras, self.threads, self.max_episode_bytes = tuple(cameras), threads, max_episode_bytes
        self._decoded, self._pid = OrderedDict(), os.getpid()

    @property
    def resampling(self):
        """What selects and resizes the frames: in every stream's semantics, and so in a conversion's mapping."""
        selection = (
            {"profile": PROFILE, "rate_hz": self.rate, "period_ns": int(1e9 / self.rate), "fidelity": "lossy"}
            if self.rate is not None
            else {"profile": None, "selection": "every frame at its log time"}
        )
        resize = {"size": list(self.size), "filter": "swscale area"} if self.size else {"size": "as recorded"}
        return {**selection, "resize": resize}

    def __len__(self):
        return len(self.ids)

    def __getstate__(self):  # a decoded episode stays with the process that decoded it
        return {**self.__dict__, "_decoded": OrderedDict()}

    def _episode(self, e):
        if self._pid != os.getpid():
            self._decoded, self._pid = OrderedDict(), os.getpid()
        if e not in self._decoded:
            self._decoded.clear()  # one episode in memory
            self._decoded[e] = _Decoded(
                self.paths[e], self.cameras, self.rate, self.size, self.threads, self.max_episode_bytes
            )
        return self._decoded[e]

    def episode_metadata(self):
        """One row per episode, with the resampling counts. Every file is read once for it (no video is decoded)."""
        rows = []
        for e, (uuid, path) in enumerate(zip(self.ids, self.paths, strict=True)):
            decoded = self._episode(e)
            task = decoded.session.get("task_info", {})
            fps = {d.get("device_type"): d.get("fps") for d in decoded.session.get("devices", [])}
            rows.append(
                {
                    "id": uuid,
                    "path": str(path.relative_to(self.root)),
                    "task_name": task.get("task_name"),
                    "task_description": task.get("task_description"),
                    "paradigm": decoded.session.get("operator", {}).get("collection_method", {}).get("paradigm"),
                    "environment_id": task.get("environment_id"),
                    "scene_id": task.get("scene_id"),
                    "declared_fps": fps.get(f"{self.cameras[0]}_camera") if self.cameras else None,
                    "has_body": "/pose/body" in decoded.inventory,
                    "bytes": path.stat().st_size,
                    # what a conversion keeps of the episode's metadata: its table takes scalar columns
                    "session_json": json.dumps(decoded.session, sort_keys=True),
                    "topics_json": json.dumps(decoded.inventory, sort_keys=True),
                    "messages_off_the_frames_json": json.dumps(decoded.off_frames, sort_keys=True),
                    "segments_outside_ticks_json": json.dumps(self._segments(decoded)[1], sort_keys=True),
                    **decoded.counts,
                }
            )
        return rows

    def __getitem__(self, index):
        e = index_of(index, len(self))
        decoded = self._episode(e)
        n = len(decoded.ticks)
        provenance = {"source": "MCAP message log_time", "unit": "ns since the Unix epoch"}
        if self.rate is not None:
            provenance = {"source": f"ticks of {PROFILE}", "unit": "ns since the Unix epoch", "rate_hz": self.rate}
        times = TimeIndex(decoded.ticks, "mcap/log_time", provenance)
        note = {"resampling": self.resampling}

        def stream(name, kind, dtype, shape, read, units=None, **semantics):
            spec = StreamSpec(name, kind, dtype, shape, "episode/frame", units, {**semantics, **note})
            return Stream(spec, n, None, lambda indices: read()[indices], time_index=times)

        streams = {}
        for topic in sorted(decoded.at_frame):
            schema, name = decoded.inventory[topic]["schema"], _stream_name(topic)
            if schema == "foxglove.CompressedVideo":
                streams[name] = stream(
                    name,
                    "image",
                    "uint8",
                    (*(self.size or self._recorded_size(decoded, topic)), 3),
                    lambda topic=topic: self._episode(e).pixels(topic),
                    normalization="RGB HWC uint8",
                    encoding="H.264 Annex-B packets, one frame per MCAP message",
                    decoder="FFmpeg (PyAV), every packet in order",
                )
            elif schema == "foxglove.CameraCalibration":
                width, height, frame_id, model, d, r, p = decoded.values[topic][0][1]
                streams[name] = stream(
                    name,
                    "source",
                    "float64",
                    (3, 3),
                    lambda topic=topic: np.stack([v[0] for v in self._episode(e).take(topic)]),
                    "px",
                    matrix="K, row-major 3x3, pixels of the recorded size",
                    width=width,
                    height=height,
                    frame_id=frame_id,
                    distortion_model=model,
                    D=list(d),
                    R=list(r),
                    P=list(p),
                    first_message_only="width, height, distortion and R, P are the first message's",
                )
            elif schema == "foxglove.FrameTransforms":
                parent, child = decoded.values[topic][0][1]
                streams[name] = stream(
                    name,
                    "state",
                    "float64",
                    (7,),
                    lambda topic=topic: np.stack([v[0] for v in self._episode(e).take(topic)]),
                    "m, unit quaternion",
                    components=_POSE_ORDER,
                    source_order="translation x, y, z; rotation x, y, z, w",
                    frame=_WORLD,
                    subject="head camera",
                    parent_frame_id=parent,
                    child_frame_id=child,
                )
            elif schema.startswith("pose."):
                count = len(decoded.values[topic][0])
                if any(len(v) != count for v in decoded.values[topic]):
                    raise DataError(f"{decoded.path}: {topic} changes its number of transforms")
                shape = (7,) if count == 1 else (count, 7)
                streams[name] = stream(
                    name,
                    "state",
                    "float64",
                    shape,
                    lambda topic=topic, shape=shape: np.stack(self._episode(e).take(topic)).reshape(-1, *shape),
                    "m, unit quaternion",
                    components=_POSE_ORDER,
                    frame=_WORLD,
                    subject="human operator",
                    transforms=count,
                    order="as published; the joint order is not documented with the files",
                )
            else:  # bad-frame flags
                streams[name] = stream(
                    name,
                    "source",
                    "bool",
                    (),
                    lambda topic=topic: np.array([v[0] for v in self._episode(e).take(topic)], np.bool_),
                    meaning="is_bad, as published; what was wrong is in the `.problems` records",
                )
                records = [
                    Record(
                        f"{name}.problems/{i}",
                        i,
                        i + 1,
                        {"is_bad": bad, "problem_type": problems},
                        provenance={"availability": "unknown; an annotation made afterwards"},
                    )
                    for i, (bad, problems) in enumerate(decoded.take(topic))
                    if bad or problems
                ]
                streams[name + ".problems"] = RecordStream(name + ".problems", records, semantics={"topic": topic})
        if self.rate is not None:  # which recorded frame each tick shows, and when it was recorded
            streams["resampling.source_frame"] = stream(
                "resampling.source_frame", "source", "int64", (), lambda: self._episode(e).frames, profile=PROFILE
            )
            streams["resampling.source_time_ns"] = stream(
                "resampling.source_time_ns",
                "source",
                "int64",
                (),
                lambda: self._episode(e).frame_times[self._episode(e).frames],
                "ns",
                profile=PROFILE,
            )
        metadata = {
            "session": decoded.session,
            "source_path": str(self.paths[e].relative_to(self.root)),
            "topics": decoded.inventory,
            "unmapped_topics": decoded.unmapped,
            "messages_off_the_frames": {t: c for t, c in decoded.off_frames.items() if c},
            "resampling": {**self.resampling, **decoded.counts},
        }
        # always there, empty for an episode without segments: a conversion needs every episode to have the stream
        streams["annotation.semantic_segments"], outside = self._segments(decoded)
        if outside:
            metadata["segments_outside_ticks"] = outside
        return Episode(self.ids[e], streams, metadata)

    @staticmethod
    def _recorded_size(decoded, topic):
        calibration = topic.rsplit("/", 1)[0] + "/intrinsic"
        if calibration not in decoded.values:
            raise DataError(f"{decoded.path}: {topic} has no calibration to state its size; pass --size")
        width, height = decoded.values[calibration][0][1][:2]
        return height, width

    @staticmethod
    def _segments(decoded):
        """Semantic segments as intervals of ticks: the published seconds count from the first recorded frame."""
        seconds = (decoded.ticks - decoded.frame_times[0]) / 1e9
        records, outside = [], []
        for i, (log_time, start, end, payload) in enumerate(decoded.segments):
            lo = int(np.searchsorted(seconds, start, side="left"))
            hi = min(int(np.searchsorted(seconds, end, side="left")), len(seconds))
            if hi <= lo:
                outside.append(payload)
                continue
            provenance = {"log_time": int(log_time), "availability": "unknown; an annotation made afterwards"}
            records.append(Record(f"segment/{i}", lo, hi, payload, provenance=provenance))
        semantics = {
            "topic": _SEGMENTS,
            "bounds": "ticks whose time from the first recorded frame lies in [start_time, end_time) seconds; the "
            "published seconds are in each record's payload",
        }
        return RecordStream("annotation.semantic_segments", records, semantics=semantics), outside


def _commit():
    """The checkout this script lies in, for the output's provenance (None outside a git checkout)."""
    here = Path(__file__).resolve().parent
    found = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    if found.returncode:
        return None
    dirty = subprocess.run(
        ["git", "-C", str(here), "status", "--porcelain", "--", "."], capture_output=True, text=True
    )
    return found.stdout.strip() + ("+modified" if dirty.stdout.strip() else "")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="a directory of one sub-SKU's <uuid>.mcap files")
    parser.add_argument("destination", type=Path, help="a new directory for the BRCD dataset")
    parser.add_argument(
        "--rate", type=float, help="ticks per second (egosuite/latest-frame@1); omit to keep every frame"
    )
    parser.add_argument("--size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), help="omit to keep 1456x1920")
    parser.add_argument("--encoding", default="mp4/h264:crf=20:gop=10")
    parser.add_argument("--cameras", nargs="+", default=list(CAMERAS), choices=("head_left", "head_right"))
    parser.add_argument("--uuids", type=Path, help="a file with one episode uuid per line; default: every file")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1, help="decoder and encoder threads per worker")
    parser.add_argument("--max-episode-bytes", type=int, default=8 * 1024**3)
    args = parser.parse_args(argv)
    uuids = args.uuids.read_text().split() if args.uuids else None
    reader = EgoSuiteReader(
        args.source,
        rate=args.rate,
        size=args.size,
        episodes=uuids,
        cameras=args.cameras,
        threads=args.threads,
        max_episode_bytes=args.max_episode_bytes,
    )
    spec = {
        "converter": {
            "script": "examples/convert/egosuite.py",
            "version": VERSION,
            "commit": _commit(),
            "arguments": {
                "rate": args.rate,
                "size": args.size,
                "cameras": args.cameras,
                "encoding": args.encoding,
                "uuids": len(uuids) if uuids is not None else "every file",
            },
            "resampling": reader.resampling,
        },
        "format": "EgoSuite MCAP",
        "directory": args.source.name,
        "episodes": len(reader),
        "copies_skipped": len(reader.duplicates),
    }
    receipt = RobotDataset(reader, spec=spec).convert(
        args.destination, rate=args.rate, encoding=args.encoding, workers=args.workers, threads=args.threads
    )
    print(json.dumps({k: receipt.get(k) for k in ("episodes", "seconds", "verification")}, indent=1))


if __name__ == "__main__":
    main()

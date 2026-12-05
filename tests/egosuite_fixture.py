# /// script
# requires-python = ">=3.11"
# dependencies = ["mcap", "protobuf", "av", "numpy"]
# ///
"""Synthetic EgoSuite MCAP episodes for tests/test_convert_egosuite.py, written with the MCAP packages this script
states for itself (the test suite does not depend on them).

    uv run tests/egosuite_fixture.py OUT

OUT gets one directory per sub-SKU (`hands/`, `body/`) of `<task>/<uuid>.mcap` files as the publisher lays them out,
and `<uuid>.npz` beside each directory with what was written: log times, the frames a decoder returns, poses.
"""

import sys
from pathlib import Path

import numpy as np

UUIDS = [f"{i}{i}{i}{i}{i}{i}{i}{i}-0000-4000-8000-000000000000" for i in (1, 2, 3)]
# sub-SKU, task directory, uuid, what the episode is like
EPISODES = (
    ("hands", "Fold a towel", UUIDS[0], dict(frames=13, bad_hand=(3, 4), segments=((0, 0.2, "a"), (0.2, 9, "b")))),
    ("hands", "Sort socks", UUIDS[1], dict(frames=9, rate=25, seed=1, segments=(), missing={"/pose/head": (2,)})),
    ("body", "Fold a towel", UUIDS[2], dict(frames=7, body=True, seed=2)),
)

# EgoSuite's protobuf files as the published MCAPs embed them: {file: (package, dependencies, {message: fields})},
# a field "name:number:type" with a leading "*" when repeated; a type is a scalar or a full message name.
_EGOSUITE_PROTO = {
    "common/header.proto": ("common.header", (), {"Header": "count:1:int32 ts:2:int64 sender:3:string"}),
    "pose/pose_common.proto": (
        "pose.common",
        (),
        {
            "Quaternion": "w:1:double x:2:double y:3:double z:4:double",
            "Position": "x:1:double y:2:double z:3:double",
            "Transform": "pos:1:pose.common.Position quat:2:pose.common.Quaternion",
        },
    ),
    "pose/frames.proto": (
        "pose",
        ("common/header.proto", "pose/pose_common.proto"),
        {
            f"{name}Frame": "header:1:common.header.Header *transforms:2:pose.common.Transform"
            for name in ("HeadCam", "RightEyeCam", "Head", "LeftHand", "RightHand", "UpperBody", "LowerBody", "Body")
        },
    ),
    "annotation/annotation.proto": (
        "annotation",
        ("common/header.proto",),
        {
            "BadFrameHand": "header:1:common.header.Header is_bad:2:bool *problem_type:3:string",
            "BadFrameBody": "header:1:common.header.Header is_bad:2:bool *problem_type:3:string",
            "SegmentInfo": "subtask_description:1:string *skill:2:string start_time:3:double end_time:4:double",
            "SemanticSegment": "header:1:common.header.Header task_description:2:string "
            "segment:3:annotation.SegmentInfo",
        },
    ),
    "session/metadata.proto": (
        "session",
        ("common/header.proto",),
        {
            "CaptureDevice": "device_type:2:string fps:4:string",
            "TaskInfo": "episode_uuid:1:string task_name:2:string task_description:3:string",
            "CollectionMethod": "description:1:string paradigm:2:string",
            "Operator": "collection_method:1:session.CollectionMethod",
            "SessionMetadata": "header:1:common.header.Header *devices:3:session.CaptureDevice "
            "task_info:6:session.TaskInfo operator:7:session.Operator",
        },
    ),
    "foxglove/foxglove.proto": (
        "foxglove",
        (),
        {
            "Quaternion": "x:1:double y:2:double z:3:double w:4:double",
            "Vector3": "x:1:double y:2:double z:3:double",
            "FrameTransform": "parent_frame_id:2:string child_frame_id:3:string translation:4:foxglove.Vector3 "
            "rotation:5:foxglove.Quaternion",
            "FrameTransforms": "*transforms:1:foxglove.FrameTransform",
            "CameraCalibration": "frame_id:9:string width:2:fixed32 height:3:fixed32 distortion_model:4:string "
            "*D:5:double *K:6:double *R:7:double *P:8:double",
            "CompressedVideo": "frame_id:2:string data:3:bytes format:4:string",
        },
    ),
}


def _egosuite_messages():
    """({full message name: class}, {full message name: FileDescriptorSet bytes with its dependencies})."""
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    scalar = descriptor_pb2.FieldDescriptorProto
    types = {t: getattr(scalar, f"TYPE_{t.upper()}") for t in ("double", "int32", "int64", "string", "bool", "bytes")}
    types["fixed32"] = scalar.TYPE_FIXED32
    files, pool = {}, descriptor_pool.DescriptorPool()
    for name, (package, dependencies, messages) in _EGOSUITE_PROTO.items():
        file = descriptor_pb2.FileDescriptorProto(name=name, package=package, syntax="proto3")
        file.dependency.extend(dependencies)
        for message, fields in messages.items():
            proto = file.message_type.add(name=message)
            for field in fields.split():
                label, kind = field.rsplit(":", 2)[0], field.rsplit(":", 2)[2]
                added = proto.field.add(name=label.lstrip("*"), number=int(field.rsplit(":", 2)[1]))
                added.label = scalar.LABEL_REPEATED if label.startswith("*") else scalar.LABEL_OPTIONAL
                if kind in types:
                    added.type = types[kind]
                else:
                    added.type, added.type_name = scalar.TYPE_MESSAGE, "." + kind
        files[name] = file
        pool.Add(file)
    classes, schemas = {}, {}
    for name, (package, _, messages) in _EGOSUITE_PROTO.items():
        needed, stack = [], [name]
        while stack:  # the file and what it depends on, dependencies first
            current = stack.pop()
            needed.insert(0, current)
            stack.extend(files[current].dependency)
        closure = descriptor_pb2.FileDescriptorSet(file=[files[n] for n in dict.fromkeys(needed)])
        for message in messages:
            full = f"{package}.{message}"
            classes[full] = message_factory.GetMessageClass(pool.FindMessageTypeByName(full))
            schemas[full] = closure.SerializeToString()
    return classes, schemas


def egosuite_mcap(
    path,
    *,
    frames,
    uuid="00000000-0000-4000-8000-000000000000",
    rate=30,
    size=(32, 48),
    body=False,
    segments=((0.0, 0.2, "first"),),
    bad_hand=(),
    shifted=None,
    missing=None,
    cameras=("head_left", "head_right"),
    start_ns=1_700_000_000_000_000_000,
    seed=0,
):
    """One EgoSuite episode as the publisher writes it (zstd chunks, protobuf with embedded schemas, an H.264 packet
    a video message, keyframes every 4 frames); returns what was written: log times, lossless frames per camera,
    poses per topic (frames, transforms, 7) and the flags. `shifted` names a pose topic written 1 ms late, `missing`
    maps a pose topic to the frames it has no message for."""
    from fractions import Fraction

    import av
    from mcap.writer import CompressionType, Writer

    classes, schemas = _egosuite_messages()
    rng = np.random.default_rng(seed)
    height, width = size
    times = start_ns + np.rint(np.arange(frames) * (1e9 / rate)).astype(np.int64)
    pixels = {c: rng.integers(0, 256, (frames, height, width, 3), dtype=np.uint8) for c in cameras}
    poses = {"/pose/headcam": 1, "/pose/right_eye_cam": 1, "/pose/head": 1, "/pose/left_hand": 21}
    poses["/pose/right_hand"] = 21
    if body:
        poses.update({"/pose/upper_body": 14, "/pose/lower_body": 8, "/pose/body": 22})
    values = {t: rng.normal(size=(frames, n, 7)) for t, n in poses.items()}
    schema_of = {
        "/pose/headcam": "pose.HeadCamFrame",
        "/pose/right_eye_cam": "pose.RightEyeCamFrame",
        "/pose/head": "pose.HeadFrame",
        "/pose/left_hand": "pose.LeftHandFrame",
        "/pose/right_hand": "pose.RightHandFrame",
        "/pose/upper_body": "pose.UpperBodyFrame",
        "/pose/lower_body": "pose.LowerBodyFrame",
        "/pose/body": "pose.BodyFrame",
        "/annotation/bad_frame/pose/hand": "annotation.BadFrameHand",
        "/annotation/semantic_segments": "annotation.SemanticSegment",
        "/session/metadata": "session.SessionMetadata",
    }
    for camera in cameras:
        schema_of[f"/sensor/camera/{camera}/video"] = "foxglove.CompressedVideo"
        schema_of[f"/sensor/camera/{camera}/intrinsic"] = "foxglove.CameraCalibration"
        schema_of[f"/sensor/camera/{camera}/extrinsic"] = "foxglove.FrameTransforms"
    packets, decoded = {}, {}
    for camera in cameras:  # lossless, no B-frames, Annex-B: a packet per frame, as in the published files
        encoder = av.CodecContext.create("libx264", "w")
        encoder.width, encoder.height, encoder.pix_fmt = width, height, "yuv444p"
        encoder.time_base = Fraction(1, rate)
        encoder.options = {"qp": "0", "bf": "0", "g": "4", "x264-params": "annexb=1:repeat-headers=1:scenecut=0"}
        out = []
        for i, frame in enumerate(pixels[camera]):
            image = av.VideoFrame.from_ndarray(frame, format="rgb24").reformat(format="yuv444p")
            image.pts = i
            out += encoder.encode(image)
        out += encoder.encode(None)
        packets[camera] = [bytes(p) for p in out]
        assert len(packets[camera]) == frames
        decoder = av.CodecContext.create("h264", "r")  # what a decoder gives back for those packets
        got = [f for p in packets[camera] for f in decoder.decode(av.Packet(p))] + decoder.decode(None)
        decoded[camera] = np.stack([f.to_ndarray(format="rgb24") for f in got])
    header = classes["common.header.Header"]
    with open(path, "wb") as stream:
        writer = Writer(stream, compression=CompressionType.ZSTD, chunk_size=16 * 1024)
        writer.start()
        channels = {}
        for topic, schema in schema_of.items():
            if topic.startswith("/pose/") and topic not in poses:
                continue  # a recording without body poses has no such channels
            sid = writer.register_schema(name=schema, encoding="protobuf", data=schemas[schema])
            channels[topic] = writer.register_channel(topic=topic, message_encoding="protobuf", schema_id=sid)

        def put(topic, message, t):
            writer.add_message(channels[topic], log_time=int(t), publish_time=int(t), data=message.SerializeToString())

        session = classes["session.SessionMetadata"](header=header(ts=int(times[0]), sender="test"))
        session.task_info.episode_uuid, session.task_info.task_name = uuid, "Fold a towel"
        session.operator.collection_method.paradigm = "natural_human_hand"
        for camera in cameras:
            session.devices.add(device_type=f"{camera}_camera", fps=f"{float(rate)}")
        put("/session/metadata", session, times[0])
        for start, end, text in segments:
            segment = classes["annotation.SemanticSegment"](task_description="Fold a towel")
            segment.segment.subtask_description, segment.segment.start_time, segment.segment.end_time = (
                text,
                start,
                end,
            )
            put("/annotation/semantic_segments", segment, times[0] + round(start * 1e9))
        for i, t in enumerate(times):
            for topic, n in poses.items():
                message = classes[schema_of[topic]](header=header(count=i, ts=int(t)))
                for x, y, z, qw, qx, qy, qz in values[topic][i]:
                    added = message.transforms.add()
                    added.pos.x, added.pos.y, added.pos.z = x, y, z
                    added.quat.w, added.quat.x, added.quat.y, added.quat.z = qw, qx, qy, qz
                if i not in (missing or {}).get(topic, ()):
                    put(topic, message, t + (1_000_000 if topic == shifted else 0))
            flag = classes["annotation.BadFrameHand"](is_bad=i in bad_hand)
            if i in bad_hand:
                flag.problem_type.append("left:occlusion")
            put("/annotation/bad_frame/pose/hand", flag, t)
            for c, camera in enumerate(cameras):
                video = classes["foxglove.CompressedVideo"](frame_id=f"{camera}_camera", data=packets[camera][i])
                video.format = "h264"
                put(f"/sensor/camera/{camera}/video", video, t)
                k = [100.0 + c, 0, width / 2, 0, 100.0 + c, height / 2, 0, 0, 1]
                calibration = classes["foxglove.CameraCalibration"](frame_id=f"{camera}_camera", K=k)
                calibration.width, calibration.height = width, height
                put(f"/sensor/camera/{camera}/intrinsic", calibration, t)
                x, y, z, qw, qx, qy, qz = values["/pose/headcam" if c == 0 else "/pose/right_eye_cam"][i, 0]
                extrinsic = classes["foxglove.FrameTransforms"]()
                added = extrinsic.transforms.add(parent_frame_id="world", child_frame_id=f"{camera}_camera")
                added.translation.x, added.translation.y, added.translation.z = x, y, z
                added.rotation.x, added.rotation.y, added.rotation.z, added.rotation.w = qx, qy, qz, qw
                put(f"/sensor/camera/{camera}/extrinsic", extrinsic, t)
        writer.finish()
    return {"times": times, "frames": decoded, "poses": values, "bad_hand": sorted(bad_hand), "uuid": uuid}


def main(out):
    for sub, task, uuid, kwargs in EPISODES:
        (out / sub / task).mkdir(parents=True, exist_ok=True)
        truth = egosuite_mcap(out / sub / task / f"{uuid}.mcap", uuid=uuid, **kwargs)
        arrays = {f"pose{topic.replace('/', '.')}": values for topic, values in truth["poses"].items()}
        np.savez(out / f"{uuid}.npz", times=truth["times"], **truth["frames"], **arrays)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

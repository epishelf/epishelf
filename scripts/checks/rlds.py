"""Read single episodes of a public RLDS (TFDS TFRecord) release by HTTP range requests, without TensorFlow: walk a
shard's record headers to the wanted record and parse its `tf.train.Example` with a minimal protobuf reader. Used to
compare third-party exports with the published RLDS values; not an Epishelf reader."""

import json
import struct
import urllib.request

import numpy as np


def _range(url, start, length):
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(request) as response:
        data = response.read()
    if len(data) != length:
        raise OSError(f"{url}: asked {length} bytes at {start}, got {len(data)}")
    return data


class Shards:
    """An RLDS split on Google Cloud Storage: `base` (an https URL of the version directory), dataset_info.json's
    shard lengths, and per-object generation (GCS's version identity) and MD5."""

    def __init__(self, bucket, prefix, name):
        self.bucket, self.prefix, self.name = bucket, prefix.rstrip("/"), name
        self.base = f"https://storage.googleapis.com/{bucket}/{self.prefix}"
        with urllib.request.urlopen(f"{self.base}/dataset_info.json") as response:
            self.info = json.loads(response.read())
        split = next(s for s in self.info["splits"] if s["name"] == "train")
        self.lengths = [int(n) for n in split["shardLengths"]]
        self.bounds = np.cumsum([0, *self.lengths])
        self.bytes_read = 0

    def shard_url(self, shard):
        return f"{self.base}/{self.name}-train.tfrecord-{shard:05d}-of-{len(self.lengths):05d}"

    def object(self, shard):
        """GCS metadata of a shard object: generation, size, md5Hash, crc32c."""
        path = urllib.request.quote(
            f"{self.prefix}/{self.name}-train.tfrecord-{shard:05d}-of-{len(self.lengths):05d}", ""
        )
        url = (
            f"https://storage.googleapis.com/storage/v1/b/{self.bucket}/o/{path}?fields=generation,size,md5Hash,crc32c"
        )
        with urllib.request.urlopen(url) as response:
            return json.loads(response.read())

    def locate(self, episode):
        shard = int(np.searchsorted(self.bounds, episode, side="right")) - 1
        return shard, int(episode - self.bounds[shard])

    def episode(self, episode):
        """(shard, record, byte offset, the record's Example features) of the episode-th episode in shard order."""
        shard, record = self.locate(episode)
        url, offset = self.shard_url(shard), 0
        for _ in range(record):  # each record: u64 length, u32 CRC, data, u32 CRC
            (length,) = struct.unpack("<Q", _range(url, offset, 8))
            self.bytes_read += 8
            offset += 16 + length
        (length,) = struct.unpack("<Q", _range(url, offset, 8))
        data = _range(url, offset + 12, length)
        self.bytes_read += 8 + length
        return shard, record, offset, parse_example(data)


def _varint(data, i):
    value = shift = 0
    while True:
        byte = data[i]
        i += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, i
        shift += 7


def _fields(data):
    """(field number, wire type, value) of a protobuf message: varints as ints, length-delimited as bytes."""
    i = 0
    while i < len(data):
        key, i = _varint(data, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(data, i)
        elif wire == 2:
            size, i = _varint(data, i)
            value, i = data[i : i + size], i + size
        elif wire == 5:
            value, i = data[i : i + 4], i + 4
        elif wire == 1:
            value, i = data[i : i + 8], i + 8
        else:
            raise ValueError(f"unsupported wire type {wire}")
        yield number, wire, value


def _feature(data):
    """A tf.train.Feature: bytes_list (1) -> list of bytes, float_list (2) -> float32 array, int64_list (3) -> int64
    array."""
    for number, _, value in _fields(data):
        items = list(_fields(value))
        if number == 1:
            return [v for _, _, v in items]
        if number == 2:
            packed = b"".join(v for _, w, v in items if w == 2) + b"".join(v for _, w, v in items if w == 5)
            return np.frombuffer(packed, "<f4").copy()
        if number == 3:
            out = []
            for _, wire, value in items:
                if wire == 0:
                    out.append(value)
                else:
                    j = 0
                    while j < len(value):
                        v, j = _varint(value, j)
                        out.append(v)
            return np.asarray([v - (1 << 64) if v >= 1 << 63 else v for v in out], np.int64)
    return []


def parse_example(data):
    """A serialized tf.train.Example -> {feature name: values}."""
    out = {}
    for number, _, features in _fields(data):
        if number != 1:
            continue
        for entry_number, _, entry in _fields(features):
            if entry_number != 1:
                continue
            key = value = None
            for n, _, v in _fields(entry):
                if n == 1:
                    key = v.decode()
                elif n == 2:
                    value = _feature(v)
            out[key] = value
    return out

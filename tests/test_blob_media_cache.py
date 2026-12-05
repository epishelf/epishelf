import pickle

import pytest
from blobpack import PackWriter


def test_shard_fd_eviction_keeps_validated_index(tmp_path, monkeypatch):
    from blobpack._sources import LocalSource
    from blobpack._zip import PackFile

    from epishelf.media import BlobMedia
    from epishelf.media.blobs import ShardPool

    with PackWriter(tmp_path / "media", max_blob_count=1) as writer:
        refs = [writer.add(str(i), bytes([i])) for i in range(4)]
    built, sources = [], set()
    original_build, original_open = PackFile._build_index, LocalSource._ensure_fd

    def build(pack, **kwargs):
        built.append(pack.path)
        return original_build(pack, **kwargs)

    def ensure(source):
        fd = original_open(source)
        sources.add(source)
        assert sum(s.is_open for s in sources) <= 3  # Two idle descriptors plus the active acquisition.
        return fd

    monkeypatch.setattr(PackFile, "_build_index", build)
    monkeypatch.setattr(LocalSource, "_ensure_fd", ensure)
    pool = ShardPool(8, max_open_files=2)
    try:
        for i in [0, 1, 2, 3, 0, 1, 2, 3]:
            with pool.open(BlobMedia(str(tmp_path / "media"), refs[i])) as handle:
                assert handle.read() == bytes([i])
            assert sum(s.is_open for s in sources) <= 2
        assert len(built) == 4  # closing FDs must not rebuild indices
    finally:
        pool.close()
    assert not any(s.is_open for s in sources)


def test_shard_pool_preserves_decoder_in_use(tmp_path):
    from epishelf.media import BlobMedia
    from epishelf.media.blobs import ShardPool

    with PackWriter(tmp_path / "media", max_blob_count=1) as writer:
        refs = [writer.add(str(i), bytes([i])) for i in range(3)]
    media = [BlobMedia(str(tmp_path / "media"), ref) for ref in refs]
    pool = ShardPool(2, max_open_files=2)
    try:
        with pool.open(media[0]) as active:
            for item in media[1:]:
                with pool.open(item) as other:
                    assert len(other.read()) == 1
                assert pool.key(media[0]) in pool._open
            assert active.read() == b"\0"
    finally:
        pool.close()


def test_pickled_media_reader_loads_its_own_index(tmp_path, monkeypatch):
    from blobpack._zip import PackFile

    from epishelf.media import BlobMedia, VideoReader

    with PackWriter(tmp_path / "media") as packs:
        ref = packs.add("payload", b"source bytes")
    media = BlobMedia(str(tmp_path / "media"), ref)
    reader = VideoReader()
    with reader.open_media(media) as handle:
        assert handle.read() == b"source bytes"
    restored = pickle.loads(pickle.dumps(reader))
    reader.close()
    assert not restored._shards._open

    built, original = [], PackFile._build_index

    def build(pack, **kwargs):
        built.append(pack.path)
        return original(pack, **kwargs)

    monkeypatch.setattr(PackFile, "_build_index", build)
    try:
        with restored.open_media(media) as handle:
            assert handle.read() == b"source bytes"
        assert len(built) == 1
    finally:
        restored.close()


@pytest.mark.parametrize("random_access", [False, True])
def test_shard_descriptors_are_advised_only_for_random_access(tmp_path, monkeypatch, random_access):
    """The pool's shard descriptors keep the kernel's readahead by default; random_access=True advises each one
    POSIX_FADV_RANDOM once, also in a pickled pool (a spawned worker's)."""
    import os

    from epishelf.media import BlobMedia
    from epishelf.media.blobs import ShardPool

    if not hasattr(os, "posix_fadvise"):
        pytest.skip("no posix_fadvise")
    with PackWriter(tmp_path / "media", max_blob_count=1) as writer:
        refs = [writer.add(str(i), bytes([i])) for i in range(2)]
    advised = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, offset, n, advice: advised.append(advice))
    pool = ShardPool(8, random_access=random_access)
    try:
        for i in [0, 1, 0]:
            with pool.open(BlobMedia(str(tmp_path / "media"), refs[i])) as handle:
                assert handle.read() == bytes([i])
        copy = pickle.loads(pickle.dumps(pool))
        assert copy.random_access is random_access
        with copy.open(BlobMedia(str(tmp_path / "media"), refs[1])) as handle:
            assert handle.read() == bytes([1])
        copy.close()
    finally:
        pool.close()
    assert advised == ([os.POSIX_FADV_RANDOM] * 3 if random_access else [])


def test_video_paths_are_advised_only_for_random_access(tmp_path, monkeypatch):
    import os

    from epishelf.media import VideoReader

    if not hasattr(os, "posix_fadvise"):
        pytest.skip("no posix_fadvise")
    (tmp_path / "v.mp4").write_bytes(b"x" * 8)
    advised = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, offset, n, advice: advised.append(advice))
    for random_access in (False, True):
        reader = VideoReader(random_access=random_access)
        with reader.open_media(str(tmp_path / "v.mp4")) as handle:
            assert handle.read() == b"x" * 8
        assert pickle.loads(pickle.dumps(reader)).random_access is random_access
    assert advised == [os.POSIX_FADV_RANDOM]

import hashlib
from contextlib import contextmanager

import pytest
import requests

from experiments.wan_ffn_quant import fetch_weights as fetch


class Response:
    def __init__(self, content_range, chunks, error=None):
        self.status_code = 206
        self.headers = {"Content-Range": content_range}
        self.chunks = chunks
        self.error = error

    def iter_content(self, chunk_size):
        yield from self.chunks
        if self.error:
            raise self.error


def test_resume_failed_range_from_exact_byte_and_rotate_source(tmp_path, monkeypatch):
    shard = fetch.Shard("transformer/shard.safetensors", 14, hashlib.sha256(b"0123456789abcd").hexdigest())
    section = fetch.Chunk(4, 12)
    requests_seen = []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        @contextmanager
        def get(self, url, *, headers, **_):
            requests_seen.append((url, headers["Range"]))
            if len(requests_seen) == 1:
                yield Response("bytes 4-11/14", [b"456"], requests.ConnectionError("simulation"))
            else:
                yield Response("bytes 7-11/14", [b"789ab"])

    monkeypatch.setattr(fetch.requests, "Session", Session)
    monkeypatch.setattr(fetch.time, "sleep", lambda _: None)
    fetch.fetch_chunk(tmp_path, shard, section, fetch.ROUTES)
    assert [requested for _, requested in requests_seen] == ["bytes=4-11", "bytes=7-11"]
    assert requests_seen[1][0] != requests_seen[0][0]
    assert shard.chunk(tmp_path, section).read_bytes() == b"456789ab"


def test_install_uses_legacy_prefix_and_requires_pinned_sha(tmp_path):
    original = b"0123456789abcd"
    shard = fetch.Shard("transformer/shard.safetensors", len(original), hashlib.sha256(original).hexdigest())
    prefix = shard.prefix(tmp_path)
    prefix.parent.mkdir()
    prefix.write_bytes(original[:4])
    sections = fetch.ranges(shard.size, 4, chunk_bytes=6)
    assert sections == (fetch.Chunk(4, 10), fetch.Chunk(10, 14))
    first, last = (shard.chunk(tmp_path, section) for section in sections)
    first.parent.mkdir()
    first.write_bytes(original[4:10])
    last.write_bytes(b"fail")
    with pytest.raises(ValueError, match="official SHA-256"):
        fetch.install(tmp_path, shard, sections)
    assert prefix.read_bytes() == original[:4]
    assert not shard.blob(tmp_path).exists()
    last.write_bytes(original[10:])
    fetch.install(tmp_path, shard, sections)
    snapshot = tmp_path / "snapshots" / fetch.REVISION / shard.name
    assert snapshot.read_bytes() == original
    assert not prefix.exists()
    assert not first.exists()


def test_rejects_wrong_range_before_appending(tmp_path):
    target = tmp_path / "partial"
    target.write_bytes(b"0123")

    class Session:
        @contextmanager
        def get(self, *_args, **_kwargs):
            yield Response("bytes 0-9/10", [b"wrong"])

    with pytest.raises(OSError, match="unexpected byte range"):
        fetch.fetch_range(Session(), "example", target, 4, 10, 10)
    assert target.read_bytes() == b"0123"

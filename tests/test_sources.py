"""The source data (sources.py): a download goes on where it stopped, and starts over where it came down damaged."""

import hashlib
import io

import pytest

from pipeline import sources

DATA = bytes(range(256)) * 4


class Server:
    """Has DATA and answers a range of it, cut off after `most` bytes; `asked`: where each range began."""

    def __init__(self):
        self.asked, self.most = [], len(DATA)

    def open(self, request, timeout):
        start = int(request.get_header("Range").removeprefix("bytes=").removesuffix("-"))
        self.asked.append(start)
        answer = type("Answer", (io.BytesIO,), {"status": 206})
        return answer(DATA[start:][: self.most])


@pytest.fixture
def server(monkeypatch, tmp_path):
    spec = {"file": "a.bin", "url": "http://x/a.bin", "sha256": hashlib.sha256(DATA).hexdigest(), "bytes": len(DATA)}
    monkeypatch.setattr(sources, "SOURCES", {"a": spec})
    monkeypatch.setattr(sources, "CACHE", tmp_path)
    (tmp_path / "sources").mkdir()
    server = Server()
    monkeypatch.setattr(sources.urllib.request, "urlopen", server.open)
    return server


def test_a_download_cut_short_goes_on_where_it_stopped(server, tmp_path):
    server.most = 1000
    with pytest.raises(RuntimeError, match="in part"):
        sources.fetch("a")
    assert sources.fetch("a").read_bytes() == DATA and server.asked == [0, 1000]


def test_a_download_that_came_down_whole_is_not_asked_for_again(server, tmp_path):
    (tmp_path / "sources" / "a.bin.part").write_bytes(DATA)
    assert sources.fetch("a").read_bytes() == DATA and server.asked == []


def test_a_damaged_download_is_removed_and_starts_over(server, tmp_path):
    (tmp_path / "sources" / "a.bin.part").write_bytes(b"x" + DATA[1:])
    with pytest.raises(RuntimeError, match="damaged"):
        sources.fetch("a")
    assert sources.fetch("a").read_bytes() == DATA and server.asked == [0]

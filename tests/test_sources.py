import hashlib
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError

import pytest

from pipeline import sources

DATA = bytes(range(256)) * 4
ARCHIVE, COPY = "http://archive/", "http://copy/"


class Server:
    def __init__(self):
        self.asked, self.most, self.has = [], None, {ARCHIVE: DATA, COPY: DATA}

    def open(self, request, timeout):
        place = request.full_url.removesuffix("a.bin")
        start = int(request.get_header("Range").removeprefix("bytes=").removesuffix("-"))
        self.asked.append((place, start))
        if self.has[place] is None:
            raise URLError("no answer")
        answer = type("Answer", (io.BytesIO,), {"status": 206})
        return answer(self.has[place][start:][: self.most])


@pytest.fixture
def server(monkeypatch, tmp_path):
    spec = {"file": "a.bin", "url": ARCHIVE + "a.bin", "sha256": hashlib.sha256(DATA).hexdigest(), "bytes": len(DATA)}
    monkeypatch.setattr(sources, "SOURCES", {"a": spec})
    monkeypatch.setattr(sources, "COPIES", COPY)
    monkeypatch.setattr(sources, "CACHE", tmp_path)
    (tmp_path / "sources").mkdir()
    server = Server()
    monkeypatch.setattr(sources.urllib.request, "urlopen", server.open)
    return server


def test_a_download_cut_short_goes_on_where_it_stopped(server):
    server.most = 1000
    with pytest.raises(RuntimeError, match="in part"):
        sources.fetch("a")
    server.asked.clear()
    assert sources.fetch("a").read_bytes() == DATA and server.asked == [(ARCHIVE, 1000)]


def test_a_download_that_came_down_whole_is_not_asked_for_again(server, tmp_path):
    (tmp_path / "sources" / "a.bin.part").write_bytes(DATA)
    assert sources.fetch("a").read_bytes() == DATA and server.asked == []


def test_a_damaged_download_is_removed(server, tmp_path):
    (tmp_path / "sources" / "a.bin.part").write_bytes(b"x" + DATA[1:])
    server.has[COPY] = None
    with pytest.raises(URLError):
        sources.fetch("a")
    server.asked.clear()
    assert sources.fetch("a").read_bytes() == DATA and server.asked == [(ARCHIVE, 0)]


def test_a_file_that_several_ask_for_at_once_comes_down_once(server, monkeypatch):
    together, answer = threading.Barrier(4), sources.urllib.request.urlopen

    def slowly(request, timeout):
        time.sleep(0.05)
        return answer(request, timeout)

    def fetch(_):
        together.wait()
        return sources.fetch("a").read_bytes()

    monkeypatch.setattr(sources.urllib.request, "urlopen", slowly)
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(fetch, range(4))) == [DATA] * 4
    assert server.asked == [(ARCHIVE, 0)]


@pytest.mark.parametrize("archive", [None, b"x" + DATA[1:], DATA[:500], DATA + b"x"])
def test_our_copy_stands_in_where_the_archive_has_not_this_file(server, archive):
    server.has[ARCHIVE] = archive
    assert sources.fetch("a").read_bytes() == DATA and server.asked == [(ARCHIVE, 0), (COPY, 0)]

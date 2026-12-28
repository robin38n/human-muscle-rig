"""Third-party source data: fetched by URL, verified by SHA-256, cached under .cache/sources."""

import hashlib
import sys
import urllib.request

from .paths import CACHE

BASE = "https://dbarchive.biosciencedbc.jp/data/bodyparts3d/LATEST/"
BASE_3 = "https://dbarchive.biosciencedbc.jp/data/bodyparts3d/20110915/"
# the pinned files once more, unchanged: the archive replaces files without notice
COPIES = "https://github.com/robin38n/human-muscle-rig/releases/download/v1.1.0/"
SOURCES = {
    "bp3d_meshes": {
        "file": "isa_BP3D_4.0_obj_99.zip",
        "url": BASE + "isa_BP3D_4.0_obj_99.zip",
        "sha256": "ac7d9ab0b3d75b4c75445f0f39e3782f309bbb321d2191f449773107ae504793",
        "bytes": 142_717_267,
    },
    "bp3d_elements": {
        "file": "isa_element_parts.txt",
        "url": BASE + "isa_element_parts.txt",
        "sha256": "a3de74423f943b0d724ae8f59b3a817f87c423a544f8db98113b1980817cbeaf",
        "bytes": 1_142_159,
    },
    "bp3d_3_meshes": {
        "file": "BodyParts3D_3.0_obj_99.zip",
        "url": BASE_3 + "BodyParts3D_3.0_obj_99.zip",
        "sha256": "5ca7f9c4e1663174dfedc8d5a4e8f7efdc7779fd3df307c2c85a4f768ccc5edc",
        "bytes": 134_338_019,
    },
    "bp3d_3_names": {
        "file": "parts_list_e.txt",
        "url": BASE_3 + "parts_list_e.txt",
        "sha256": "824a34ed939a53375037d0d68b88ad2b63b1f0ae15a585632af2a63c2ab2e4af",
        "bytes": 49_357,
    },
}
ATTRIBUTION = "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(name):
    """Path of a verified source file, downloaded if it is not cached: from the archive, or our copy where the archive
    does not give this very file."""
    src = SOURCES[name]
    path = CACHE / "sources" / src["file"]
    if path.exists():
        if sha256(path) != src["sha256"]:
            raise RuntimeError(f"{path} does not match the pinned checksum; delete it and fetch again")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        part = _download(src, src["url"], path.with_suffix(path.suffix + ".part"))
    except (OSError, RuntimeError) as error:
        print(f"not from the archive ({error}): taking our copy", file=sys.stderr)
        part = _download(src, COPIES + src["file"], path.with_suffix(path.suffix + ".copy"))
    part.rename(path)
    return path


def take_copies():
    """Our copies of the files that are not cached, for a machine that starts from nothing time and again, as those of
    GitHub do: the archive is slow, and its terms forbid heavy load."""
    for src in SOURCES.values():
        path = CACHE / "sources" / src["file"]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            _download(src, COPIES + src["file"], path.with_suffix(path.suffix + ".copy")).rename(path)


def _download(src, url, part):
    """`part` holding the whole verified file, on one connection."""
    have = part.stat().st_size if part.exists() else 0
    if have < src["bytes"]:
        # one connection, resumable: the archive is slow and its terms forbid heavy load
        request = urllib.request.Request(
            url, headers={"User-Agent": "human-muscle-rig build", "Range": f"bytes={have}-"}
        )
        print(f"fetching {src['file']} ({src['bytes'] / 1e6:.0f} MB, resuming at {have / 1e6:.0f} MB)", file=sys.stderr)
        with (
            urllib.request.urlopen(request, timeout=120) as response,
            open(part, "ab" if response.status == 206 else "wb") as out,
        ):
            for block in iter(lambda: response.read(1 << 20), b""):
                out.write(block)
        if part.stat().st_size < src["bytes"]:
            raise RuntimeError(f"{src['file']} came down in part: fetch again to go on from there")
    if sha256(part) != src["sha256"]:
        part.unlink()
        raise RuntimeError(f"{src['file']} came down damaged or is another file, and is removed")
    return part

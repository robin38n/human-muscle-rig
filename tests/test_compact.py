"""The compact clip files and the names of the release's files (ADR 24)."""

import json
import re
import zlib

import numpy as np
import pytest

from pipeline import build, compact, metadata
from pipeline.paths import BUILD, DIST, NAME, ROOT

META = DIST / f"{NAME}.json"
built = pytest.mark.skipif(
    not (META.exists() and (BUILD / "verify" / "baked.json").exists()), reason="build the model first"
)


def angle_between(a, b):
    """Degrees between the rotations of unit quaternions (rows)."""
    a, b = (x / np.linalg.norm(x, axis=-1, keepdims=True) for x in (a, b))  # written to a few decimals
    sign = np.where((a * b).sum(-1, keepdims=True) < 0, -1.0, 1.0)  # arccos of the dot is too coarse near 0
    return np.degrees(4 * np.arcsin(np.linalg.norm(a - sign * b, axis=-1) / 2))


def synthetic():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(40, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return {
        "name": "c", "duration": 1.3, "fps": 30, "frames": 40, "loop": False,
        "usdFile": "u.usdz", "dataFile": "d",
        "rotations": {"root": np.round(q, 6).tolist(), "head": np.round(q[::-1], 6).tolist()},
        "rootTranslation": np.round(rng.normal(size=(40, 3)), 6).tolist(),
    }  # fmt: skip


def test_a_compact_clip_is_raw_deflate_of_json_within_the_bounds_of_the_baked_clip():
    clip = synthetic()
    data = compact.pack(clip)
    assert compact.pack(clip) == data  # rebuilds are byte-identical
    assert json.loads(zlib.decompress(data, -15)).keys() == clip.keys()  # no header, no checksum
    with pytest.raises(zlib.error):
        zlib.decompress(data)  # not a zlib stream
    back = compact.unpack(data)
    assert {k: v for k, v in back.items() if k not in ("rotations", "rootTranslation")} == {
        k: v for k, v in clip.items() if k not in ("rotations", "rootTranslation")
    }
    for joint, q in clip["rotations"].items():
        assert angle_between(np.array(back["rotations"][joint]), np.array(q)).max() < 0.01
    assert np.abs(np.array(back["rootTranslation"]) - clip["rootTranslation"]).max() < 1e-4


@built
def test_every_compact_clip_of_the_release_holds_the_baked_clip_within_001_degrees_and_01_mm():
    meta = json.loads(META.read_text())
    baked = {c["name"]: c for c in json.loads((BUILD / "verify" / "baked.json").read_text())["clips"]}
    assert set(baked) == {c["name"] for c in meta["clips"]}
    for clip in meta["clips"]:
        data = compact.unpack((DIST / clip["dataFile"]).read_bytes())
        want = baked[clip["name"]]
        assert data["frames"] == clip["frames"] == len(data["rootTranslation"])
        assert (
            data.keys() == want.keys() and data["usdFile"] == clip["usdFile"] and data["dataFile"] == clip["dataFile"]
        )
        assert data["rotations"].keys() == want["rotations"].keys()
        for joint, q in want["rotations"].items():
            assert angle_between(np.array(data["rotations"][joint]), np.array(q)).max() < 0.01, (clip["name"], joint)
        assert np.abs(np.array(data["rootTranslation"]) - want["rootTranslation"]).max() < 1e-4, clip["name"]


@built
def test_the_compact_file_is_a_fraction_of_the_usdz_and_of_the_baked_json():
    meta = json.loads(META.read_text())
    packed = sum((DIST / c["dataFile"]).stat().st_size for c in meta["clips"])
    usdz = sum((DIST / c["usdFile"]).stat().st_size for c in meta["clips"])
    baked = (BUILD / "verify" / "baked.json").stat().st_size
    assert packed < usdz / 8 and packed < baked / 8


# ---- names


def test_clip_and_setup_files_carry_the_models_name_and_cannot_meet_another_file():
    names = [
        *metadata.clip_files(NAME, "lite").values(),  # a clip called like another part of the release
        *metadata.clip_files(NAME, "motion").values(),
        *build.props.files("ports").values(),
        *build.info()["files"].values(),
        *metadata.lite_files(NAME).values(),
    ]
    assert len(names) == len(set(names)) and all(n.startswith(f"{NAME}.") and "/" not in n for n in names)


@built
def test_the_release_is_one_flat_folder_of_files_named_after_the_model_and_summed():
    meta = json.loads(META.read_text())
    files = sorted(p for p in DIST.iterdir())
    assert all(p.is_file() and p.name.startswith(f"{NAME}.") for p in files), [p.name for p in files]
    listed = [
        *meta["files"].values(),
        *meta["variants"]["lite"]["files"].values(),
        *meta["cover"]["files"].values(),
        *meta["plainHead"]["files"].values(),
        *(f for c in meta["clips"] for f in (c["usdFile"], c["dataFile"])),
        *(f for s in meta["setups"].values() for f in s["files"].values()),
    ]
    assert len(listed) == len(set(listed)) and set(listed) | {f"{NAME}.json", f"{NAME}.SHA256SUMS"} == {
        p.name for p in files
    }
    sums = (DIST / f"{NAME}.SHA256SUMS").read_text().splitlines()
    assert sorted(line.split("  ", 1)[1] for line in sums) == sorted(
        p.name for p in files if "SHA256SUMS" not in p.name
    )


def test_the_swift_of_compact_clip_files_is_what_the_realitykit_check_compiles():
    """Every line of Swift under "Compact clip files" in docs/INTEGRATION.md, in its order, is in tools/rkcheck's
    Compact.swift (comments aside), which the RealityKit check builds and runs."""
    text = (ROOT / "docs" / "INTEGRATION.md").read_text(encoding="utf-8")
    section = text.split("\n### Compact clip files\n", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```swift\n(.*?)```", section, re.S)

    def code(lines):
        return [c for c in (line.split("//")[0].strip() for line in lines) if c]

    source = code((ROOT / "tools" / "rkcheck" / "Sources" / "Compact.swift").read_text(encoding="utf-8").splitlines())
    assert blocks
    for block in blocks:
        at = 0
        for line in code(block.splitlines()):
            assert line in source[at:], f"not in Compact.swift (or not in this order): {line}"
            at = source.index(line, at) + 1

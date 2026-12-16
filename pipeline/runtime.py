"""Run the checks that live outside Python: the web viewer (three.js) and RealityKit."""

import os
import platform
import subprocess

from . import metadata
from .build import NAME
from .paths import BUILD, DIST, ROOT


def _run(command, log, env=None):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)
    tail = (result.stdout + result.stderr).strip().splitlines()[-1:] or [""]
    log(f"{'ok  ' if result.returncode == 0 else 'FAIL'} {' '.join(str(c) for c in command[:4])}: {tail[0]}")
    return result.returncode == 0


def web(log=print):
    """Screenshots of every shot and the three.js skinning check of both models' GLBs, on one build of the viewer."""
    if not _run(["node", "tools/viewer-session.mjs"], log):
        return False
    built = {**os.environ, "VIEWER_BUILT": "1"}
    shots = _run(["node", "tools/viewer-shots.mjs", "--out", str(BUILD / "renders" / "web")], log, built)
    skin = [
        _run(["node", "tools/viewer-skin-check.mjs", *flags], log, built)
        for flags in ((), ("--meshopt",), ("--lite",), ("--lite", "--meshopt"))
    ]
    return shots and all(skin)


def realitykit(log=print):
    """RealityKit load, clip and render checks of both models' USDZ. macOS only."""
    if platform.system() != "Darwin":
        log("skip RealityKit check (needs macOS)")
        return None
    binary = ROOT / "tools" / "rkcheck" / "rkcheck"
    sources = list((ROOT / "tools" / "rkcheck" / "Sources").glob("*.swift"))
    if not binary.exists() or binary.stat().st_mtime < max(s.stat().st_mtime for s in sources):
        subprocess.run([str(ROOT / "tools" / "rkcheck" / "build.sh")], cwd=ROOT, check=True)
    meta, fixtures = DIST / f"{NAME}.json", BUILD / "verify"
    full = _run([binary, DIST / f"{NAME}.usdz", meta, fixtures, fixtures / "realitykit"], log)
    usdz = DIST / metadata.lite_files(NAME)["usdz"]
    lite = _run([binary, usdz, meta, fixtures, fixtures / "realitykit-lite", "--lite"], log)
    return full and lite

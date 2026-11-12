"""Run the checks that live outside Python: the web viewer (three.js) and RealityKit."""

import platform
import subprocess

from .build import NAME
from .paths import BUILD, DIST, ROOT


def _run(command, log):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    tail = (result.stdout + result.stderr).strip().splitlines()[-1:] or [""]
    log(f"{'ok  ' if result.returncode == 0 else 'FAIL'} {' '.join(str(c) for c in command[:3])}: {tail[0]}")
    return result.returncode == 0


def web(log=print):
    """Screenshots of every shot and the three.js skinning check."""
    subprocess.run(["node", "tools/viewer-assets.mjs"], cwd=ROOT, check=True, capture_output=True)
    shots = _run(["node", "tools/viewer-shots.mjs", "--out", str(BUILD / "renders" / "web")], log)
    skin = _run(["node", "tools/viewer-skin-check.mjs"], log)
    return shots and skin


def realitykit(log=print):
    """RealityKit load, clip and render checks. macOS only."""
    if platform.system() != "Darwin":
        log("skip RealityKit check (needs macOS)")
        return None
    binary = ROOT / "tools" / "rkcheck" / "rkcheck"
    sources = list((ROOT / "tools" / "rkcheck" / "Sources").glob("*.swift"))
    if not binary.exists() or binary.stat().st_mtime < max(s.stat().st_mtime for s in sources):
        subprocess.run([str(ROOT / "tools" / "rkcheck" / "build.sh")], cwd=ROOT, check=True)
    return _run(
        [binary, DIST / f"{NAME}.usdz", DIST / f"{NAME}.json", BUILD / "verify", BUILD / "verify" / "realitykit"], log
    )

"""Run the checks that live outside Python: the web viewer (three.js) and RealityKit."""

import json
import os
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor

from . import cache, metadata, parallel, stages
from .build import NAME
from .paths import BUILD, DIST, ROOT


def _run(command, log, env=None):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)
    tail = (result.stdout + result.stderr).strip().splitlines()[-1:] or [""]
    line = f"{'ok  ' if result.returncode == 0 else 'FAIL'} {' '.join(str(c) for c in command[:4])}: {tail[0]}"
    log(line)
    return result.returncode == 0, line


def _subtask_stamp(name):
    return BUILD / "stages" / "runtime" / f"{name}.json"


def _subtask_hit(name, key, outputs, ok_json=None):
    if not cache.enabled:
        return None
    stamp = _subtask_stamp(name)
    if not stamp.exists() or not outputs or not all(p.exists() for p in outputs):
        return None
    try:
        saved = json.loads(stamp.read_text(encoding="utf-8"))
        if saved.get("key") != key:
            return None
        if ok_json is not None and not json.loads(ok_json.read_text(encoding="utf-8")).get("ok"):
            return None
        return saved.get("line", f"ok   {name}: cached")
    except (OSError, ValueError):
        return None


def _subtask_save(name, key, line):
    stamp = _subtask_stamp(name)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps({"key": key, "line": line}, indent=1) + "\n", encoding="utf-8")


def _node_version():
    try:
        return subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def _existing(*paths):
    return [p for p in paths if p.exists()]


def _viewer_sources():
    return stages.files(*stages.VIEWER) + _existing(ROOT / "pnpm-lock.yaml")


def _setup_glbs():
    meta_path = DIST / f"{NAME}.json"
    if not meta_path.exists():
        return []
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return _existing(*(DIST / s["files"]["glb"] for s in meta.get("setups", {}).values()))


def _setup_usdzs():
    meta_path = DIST / f"{NAME}.json"
    if not meta_path.exists():
        return []
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return _existing(*(DIST / s["files"]["usdz"] for s in meta.get("setups", {}).values()))


def _shot_pngs(out_dir):
    shots_path = BUILD / "verify" / "shots.json"
    if not shots_path.exists():
        return []
    spec = json.loads(shots_path.read_text(encoding="utf-8"))
    names = [s["name"] for s in spec.get("shots", ())] + [s["name"] for s in spec.get("lite", ())]
    return [out_dir / f"{n}.png" for n in names]


def web(log=print):
    """Screenshots of every shot and the three.js skinning check of both models' GLBs, on one build of the viewer.
    Each subtask is kept individually by its exact inputs, and stale subtasks run concurrently."""
    viewer = _viewer_sources()
    node = _node_version()
    meta_path = DIST / f"{NAME}.json"
    lighter = metadata.lite_files(NAME)
    session_tools = _existing(
        ROOT / "tools" / "viewer-session.mjs",
        ROOT / "tools" / "viewer-assets.mjs",
        ROOT / "tools" / "body.mjs",
        ROOT / "tools" / "serve.mjs",
    )
    skin_tools = [
        *session_tools,
        *_existing(ROOT / "tools" / "viewer-skin-check.mjs", ROOT / "tools" / "skin-deviation.mjs"),
    ]
    shot_tools = [*session_tools, *_existing(ROOT / "tools" / "viewer-shots.mjs")]
    shots_out = BUILD / "renders" / "web"

    tasks = [
        (
            "web-shots",
            ["node", "tools/viewer-shots.mjs", "--out", str(shots_out)],
            cache.key(
                "web-shots",
                node,
                *viewer,
                *shot_tools,
                *_existing(
                    meta_path,
                    BUILD / "verify" / "shots.json",
                    DIST / f"{NAME}.glb",
                    DIST / f"{NAME}.meshopt.glb",
                    DIST / lighter["glb"],
                    DIST / lighter["glbMeshopt"],
                ),
                *_setup_glbs(),
            ),
            _shot_pngs(shots_out),
            None,
        ),
        (
            "web-skin",
            ["node", "tools/viewer-skin-check.mjs"],
            cache.key(
                "web-skin",
                node,
                *viewer,
                *skin_tools,
                *_existing(meta_path, DIST / f"{NAME}.glb", BUILD / "verify" / "reference.json"),
            ),
            [BUILD / "verify" / "web-skin-check.json"],
            BUILD / "verify" / "web-skin-check.json",
        ),
        (
            "web-skin-meshopt",
            ["node", "tools/viewer-skin-check.mjs", "--meshopt"],
            cache.key(
                "web-skin-meshopt",
                node,
                *viewer,
                *skin_tools,
                *_existing(meta_path, DIST / f"{NAME}.meshopt.glb", BUILD / "verify" / "reference.json"),
            ),
            [BUILD / "verify" / "web-skin-check-meshopt.json"],
            BUILD / "verify" / "web-skin-check-meshopt.json",
        ),
        (
            "web-skin-lite",
            ["node", "tools/viewer-skin-check.mjs", "--lite"],
            cache.key(
                "web-skin-lite",
                node,
                *viewer,
                *skin_tools,
                *_existing(meta_path, DIST / lighter["glb"], BUILD / "verify" / "reference-lite.json"),
            ),
            [BUILD / "verify" / "web-skin-check-lite.json"],
            BUILD / "verify" / "web-skin-check-lite.json",
        ),
        (
            "web-skin-lite-meshopt",
            ["node", "tools/viewer-skin-check.mjs", "--lite", "--meshopt"],
            cache.key(
                "web-skin-lite-meshopt",
                node,
                *viewer,
                *skin_tools,
                *_existing(meta_path, DIST / lighter["glbMeshopt"], BUILD / "verify" / "reference-lite.json"),
            ),
            [BUILD / "verify" / "web-skin-check-lite-meshopt.json"],
            BUILD / "verify" / "web-skin-check-lite-meshopt.json",
        ),
    ]

    stale = []
    for name, cmd, key, outputs, ok_json in tasks:
        if cached_line := _subtask_hit(name, key, outputs, ok_json):
            log(f"{cached_line} [cached]")
        else:
            stale.append((name, cmd, key))
    if not stale:
        return True
    ok, _ = _run(["node", "tools/viewer-session.mjs"], log)
    if not ok:
        return False
    built = {**os.environ, "VIEWER_BUILT": "1"}
    workers = min(parallel.jobs(), 4, len(stale))

    def _exec(task):
        name, cmd, key = task
        lines = []
        passed, line = _run(cmd, lines.append, built)
        if passed:
            _subtask_save(name, key, line)
        return passed, lines

    if workers <= 1:
        results = [_exec(t) for t in stale]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_exec, stale))
    for _, lines in results:
        for line in lines:
            log(line)
    return all(passed for passed, _ in results)


def realitykit(log=print):
    """RealityKit load, clip and render checks of both models' USDZ. macOS only."""
    if platform.system() != "Darwin":
        log("skip RealityKit check (needs macOS)")
        return None
    binary = ROOT / "tools" / "rkcheck" / "rkcheck"
    sources = sorted((ROOT / "tools" / "rkcheck" / "Sources").glob("*.swift"))
    if not binary.exists() or binary.stat().st_mtime < max(s.stat().st_mtime for s in sources):
        subprocess.run([str(ROOT / "tools" / "rkcheck" / "build.sh")], cwd=ROOT, check=True)
    meta, fixtures = DIST / f"{NAME}.json", BUILD / "verify"
    lighter = metadata.lite_files(NAME)
    macos = platform.mac_ver()[0]
    rk_files = [
        *sources,
        *_existing(ROOT / "tools" / "rkcheck" / "build.sh", meta, fixtures / "shots.json", fixtures / "baked.json"),
        *_setup_usdzs(),
    ]

    tasks = [
        (
            "realitykit",
            [binary, DIST / f"{NAME}.usdz", meta, fixtures, fixtures / "realitykit"],
            cache.key("rk-full", macos, *rk_files, *_existing(DIST / f"{NAME}.usdz", fixtures / "reference.json")),
            [fixtures / "realitykit" / "rkcheck.json"],
            fixtures / "realitykit" / "rkcheck.json",
        ),
        (
            "realitykit-lite",
            [binary, DIST / lighter["usdz"], meta, fixtures, fixtures / "realitykit-lite", "--lite"],
            cache.key(
                "rk-lite",
                macos,
                *rk_files,
                *_existing(DIST / lighter["usdz"], DIST / lighter["usdzNoClips"], fixtures / "reference-lite.json"),
            ),
            [fixtures / "realitykit-lite" / "rkcheck.json"],
            fixtures / "realitykit-lite" / "rkcheck.json",
        ),
    ]
    stale = []
    for name, cmd, key, outputs, ok_json in tasks:
        if cached_line := _subtask_hit(name, key, outputs, ok_json):
            log(f"{cached_line} [cached]")
        else:
            stale.append((name, cmd, key))
    if not stale:
        return True

    def _exec(task):
        name, cmd, key = task
        lines = []
        passed, line = _run(cmd, lines.append)
        if passed:
            _subtask_save(name, key, line)
        return passed, lines

    with ThreadPoolExecutor(max_workers=len(stale)) as pool:
        results = list(pool.map(_exec, stale))
    for _, lines in results:
        for line in lines:
            log(line)
    return all(passed for passed, _ in results)

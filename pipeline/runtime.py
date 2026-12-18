"""Run the checks that live outside Python: the web viewer (three.js) and RealityKit."""

import json
import os
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from . import cache, metadata, parallel, stages, trace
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
    """What the viewer is built from and bundles: its sources and every body's library (stages.library)."""
    return stages.files(*stages.VIEWER, *stages.library()) + _existing(ROOT / "pnpm-lock.yaml")


def _read_meta():
    meta_path = DIST / f"{NAME}.json"
    return json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}


def _setup_files(kind):
    return _existing(*(DIST / s["files"][kind] for s in _read_meta().get("setups", {}).values()))


def _rk_release_files():
    """All release files checked by tools/rkcheck besides the main USDZ: setups, clips, motion.json and ports.json."""
    meta = _read_meta()
    files = meta.get("files", {})
    paths = [DIST / files[k] for k in ("motion", "ports") if k in files]
    for clip in meta.get("clips", ()):
        for k in ("usdFile", "dataFile"):
            if k in clip:
                paths.append(DIST / clip[k])
    paths.extend(DIST / s["files"]["usdz"] for s in meta.get("setups", {}).values())
    return _existing(*paths)


def _shot_pngs(out_dir, groups=("shots", "lite")):
    shots_path = BUILD / "verify" / "shots.json"
    if not shots_path.exists():
        return []
    spec = json.loads(shots_path.read_text(encoding="utf-8"))
    return [out_dir / f"{s['name']}.png" for group in groups for s in spec.get(group, ())]


def _run_subtasks(tasks, log, *, env=None, max_workers=4, prepare=None):
    stale = []
    for name, cmd, key, outputs, ok_json in tasks:
        if cached_line := _subtask_hit(name, key, outputs, ok_json):
            log(f"{cached_line} [cached]")
        else:
            stale.append((name, cmd, key))
    if not stale:
        return True
    if prepare is not None and not prepare():
        return False

    def _exec(task):
        name, cmd, key = task
        lines = []
        passed, line = _run(cmd, lines.append, env)
        if passed:
            _subtask_save(name, key, line)
        return passed, lines

    workers = min(max_workers, len(stale))
    if workers <= 1:
        results = [_exec(t) for t in stale]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(partial(trace.aside_call, _exec), stale))
    for _, lines in results:
        for line in lines:
            log(line)
    return all(passed for passed, _ in results)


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
        ROOT / "tools" / "library.mjs",
    )
    skin_tools = [
        *session_tools,
        *_existing(ROOT / "tools" / "viewer-skin-check.mjs", ROOT / "tools" / "skin-deviation.mjs"),
    ]
    shot_tools = [*session_tools, *_existing(ROOT / "tools" / "viewer-shots.mjs")]
    shots_out = BUILD / "renders" / "web"

    def skin_task(name, flags, glb, ref_name, out_name):
        out = BUILD / "verify" / out_name
        return (
            name,
            ["node", "tools/viewer-skin-check.mjs", *flags],
            cache.key(name, node, *viewer, *skin_tools, *_existing(meta_path, DIST / glb, BUILD / "verify" / ref_name)),
            [out],
            out,
        )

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
                *_setup_files("glb"),
            ),
            _shot_pngs(shots_out),
            None,
        ),
        skin_task("web-skin", (), f"{NAME}.glb", "reference.json", "web-skin-check.json"),
        skin_task(
            "web-skin-meshopt", ("--meshopt",), f"{NAME}.meshopt.glb", "reference.json", "web-skin-check-meshopt.json"
        ),
        skin_task("web-skin-lite", ("--lite",), lighter["glb"], "reference-lite.json", "web-skin-check-lite.json"),
        skin_task(
            "web-skin-lite-meshopt",
            ("--lite", "--meshopt"),
            lighter["glbMeshopt"],
            "reference-lite.json",
            "web-skin-check-lite-meshopt.json",
        ),
    ]
    return _run_subtasks(
        tasks,
        log,
        env={**os.environ, "VIEWER_BUILT": "1"},
        max_workers=min(parallel.jobs(), 4),
        prepare=lambda: _run(["node", "tools/viewer-session.mjs"], log)[0],
    )


def realitykit(log=print):
    """RealityKit load, clip and render checks of both models' USDZ. macOS only."""
    if platform.system() != "Darwin":
        log("skip RealityKit check (needs macOS)")
        return None
    binary = ROOT / "tools" / "rkcheck" / "rkcheck"
    sources = sorted((ROOT / "tools" / "rkcheck" / "Sources").glob("*.swift"))
    script = ROOT / "tools" / "rkcheck" / "build.sh"  # its compiler flags make the binary as much as the sources
    if not binary.exists() or binary.stat().st_mtime < max(s.stat().st_mtime for s in [*sources, script]):
        subprocess.run([str(script)], cwd=ROOT, check=True)
    meta, fixtures = DIST / f"{NAME}.json", BUILD / "verify"
    lighter = metadata.lite_files(NAME)
    macos = platform.mac_ver()[0]
    rk_files = [
        *sources,
        *_existing(ROOT / "tools" / "rkcheck" / "build.sh", meta, fixtures / "shots.json", fixtures / "baked.json"),
        *_rk_release_files(),
    ]
    full_out, lite_out = fixtures / "realitykit", fixtures / "realitykit-lite"
    tasks = [
        (
            "realitykit",
            [binary, DIST / f"{NAME}.usdz", meta, fixtures, full_out],
            cache.key("rk-full", macos, *rk_files, *_existing(DIST / f"{NAME}.usdz", fixtures / "reference.json")),
            [full_out / "rkcheck.json", *_shot_pngs(full_out, ("shots",))],
            full_out / "rkcheck.json",
        ),
        (
            "realitykit-lite",
            [binary, DIST / lighter["usdz"], meta, fixtures, lite_out, "--lite"],
            cache.key(
                "rk-lite",
                macos,
                *rk_files,
                *_existing(DIST / lighter["usdz"], DIST / lighter["usdzNoClips"], fixtures / "reference-lite.json"),
            ),
            [lite_out / "rkcheck.json", *_shot_pngs(lite_out, ("lite",))],
            lite_out / "rkcheck.json",
        ),
    ]
    return _run_subtasks(tasks, log, max_workers=len(tasks))

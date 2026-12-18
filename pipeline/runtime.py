"""Run the checks that live outside Python: the web viewer (three.js) and RealityKit."""

import json
import os
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from . import kept, metadata, parallel, stages, trace
from .build import NAME
from .paths import BUILD, DIST, ROOT


def _run(command, log, env=None):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)
    tail = (result.stdout + result.stderr).strip().splitlines()[-1:] or [""]
    line = f"{'ok  ' if result.returncode == 0 else 'FAIL'} {' '.join(str(c) for c in command[:4])}: {tail[0]}"
    log(line)
    return result.returncode == 0, line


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
    """Each task (name, command, the files and values it reads, the files it writes) as `_run` runs it, kept while
    those are as they were (kept.result; a task that passed only); those that do not stand at once, after `prepare`."""
    if not all(kept.stands(f"runtime/{name}", *given, made=made) for name, _, given, made in tasks):
        if prepare is not None and not prepare():
            return False

    def _exec(task):
        name, cmd, given, made = task
        lines, ran = [], []

        def run():
            ran.append(name)
            return _run(cmd, lines.append, env)

        passed, line = kept.result(f"runtime/{name}", run, *given, made=made, keep=lambda found: found[0])
        return passed, lines if ran else [f"{line} [cached]"]

    workers = min(max_workers, len(tasks))
    if workers <= 1:
        results = [_exec(t) for t in tasks]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(partial(trace.aside_call, _exec), tasks))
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
            (node, *viewer, *skin_tools, *_existing(meta_path, DIST / glb, BUILD / "verify" / ref_name)),
            [out],
        )

    tasks = [
        (
            "web-shots",
            ["node", "tools/viewer-shots.mjs", "--out", str(shots_out)],
            (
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
            (macos, *rk_files, *_existing(DIST / f"{NAME}.usdz", fixtures / "reference.json")),
            [full_out / "rkcheck.json", *_shot_pngs(full_out, ("shots",))],
        ),
        (
            "realitykit-lite",
            [binary, DIST / lighter["usdz"], meta, fixtures, lite_out, "--lite"],
            (
                macos,
                *rk_files,
                *_existing(DIST / lighter["usdz"], DIST / lighter["usdzNoClips"], fixtures / "reference-lite.json"),
            ),
            [lite_out / "rkcheck.json", *_shot_pngs(lite_out, ("lite",))],
        ),
    ]
    return _run_subtasks(tasks, log, max_workers=len(tasks))

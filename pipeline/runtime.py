"""Run the checks that live outside Python: the web viewer (three.js) and RealityKit, each kept by the command, the
files and the values it reads (kept.result) while it passed."""

import functools
import json
import os
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from . import kept, metadata, parallel, stages, trace
from .build import NAME
from .paths import BODIES, BUILD, DIST, ROOT, build_of

# what the viewer is built from, as tools/viewer-session.mjs keys its bundle (BUNDLE_INPUTS)
VIEWER = (
    "viewer/src",
    "viewer/index.html",
    "viewer/vite.config.ts",
    "viewer/package.json",
    "viewer/tsconfig.json",
    "pnpm-lock.yaml",
)


def _run(command, log, env=None):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)
    output, passed = (result.stdout + result.stderr).strip(), result.returncode == 0
    tail = output.splitlines()[-1:] or [""]
    line = f"{'ok  ' if passed else 'FAIL'} {' '.join(str(c) for c in command[:4])}: {tail[0]}"
    log(line if passed else f"{line}\n{output}")
    return passed, line


def _existing(*paths):
    return [p for p in paths if p.exists()]


def viewer():
    """The files of VIEWER but the unit tests, which no bundle holds."""
    return [p for p in stages.files(*VIEWER) if not p.name.endswith(".test.ts")]


def library():
    """The folders whose motion files the viewer bundles, as tools/viewer-assets.mjs reads them: those VIEWER_LIBRARY
    names (separated as PATH is, relative to the repository) when it is set, else every body's library folder
    (build/library/, build/<body>/library/)."""
    named = os.environ.get("VIEWER_LIBRARY")
    each = os.pathsep.join((build_of(body) / "library").relative_to(ROOT).as_posix() for body in BODIES)
    return [f for f in (named if named is not None else each).split(os.pathsep) if f]


@functools.cache
def node_version():
    """The Node the checks outside Python run on, or None where there is none."""
    try:
        return subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def _viewer_sources():
    """What the viewer is built from and bundles: its sources and every body's library."""
    return [*viewer(), *stages.files(*library())]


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


def _task(name, command, reads, writes):
    """A check outside Python: its name, its command, what it is kept by (the command, with its paths relative to the
    repository, and the files and values it reads) and the files it writes."""
    words = [Path(os.path.relpath(c, ROOT)).as_posix() if isinstance(c, Path) else c for c in command]
    return name, command, (words, *reads), writes


def _stale(tasks):
    return [name for name, _, given, made in tasks if not kept.stands(f"runtime/{name}", *given, made=made)]


def stale():
    """The names of the checks outside Python that do not stand as they last passed, which running them would run; asked
    aside, as what they read is no input of the work that asks."""
    with trace.aside():
        return _stale([*_web(), *_realitykit()])


def _run_subtasks(tasks, log, *, env=None, max_workers=4, prepare=None):
    """Each task (`_task`) as `_run` runs it, kept while what it reads is as it was (kept.result; a task that passed
    only); those that do not stand at once, after `prepare`."""
    if _stale(tasks) and prepare is not None and not prepare():
        return False

    def _exec(task):
        name, cmd, given, made = task
        lines = []
        run = partial(_run, cmd, lines.append, env)
        passed, line = kept.result(f"runtime/{name}", run, *given, made=made, keep=lambda found: found[0])
        return passed, lines if kept.ran(f"runtime/{name}") else [f"{line} [cached]"]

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


def _web():
    """Screenshots of every shot and the three.js skinning check of both models' GLBs, as tasks (`_task`)."""
    viewer = _viewer_sources()
    node = node_version()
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
        return _task(
            name,
            ["node", "tools/viewer-skin-check.mjs", *flags],
            (node, *viewer, *skin_tools, *_existing(meta_path, DIST / glb, BUILD / "verify" / ref_name)),
            [out],
        )

    return [
        _task(
            "web-shots",
            ["node", "tools/viewer-shots.mjs", "--out", shots_out],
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


def web(log=print):
    """The web checks (`_web`) on one build of the viewer, made only where one of them runs; those that do not stand
    run side by side."""
    return _run_subtasks(
        _web(),
        log,
        env={**os.environ, "VIEWER_BUILT": "1"},
        max_workers=min(parallel.jobs(), 4),
        prepare=lambda: _run(["node", "tools/viewer-session.mjs"], log)[0],
    )


def _checker():
    """RealityKit's checker, its Swift sources and the script that builds it from them, whose compiler flags make it
    as much as the sources."""
    folder = ROOT / "tools" / "rkcheck"
    return folder / "rkcheck", sorted((folder / "Sources").glob("*.swift")), folder / "build.sh"


def _realitykit():
    """RealityKit load, clip and render checks of both models' USDZ, as tasks (`_task`); none but on macOS."""
    if platform.system() != "Darwin":
        return []
    binary, sources, script = _checker()
    meta, fixtures = DIST / f"{NAME}.json", BUILD / "verify"
    lighter = metadata.lite_files(NAME)
    macos = platform.mac_ver()[0]
    rk_files = [
        *sources,
        *_existing(script, meta, fixtures / "shots.json", fixtures / "baked.json"),
        *_rk_release_files(),
    ]
    full_out, lite_out = fixtures / "realitykit", fixtures / "realitykit-lite"
    return [
        _task(
            "realitykit",
            [binary, DIST / f"{NAME}.usdz", meta, fixtures, full_out],
            (macos, *rk_files, *_existing(DIST / f"{NAME}.usdz", fixtures / "reference.json")),
            [full_out / "rkcheck.json", *_shot_pngs(full_out, ("shots",))],
        ),
        _task(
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


def _build_checker():
    """RealityKit's checker, built anew where its sources are newer than it: before a check that does not stand."""
    binary, sources, script = _checker()
    if not binary.exists() or binary.stat().st_mtime < max(s.stat().st_mtime for s in [*sources, script]):
        subprocess.run([str(script)], cwd=ROOT, check=True)
    return True


def realitykit(log=print):
    """The RealityKit checks (`_realitykit`); macOS only."""
    if platform.system() != "Darwin":
        log("skip RealityKit check (needs macOS)")
        return None
    tasks = _realitykit()
    return _run_subtasks(tasks, log, max_workers=len(tasks), prepare=_build_checker)

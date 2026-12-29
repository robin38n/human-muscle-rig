import functools
import json
import os
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from . import kept, parallel, stages, trace
from .paths import (
    BUILD,
    DIST,
    NAME,
    ROOT,
    complete_files,
    face_files,
    lite_files,
)

VIEWER = (
    "viewer/src",
    "viewer/index.html",
    "viewer/vite.config.ts",
    "viewer/package.json",
    "viewer/tsconfig.json",
    "pnpm-lock.yaml",
)
ENGINE = (
    *(f"viewer/src/engine/{name}.ts" for name in ("model", "meta", "occluded", "palette")),
    "viewer/package.json",
    "pnpm-lock.yaml",
)


def _run(command, log):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    output, passed = (result.stdout + result.stderr).strip(), result.returncode == 0
    tail = output.splitlines()[-1:] or [""]
    line = f"{'ok  ' if passed else 'FAIL'} {' '.join(str(c) for c in command[:4])}: {tail[0]}"
    log(line if passed else f"{line}\n{output}")
    return passed, line


def _existing(*paths):
    return [p for p in paths if p.exists()]


def viewer():
    return [p for p in stages.files(*VIEWER) if not p.name.endswith(".test.ts")]


@functools.cache
def node_version():
    try:
        return subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def _read_meta():
    meta_path = DIST / f"{NAME}.json"
    return json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}


def _setup_files(kind):
    return _existing(*(DIST / s["files"][kind] for s in _read_meta().get("setups", {}).values()))


def _rk_release_files():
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
    words = [Path(os.path.relpath(c, ROOT)).as_posix() if isinstance(c, Path) else c for c in command]
    return name, command, (words, *reads), writes


def _stale(tasks):
    return [name for name, _, given, made in tasks if not kept.stands(f"runtime/{name}", *given, made=made)]


def stale():
    with trace.aside():
        return _stale([*_web(), *_realitykit()])


def _run_subtasks(tasks, log, *, max_workers=4, prepare=None):
    if prepare is not None and _stale(tasks):
        prepare()

    def _exec(task):
        name, cmd, given, made = task
        lines = []
        run = partial(_run, cmd, lines.append)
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
    node = node_version()
    meta_path = DIST / f"{NAME}.json"
    lighter = lite_files(NAME)
    shots_out = BUILD / "renders" / "web"

    def tools(*names):
        return _existing(*(ROOT / "tools" / f"{name}.mjs" for name in ("body", *names)))

    engine = [*stages.files(*ENGINE), *tools("viewer-skin-check", "skin-deviation")]

    def skin_task(name, flags, glb, ref_name, out_name):
        out = BUILD / "verify" / out_name
        return _task(
            name,
            ["node", "tools/viewer-skin-check.mjs", *flags],
            (node, *engine, *_existing(meta_path, DIST / glb, BUILD / "verify" / ref_name)),
            [out],
        )

    return [
        _task(
            "web-shots",
            ["node", "tools/viewer-shots.mjs", "--out", shots_out],
            (
                node,
                *viewer(),
                *tools("viewer-shots", "viewer-session", "viewer-assets", "serve", "library"),
                *_existing(
                    meta_path,
                    BUILD / "verify" / "shots.json",
                    DIST / f"{NAME}.glb",
                    DIST / f"{NAME}.meshopt.glb",
                    DIST / lighter["glb"],
                    DIST / lighter["glbMeshopt"],
                    DIST / face_files(NAME)["glbMeshopt"],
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
        skin_task(
            "web-skin-face",
            ("--face", "--meshopt"),
            face_files(NAME)["glbMeshopt"],
            "reference-face.json",
            "web-skin-check-face-meshopt.json",
        ),
        skin_task(
            "web-skin-complete",
            ("--complete",),
            complete_files(NAME)["glb"],
            "reference-complete.json",
            "web-skin-check-complete.json",
        ),
        skin_task(
            "web-skin-complete-meshopt",
            ("--complete", "--meshopt"),
            complete_files(NAME)["glbMeshopt"],
            "reference-complete.json",
            "web-skin-check-complete-meshopt.json",
        ),
    ]


def web(log=print):
    return _run_subtasks(_web(), log, max_workers=min(parallel.jobs(), 4))


def _checker():
    folder = ROOT / "tools" / "rkcheck"
    return folder / "rkcheck", sorted((folder / "Sources").glob("*.swift")), folder / "build.sh"


def _draws():
    return platform.system() == "Darwin" and os.environ.get("PIPELINE_REALITYKIT") != "0"


def _realitykit():
    if not _draws():
        return []
    binary, sources, script = _checker()
    meta, fixtures = DIST / f"{NAME}.json", BUILD / "verify"
    lighter = lite_files(NAME)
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


def built_checker():
    binary, sources, script = _checker()
    if not binary.exists() or binary.stat().st_mtime < max(s.stat().st_mtime for s in [*sources, script]):
        subprocess.run([str(script)], cwd=ROOT, check=True)
    return binary


def realitykit(log=print):
    if not _draws():
        log("skip RealityKit check (needs macOS and a graphics card)")
        return None
    tasks = _realitykit()
    return _run_subtasks(tasks, log, max_workers=len(tasks), prepare=built_checker)

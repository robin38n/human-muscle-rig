"""Fast, read-only overview of pipeline caches, stages and what will run next (`pipeline status`)."""

import json

from . import cache, pose, sources, stages, trace
from .paths import BODY, BUILD, CARRIED, DIST, NAME, ROOT


def _kept_status(stamp, outputs):
    with trace.aside():
        why = cache._stale(stamp, outputs)
    return {"status": "fresh" if why is None else "stale", **({"reason": why} if why else {})}


def _stage_status(stage_fn):
    try:
        stage = stage_fn()
        why = stage.stale()
    except OSError:
        why = "inputs missing"
    return {"status": "fresh" if why is None else "stale", **({"reason": why} if why else {})}


def _sources_status():
    folder = sources.CACHE / "sources"  # where sources.fetch keeps them
    missing = [name for name, spec in sources.SOURCES.items() if not (folder / spec["file"]).exists()]
    if missing:
        return {"status": "missing", "reason": f"missing {', '.join(missing)}"}
    return {"status": "fresh"}


def _attachments_status():
    stored, stamp = BUILD / "attachments.pkl", BUILD / "attachments.key"
    if stored.exists() and stamp.exists():
        return {"status": "cached"}
    return {"status": "missing", "reason": "not cached yet"}


def _subtask_summary(folder):
    if not folder.exists():
        return 0
    return sum(1 for p in folder.glob("*.json") if p.is_file())


def collect():
    """Gather cache and stage freshness for the active body without mutating any files."""
    info = {
        "body": BODY,
        "buildDir": BUILD.relative_to(ROOT).as_posix(),
        "distDir": DIST.relative_to(ROOT).as_posix(),
        "items": {},
    }
    items = info["items"]
    items["sources"] = _sources_status()
    items["geometry"] = _kept_status(BUILD / "geometry.key", [BUILD / "meshes.npz", BUILD / "body.npz"])
    items["model"] = _kept_status(BUILD / "model.key", [BUILD / "model.pkl"])
    items["lite"] = _kept_status(BUILD / "lite.key", [BUILD / "lite.pkl"])
    items["patched"] = _kept_status(BUILD / "patched.key", [BUILD / "patched.pkl"])
    items["attachments"] = _attachments_status()
    if CARRIED:
        carry = _kept_status(BUILD / "motion.key", [pose.examples()])
        carry["cachedGroups"] = _subtask_summary(BUILD / "carry-groups")
        items["carry"] = carry
    items["build"] = _stage_status(stages.build)
    items["render"] = _stage_status(lambda: stages.render(False))
    items["render (blender)"] = _stage_status(lambda: stages.render(True))
    rt = _stage_status(stages.runtime)
    rt["cachedSubtasks"] = _subtask_summary(BUILD / "stages" / "runtime")
    items["runtime"] = rt
    ver = _stage_status(lambda: stages.verify(False))
    ver["cachedChecks"] = _subtask_summary(BUILD / "stages" / "checks")
    items["verify"] = ver
    items["verify (blender)"] = _stage_status(lambda: stages.verify(True))

    def fresh(name):  # render and verify are kept with or without --blender
        return "fresh" in (items[name]["status"], items.get(f"{name} (blender)", {}).get("status"))

    if items["sources"]["status"] != "fresh":
        info["next"] = "uv run python -m pipeline fetch"
    elif all(fresh(name) for name in ("geometry", "carry", "build", "render", "runtime", "verify") if name in items):
        info["next"] = "up to date"
    else:  # `all` without --only, --no-runtime or --no-record: the one command that keeps every stage it runs
        info["next"] = "uv run python -m pipeline all" + ("" if not CARRIED else f" --body {BODY}")
    info["distFiles"] = sum(1 for p in DIST.rglob("*") if p.is_file()) if DIST.exists() else 0
    info["releaseMeta"] = (DIST / f"{NAME}.json").exists()
    return info


def run(as_json=False, log=print):
    """Print the cache and stage status for the active body."""
    info = collect()
    if as_json:
        log(json.dumps(info, indent=2))
        return info
    log(f"body: {info['body']}  (build: {info['buildDir']}, dist: {info['distDir']}, {info['distFiles']} dist files)")
    for name, entry in info["items"].items():
        extra = []
        if "reason" in entry:
            extra.append(entry["reason"])
        if entry.get("cachedGroups"):
            extra.append(f"{entry['cachedGroups']} groups cached")
        if entry.get("cachedSubtasks"):
            extra.append(f"{entry['cachedSubtasks']} subtasks cached")
        if entry.get("cachedChecks"):
            extra.append(f"{entry['cachedChecks']} checks cached")
        suffix = f"  ({'; '.join(extra)})" if extra else ""
        log(f"  {entry['status']:7s}  {name:18s}{suffix}")
    log(f"next: {info['next']}")
    return info

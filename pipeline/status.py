"""Fast, read-only overview of what is kept, of the stages and of what will run next (`pipeline status`)."""

import json

from . import kept, sources, stages
from .paths import BODY, BUILD, CARRIED, DIST, NAME, ROOT


def _stage_status(stage_fn):
    try:
        why = stage_fn().stale()
    except OSError:
        why = "inputs missing"
    return {"status": "fresh" if why is None else "stale", **({"reason": why} if why else {})}


def _sources_status():
    folder = sources.CACHE / "sources"  # where sources.fetch keeps them
    missing = [name for name, spec in sources.SOURCES.items() if not (folder / spec["file"]).exists()]
    if missing:
        return {"status": "missing", "reason": f"missing {', '.join(missing)}"}
    return {"status": "fresh"}


def collect():
    """What is kept (kept.overview) and whether each stage stands, for the active body, without changing any file."""
    info = {
        "body": BODY,
        "buildDir": BUILD.relative_to(ROOT).as_posix(),
        "distDir": DIST.relative_to(ROOT).as_posix(),
        "items": {"sources": _sources_status()},
    }
    items = info["items"]
    for store, (count, stale, why) in kept.overview().items():
        items[store] = {"status": "stale" if stale else "fresh", "kept": count, **({"reason": why} if why else {})}
    items["build"] = _stage_status(stages.build)
    items["render"] = _stage_status(lambda: stages.render(False))
    items["render (blender)"] = _stage_status(lambda: stages.render(True))
    items["runtime"] = _stage_status(stages.runtime)
    items["verify"] = _stage_status(lambda: stages.verify(False))
    items["verify (blender)"] = _stage_status(lambda: stages.verify(True))

    def fresh(name):  # render and verify are kept with or without --blender
        return "fresh" in (items[name]["status"], items.get(f"{name} (blender)", {}).get("status"))

    if items["sources"]["status"] != "fresh":
        info["next"] = "uv run python -m pipeline fetch"
    elif all(fresh(name) for name in ("geometry", "examples", "build", "render", "runtime", "verify") if name in items):
        info["next"] = "up to date"
    else:  # `all` without --only, --no-runtime or --no-record: the one command that keeps every stage it runs
        info["next"] = "uv run python -m pipeline all" + ("" if not CARRIED else f" --body {BODY}")
    info["distFiles"] = sum(1 for p in DIST.rglob("*") if p.is_file()) if DIST.exists() else 0
    info["releaseMeta"] = (DIST / f"{NAME}.json").exists()
    return info


def run(as_json=False, log=print):
    """Print what is kept and the stages' status for the active body."""
    info = collect()
    if as_json:
        log(json.dumps(info, indent=2))
        return info
    log(f"body: {info['body']}  (build: {info['buildDir']}, dist: {info['distDir']}, {info['distFiles']} dist files)")
    for name, entry in info["items"].items():
        extra = [f"{entry['kept']} kept"] if entry.get("kept", 1) > 1 else []
        extra += [entry["reason"]] if "reason" in entry else []
        suffix = f"  ({'; '.join(extra)})" if extra else ""
        log(f"  {entry['status']:7s}  {name:18s}{suffix}")
    log(f"next: {info['next']}")
    return info

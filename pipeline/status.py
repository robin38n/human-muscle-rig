import json

from . import kept, runtime, sources
from .paths import BODY, BUILD, CARRIED, DIST, NAME, ROOT

KEPT_BY_ALL = ("build", "render", "runtime", "verify")


def _sources_status():
    folder = sources.CACHE / "sources"
    missing = [name for name, spec in sources.SOURCES.items() if not (folder / spec["file"]).exists()]
    if missing:
        return {"status": "missing", "reason": f"missing {', '.join(missing)}"}
    return {"status": "fresh"}


def collect():
    info = {
        "body": BODY,
        "buildDir": BUILD.relative_to(ROOT).as_posix(),
        "distDir": DIST.relative_to(ROOT).as_posix(),
        "items": {"sources": _sources_status()},
    }
    items = info["items"]
    for store, (count, stale, why) in kept.overview().items():
        items[store] = {"status": "stale" if stale else "fresh", "kept": count, **({"reason": why} if why else {})}
    for name in KEPT_BY_ALL:
        items.setdefault(name, {"status": "stale", "reason": "never kept"})
    if items["runtime"]["status"] == "fresh" and (names := runtime.stale()):
        items["runtime"] |= {"status": "stale", "reason": f"to run again: {', '.join(names)}"}
    if items["sources"]["status"] != "fresh":
        info["next"] = "uv run python -m pipeline fetch"
    elif all(items[name]["status"] == "fresh" for name in ("geometry", "examples", *KEPT_BY_ALL) if name in items):
        info["next"] = "up to date"
    else:
        info["next"] = "uv run python -m pipeline all" + f" --body {BODY}" * CARRIED
    info["distFiles"] = sum(1 for p in DIST.rglob("*") if p.is_file()) if DIST.exists() else 0
    info["releaseMeta"] = (DIST / f"{NAME}.json").exists()
    return info


def run(as_json=False, log=print):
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

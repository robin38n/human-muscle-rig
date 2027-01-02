import dataclasses
import hashlib
import importlib
import json
import os
import pickle
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

import numpy as np

from . import cost, parallel, trace
from .paths import BODY, ROOT, build_of

FRESH = "PIPELINE_FRESH"
fresh = int(os.environ.get(FRESH) or 0)
_MAKE = """import sys
from pipeline import trace
with trace.recording() as used:
    from pipeline import kept
    kept._make(used, *sys.argv[1:])
"""
_ran, _begun = {}, {}


def key(*values):
    digest = hashlib.sha256()

    def add(item):
        if isinstance(item, Path):
            digest.update(f"{item.name}\0{trace.content(_relative(item))}\0".encode())
        elif isinstance(item, np.ndarray):
            digest.update(f"{item.dtype}{item.shape}\0".encode())
            digest.update(np.ascontiguousarray(item))
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            digest.update(f"{type(item).__name__}\0".encode())
            add({f.name: getattr(item, f.name) for f in dataclasses.fields(item)})
        elif isinstance(item, dict):
            digest.update(f"{{{len(item)}\0".encode())
            for name in sorted(item, key=repr):
                add(name)
                add(item[name])
        elif isinstance(item, (set, frozenset)):
            add(sorted(item, key=repr))
        elif isinstance(item, (list, tuple)):
            digest.update(f"[{len(item)}\0".encode())
            for part in item:
                add(part)
        else:
            digest.update(f"{item!r}\0".encode())

    for value in values:
        add(value)
    return digest.hexdigest()


def where(name, body=BODY):
    return build_of(body) / "kept" / f"{name}.json"


def _relative(path):
    return Path(os.path.relpath(path, ROOT)).as_posix()


def _why(stamp, given=None, made=None, above=True):
    try:
        held = json.loads(stamp.read_text(encoding="utf-8"))
        if stamp.stat().st_mtime_ns < fresh:
            return "--fresh", None
    except (OSError, ValueError):
        return "never kept", None
    if given is not None and held.get("given") != given:
        return "made from other values", None
    judged = held if above else {**held, "used": {**held["used"], "kept": {}}}
    why = trace.unkept(judged, None if made is None else [_relative(p) for p in made])
    return why, None if why else held


def _write(path, data):
    tmp = path.with_name(f".tmp.{os.getpid()}.{path.name}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _keep(stamp, used, given, made, value=None, record=None, spent=None):
    try:
        made_with = trace.of(used)
    except trace.Changed as why:
        print(f"{stamp.stem} is not kept: {why}")
        return _forget(stamp)
    _store(stamp, made_with if record is None else _merged(record, made_with), given, made, value, spent)


def _store(stamp, record, given, made, value=None, spent=None, how=None):
    with trace.aside():
        stamp.parent.mkdir(parents=True, exist_ok=True)
        if value is not None:
            _write(stamp.with_suffix(".pkl"), pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
        made = {_relative(p): trace.content(_relative(p)) for p in made}
        held = {"given": given, "used": record, "made": made, "value": value is not None, "spent": spent}
        held |= {"how": how} if how else {}
        _write(stamp, (json.dumps(held, indent=1) + "\n").encode())


def _merged(old, new):
    out = {**new, "code": {f: {**old["code"].get(f, {}), **p} for f, p in new["code"].items()}}
    out["code"] |= {f: p for f, p in old["code"].items() if f not in new["code"]}
    for section in ("files", "folders", "paths"):
        out[section] = {**old[section], **new[section]}
    out["ran"] = sorted({*old["ran"], *new["ran"]})
    if kept := {**old.get("kept", {}), **new.get("kept", {})}:
        out["kept"] = kept
    return out


def _forget(stamp):
    with trace.aside():
        stamp.unlink(missing_ok=True)
        stamp.with_suffix(".pkl").unlink(missing_ok=True)


def _read(*given):
    trace.read(*(value for value in given if isinstance(value, Path)))


def why(name, *given, made=(), body=BODY):
    with trace.aside():
        return _why(where(name, body), key(*given), made)[0]


def stands(name, *given, made=(), body=BODY):
    return why(name, *given, made=made, body=body) is None


def value(name, body=BODY):
    with trace.aside():
        return pickle.loads(where(name, body).with_suffix(".pkl").read_bytes())


def ran(name, body=BODY):
    return _ran.get(where(name, body), 0)


def result(name, make, *given, made=(), keep=None, body=BODY):
    stamp = where(name, body)
    with trace.aside():
        hashed = key(*given)
        why, held = _why(stamp, hashed, made)
        try:
            value = None if why or not held["value"] else pickle.loads(stamp.with_suffix(".pkl").read_bytes())
        except (OSError, pickle.UnpicklingError, EOFError):
            why = "its value is lost"
    _read(*given)
    _ran[stamp] = int(bool(why))
    if not why:
        trace.taken(held["used"])
        return value
    with trace.recording(callers=0) as used, cost.spending() as spending:
        value = make()
    if keep is None or keep(value):
        _keep(stamp, used, hashed, made, value, spent=used.with_shared(spending.spent))
    else:
        try:
            trace.of(used)
        except trace.Changed:
            pass
        _forget(stamp)
    return value


def file(name, path, write, *given, body=BODY):

    def make():
        tmp = path.with_name(f".tmp.{os.getpid()}.{path.name}")
        try:
            write(tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    result(name, make, *given, made=[path], body=body)
    return path


def each(name, measure, items, *given, prune=False, body=BODY):
    stamp, keys = where(name, body), [key(item) for item in items]
    with trace.aside():
        hashed = key(*given)
        why, held = _why(stamp, hashed)
        try:
            known = {} if why else pickle.loads(stamp.with_suffix(".pkl").read_bytes())
        except (OSError, pickle.UnpicklingError, EOFError):
            why, known = "its values are lost", {}
    _read(*given)
    if not why:
        trace.taken(held["used"])
    todo = dict(zip(keys, items))
    todo = {k: item for k, item in todo.items() if k not in known}
    _ran[stamp] = len(todo)
    if todo:
        with trace.recording(callers=0) as used, cost.spending() as spending:
            known.update(zip(todo, measure(list(todo.values()))))
            cost.units(len(todo))
        stored, before = {k: known[k] for k in keys} if prune else known, {} if why else held
        spent = cost.on_average(len(stored), used.with_shared(spending.spent), before.get("spent"))
        _keep(stamp, used, hashed, (), stored, before.get("used"), spent)
    return [known[k] for k in keys]


def apart(name, work, made, log=print, body=BODY, *, given=(), leave=(), tight=False):
    stamp = where(name, body)
    how = {"work": work, "leave": [_relative(p) for p in leave], "body": body, "tight": tight}
    with trace.aside():
        why, held = _stood(stamp, how, key(*given), made, log)
    made = [ROOT / name for name in held["made"]]
    trace.read(*made)
    trace.took(stamp, made)
    return bool(why)


def _stood(stamp, how, given, made, log):
    name = stamp.stem
    why, held = _why(stamp, given, made)
    if why and not _why(stamp, given, made, above=False)[0]:
        _settle(stamp, log)
        why, held = _why(stamp, given, made)
    if why:
        with parallel.one_run_at_a_time(stamp.with_suffix(".lock"), f"pid {os.getpid()}: {name}"):
            why, held = _why(stamp, given, made)
            if why:
                log(f"{name}: making it anew ({why})")
                _anew(name, stamp, how, given, made, log)
                held = json.loads(stamp.read_text(encoding="utf-8"))
    if not why:
        named = list(held["made"])
        log(f"{name} unchanged: reusing {', '.join(named) if len(named) <= 3 else f'its {len(named)} files'}")
    return why, held


def _settle(stamp, log):
    def settled(above):
        held = json.loads(above.read_text(encoding="utf-8"))
        if how := held.get("how"):
            _stood(above, how, held["given"], [ROOT / name for name in held["made"]], log)

    above = [ROOT / name for name in json.loads(stamp.read_text(encoding="utf-8"))["used"].get("kept", ())]
    if stale := [stamp for stamp in above if stamp.exists() and _why(stamp)[0]]:
        with parallel.threads(len(stale)) as pool:
            list(pool.map(settled, stale))


def begin(name, work, first, body=BODY):
    _begun[where(name, body)] = _process(body, work, first)


def dismiss():
    while _begun:
        _begun.popitem()[1].communicate()


def _process(body, *asked, **env):
    env = os.environ | {"PIPELINE_BODY": body} | env
    pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE}
    return subprocess.Popen([sys.executable, "-c", _MAKE, *asked], cwd=ROOT, env=env, text=True, **pipes)


def _anew(name, stamp, how, given, made, log):
    asked = {"stamp": str(stamp), "given": given, "made": [str(p) for p in made], "how": how}
    tight = {"MallocLargeCache": "0"} if how["tight"] else {}
    with _begun.pop(stamp, None) or _process(how["body"], how["work"], **tight) as run:
        with suppress(BrokenPipeError), run.stdin as job:
            job.write(json.dumps(asked))
        for line in run.stdout:
            log(line.rstrip())
    if run.returncode:
        raise SystemExit(f"{name} could not be made")


def _named(work):
    module, function = work.rsplit(".", 1)
    return getattr(importlib.import_module(f"{__package__}.{module}"), function)


def _make(used, work, first=None):
    make = _named(work)
    if first:
        _named(first)()
    if not (asked := sys.stdin.read()):
        return
    asked = json.loads(asked)
    wrote = make()
    made = [Path(p) for p in (asked["made"] if wrote is None else wrote)]
    spent = used.with_shared(cost.handed())
    record = used.record(leave=[*map(_relative, made), *asked["how"]["leave"]])
    _store(Path(asked["stamp"]), record, asked["given"], made, spent=spent, how=asked["how"])


def recorded(name, used, made, *given, value=None, leave=(), body=BODY):
    stamp = where(name, body)
    try:
        record = used.record(leave=[_relative(p) for p in leave])
    except trace.Changed as why:
        print(f"{name} is not kept: {why}")
        return _forget(stamp)
    with trace.aside():
        hashed = key(*given)
    _store(stamp, record, hashed, made, value)


def each_of(body=BODY):
    folder = build_of(body) / "kept"
    with trace.aside():
        stamps = sorted(folder.rglob("*.json")) if folder.is_dir() else ()
        return [(stamp.relative_to(folder).with_suffix("").as_posix(), *_why(stamp)) for stamp in stamps]


def overview(body=BODY):
    out = {}
    for name, why, _ in each_of(body):
        store = name.split("/")[0]
        count, stale, first = out.get(store, (0, 0, None))
        out[store] = (count + 1, stale + bool(why), first or why)
    return out

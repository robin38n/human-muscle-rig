"""Kept results: what a piece of work made, taken as it is while what the work read and ran is as it was.

A kept result has a stamp in the kept/ folder of the body's build folder (build/kept/, build/<body>/kept/): the record
of what making it used (trace.py: the pipeline's code that ran, piece by piece, the files it read, by content, the
folders it listed, the paths it asked about, the commands it started and the results kept apart it took), the hash of
the values in memory it was made from (`given`: what no record sees, and the files that a command or a library outside
Python reads), and the hashes of the files it made. It stands while all of that is as it was. Whoever takes it is told
what making it used, as if it had made it, so a stage that takes it is kept by all that too. `--fresh` makes anew
every result kept before the run began, in the processes it starts too (FRESH in their environment), and takes what it
made itself.

The forms: `result`, a value made in this process; `file`, a file written in this process; `each`, a value per item,
where only the items not yet kept are made; `apart`, files that a function makes in a process of its own, whose record
then holds all it used and nothing that ran before it (the geometry, the models, the build); `recorded`, what work
made in a recording open since its process began, which takes what ran before it there (the renders and the checks of
`pipeline all`). `why` and `stands` ask without taking, `ran` tells whether the last ask made the result;
`overview` tells what is kept (`pipeline status`).
"""

import dataclasses
import hashlib
import importlib
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import parallel, trace
from .paths import BODY, ROOT, build_of

FRESH = "PIPELINE_FRESH"
# --fresh: when the run began (time.time_ns()); what was kept before then is made anew
fresh = int(os.environ.get(FRESH) or 0)
# what the process of `apart` runs: recorded from before it imports the work
_MAKE = """import sys
from pipeline import trace
with trace.recording() as used:
    from pipeline import kept
    kept._make(used, *sys.argv[1:])
"""
_ran = {}  # {stamp: how much the last ask made}: `ran`


def key(*values):
    """Hash of values in memory: arrays, dataclasses (by their fields), dicts, lists, tuples and sets of them, files
    (Path, by content) and plain values, each ended by a zero byte."""
    digest = hashlib.sha256()

    def add(item):
        if isinstance(item, Path):
            digest.update(f"{item.name}\0{trace.content(_relative(item))}\0".encode())
        elif isinstance(item, np.ndarray):
            digest.update(f"{item.dtype}{item.shape}\0".encode() + np.ascontiguousarray(item).tobytes())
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


def _stamp(name, body):
    return build_of(body) / "kept" / f"{name}.json"


def where(name, body=BODY):
    """The stamp of the result kept by `name`."""
    return _stamp(name, body)


def _relative(path):
    return Path(os.path.relpath(path, ROOT)).as_posix()


def _why(stamp, given=None, made=None):
    """(why the result kept by `stamp` does not stand, None) or (None, its stamp); in an aside. `given` and `made`
    (the hash of the values and the files) are asked about only where given."""
    try:
        held = json.loads(stamp.read_text(encoding="utf-8"))
        if stamp.stat().st_mtime_ns < fresh:
            return "--fresh", None
    except (OSError, ValueError):
        return "never kept", None
    if given is not None and held.get("given") != given:
        return "made from other values", None
    why = trace.unkept(held, None if made is None else [_relative(p) for p in made])
    return why, None if why else held


def _write(path, data):
    tmp = path.with_name(f".tmp.{os.getpid()}.{path.name}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _keep(stamp, used, given, made, value=None, record=None):
    """Stamp what the closed recording `used` made (with the record `record` of earlier work beside it, for `each`);
    `value`, where not None, kept beside the stamp."""
    try:
        made_with = trace.of(used)
    except trace.Changed as why:
        print(f"{stamp.stem} is not kept: {why}")
        return _forget(stamp)
    _store(stamp, made_with if record is None else _merged(record, made_with), given, made, value)


def _store(stamp, record, given, made, value=None):
    """Write the stamp: the record of what made the result, the hash of the values it was `given` and the hashes of
    the files it `made`; `value`, where not None, beside it."""
    with trace.aside():
        stamp.parent.mkdir(parents=True, exist_ok=True)
        if value is not None:
            _write(stamp.with_suffix(".pkl"), pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
        made = {_relative(p): trace.content(_relative(p)) for p in made}
        held = {"given": given, "used": record, "made": made, "value": value is not None}
        _write(stamp, (json.dumps(held, indent=1) + "\n").encode())


def _merged(old, new):
    """One record of two pieces of work, each of which made a part of a result."""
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
    """The files among the values given: what the work reads outside Python, read by whoever takes it."""
    trace.read(*(value for value in given if isinstance(value, Path)))


def why(name, *given, made=(), body=BODY):
    """Why the result `name` does not stand for these values and files (`result`), or None; without taking it."""
    with trace.aside():
        return _why(_stamp(name, body), key(*given), made)[0]


def stands(name, *given, made=(), body=BODY):
    """Whether the result `name` stands, for these values and files (`result`), without taking it."""
    return why(name, *given, made=made, body=body) is None


def value(name, body=BODY):
    """The value kept beside the result `name`, as it is: for one that `why` finds standing."""
    with trace.aside():
        return pickle.loads(_stamp(name, body).with_suffix(".pkl").read_bytes())


def ran(name, body=BODY):
    """How much the last ask for the result `name` in this process made rather than took as kept: 1 or 0 for
    `result` and `file`, the items measured for `each`."""
    return _ran.get(_stamp(name, body), 0)


def result(name, make, *given, made=(), keep=None, body=BODY):
    """`make()`, kept by `name` while the values `given` and what `make` read and ran are as they were, and the files
    `made`, which `make` writes, are those it wrote. `keep(value)`: whether to keep a value (all by default)."""
    stamp = _stamp(name, body)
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
    with trace.recording(callers=0) as used:
        value = make()
    if keep is None or keep(value):
        _keep(stamp, used, hashed, made, value)
    else:
        try:
            trace.of(used)
        except trace.Changed:
            pass
        _forget(stamp)
    return value


def file(name, path, write, *given, body=BODY):
    """The file `path` as `write(path)` writes it, kept by `name` (`result`); written to a file beside it and moved
    there, so that it is the one made or none."""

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
    """The value of each item, kept per item (by its `key`) in the store `name` while the values `given` and what
    measuring read and ran are as they were: `measure([item])` gives the values of the items not yet kept, in their
    order. `prune`: the store keeps these items only."""
    stamp, keys = _stamp(name, body), [key(item) for item in items]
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
        with trace.recording(callers=0) as used:
            known.update(zip(todo, measure(list(todo.values()))))
        stored = {k: known[k] for k in keys} if prune else known
        _keep(stamp, used, hashed, (), stored, None if why else held["used"])
    return [known[k] for k in keys]


def apart(name, work, made, log=print, body=BODY, *, given=(), leave=(), tight=False):
    """The files `made` as `work` last wrote them (a function of the pipeline without arguments, as "module.function",
    which returns the files it wrote where they are known only once it ran), while everything it used then is as it
    was; else written anew, in a process of its own, so that its record holds all it used and nothing that ran before
    it. Whoever asks is recorded as reading the files, whatever made them: a result that comes out the same leaves what
    was made from it standing. `given`: values from outside that tell this result from others by its name (`result`).
    `leave`: files the work writes anew every time and reads, which are no input of it. `body`: the body the work is
    for (paths.py), whose folder holds the files. `tight`: on macOS, that what the work frees goes back to the system
    at once instead of being held for what comes next: less than half the memory, but slower where large arrays come and
    go. Returns whether the work ran."""
    stamp = _stamp(name, body)
    with trace.aside():
        hashed = key(*given)
        why, held = _why(stamp, hashed, made)
        if why:  # of several processes that ask at once, one makes it and the others wait and take that
            with parallel.one_run_at_a_time(stamp.with_suffix(".lock"), f"pid {os.getpid()}: {name}"):
                why, held = _why(stamp, hashed, made)
                if why:
                    log(f"{name}: making it anew ({why})")
                    _anew(name, stamp, work, hashed, made, leave, log, body, tight)
                    held = json.loads(stamp.read_text(encoding="utf-8"))
    if not why:
        named = list(held["made"])
        log(f"{name} unchanged: reusing {', '.join(named) if len(named) <= 3 else f'its {len(named)} files'}")
    made = [ROOT / name for name in held["made"]]
    trace.read(*made)
    trace.took(stamp, made)
    return bool(why)


def _anew(name, stamp, work, given, made, leave, log, body, tight):
    """The process of `apart`, which leaves the files and their stamp."""
    asked = json.dumps({"given": given, "made": [str(p) for p in made], "leave": [str(p) for p in leave]})
    command = [sys.executable, "-c", _MAKE, str(stamp), work, asked]
    env = os.environ | {"PIPELINE_BODY": body} | ({"MallocLargeCache": "0"} if tight else {})
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True) as run:
        for line in run.stdout:
            log(line.rstrip())
    if run.returncode:
        raise SystemExit(f"{name} could not be made")


def _make(used, stamp, work, asked):
    """In the process `apart` starts: the work, then the record of what it used and the hashes of what it wrote."""
    asked = json.loads(asked)
    module, function = work.rsplit(".", 1)
    wrote = getattr(importlib.import_module(f"{__package__}.{module}"), function)()
    made = [Path(p) for p in (asked["made"] if wrote is None else wrote)]
    record = used.record(leave=[_relative(p) for p in [*made, *map(Path, asked["leave"])]])
    _store(Path(stamp), record, asked["given"], made)


def recorded(name, used, made, *given, value=None, leave=(), body=BODY):
    """Keep what the recording `used`, open since its process began, made so far: the files `made`, from the values
    `given`, with `value` beside them. For work that takes what ran before it in its process, which a recording of its
    own would not see (the renders and checks of `pipeline all`); `leave`: files it reads that are no input of it."""
    stamp = _stamp(name, body)
    try:
        record = used.record(leave=[_relative(p) for p in leave])
    except trace.Changed as why:
        print(f"{name} is not kept: {why}")
        return _forget(stamp)
    with trace.aside():
        hashed = key(*given)
    _store(stamp, record, hashed, made, value)


def overview(body=BODY):
    """{store: (results kept, how many of them no longer stand, why the first one does not)} of the body: a store is a
    stamp in kept/ or a folder of them. The values given are not asked about: no record holds them."""
    folder, out = build_of(body) / "kept", {}
    with trace.aside():
        for stamp in sorted(folder.rglob("*.json")) if folder.is_dir() else ():
            store = stamp.relative_to(folder).parts[0].removesuffix(".json")
            why = _why(stamp)[0]
            count, stale, first = out.get(store, (0, 0, None))
            out[store] = (count + 1, stale + bool(why), first or why)
    return out

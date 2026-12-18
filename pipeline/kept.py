"""Kept results: what a piece of work made, taken as it is while what the work read and ran is as it was.

A kept result has a stamp in the kept/ folder of the body's build folder (build/kept/, build/<body>/kept/): the record
of what making it used (trace.py: the pipeline's code that ran, piece by piece, the files it read, by content, the
folders it listed, the paths it asked about, the commands it started and the results kept apart it took), the hash of
the values in memory it was made from (`given`: what no record sees, and the files that a command or a library outside
Python reads), and the hashes of the files it made. It stands while all of that is as it was. Whoever takes it is told
what making it used, as if it had made it, so a stage that takes it is kept by all that too. `--fresh` makes every
result anew, in the processes a run starts too (FRESH in their environment).

The forms: `result`, a value made in this process; `file`, a file written in this process; `each`, a value per item,
where only the items not yet kept are made; `apart`, files that a function makes in a process of its own, whose record
then holds all it used and nothing that ran before it (the geometry, the models). `stands` asks without taking;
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

from . import trace
from .paths import BODY, ROOT, build_of

FRESH = "PIPELINE_FRESH"
enabled = FRESH not in os.environ
# what the process of `apart` runs: recorded from before it imports the work
_MAKE = """import sys
from pipeline import trace
with trace.recording() as used:
    from pipeline import kept
    kept._make(used, *sys.argv[1:])
"""


def key(*values):
    """Hash of values in memory: arrays, dataclasses (by their fields), dicts, lists, tuples and sets of them, files
    (Path, by content) and plain values."""
    digest = hashlib.sha256()

    def add(item):
        if isinstance(item, Path):
            try:
                with open(item, "rb") as f:
                    digest.update(item.name.encode() + b"\0" + hashlib.file_digest(f, "sha256").digest())
            except FileNotFoundError:
                digest.update(item.name.encode() + b"\0missing")
        elif isinstance(item, np.ndarray):
            digest.update(f"{item.dtype}{item.shape}".encode() + np.ascontiguousarray(item).tobytes())
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            digest.update(type(item).__name__.encode())
            add({f.name: getattr(item, f.name) for f in dataclasses.fields(item)})
        elif isinstance(item, dict):
            digest.update(f"{{{len(item)}".encode())
            for name in sorted(item, key=repr):
                add(name)
                add(item[name])
        elif isinstance(item, (set, frozenset)):
            add(sorted(item, key=repr))
        elif isinstance(item, (list, tuple)):
            digest.update(f"[{len(item)}".encode())
            for part in item:
                add(part)
        else:
            digest.update(repr(item).encode())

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
    if not enabled:
        return "--fresh", None
    try:
        held = json.loads(stamp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "never kept", None
    if given is not None and held.get("given") != given:
        return "made from other values", None
    if made is not None and set(held.get("made", {})) != {_relative(p) for p in made}:
        return "made other files", None
    if moved := trace.changed(held["used"]):
        return f"{moved[0]}{f' and {len(moved) - 1} more' if len(moved) > 1 else ''} changed", None
    for name, made_as in held["made"].items():
        if trace.content(name) != made_as:
            return f"{Path(name).name} is not the file that was made", None
    return None, held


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
    if record is not None:
        made_with = _merged(record, made_with)
    with trace.aside():
        stamp.parent.mkdir(parents=True, exist_ok=True)
        if value is not None:
            _write(stamp.with_suffix(".pkl"), pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
        made = {_relative(p): trace.content(_relative(p)) for p in made}
        held = {"given": given, "used": made_with, "made": made, "value": value is not None}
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


def stands(name, *given, made=(), body=BODY):
    """Whether the result `name` stands, for these values and files (`result`), without taking it."""
    with trace.aside():
        return _why(_stamp(name, body), key(*given), made)[0] is None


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
    if todo:
        with trace.recording(callers=0) as used:
            known.update(zip(todo, measure(list(todo.values()))))
        stored = {k: known[k] for k in keys} if prune else known
        _keep(stamp, used, hashed, (), stored, None if why else held["used"])
    return [known[k] for k in keys]


def apart(name, work, made, log=print, body=BODY):
    """The files `made` as `work` last wrote them (a function of the pipeline without arguments, as "module.function"),
    while everything it used then is as it was; else written anew, in a process of its own, so that its record holds all
    it used and nothing that ran before it. Whoever asks is recorded as reading the files, whatever made them: a result
    that comes out the same leaves what was made from it standing. `body`: the body the work is for (paths.py), whose
    folder holds the files. Returns whether the work ran."""
    stamp = _stamp(name, body)
    with trace.aside():
        why = "--fresh" if not enabled else trace.unkept(_relative(stamp), [_relative(o) for o in made])
    if why:
        log(f"{name}: making it anew ({why})")
        command = [sys.executable, "-c", _MAKE, str(stamp), work, *map(str, made)]
        env = {k: v for k, v in os.environ.items() if k != FRESH} | {"PIPELINE_BODY": body}
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True) as run:
            for line in run.stdout:
                log(line.rstrip())
        if run.returncode:
            raise SystemExit(f"{name} could not be made")
    else:
        log(f"{name} unchanged: reusing {', '.join(_relative(o) for o in made)}")
    trace.read(*made)
    trace.took(stamp, made)
    return bool(why)


def _make(used, stamp, work, *made):
    """In the process `apart` starts: the work, then the record of what it used and the hashes of what it wrote."""
    module, function = work.rsplit(".", 1)
    getattr(importlib.import_module(f"{__package__}.{module}"), function)()
    written = [_relative(output) for output in made]
    Path(stamp).parent.mkdir(parents=True, exist_ok=True)
    held = {"used": used.record(leave=written), "made": {name: trace.content(name) for name in written}}
    Path(stamp).write_text(json.dumps(held, indent=1) + "\n")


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

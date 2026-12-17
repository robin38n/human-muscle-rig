"""Reuse a result while what it was made from stays the same.

What takes minutes to make (the geometry, the two models) is kept with a record of what making it used (`kept`,
trace.py): the code that ran, piece by piece, and the files it read. It is made again when one of those is no longer
what it was, so an edit of comments, or to a function the work never ran, leaves it standing. A smaller result is
stored with a key (`key`, `valid`): the hash of its inputs and of the source of every pipeline module its code
imports, directly or not (`sources`). `--fresh` ignores what is kept either way, in the processes a run starts
too (FRESH in their environment); what is made anew then takes what it is made from as the run left it.
"""

import ast
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import trace
from .paths import BODY, ROOT

PACKAGE = Path(__file__).resolve().parent
FRESH = "PIPELINE_FRESH"
enabled = FRESH not in os.environ
# what the process of `kept` runs: recorded from before it imports the work
_MAKE = """import sys
from pipeline import trace
with trace.recording() as used:
    from pipeline import cache
    cache._make(used, *sys.argv[1:])
"""


def _stale(stamp, outputs):
    """Why the outputs are not what `stamp` records, or None while they stand."""
    if not enabled:
        return "--fresh"
    try:
        held = json.loads(stamp.read_text())
        moved = trace.changed(held["used"])
    except (OSError, ValueError, TypeError, KeyError):
        return "no record of what made it"
    if moved:
        return f"{moved[0]}{f' and {len(moved) - 1} more' if len(moved) > 1 else ''} changed"
    for output in outputs:
        if held["made"].get(output.name) != trace.content(Path(os.path.relpath(output, ROOT)).as_posix()):
            return f"{output.name} is not the file that was made"
    return None


def kept(stamp, work, outputs, log=print, body=BODY):
    """The files `outputs` as `work` last wrote them (a function of the pipeline without arguments, as
    "module.function"), while everything it used then is as it was; else written anew, in a process of its own, so
    that its record (`stamp`) holds all it used and nothing that ran before it. Whoever asks is recorded as reading
    the files, whatever made them: a result that comes out the same leaves what was made from it standing. `body`:
    the body the work is for (paths.py), whose folder holds the files. Returns whether the work ran."""
    with trace.aside():
        why = _stale(stamp, outputs)
    if why:
        log(f"{stamp.stem}: making it anew ({why})")
        command = [sys.executable, "-c", _MAKE, str(stamp), work, *map(str, outputs)]
        apart = {name: value for name, value in os.environ.items() if name != FRESH} | {"PIPELINE_BODY": body}
        with subprocess.Popen(command, cwd=ROOT, env=apart, stdout=subprocess.PIPE, text=True) as run:
            for line in run.stdout:
                log(line.rstrip())
        if run.returncode:
            raise SystemExit(f"{stamp.stem} could not be made")
    else:
        log(f"{stamp.stem} unchanged: reusing {', '.join(o.relative_to(ROOT).as_posix() for o in outputs)}")
    trace.read(*outputs)
    return bool(why)


def _make(used, stamp, work, *outputs):
    """In the process `kept` starts: the work, then the record of what it used and the hashes of what it wrote."""
    module, function = work.rsplit(".", 1)
    getattr(importlib.import_module(f"{__package__}.{module}"), function)()
    written = [Path(os.path.relpath(output, ROOT)).as_posix() for output in outputs]
    made = {Path(name).name: trace.content(name) for name in written}
    Path(stamp).write_text(json.dumps({"used": used.record(leave=written), "made": made}, indent=1) + "\n")


def _file(name):
    """Source of a pipeline module by its dotted name ("pose", "checks.body"): the file, or a package's __init__."""
    path = PACKAGE.joinpath(*name.split("."))
    return path / "__init__.py" if path.is_dir() else path.with_suffix(".py")


def sources(*modules):
    """Source files of these pipeline modules and of every pipeline module they import, in subpackages too."""
    todo, seen = list(modules), set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        parts, path = name.split("."), _file(name)
        todo += [".".join(parts[:i]) for i in range(1, len(parts))]  # importing a submodule runs its packages
        package = parts if path.name == "__init__.py" else parts[:-1]
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level:  # imports inside functions count too
                base = package[: len(package) + 1 - node.level] + (node.module.split(".") if node.module else [])
                todo += [".".join(base[: i + 1]) for i in range(len(base))]
                # `from x import y`: y counts where it is a module
                todo += [m for m in (".".join([*base, alias.name]) for alias in node.names) if _file(m).exists()]
    return [_file(name) for name in sorted(seen)]


def code_key(*modules, extra=(), include_lock=False):
    """AST-normalized hash of these pipeline modules and what they import (ignoring comments, docstrings and
    formatting), evaluated inside `trace.aside()` so reading source files does not poison an active recording."""
    import inspect
    import textwrap

    with trace.aside():
        parts = []
        for path in sources(*modules):
            rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
            known, _ = trace._pieces(rel) if path.is_relative_to(ROOT) else trace.pieces(path.read_text("utf-8"))
            parts.append((rel, known[trace.WHOLE]))
        for fn in extra:
            if callable(fn):
                name = f"{getattr(fn, '__module__', '')}.{getattr(fn, '__qualname__', repr(fn))}"
                try:
                    src = textwrap.dedent(inspect.getsource(fn))
                    parts.append((name, trace.pieces(src)[0][trace.WHOLE]))
                except (OSError, TypeError, SyntaxError):
                    parts.append((name, repr(fn)))
            else:
                parts.append(fn)
        if include_lock:
            parts.append(("lock", trace.lock()))
        return key(parts)


def key(*inputs):
    """Hash of files (Path), arrays, and lists, tuples, dicts and plain values made of them."""
    digest = hashlib.sha256()

    def add(item):
        if isinstance(item, Path):
            with open(item, "rb") as f:
                digest.update(item.name.encode() + b"\0" + hashlib.file_digest(f, "sha256").digest())
        elif isinstance(item, np.ndarray):
            digest.update(f"{item.dtype}{item.shape}".encode() + np.ascontiguousarray(item).tobytes())
        elif isinstance(item, dict):
            for name in sorted(item):
                add(name)
                add(item[name])
        elif isinstance(item, (list, tuple)):
            digest.update(f"[{len(item)}".encode())
            for part in item:
                add(part)
        else:
            digest.update(repr(item).encode())

    for item in inputs:
        add(item)
    return digest.hexdigest()


def model_key(m):
    """Content digest of a model's skeleton, layers and instances for artifact, render and verification caches."""
    sk = m.skeleton
    return key(
        sk.names,
        sk.parents,
        sk.positions,
        sk.offsets,
        [(n, la.V, la.N, la.UV, la.joints, la.weights, la.F, la.cell, la.occlusion) for n, la in m.layers.items()],
        [(i.id, i.cell, i.side, i.triangles) for i in m.instances],
    )


def valid(stamp, key, *results):
    """Whether the results exist and were made from inputs with this key (stored in the file `stamp`)."""
    return enabled and stamp.exists() and stamp.read_text() == key and all(r.exists() for r in results)

"""Reuse a result while its inputs stay the same.

A result is stored with a key: the hash of its input files and of the source of every pipeline module the
work imports, directly or not. Any edit to those makes the work run again; `--fresh` ignores stored results.
"""

import ast
import hashlib
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parent
enabled = True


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


def key(*inputs):
    """Hash of files (Path), arrays, and lists, tuples, dicts and plain values made of them."""
    digest = hashlib.sha256()

    def add(item):
        if isinstance(item, Path):
            digest.update(item.name.encode() + b"\0" + item.read_bytes())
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


def valid(stamp, key, *results):
    """Whether the results exist and were made from inputs with this key (stored in the file `stamp`)."""
    return enabled and stamp.exists() and stamp.read_text() == key and all(r.exists() for r in results)

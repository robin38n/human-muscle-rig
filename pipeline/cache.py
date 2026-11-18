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


def sources(*modules):
    """Source files of these pipeline modules and of every pipeline module they import."""
    todo, seen = list(modules), set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        for node in ast.walk(ast.parse((PACKAGE / f"{name}.py").read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 1:  # imports inside functions count too
                todo += [node.module.split(".")[0]] if node.module else [alias.name for alias in node.names]
    return [PACKAGE / f"{name}.py" for name in sorted(seen)]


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

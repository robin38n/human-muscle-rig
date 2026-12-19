"""Read BodyParts3D 4.0 elements and bring them into model space.

BodyParts3D: millimetres, x to the body's left, y to the back, z up.
Model space: metres, x to the body's left, y up, z to the front (glTF and USD convention).
"""

import csv
import functools
import os
import zipfile
from collections import defaultdict

import numpy as np

from . import meshops, sources
from .paths import CACHE

ZIP_DIR = "isa_BP3D_4.0_obj_99"


def to_model(points_mm):
    p = np.asarray(points_mm, dtype=np.float64)
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1) * 0.001


@functools.cache
def concepts():
    """Element file ID -> [(FMA ID, concept name)], most specific concept first."""
    members, names = defaultdict(set), {}
    with open(sources.fetch("bp3d_elements"), encoding="utf-8") as f:
        rows = csv.reader(f, delimiter="\t")
        next(rows)
        for fma, name, element in rows:
            members[fma].add(element)
            names[fma] = name
    table = defaultdict(list)
    for fma, elements in members.items():
        for element in elements:
            table[element].append((len(elements), fma, names[fma]))
    return {el: [(fma, name) for _, fma, name in sorted(rows)] for el, rows in table.items()}


@functools.cache
def _archive():
    return zipfile.ZipFile(sources.fetch("bp3d_meshes"))


def load(element, expect=None):
    """Welded, outward-oriented mesh of one element in model space.

    `expect` is the concept name the catalog believes this file holds; a mismatch is an error,
    so a wrong file ID cannot slip a different structure into the model.
    """
    known = concepts().get(element)
    if known is None:
        raise KeyError(f"unknown BodyParts3D element {element}")
    if expect is not None and expect not in {name for _, name in known}:
        raise ValueError(f"{element} is {known[0][1]!r}, catalog expects {expect!r}")
    cached = CACHE / "ingest" / sources.SOURCES["bp3d_meshes"]["sha256"] / f"{element}.npz"
    if cached.exists():
        data = np.load(cached)
        return data["V"], data["F"]
    V, F = meshops.load_obj(_archive().read(f"{ZIP_DIR}/{element}.obj"))
    V, F = meshops.weld(to_model(V), F)
    V, F = meshops.drop_debris(V, F)
    F = meshops.orient_outward(V, F)
    cached.parent.mkdir(parents=True, exist_ok=True)
    partial = cached.with_name(f"{element}.{os.getpid()}.npz")  # workers may convert the same file at once
    np.savez(partial, V=V, F=F)
    os.replace(partial, cached)
    return V, F


def fma_id(element, name):
    """FMA ID of the concept called `name` that contains `element`."""
    for fma, concept in concepts()[element]:
        if concept == name:
            return fma
    raise KeyError(f"{element} is not part of {name!r}")

import csv
import functools
import zipfile
from collections import defaultdict

import numpy as np

from . import meshops, sources, trace

ZIP_DIR = "isa_BP3D_4.0_obj_99"


def to_model(points_mm):
    p = np.asarray(points_mm, dtype=np.float64)
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1) * 0.001


@functools.cache
def concepts():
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
    known = concepts().get(element)
    if known is None:
        raise KeyError(f"unknown BodyParts3D element {element}")
    if expect is not None and expect not in {name for _, name in known}:
        raise ValueError(f"{element} is {known[0][1]!r}, catalog expects {expect!r}")
    return _mesh(element)


@trace.once
def _mesh(element):
    V, F = meshops.load_obj(_archive().read(f"{ZIP_DIR}/{element}.obj"))
    V, F = meshops.weld(to_model(V), F)
    V, F = meshops.drop_debris(V, F)
    F = meshops.orient_outward(V, F)
    for array in (V, F):
        array.flags.writeable = False
    return V, F


def fma_id(element, name):
    for fma, concept in concepts()[element]:
        if concept == name:
            return fma
    raise KeyError(f"{element} is not part of {name!r}")

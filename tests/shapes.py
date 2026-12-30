import functools
import importlib.util
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import model, native, rig, sources
from pipeline.paths import CACHE, ROOT

needs_source = pytest.mark.skipif(
    not all((CACHE / "sources" / s["file"]).exists() for s in sources.SOURCES.values()),
    reason="fetch the source data first",
)


def _apart_from_openusd(test):
    code = f"from {test.__module__} import {test.__name__} as test; test.__wrapped__()"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def blender_tree(V, F):
    import bpy  # noqa: F401
    from mathutils.bvhtree import BVHTree

    return BVHTree.FromPolygons(V.tolist(), F.tolist(), all_triangles=True)


def with_blender(test):

    @functools.wraps(test)
    def run():
        if importlib.util.find_spec("bpy") is None:
            pytest.skip("needs Blender")
        if "pxr" not in sys.modules:
            return test()
        _apart_from_openusd(test)

    return run


def crossings_of(T, F):
    u, w, z = np.moveaxis(np.asarray(T, float)[F], 2, 0)
    i0, j0 = np.ceil(u.min(1)).astype(np.int64), np.ceil(w.min(1)).astype(np.int64)
    ni = np.maximum(np.floor(u.max(1)).astype(np.int64) - i0 + 1, 0)
    nj = np.maximum(np.floor(w.max(1)).astype(np.int64) - j0 + 1, 0)
    e0u, e0w, e1u, e1w = u[:, 1] - u[:, 0], w[:, 1] - w[:, 0], u[:, 2] - u[:, 0], w[:, 2] - w[:, 0]
    area = e0u * e1w - e0w * e1u
    count = np.where(np.abs(area) > 1e-12, ni * nj, 0)
    face = np.repeat(np.arange(len(F)), count)
    k = np.arange(len(face)) - np.repeat(np.cumsum(count) - count, count)
    i, j = i0[face] + k % ni[face], j0[face] + k // ni[face]
    qu, qw, a = i - u[face, 0], j - w[face, 0], area[face]
    b1 = (qu * e1w[face] - qw * e1u[face]) / a
    b2 = (e0u[face] * qw - e0w[face] * qu) / a
    inside = (b1 >= -1e-9) & (b2 >= -1e-9) & (b1 + b2 <= 1 + 1e-9)
    face, i, j, b1, b2 = face[inside], i[inside], j[inside], b1[inside], b2[inside]
    depth = z[face, 0] + b1 * (z[face, 1] - z[face, 0]) + b2 * (z[face, 2] - z[face, 0])
    first = (i == i0[face]) & (j == j0[face])
    return SimpleNamespace(i=i, j=j, depth=depth, behind=area[face] > 0, face=face, first=first)


def crossings_by_hand(V, F, direction, step):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    t = np.cross(d, (1.0, 0.0, 0.0) if abs(d[0]) < 0.9 else (0.0, 1.0, 0.0))
    t /= np.linalg.norm(t)
    return crossings_of(np.asarray(V, float) @ np.stack([t / step, np.cross(d, t) / step, d], axis=1), F)


def first_hits_by_hand(found):
    ray = (found.i - found.i.min()) * (found.j.max() - found.j.min() + 1) + (found.j - found.j.min())
    order = np.lexsort((found.behind, np.round(found.depth, 7), ray))
    first = order[np.r_[True, ray[order][1:] != ray[order][:-1]]]
    return first


def only_posed_in_rust(monkeypatch):
    real = native.compiled
    monkeypatch.setattr(native, "compiled", lambda name, *how: real(name, *how) if name == "posed" else None)


def box(lo, hi):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    V = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    F = np.array(
        [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5],
         [0, 4, 7], [0, 7, 3]]
    )  # fmt: skip
    return V, F


def sphere(radius=1.0, rings=24, segments=48, center=(0.0, 0.0, 0.0)):
    V = [(0.0, radius, 0.0)]
    for r in range(1, rings):
        phi = np.pi * r / rings
        for s in range(segments):
            theta = 2 * np.pi * s / segments
            V.append((radius * np.sin(phi) * np.cos(theta), radius * np.cos(phi), radius * np.sin(phi) * np.sin(theta)))
    V.append((0.0, -radius, 0.0))
    F = []
    for s in range(segments):
        F.append((0, 1 + (s + 1) % segments, 1 + s))
    for r in range(rings - 2):
        a, b = 1 + r * segments, 1 + (r + 1) * segments
        for s in range(segments):
            n = (s + 1) % segments
            F += [(a + s, a + n, b + n), (a + s, b + n, b + s)]
    last, base = len(V) - 1, 1 + (rings - 2) * segments
    for s in range(segments):
        F.append((last, base + s, base + (s + 1) % segments))
    return np.array(V) + np.array(center), np.array(F)


def chain_skeleton(n=3, spacing=0.3):
    names = [f"j{i}" for i in range(n)]
    positions = np.array([[0.0, i * spacing, 0.0] for i in range(n)])
    axes = {name: {"flexion": np.array([1.0, 0.0, 0.0])} for name in names}
    return rig.Skeleton(names, [-1] + list(range(n - 1)), positions, axes, {"all": names}, np.arange(n), {})


def armed_skeleton(drivers=None):
    names, parents, positions, axes = ["trunk"], [-1], [[0.0, 1.0, 0.0]], {"trunk": {}}
    for side, x in (("_r", -1.0), ("_l", 1.0)):
        mirror = np.array([1.0, x * -1.0, x * -1.0])
        base = len(names)
        names += ["girdle" + side, "arm" + side, "forearm" + side]
        parents += [0, base, base + 1]
        positions += [[0.1 * x, 1.0, 0.0], [0.2 * x, 1.0, 0.0], [0.2 * x, 0.7, 0.0]]
        axes["girdle" + side] = {"upward": np.array([0.0, 0.0, -1.0]) * mirror}
        axes["arm" + side] = {
            "flexion": np.array([-1.0, 0.0, 0.0]) * mirror,
            "abduction": np.array([0.0, 0.0, -1.0]) * mirror,
        }
        axes["forearm" + side] = {}
    twin = np.array([0, 4, 5, 6, 1, 2, 3])
    return rig.Skeleton(names, parents, np.array(positions), axes, {}, twin, {"drivers": drivers or {}})


def tiny_model():
    sk = chain_skeleton()
    V, F = box((-0.05, 0.0, -0.05), (0.05, 0.9, 0.05))
    N = V / np.linalg.norm(V, axis=1, keepdims=True).clip(1e-9)
    return _muscles(sk, V, F, N, np.where(V[:, 1] > 0.5, 2, 0))


def _muscles(sk, V, F, N, joint):
    joints = np.zeros((len(V), 4), np.uint16)
    weights = np.zeros((len(V), 4), np.float32)
    joints[:, 0] = joint
    weights[:, 0] = 1.0
    cell = np.full(len(V), 128, np.uint16)
    occlusion = np.ones(len(V), np.float32)
    layer = model.Layer("muscles", V.astype(np.float32), N.astype(np.float32), model.uv_for(cell, occlusion), joints,
                        weights, F.astype(np.uint32), cell, occlusion)  # fmt: skip
    return model.Model(sk, {"muscles": layer}, [])


def tiny_clip(m, frames=5):
    q = np.tile([0.0, 0.0, 0.0, 1.0], (frames, len(m.skeleton.names), 1))
    for f in range(frames):
        half = np.radians(10.0 * f) / 2
        q[f, 1] = [np.sin(half), 0.0, 0.0, np.cos(half)]
    return {"name": "bend", "times": np.arange(frames) / 30, "rotations": q, "root_translation": np.zeros((frames, 3)),
            "loop": False}  # fmt: skip


INFO = {"name": "test-model", "version": "0.0.0", "license": "CC-BY-4.0", "copyright": "nobody",
        "attribution": "Adapted from BodyParts3D", "files": {}}  # fmt: skip


def armed_model():
    sk = armed_skeleton()
    parts = [(box((-0.35, 0.3, -0.1), (0.35, 0.6, 0.1)), sk.index("trunk"))]
    for side, x in (("_r", -0.2), ("_l", 0.2)):
        parts.append((box((x - 0.03, 0.4, -0.03), (x + 0.03, 0.7, 0.03)), sk.index("forearm" + side)))
    Vs, Fs, Js, offset = [], [], [], 0
    for (V, F), joint in parts:
        grid = np.array([[a, b, c] for a in np.linspace(0, 1, 6) for b in np.linspace(0, 1, 6) for c in (0.0, 1.0)])
        extra = np.concatenate([V.min(0) + np.roll(grid, k, axis=1) * (V.max(0) - V.min(0)) for k in range(3)])
        Vs.append(np.concatenate([V, extra]))
        Fs.append(F + offset)
        Js.append(np.full(len(Vs[-1]), joint))
        offset += len(Vs[-1])
    V = np.concatenate(Vs)
    return _muscles(sk, V, np.concatenate(Fs), V, np.concatenate(Js))

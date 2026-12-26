"""Small synthetic meshes and models for the tests."""

import functools
import importlib.util
import json
import subprocess
import sys

import numpy as np
import pytest

from pipeline import model, rig, sources, stages
from pipeline.paths import BODIES, CACHE, ROOT, dist_of

needs_source = pytest.mark.skipif(
    not all((CACHE / "sources" / s["file"]).exists() for s in sources.SOURCES.values()),
    reason="fetch the source data first",
)


def built_whole(folder):
    """Whether the files in a release's folder have the skin and the fat, which a build with `--no-cover` lacks."""
    return all(json.loads(path.read_text()).get("cover", True) for path in folder.glob("*.build.json"))


# beside a build without the skin and the fat an older cover may lie, of another model
needs_cover = pytest.mark.skipif(
    not (stages.COVERED and all(built_whole(dist_of(body)) for body in BODIES)),
    reason="of the skin and the fat, which --no-cover leaves out",
)


def with_blender(test):
    """A test without arguments that casts rays or asks for nearest points, which Blender does. OpenUSD brings other
    versions of the same libraries: where a file of the run has loaded it (`uv run pytest` on all of them) the test
    gets a process of its own. Where Blender is not installed it is skipped."""

    @functools.wraps(test)
    def run():
        if importlib.util.find_spec("bpy") is None:
            pytest.skip("needs Blender")
        if "pxr" not in sys.modules:
            return test()
        code = f"from {test.__module__} import {test.__name__} as test; test.__wrapped__()"
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)

    return run


def box(lo, hi):
    """Closed, outward-oriented box."""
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
    """Closed, outward-oriented UV sphere."""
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
    """Vertical chain of joints: root at the origin, each child `spacing` above its parent."""
    names = [f"j{i}" for i in range(n)]
    positions = np.array([[0.0, i * spacing, 0.0] for i in range(n)])
    axes = {name: {"flexion": np.array([1.0, 0.0, 0.0])} for name in names}
    return rig.Skeleton(names, [-1] + list(range(n - 1)), positions, axes, {"all": names}, np.arange(n), {})


def armed_skeleton(drivers=None):
    """A trunk joint with a girdle, an arm and a forearm on each side; the arms hang down."""
    names, parents, positions, axes = ["trunk"], [-1], [[0.0, 1.0, 0.0]], {"trunk": {}}
    for side, x in (("_r", -1.0), ("_l", 1.0)):
        mirror = np.array([1.0, x * -1.0, x * -1.0])  # rotation axes of the left side are mirrored pseudo-vectors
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
    """A column skinned to a three-joint chain, in one layer."""
    sk = chain_skeleton()
    V, F = box((-0.05, 0.0, -0.05), (0.05, 0.9, 0.05))
    joints = np.zeros((len(V), 4), np.uint16)
    weights = np.zeros((len(V), 4), np.float32)
    joints[:, 0] = np.where(V[:, 1] > 0.5, 2, 0)
    weights[:, 0] = 1.0
    N = V / np.linalg.norm(V, axis=1, keepdims=True).clip(1e-9)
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
    """armed_skeleton with a hip block on the trunk below the shoulders and a slab on each forearm."""
    sk = armed_skeleton()
    parts = [(box((-0.35, 0.3, -0.1), (0.35, 0.6, 0.1)), sk.index("trunk"))]
    for side, x in (("_r", -0.2), ("_l", 0.2)):
        parts.append((box((x - 0.03, 0.4, -0.03), (x + 0.03, 0.7, 0.03)), sk.index("forearm" + side)))
    Vs, Fs, Js, offset = [], [], [], 0
    for (V, F), joint in parts:
        # refine the boxes so that their faces carry points, not only their corners
        grid = np.array([[a, b, c] for a in np.linspace(0, 1, 6) for b in np.linspace(0, 1, 6) for c in (0.0, 1.0)])
        extra = np.concatenate([V.min(0) + np.roll(grid, k, axis=1) * (V.max(0) - V.min(0)) for k in range(3)])
        Vs.append(np.concatenate([V, extra]))
        Fs.append(F + offset)
        Js.append(np.full(len(Vs[-1]), joint))
        offset += len(Vs[-1])
    V = np.concatenate(Vs)
    joints = np.zeros((len(V), 4), np.uint16)
    joints[:, 0] = np.concatenate(Js)
    weights = np.zeros((len(V), 4), np.float32)
    weights[:, 0] = 1.0
    cell = np.full(len(V), 128, np.uint16)
    occlusion = np.ones(len(V), np.float32)
    layer = model.Layer("muscles", V.astype(np.float32), V.astype(np.float32), model.uv_for(cell, occlusion), joints,
                        weights, np.concatenate(Fs).astype(np.uint32), cell, occlusion)  # fmt: skip
    return model.Model(sk, {"muscles": layer}, [])

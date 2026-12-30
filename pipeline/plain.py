import pickle

import numpy as np
from scipy.spatial import cKDTree

from . import catalog, closed, kept, lattice, lite, meshops, model, parallel, rays, shade, skin, solvers, voxel
from .paths import BODY, BUILD, build_of

TRIANGLES = 3600
UNDER = 0.007
BENEATH = 16
FAR_SHADE = 0.06
LIGHT = 0.4


def build(log=print, body=BODY):
    stored = build_of(body) / "head.pkl"
    kept.apart("head", "plain._store", [stored], log, body, tight=True)
    return pickle.loads(stored.read_bytes())


def _store():
    made = _made(lite.Body(lattice.load()), model.build(print))
    (BUILD / "head.pkl").write_bytes(pickle.dumps(made, pickle.HIGHEST_PROTOCOL))


def _form(grid, mask):
    room = 8
    mask = np.pad(mask, ((room, 0), (room, room), (room, room)))
    grid = voxel.Grid(tuple(int(lo) - room for lo in grid.lo), mask.shape, grid.h)
    everywhere = (tuple(slice(0, n) for n in mask.shape), np.ones(mask.shape, np.float32), lite.SMOOTH_HEAD)
    V, F = closed.surface(grid, mask, [everywhere], lambda *_: None)
    every = np.ones(len(V), bool)
    V, F = closed.repaired(*closed.collapse(V, F, TRIANGLES / len(F), every))
    return closed.relaxed(V, F, closed.mirror_map(V), every[: len(V)]), F


def _diffuse(V, F, values, width):
    i, j = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2).T
    pull = 1 / np.maximum(np.sum((V[i] - V[j]) ** 2, axis=1), 1e-12)
    weight = np.maximum(np.bincount(i, minlength=len(V)), 1) / width**2
    own = np.arange(len(V))
    diagonal = weight + np.bincount(i, pull, len(V))
    rows, columns = np.concatenate([i, own]), np.concatenate([j, own])
    return solvers.sparse_solved(rows, columns, np.concatenate([-pull, diagonal]), weight[:, None] * values)


def _weights(V, F, N, mirror, m):
    skeleton = m.skeleton
    layers = list(m.layers.values())
    P = np.concatenate([la.V for la in layers]).astype(np.float64)
    J = np.concatenate([la.joints for la in layers]).astype(np.int64)
    Wt = np.concatenate([la.weights for la in layers]).astype(np.float64)
    right = np.flatnonzero(V[:, 0] <= 0)
    distance, nearest = cKDTree(P).query((V - N * UNDER)[right], k=BENEATH, workers=parallel.cores())
    share = 1 / np.maximum(distance, 1e-4) ** 2
    share /= share.sum(axis=1, keepdims=True)
    W = np.zeros((len(V), len(skeleton.names)))
    np.add.at(W, (np.repeat(right, BENEATH * 4), J[nearest].ravel()), (share[:, :, None] * Wt[nearest]).ravel())
    left = np.flatnonzero(V[:, 0] > 0)
    W[left] = W[mirror[left]][:, skeleton.mirror]
    midline = np.flatnonzero(mirror == np.arange(len(V)))
    W[midline] = (W[midline] + W[midline][:, skeleton.mirror]) / 2
    shoulder = skeleton.positions[skeleton.index("upper_arm_r")]
    both = np.column_stack((-np.abs(V[:, 0]), V[:, 1:]))
    near = np.clip((0.3 - np.linalg.norm(both - shoulder, axis=1)) / 0.1, 0, 1)
    width = 0.014 * (1 - near) + 0.032 * near
    for _ in range(2):
        W = _diffuse(V, F, W, width / np.sqrt(2))
    return W


def _made(body, m):
    head = next(s for s in catalog.load() if s.id == "head")
    V, F = _form(*body.solids["head"])
    N, mirror = meshops.vertex_normals(V, F), closed.mirror_map(V)
    midline = mirror == np.arange(len(V))
    joints, weights = skin.mirrored_influences(
        _weights(V, F, N, mirror, m), mirror, (V[:, 0] > 0) & ~midline, midline, m.skeleton
    )
    gone = {i.cell for i in m.instances if i.structure.id in catalog.of_a_face()}
    points, *_, faces = rays.joined(m)
    cells = np.concatenate([la.cell for la in m.layers.values()])
    faces = faces[~np.isin(cells[faces[:, 0]], list(gone))]
    around = meshops.triangle_tree(np.concatenate([V, points]), np.concatenate([F, faces + len(V)]))
    shown = (LIGHT + (1 - LIGHT) * shade.among(V, N, around, FAR_SHADE, 96)).astype(np.float32)
    cell = np.full(len(V), head.cell, np.uint16)
    out = model.Model(m.skeleton, instances=[model.Instance(head.id, head, head.cell, "m", len(F))])
    out.layers["head"] = model.Layer("head", V.astype(np.float32), N.astype(np.float32), model.uv_for(cell, shown),
                                     joints, weights, F.astype(np.uint32), cell, shown)  # fmt: skip
    return out

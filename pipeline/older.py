import csv
import functools
import pickle
import zipfile

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from . import bp3d, catalog, kept, meshops, parallel, sources, trace
from .paths import BODIES, BUILD, build_of

ZIP_DIR = "BodyParts3D_3.0_obj_99"
HEIGHTS = (0.76, 1.40)
BONES = {"hip_bone", "sacrum", "lumbar_vertebrae", "thoracic_vertebrae", "ribs", "costal_cartilage", "sternum",
         "scapula", "clavicle", "humerus", "femur"}  # fmt: skip
SAME_FORM_MUSCLES = {
    "external_oblique", "linea_alba", "serratus_anterior", "serratus_posterior_inferior", "erector_spinae",
    "psoas_major", "iliacus", "teres_major", "gluteus_maximus", "gluteus_medius", "rhomboids", "infraspinatus",
    "pectoralis_major_abdominal", "pectoralis_major_sternocostal", "tensor_fasciae_latae", "trapezius_middle",
    "deltoid_posterior"}  # fmt: skip
APART = {"bones": 0.018, "muscles": 0.024}
GIVE = 0.008
ROUNDS = 5
LIKE = 0.5
FAR = 0.015


@functools.cache
def names():
    with open(sources.fetch("bp3d_3_names"), encoding="utf-8") as f:
        rows = csv.reader(f, delimiter="\t")
        next(rows)
        return dict(rows)


@functools.cache
def _archive():
    return zipfile.ZipFile(sources.fetch("bp3d_3_meshes"))


def _file(fma):
    return f"{ZIP_DIR}/{fma}.obj"


def load(fma):
    V, F = meshops.load_obj(_archive().read(_file(fma)))
    V, F = meshops.drop_debris(*meshops.weld(bp3d.to_model(V), F))
    return V, meshops.orient_outward(V, F)


def _spread(V, F, apart):
    corners = V[F]
    longest = np.max(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2), axis=1)
    steps = np.maximum(np.ceil(longest / (apart / 4)).astype(int), 1)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    points, face = [], []
    for n in np.unique(steps):
        mine = np.flatnonzero(steps == n)
        i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        inside = i + j < n
        a, b = (i[inside] + 1 / 3) / n, (j[inside] + 1 / 3) / n
        share = np.stack([a, b, 1 - a - b], axis=1)
        points.append(np.einsum("kc,tcx->tkx", share, corners[mine]).reshape(-1, 3))
        face.append(np.repeat(mine, len(share)))
    points, face = np.concatenate(points), np.concatenate(face)
    first, _ = meshops.unique_rows(np.floor(points / apart).astype(np.int64))
    return points[first], normal[face[first]]


class _Surface:
    def __init__(self, V, F, apart=0.003):
        self.points, self.normals = _spread(V, F, apart)
        self.tree = cKDTree(self.points)

    def nearest(self, points):
        _, i = self.tree.query(points)
        off = np.einsum("ij,ij->i", points - self.points[i], self.normals[i])[:, None] * self.normals[i]
        return points - off, np.linalg.norm(off, axis=1), self.normals[i]


def _laid(P, surface, Q, rounds=40, trim=0.9):
    R, t = np.eye(3), Q.mean(0) - P.mean(0)
    for _ in range(rounds):
        moved = P @ R.T + t
        d, i = surface.tree.query(moved)
        e, j = cKDTree(moved).query(Q)
        a, b, off = np.concatenate([P, P[j]]), np.concatenate([surface.points[i], Q]), np.concatenate([d, e])
        near = off <= np.quantile(off, trim)
        a, b = a[near], b[near]
        U, _, Vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
        before = R, t
        R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        t = b.mean(0) - R @ a.mean(0)
        if all(map(np.array_equal, before, (R, t))):
            break
    return R, t


def _both(parts):
    files = set(_archive().namelist())
    for bone, midline, element, name in parts:
        if _file(fma := bp3d.fma_id(element, name)) in files:
            V, F = bp3d.load(element, name)
            yield bone, load(fma), meshops.symmetrize_x(V, F) if midline else (V, F)


def carry(shared):

    def matched(shared):
        bone, (V, F), (U, G) = shared
        P, N = _spread(V, F, APART["bones" if bone else "muscles"])
        trunk = (P[:, 1] > HEIGHTS[0]) & (P[:, 1] < HEIGHTS[1])
        P, N, surface = P[trunk], N[trunk], _Surface(U, G)
        if not len(P):
            return bone, None
        if not bone:
            return bone, (P, N, surface)
        R, t = _laid(_spread(V, F, 0.004)[0], surface, _spread(U, G, 0.004)[0])
        place, off, normal = surface.nearest(P @ R.T + t)
        same = (np.einsum("ij,ij->i", N @ R.T, normal) > LIKE) & (off < 0.008)
        return bone, (P[same], place[same])

    found = [(bone, points) for bone, points in parallel.tmap(matched, shared) if points]
    source, goal = (list(side) for side in zip(*(points for bone, points in found if bone)))
    muscles = [points for bone, points in found if not bone]
    warp = _plate(source, goal)
    for _ in range(ROUNDS - 1):
        found = [], []
        for P, N, surface in muscles:
            moved = warp(P)
            turned = warp(P + 0.001 * N) - moved
            place, off, normal = surface.nearest(moved)
            same = (np.einsum("ij,ij->i", turned, normal) > LIKE * np.linalg.norm(turned, axis=1)) & (off < FAR)
            found[0].append(P[same])
            found[1].append(place[same])
        warp = _plate(source + found[0], goal + found[1])
    return warp


def _plate(source, goal):
    source, goal = np.concatenate(source), np.concatenate(goal)
    shift = RBFInterpolator(source, goal - source, kernel="linear", degree=1, smoothing=GIVE)
    return lambda points: points + shift(points)


def _asked():
    structures = catalog.load()
    wanted = sorted({part.element for s in structures for part in s.parts if part.older})
    shared = [(s.id in BONES, s.side == "midline", part.element, part.name) for s in structures
              if s.id in BONES | SAME_FORM_MUSCLES for part in s.parts if not part.older]  # fmt: skip
    return wanted, shared


def _store():
    with trace.aside():
        wanted, shared = _asked()
    warp, meshes = carry(_both(shared)), {fma: load(fma) for fma in wanted}
    moved = {fma: (warp(V), F) for fma, (V, F) in meshes.items()}
    (BUILD / "older.pkl").write_bytes(pickle.dumps(moved, protocol=pickle.HIGHEST_PROTOCOL))


def made(log=lambda line: None):
    stored = build_of(BODIES[0]) / "older.pkl"
    kept.apart("older", "older._store", [stored], log, BODIES[0], given=_asked())
    return pickle.loads(stored.read_bytes())


_carried = functools.cache(made)


def carried(fma, name):
    if names().get(fma) != name:
        raise ValueError(f"{fma} is {names().get(fma)!r} in release 3.0, catalog expects {name!r}")
    return _carried()[fma]

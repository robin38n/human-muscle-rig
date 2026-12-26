"""Muscles that BodyParts3D 4.0 lacks, from release 3.0, carried onto the skeleton of 4.0.

Both releases show the same man. A bone that both have kept its shape (0.1 to 1.5 mm apart on average, laid on each
other) and lies one to two centimetres elsewhere, turned by up to nine degrees. One smooth map of space (thin plate)
through points of those bones and of the muscles both have takes 3.0 onto 4.0, and what only 3.0 has goes along.
"""

import csv
import functools
import zipfile

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from . import bp3d, catalog, kept, meshops, parallel, sources
from .paths import BODIES

ZIP_DIR = "BodyParts3D_3.0_obj_99"
HEIGHTS = (0.76, 1.40)  # metres in 3.0: the trunk, from the groin to the shoulders
BONES = {"hip_bone", "sacrum", "lumbar_vertebrae", "thoracic_vertebrae", "ribs", "costal_cartilage", "sternum",
         "scapula", "clavicle", "humerus", "femur"}  # fmt: skip
# muscles whose form is the same in both releases (0.2 to 1.5 mm apart, laid on each other); not the lower trapezius and
# the rotators, which 4.0 has anew, nor the intercostals, which 3.0 has in one mesh for both sides
MUSCLES = {"external_oblique", "linea_alba", "serratus_anterior", "serratus_posterior_inferior", "erector_spinae",
           "psoas_major", "iliacus", "teres_major", "gluteus_maximus", "gluteus_medius", "rhomboids", "infraspinatus",
           "pectoralis_major_abdominal", "pectoralis_major_sternocostal", "tensor_fasciae_latae", "trapezius_middle",
           "deltoid_posterior"}  # fmt: skip
APART = {"bones": 0.018, "muscles": 0.024}  # metres between the points taken from a surface
GIVE = 0.008  # how freely the map passes its points by
ROUNDS = 5  # fits, the muscles' points matched anew before each but the first
LIKE = 0.5  # cosine between the normals of two points that may be the same place
FAR = 0.015  # metres beyond which they are not


@functools.cache
def names():
    """{FMA ID: concept name} of what release 3.0 holds."""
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
    """Welded, outward-oriented mesh of a part of release 3.0 in model space, where 3.0 has it."""
    V, F = meshops.load_obj(_archive().read(_file(fma)))
    V, F = meshops.drop_debris(*meshops.weld(bp3d.to_model(V), F))
    return V, meshops.orient_outward(V, F)


def _spread(V, F, apart):
    """Points on a surface, one per cube of the given edge, with the normals there."""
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
    """Where on a surface the nearest place to a point is, to the spacing of its samples."""

    def __init__(self, V, F, apart=0.003):
        self.points, self.normals = _spread(V, F, apart)
        self.tree = cKDTree(self.points)

    def nearest(self, points):
        """(places, distances, normals): the place in the tangent plane of the nearest sample."""
        _, i = self.tree.query(points)
        off = np.einsum("ij,ij->i", points - self.points[i], self.normals[i])[:, None] * self.normals[i]
        return points - off, np.linalg.norm(off, axis=1), self.normals[i]


def _laid(P, surface, Q, rounds=40, trim=0.9):
    """Rotation and shift that lay the points P of one surface onto the other (`Q` its points): nearest both ways."""
    R, t = np.eye(3), Q.mean(0) - P.mean(0)
    for _ in range(rounds):
        moved = P @ R.T + t
        d, i = surface.tree.query(moved)
        e, j = cKDTree(moved).query(Q)
        a, b, off = np.concatenate([P, P[j]]), np.concatenate([surface.points[i], Q]), np.concatenate([d, e])
        near = off <= np.quantile(off, trim)
        a, b = a[near], b[near]
        U, _, Vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
        R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        t = b.mean(0) - R @ a.mean(0)
    return R, t


def _both(parts):
    """(whether a bone, mesh in 3.0, mesh in 4.0) of those of the parts (`_carried`) that 3.0 has as well."""
    files = set(_archive().namelist())
    for bone, midline, element, name in parts:
        if _file(fma := bp3d.fma_id(element, name)) in files:
            V, F = bp3d.load(element, name)
            yield bone, load(fma), meshops.symmetrize_x(V, F) if midline else (V, F)


def carry(shared):
    """The map from release 3.0 to 4.0: points (n, 3) in metres to points. `shared`: (whether a bone, mesh in 3.0, mesh
    in 4.0) of what drives it.

    A bone's points go where laying the whole bone onto its namesake takes them; a muscle's go to the nearest place of
    its namesake that faces the same way, seen from where the bones alone would take them.
    """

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


@functools.cache
def _carried():
    """{FMA ID: mesh} of all that the catalog takes from release 3.0, on the skeleton of 4.0; kept (kept.result) while
    the parts that drive the map are the same."""
    structures = catalog.load()
    wanted = sorted({part.element for s in structures for part in s.parts if part.older})
    shared = [(s.id in BONES, s.side == "midline", part.element, part.name)
              for s in structures if s.id in BONES | MUSCLES for part in s.parts if not part.older]  # fmt: skip

    def moved():
        warp, meshes = carry(_both(shared)), {fma: load(fma) for fma in wanted}
        return {fma: (warp(V), F) for fma, (V, F) in meshes.items()}

    return kept.result("older", moved, wanted, shared, body=BODIES[0])


def carried(fma, name):
    """A part of release 3.0 on the skeleton of 4.0. `name` is what the catalog believes this file holds."""
    if names().get(fma) != name:
        raise ValueError(f"{fma} is {names().get(fma)!r} in release 3.0, catalog expects {name!r}")
    return _carried()[fma]

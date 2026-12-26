"""Baked ambient occlusion per vertex, from the voxel lattice of the rest pose."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import parallel, voxel

DISTANCES = np.array([0.003, 0.006, 0.010, 0.015, 0.021, 0.028])  # sample distances along each ray (m)
RAYS = 24
START = 0.0015  # lift off the surface so a vertex does not shadow itself
OUTSIDE = 0.006  # metres out along a vertex's normal within which another structure's face in front hides it
INSIDE = 0.02  # and within which one seen from behind does: the vertex lies inside that structure
SKY = np.arange(0.012, 0.15, 0.005)  # metres along the rays that find whether a vertex sees out of the body
OPEN = 0.1  # share of those rays a vertex on the outside sees out along: not in a cavity or a cleft
NEAR = (0.004, 0.007)  # metres from another structure's outside: a border darkens in full, and not at all
NEAR_FINE = (0.0004, 0.0016)  # the same on the thin sheets and small parts of the face
SAMPLE = 0.002  # metres between the points taken on the faces on the outside
OPENED = 0.0025  # metres between the points of the lattice on which poses are compared (freed)
TOGETHER = 8_000  # points whose rays a thread follows at once: what it holds of them stays in its core's cache
CELLS = 2_000  # cells whose faces a thread takes at once, each some twenty


def _hemisphere(n):
    """Cosine-weighted directions around +z."""
    i = np.arange(n) + 0.5
    r, phi = np.sqrt(i / n), i * np.pi * (3 - np.sqrt(5))
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - r * r)], axis=1)


def density(occupied):
    """Occupancy of the half-body lattice, softened for sampling. Compute once and pass to `occlusion`."""
    return voxel.smoothed(occupied.astype(np.float32), 0.6)


def _round(n, rays):
    """`rays` directions round each of the normals `n` (n, 3), one array after the other."""
    helper = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    t = np.cross(n, helper)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    b = np.cross(n, t)
    return (d[0] * t + d[1] * b + d[2] * n for d in _hemisphere(rays))


def _together(points, normals, share):
    """What `share(points, normals)` finds of each point, so many of them at once."""
    p, n = np.array(points, np.float64), np.array(normals, np.float64)
    parts = parallel.tmap(lambda part: share(p[part], n[part]), parallel.runs(len(p), TOGETHER))
    return np.concatenate([np.zeros(0), *parts])


def _met(density, grid, start, way, steps, mirrored=False):
    """For each point which of the `steps` (metres) along its way is the first in the solid, or how many they are where
    none is. `mirrored`: the solid goes on over the midline, up to which the lattice holds it."""
    first, free = np.full(len(start), len(steps)), np.arange(len(start))
    for k, metres in enumerate(steps):
        q = start[free] + way[free] * metres
        if mirrored:
            q[:, 0] = -np.abs(q[:, 0])
        hit = ndimage.map_coordinates(density, grid.index(q).T, order=1, mode="nearest") > 0.5
        first[free[hit]], free = k, free[~hit]
    return first


def occlusion(points, normals, density, grid):
    """Fraction of sky visible from each vertex, 0 (buried) to 1 (open)."""
    blocked = np.append(1 - DISTANCES / (DISTANCES[-1] * 1.5), 0)  # near blockers count more

    def share(p, n):
        flip = p[:, 0] > 0  # the lattice holds the right half: mirror left-side vertices onto it
        p[flip, 0] *= -1
        n[flip, 0] *= -1
        start = p + n * START
        return sum(1 - blocked[_met(density, grid, start, way, DISTANCES)] for way in _round(n, RAYS)) / RAYS

    return _together(points, normals, share)


def among(points, normals, tree, far=None, rays=RAYS):
    """As `occlusion`, by rays against meshes themselves, given as their `meshops.triangle_tree`: for what is too thin
    for the lattice. `far`: metres over which what blocks a ray counts less and less, down to nothing, so that no shadow
    has an edge; without it as there. More `rays` make finer steps of shade."""
    start, blocked = (points + normals * START / 5).tolist(), np.zeros(len(points))
    reach = far or DISTANCES[-1]
    for directions in _round(normals, rays):
        met = (tree.ray_cast(o, way, reach)[3] for o, way in zip(start, directions.tolist()))
        distance = np.fromiter((np.inf if d is None else d for d in met), float, len(start))
        blocked += np.where(distance < np.inf, 1 - distance / (far or DISTANCES[-1] * 1.5), 0)
    return 1 - blocked / rays


def freed(parts, poses):
    """What the poses open: for every point of the parts [(V, N, F, joints, weights)] how much more of the sky it sees
    in the one of them that shows it best than in the rest pose, both on a lattice of OPENED metres. `poses`: the skin
    matrices of each, in which left and right move alike. A muscle that another covers at rest is dark; where a raised
    arm draws that one off it, it would show as a black hole."""
    from . import meshops, pose

    F, at = [], 0
    for V, _, faces, *_ in parts:
        F.append(faces.astype(np.int64) + at)
        at += len(V)
    F = np.concatenate(F)
    V, joints, weights = (np.concatenate([part[k] for part in parts]) for k in (0, 3, 4))
    V = V.astype(np.float64)

    def seen(P):
        right = np.flatnonzero((P[F, 0] < OPENED).any(axis=1))
        lo, hi = P.min(axis=0), P.max(axis=0)
        grid = voxel.Grid.around(lo, [0.0, *hi[1:]], OPENED)
        grid = voxel.Grid(grid.lo, (-grid.lo[0], *grid.shape[1:]), OPENED)  # the right half, up to the midline
        solid = voxel.voxelize(P, F[right], grid) | voxel.surface(P, F[right], grid)
        return occlusion(P, meshops.vertex_normals(P, F), density(solid), grid)

    rest = seen(V)
    best = np.max([seen(pose.skin(V, joints, weights, M)) for M in poses], axis=0)
    return np.split(np.maximum(best - rest, 0), np.cumsum([len(part[0]) for part in parts])[:-1])


def border_field(label, radius=2, blur=1.2):
    """Where two soft-tissue structures meet on the lattice, blurred. Compute once and pass to `borders`."""
    big = np.iinfo(label.dtype).max
    size = 2 * radius + 1
    interface = np.empty(label.shape, np.float32)

    def meets(part):
        """Some planes, taken from a block that goes as far beyond them as the filters look."""
        first = max(part.start - radius, 0)
        block = label[:, first : part.stop + radius]
        highest = ndimage.maximum_filter(block, size=size)
        lowest = ndimage.minimum_filter(np.where(block == 0, big, block), size=size)
        found = (lowest != big) & (highest != lowest)
        interface[:, part] = found[:, part.start - first :][:, : part.stop - part.start]

    parallel.tmap(meets, parallel.runs(label.shape[1], 32))
    return voxel.smoothed(interface, blur)


def borders(points, field, grid):
    """Closeness of each vertex to a border between two soft-tissue structures, 0 (far) to 1 (on it).

    Darkening these borders draws the line between neighbouring muscles even where their surfaces are flush.
    """
    p = np.array(points, np.float64)
    p[:, 0] = -np.abs(p[:, 0])
    return np.clip(ndimage.map_coordinates(field, grid.index(p).T, order=1, mode="nearest") * 1.6, 0, 1)


def _cells(lo, hi, size):
    """(box, cell) for every cell of a lattice of this size that each box [lo, hi] overlaps."""
    i0, i1 = np.floor(lo / size).astype(np.int64), np.floor(hi / size).astype(np.int64)
    span = i1 - i0 + 1
    count = span.prod(1)
    box = np.repeat(np.arange(len(lo)), count)
    k = np.arange(len(box)) - np.repeat(np.cumsum(count) - count, count)
    s = span[box]
    return box, i0[box] + np.stack([k % s[:, 0], (k // s[:, 0]) % s[:, 1], k // (s[:, 0] * s[:, 1])], axis=1)


def hidden(points, normals, code, V, F, face_code, size=0.01):
    """Whether another structure (another code) lies over each point: the first of its faces along the point's
    normal is one in front within OUTSIDE, or one seen from behind within INSIDE (the meshes overlap)."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fi, fc = _cells(np.minimum(np.minimum(A, B), C), np.maximum(np.maximum(A, B), C), size)
    end = points + normals * INSIDE
    qi, qc = _cells(np.minimum(points, end), np.maximum(points, end), size)
    lo = np.minimum(fc.min(0), qc.min(0))
    dims = np.maximum(fc.max(0), qc.max(0)) - lo + 1
    fk, qk = ((c - lo) @ np.array([dims[1] * dims[2], dims[2], 1]) for c in (fc, qc))
    order = np.argsort(fk, kind="stable")
    fk, fi = fk[order], fi[order]
    start, stop = np.searchsorted(fk, qk), np.searchsorted(fk, qk, "right")

    def met(some):
        """The points whose normal meets a face, and how far off, negative leaving it (Möller-Trumbore): of `some` of
        the cells that the normals pass."""
        count = stop[some] - start[some]
        qq = np.repeat(qi[some], count)
        ff = fi[np.repeat(start[some] - np.cumsum(count) + count, count) + np.arange(count.sum())]
        others = face_code[ff] != code[qq]
        qq, ff = qq[others], ff[others]
        d, e1, e2 = normals[qq], B[ff] - A[ff], C[ff] - A[ff]
        p = np.cross(d, e2)
        det = (e1 * p).sum(1)
        inv = 1 / np.where(np.abs(det) > 1e-14, det, np.inf)
        t = points[qq] - A[ff]
        u, r = (t * p).sum(1) * inv, np.cross(t, e1)
        w, along = (d * r).sum(1) * inv, (e2 * r).sum(1) * inv
        hit = (u >= 0) & (w >= 0) & (u + w <= 1) & (along > 0) & (along <= INSIDE)
        return qq[hit], np.where(det[hit] < 0, -along[hit], along[hit])

    found = [met(slice(0)), *parallel.tmap(met, parallel.runs(len(qi), CELLS))]
    hits, signed = (np.concatenate(part) for part in zip(*found))
    order = np.lexsort((np.abs(signed), hits))
    hits, signed = hits[order], signed[order]
    first = np.r_[True, hits[1:] != hits[:-1]][: len(hits)]
    out = np.zeros(len(points), bool)
    out[hits[first]] = (signed[first] < 0) | (signed[first] <= OUTSIDE)
    return out


def _samples(V, F, step=SAMPLE):
    """Points on the faces at most about `step` apart: (points, the face of each, its weights of the face's corners)."""
    if not len(F):
        return np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros((0, 3))
    edge = np.linalg.norm(V[F] - V[np.roll(F, 1, axis=1)], axis=2).max(1)
    rows = np.maximum(np.ceil(edge / step).astype(np.int64), 1)
    points, faces, weights = [], [], []
    for n in np.unique(rows):
        f = np.flatnonzero(rows == n)
        i, j = np.array([(i, j) for i in range(n + 1) for j in range(n + 1 - i)]).T / n
        w = np.stack([1 - i - j, i, j], axis=1)
        points.append(np.einsum("pk,fkd->fpd", w, V[F[f]]).reshape(-1, 3))
        faces.append(np.repeat(f, len(w)))
        weights.append(np.tile(w, (len(f), 1)))
    return np.concatenate(points), np.concatenate(faces), np.concatenate(weights)


def open_sky(points, normals, density, grid):
    """Share of RAYS directions around each normal along which the body's solid is not met within SKY."""

    def share(p, n):
        start = p + n * START
        return sum(_met(density, grid, start, way, SKY, mirrored=True) == len(SKY) for way in _round(n, RAYS)) / RAYS

    return _together(points, normals, share)


def outside(V, N, F, code, density, grid):
    """Vertices on the outside: no other structure lies over them (`hidden`) and they see out of the body
    (`open_sky` on the lattice's `density`). `code` names each vertex's structure."""
    out = ~hidden(V, N, code, V, F, code[F[:, 0]])
    out[out] = open_sky(V[out], N[out], density, grid) >= OPEN
    return out


def seen_lines(V, N, F, code, line, soft, density, grid, fine):
    """The border shade `line` of each vertex, kept on the outside only near another structure's outside.

    The lattice's borders reach through a structure thinner than their reach, and where a sheet's smoothed surface
    covers voxels the lattice gave to the muscle beneath: they mottled the iliotibial tract and the thoracolumbar
    fascia. A vertex on the `outside` keeps its line in full within NEAR[0] of another soft structure's outside,
    fading to none at NEAR[1]. `code` names each vertex's structure (both sides alike), `soft` the vertices that
    take a line, `fine` those of structures finer than the lattice, whose lines are as fine as they (NEAR_FINE).
    """
    out = outside(V, N, F, code, density, grid)
    faces = F[soft[F[:, 0]] & out[F].any(1)]
    thin = fine[faces[:, 0]]
    faces = np.concatenate([faces[~thin], faces[thin]])
    coarse, small = _samples(V, faces[: (~thin).sum()]), _samples(V, faces[(~thin).sum() :], NEAR_FINE[1] / 2)
    points, weights = np.concatenate([coarse[0], small[0]]), np.concatenate([coarse[2], small[2]])
    face = np.concatenate([coarse[1], small[1] + (~thin).sum()])
    keep = (weights * out[faces[face]]).sum(1) >= 0.5  # the part of a face nearer its corners on the outside
    points, owner = points[keep], code[faces[face[keep], 0]]
    order = np.argsort(owner, kind="stable")
    codes, first = np.unique(owner[order], return_index=True)
    trees = {
        c: (cKDTree(mine), mine.min(0) - NEAR[1], mine.max(0) + NEAR[1])
        for c, mine in zip(codes, np.split(points[order], first[1:]))
    }
    ask = np.flatnonzero(out & soft & (line > 0))
    distance = np.full(len(V), np.inf)

    def measure_group(c):
        q = ask[code[ask] == c]
        lo, hi = V[q].min(0), V[q].max(0)
        d = np.full(len(q), np.inf)
        for other, (tree, tlo, thi) in trees.items():
            if other != c and (hi >= tlo).all() and (lo <= thi).all():
                d = np.minimum(d, tree.query(V[q], distance_upper_bound=NEAR[1])[0])
        return q, d

    for q, d in parallel.tmap(measure_group, np.unique(code[ask])):
        distance[q] = d
    full, none = np.where(fine[:, None], NEAR_FINE, NEAR).T
    near = np.clip((none - distance) / (none - full), 0, 1)
    return np.where(out & soft, np.minimum(line, near), line)

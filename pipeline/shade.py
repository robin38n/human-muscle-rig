import ctypes

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import native, parallel, voxel

DISTANCES = np.array([0.003, 0.006, 0.010, 0.015, 0.021, 0.028])
RAYS = 24
START = 0.0015
OUTSIDE = 0.006
INSIDE = 0.02
SKY = np.arange(0.012, 0.15, 0.005)
OPEN = 0.1
NEAR = (0.004, 0.007)
NEAR_FINE = (0.0004, 0.0016)
SAMPLE = 0.002
OPENED = 0.0025
TOGETHER = 8_000
CELLS = 2_000
LABELS, SINGLES, FLAGS = (np.ctypeslib.ndpointer(k, flags="C_CONTIGUOUS") for k in (np.uint16, np.float32, bool))


def _hemisphere(n):
    i = np.arange(n) + 0.5
    r, phi = np.sqrt(i / n), i * np.pi * (3 - np.sqrt(5))
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - r * r)], axis=1)


def density(occupied):
    return voxel.smoothed(occupied.astype(np.float32), 0.6)


def _round(n, rays):
    helper = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    t = np.cross(n, helper)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    b = np.cross(n, t)
    return (d[0] * t + d[1] * b + d[2] * n for d in _hemisphere(rays))


def _together(points, normals, share):
    p, n = np.array(points, np.float64), np.array(normals, np.float64)
    parts = parallel.tmap(lambda part: share(p[part], n[part]), parallel.runs(len(p), TOGETHER))
    return np.concatenate([np.zeros(0), *parts])


def _in_c(name, *takes):
    return native.compiled("shade", name, *takes)


def _met(density, grid, start, way, steps, mirrored=False):
    size, many, real = native.WHOLE, native.WHOLES, native.REAL
    asked = SINGLES, many, many, real, size, native.REALS, native.REALS, size, native.REALS, ctypes.c_int, many
    if met := density.dtype == np.float32 and _in_c("met", *asked):
        first, held = np.empty(len(start), np.int64), (np.array(density.shape), np.array(grid.lo), grid.h)
        met(density, *held, len(start), start, way, len(steps), steps, mirrored, first)
        return first
    first, free = np.full(len(start), len(steps)), np.arange(len(start))
    for k, metres in enumerate(steps):
        q = start[free] + way[free] * metres
        if mirrored:
            q[:, 0] = -np.abs(q[:, 0])
        hit = ndimage.map_coordinates(density, grid.index(q).T, order=1, mode="nearest") > 0.5
        first[free[hit]], free = k, free[~hit]
    return first


def occlusion(points, normals, density, grid):
    blocked = np.append(1 - DISTANCES / (DISTANCES[-1] * 1.5), 0)

    def share(p, n):
        flip = p[:, 0] > 0
        p[flip, 0] *= -1
        n[flip, 0] *= -1
        start = p + n * START
        return sum(1 - blocked[_met(density, grid, start, way, DISTANCES)] for way in _round(n, RAYS)) / RAYS

    return _together(points, normals, share)


def among(points, normals, tree, far=None, rays=RAYS):
    start, blocked = (points + normals * START / 5).tolist(), np.zeros(len(points))
    reach = far or DISTANCES[-1]
    for directions in _round(normals, rays):
        met = (tree.ray_cast(o, way, reach)[3] for o, way in zip(start, directions.tolist()))
        distance = np.fromiter((np.inf if d is None else d for d in met), float, len(start))
        blocked += np.where(distance < np.inf, 1 - distance / (far or DISTANCES[-1] * 1.5), 0)
    return 1 - blocked / rays


def freed(parts, poses):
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
        grid = voxel.Grid(grid.lo, (-grid.lo[0], *grid.shape[1:]), OPENED)
        solid = voxel.voxelize(P, F[right], grid) | voxel.surface(P, F[right], grid)
        return occlusion(P, meshops.vertex_normals(P, F), density(solid), grid)

    rest = seen(V)
    best = np.max([seen(pose.skin(V, joints, weights, M)) for M in poses], axis=0)
    return np.split(np.maximum(best - rest, 0), np.cumsum([len(part[0]) for part in parts])[:-1])


def border_field(label, radius=2, blur=1.2):
    big = np.iinfo(label.dtype).max
    size = 2 * radius + 1
    interface = np.empty(label.shape, np.float32)
    meets_in_c = _in_c("meets", LABELS, native.WHOLES, native.WHOLE, native.WHOLE, SINGLES)
    if meets_in_c and label.dtype == np.uint16 and radius == 2:
        shape = np.array(label.shape)
        parallel.tmap(lambda part: meets_in_c(label, shape, part.start, part.stop, interface),
                      parallel.runs(len(label), 32))  # fmt: skip
        return voxel.smoothed(interface, blur)

    def meets(part):
        first = max(part.start - radius, 0)
        block = label[:, first : part.stop + radius]
        highest = ndimage.maximum_filter(block, size=size)
        lowest = ndimage.minimum_filter(np.where(block == 0, big, block), size=size)
        found = (lowest != big) & (highest != lowest)
        interface[:, part] = found[:, part.start - first :][:, : part.stop - part.start]

    parallel.tmap(meets, parallel.runs(label.shape[1], 32))
    return voxel.smoothed(interface, blur)


def borders(points, field, grid):
    p = np.array(points, np.float64)
    p[:, 0] = -np.abs(p[:, 0])
    return np.clip(ndimage.map_coordinates(field, grid.index(p).T, order=1, mode="nearest") * 1.6, 0, 1)


def _cells(lo, hi, size):
    i0, i1 = np.floor(lo / size).astype(np.int64), np.floor(hi / size).astype(np.int64)
    span = i1 - i0 + 1
    count = span.prod(1)
    box = np.repeat(np.arange(len(lo)), count)
    k = np.arange(len(box)) - np.repeat(np.cumsum(count) - count, count)
    s = span[box]
    return box, i0[box] + np.stack([k % s[:, 0], (k // s[:, 0]) % s[:, 1], k // (s[:, 0] * s[:, 1])], axis=1)


def hidden(points, normals, code, V, F, face_code, size=0.01):
    whole, wholes, real, reals = native.WHOLE, native.WHOLES, native.REAL, native.REALS
    asked = whole, reals, reals, wholes, whole, reals, wholes, real, real, real, FLAGS
    if hidden_in_c := _in_c("hidden", *asked):
        out = np.empty(len(points), bool)
        code, face_code = (np.ascontiguousarray(c, np.int64) for c in (code, face_code))
        faces = len(F), np.ascontiguousarray(V[F], np.float64), face_code
        hidden_in_c(len(points), points, normals, code, *faces, size, INSIDE, OUTSIDE, out)
        return out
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

    def share(p, n):
        start = p + n * START
        return sum(_met(density, grid, start, way, SKY, mirrored=True) == len(SKY) for way in _round(n, RAYS)) / RAYS

    return _together(points, normals, share)


def outside(V, N, F, code, density, grid):
    out = ~hidden(V, N, code, V, F, code[F[:, 0]])
    out[out] = open_sky(V[out], N[out], density, grid) >= OPEN
    return out


def seen_lines(V, N, F, code, line, soft, density, grid, fine):
    out = outside(V, N, F, code, density, grid)
    faces = F[soft[F[:, 0]] & out[F].any(1)]
    thin = fine[faces[:, 0]]
    faces = np.concatenate([faces[~thin], faces[thin]])
    coarse, small = _samples(V, faces[: (~thin).sum()]), _samples(V, faces[(~thin).sum() :], NEAR_FINE[1] / 2)
    points, weights = np.concatenate([coarse[0], small[0]]), np.concatenate([coarse[2], small[2]])
    face = np.concatenate([coarse[1], small[1] + (~thin).sum()])
    keep = (weights * out[faces[face]]).sum(1) >= 0.5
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

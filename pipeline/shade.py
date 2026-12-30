import numpy as np
from scipy import ndimage

from . import native, parallel, voxel
from .tree import Surface, Tree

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


def _met(density, grid, start, way, steps, mirrored=False):
    first = np.empty(len(start), np.int64)
    met = native.compiled("shade", "met")
    met(density, density.shape, grid.lo, grid.h, start, way, steps, mirrored, first)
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


def _cast(surface, start, ways, reach):
    if isinstance(surface, Surface):
        return surface.struck(start, ways, reach)
    met = (surface.ray_cast(o, way, reach)[3] for o, way in zip(start.tolist(), ways.tolist()))
    return np.fromiter((np.inf if d is None else d for d in met), float, len(start))


def among(points, normals, surface, far=None, rays=RAYS):
    start, blocked = points + normals * START / 5, np.zeros(len(points))
    for ways in _round(normals, rays):
        distance = _cast(surface, start, ways, far or DISTANCES[-1])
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


def border_field(label, blur=1.2):
    interface = np.empty(label.shape, np.float32)
    meets = native.compiled("shade", "meets")
    parallel.tmap(lambda part: meets(label, label.shape, part.start, interface[part]), parallel.runs(len(label), 32))
    return voxel.smoothed(interface, blur)


def borders(points, field, grid):
    p = np.array(points, np.float64)
    p[:, 0] = -np.abs(p[:, 0])
    return np.clip(ndimage.map_coordinates(field, grid.index(p).T, order=1, mode="nearest") * 1.6, 0, 1)


def hidden(points, normals, code, V, F, face_code, size=0.01):
    out = np.empty(len(points), bool)
    code, face_code = (np.ascontiguousarray(c, np.int64) for c in (code, face_code))
    faces = np.ascontiguousarray(V[F], np.float64), face_code
    native.compiled("shade", "hidden")(points, normals, code, *faces, size, INSIDE, OUTSIDE, out)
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
        c: (Tree(mine), mine.min(0) - NEAR[1], mine.max(0) + NEAR[1])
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
                d = np.minimum(d, tree.query(V[q], reach=NEAR[1])[0])
        return q, d

    for q, d in parallel.tmap(measure_group, np.unique(code[ask])):
        distance[q] = d
    full, none = np.where(fine[:, None], NEAR_FINE, NEAR).T
    near = np.clip((none - distance) / (none - full), 0, 1)
    return np.where(out & soft, np.minimum(line, near), line)

import numpy as np

from . import catalog, curves, graph, meshops, solvers, tree, voxel
from .evened import blurred
from .lattice import H, load_meshes

LAYER = 0.003
BESIDE = 0.008
CLOSE = 0.0002
BRIDGE, ARCH = 4, 8
HIDDEN = 2
ROOM, REST = 0.03, 0.018
BROAD, ALONG, ASIDE, MIDDLE = 0.02, 0.032, 0.04, 0.05
SHOWN, BENEATH, UNDER, OVER = 0.003, 0.02, 0.008, 0.020


def extent(body, *ids):
    boxes = voxel.boxes(body.label, max(body.index.values(), default=0))
    found = (boxes[body.index[i] - 1] for i in ids if i in body.index)
    ends = np.array([[(side.start, side.stop) for side in box] for box in found if box])
    return ends[:, :, 0].min(axis=0), ends[:, :, 1].max(axis=0)


def window(body, ids, margin):
    lo, hi = extent(body, *ids)
    pad = int(round(margin / H))
    return np.maximum(lo - pad, 0), np.minimum(hi + pad, body.label.shape)


def _within(mask, reach):
    return voxel.distance(mask, reach + 1) <= reach


def sealed(occ):
    room = np.pad(occ, 2)
    return voxel.filled(voxel.closed(room, voxel.ball(1)), levels=False)[2:-2, 2:-2, 2:-2] | occ


def _closed(mask, reach):
    pad = int(reach) + 2
    room = np.pad(mask, ((pad, 0), (pad, pad), (pad, pad)))
    return ~_within(~_within(room, reach), reach)[pad:, pad:-pad, pad:-pad]


def bridged(occ):
    middle = len(occ) // 2
    slab = slice(max(middle - 2 * ARCH, 0), middle + 2 * ARCH)
    closed = np.zeros_like(occ)
    closed[slab] = _closed(occ[slab], ARCH)
    closed[: middle - BRIDGE], closed[middle + BRIDGE :] = False, False
    return occ | closed


def flush(body, s):
    round_, reach = (s.flush[k] / 1000 / H for k in ("round", "reach"))
    near = body.window(*window(body, (s.id,), (max(round_, reach) + 2) * H))
    own, others = near.mask(s.id), near.mask(*s.flush["with"])
    between = _within(own, reach) & _within(others, reach)
    filled = _closed(own | others, round_) & between
    near.claim(s.id, voxel.opened(own | filled & (near.label == 0), voxel.ball(1.5)))


def lapped(own, over, reach):
    hidden = ~_within(~(own | over), HIDDEN)
    return own | over & hidden & _within(own, reach)


def tucked(V, over, by):
    middle = V[:, 0] == 0
    hidden = middle & (V[:, 1] < over[over[:, 0] == 0, 1].max())
    if not hidden.any() or hidden.all():
        raise ValueError("a part tucks its edge under one that covers none of it in the middle")
    return np.where(np.outer(hidden, [True, False, False]), -by, V)


def meshes():
    out = load_meshes()
    for s in (s for s in catalog.load() if s.stands_out):
        out = standing_out(out, s)
    return out


def standing_out(meshes, s):
    ((_, V, F),) = meshes[s.id]
    N, area = meshops.vertex_normals(V, F), np.bincount(F.ravel(), np.repeat(meshops.face_areas(V, F), 3), len(V))
    outer = np.einsum("ij,ij->i", N, (V - [0, 0, MIDDLE]) * [1, 0, 1]) > 0
    rim = tree.Tree(V[F[outer[F].any(axis=1) & ~outer[F].all(axis=1)]].mean(axis=1))
    cover = tree.Surface(*meshops.merge([part[1:] for sid in s.stands_out["with"] for part in meshes[sid]]))
    outside = F[outer[F].all(axis=1)]
    shown, face = meshops.surface_points(V, outside, SHOWN)
    way = tree.Surface(V, outside).normals(face)
    way /= np.linalg.norm(way, axis=1)[:, None]
    bare = tree.Tree(shown[~np.isfinite(cover.struck(shown, way, BENEATH))])
    front, N, area = V[outer], N[outer], area[outer]
    around = tree.Tree(front)

    def moved(points, along):
        away, near = around.query(points, k=64)
        way = np.einsum("nk,nkj->nj", np.exp(-((away / BROAD) ** 2) / 2) * area[near], N[near])
        at = front[near[:, 0]]
        free = _eased(1000 * rim.query(at)[0] / s.stands_out["fades"]) * _eased(np.abs(at[:, 0]) / ASIDE)
        hidden = _eased(bare.query(at)[0] / (OVER if along else UNDER))
        much = s.stands_out["mm"] * free * (1 - hidden)
        much = much * _eased((ALONG - away[:, 0]) / BROAD) if along else much - s.stands_out["beneath"] * hidden
        return points + (much / 1000 / np.linalg.norm(way, axis=1))[:, None] * way

    goes = {s.id: False} | dict.fromkeys(s.stands_out["with"], True)
    return {
        sid: [(key, moved(V, goes[sid]) if sid in goes else V, F) for key, V, F in parts]
        for sid, parts in meshes.items()
    }


def _eased(share):
    share = np.clip(share, 0, 1)
    return share * share * (3 - 2 * share)


def _level(heights, known, sigma):
    share, total = (blurred(a, sigma, 6) for a in (known, np.where(known, heights, 0)))
    return total / np.maximum(share, 1e-9)


def hemmed(body, s):
    line = np.array(s.hem["line"]) / 1000
    near = body.window(*window(body, (s.id,), ROOM))
    x, y = near.grid.centers(0), near.grid.centers(1)
    own, cover = near.mask(s.id), near.mask(*s.hem["beneath"])
    under = (near.label > 0) & ~own & ~cover
    top = curves.monotone(*line[np.argsort(line[:, 0])].T)(np.clip(x, line[:, 0].min(), line[:, 0].max()))
    rim = np.where(own.any(axis=(1, 2)), y[-1 - np.argmax(own.any(axis=2)[:, ::-1], axis=1)], np.inf)
    along = (x > line[:, 0].min()) & (x < line[:, 0].max())
    above = y - rim[:, None]
    within = along[:, None] & (y < top[:, None]) & (above > -REST / 2)
    has, bears = own.any(axis=2), under.any(axis=2)
    thick = round(s.hem["mm"] / 1000 / H)
    goes_on = _level(np.argmax(own, axis=2), has, 5)
    lowest = voxel.lowest(np.where(bears, np.argmax(under, axis=2), own.shape[2]).astype(float), 5)
    rests = _level(lowest, bears, 2) - thick
    share = np.clip(above / REST, 0, 1)
    share = share * share * (3 - 2 * share)
    room = np.where(cover.any(axis=2), own.shape[2] - np.argmax(cover[:, :, ::-1], axis=2), 0)
    start = np.round(np.maximum((1 - share) * goes_on + share * rests, room))[:, :, None]
    k = np.arange(own.shape[2])
    near.claim(s.id, within[:, :, None] & (k >= start) & (k < start + thick), s.hem["over"])


def cling(body, s):
    reach = s.clings["mm"] / 1000 / H
    near = body.window(*window(body, (s.id,), (reach + 2) * H))
    own = near.mask(s.id)
    bone = near.mask(s.clings["to"])
    over = s.clings.get("over", ())
    layer = ((near.label == 0) | near.mask(*over)) & near.inside & _within(bone, LAYER / H)
    if s.clings.get("behind"):
        first = np.where(bone.any(axis=2), np.argmax(bone, axis=2), 0)
        layer &= np.arange(bone.shape[2]) < voxel.highest(first.astype(float), 5)[:, :, None] + 2
    spread = own
    for _ in range(round(1.5 * reach)):
        spread = spread | voxel.grown(spread) & layer
    near.claim(s.id, spread, over)


def laid(V, F, under, heights):
    low, high = (h / 1000 for h in heights)
    out, some = V.copy(), np.flatnonzero(V[:, 1] < high)
    points = np.concatenate([meshops.surface_points(*mesh, 0.001)[0] for mesh in under])
    away, near = tree.Tree(points).query(V[some])
    first, beside = tree.Tree(V[some]).within(V[some], BESIDE)
    gap = away.copy()
    np.minimum.at(gap, np.repeat(np.arange(len(some)), np.diff(first)), away[beside])
    share = np.clip((high - V[some, 1]) / (high - low), 0, 1)
    share = share * share * (3 - 2 * share) * np.maximum(gap - CLOSE, 0) / np.maximum(away, 1e-9)
    out[some] += share[:, None] * (points[near] - V[some])
    return out, F


def _folds(V, F, edges, faces):
    a, b, c = V[F].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-18)
    middle, (one, other) = (a + b + c) / 3, faces.T
    alike = np.einsum("ij,ij->i", normals[one], normals[other])
    inward = np.einsum("ij,ij->i", middle[other] - middle[one], normals[one] - normals[other])
    return edges[(inward > 0) & (alike < np.cos(np.radians(35)))]


def unfolded(V, F, fixed, volume, reach, fair):
    edges, faces = meshops.adjacent(F)
    folds = _folds(V, F, edges, faces)
    if not len(folds):
        return V
    if fixed.all():
        if abs(meshops.volume(V, F) - volume) > 1e-8 * volume:
            raise ValueError("the folded muscle cannot keep the volume of its source")
        return V
    distance = tree.Tree(V[folds].reshape(-1, 3)).query(V)[0]
    weight = fair * np.exp(-0.5 * (distance / reach) ** 2)
    mean = meshops.neighbour_mean(edges, len(V))
    free, number = ~fixed, np.cumsum(~fixed) - 1
    i, j = np.flatnonzero(free), free[mean.to]
    rows = graph.Rows.listed(
        np.r_[i, mean.row()[j]],
        np.r_[number[i], number[mean.to[j]]],
        np.r_[np.ones(len(i)), -mean.value[j]],
        len(V),
        len(i),
    )

    def give(right):
        return solvers.normal_solved(rows, weight, np.ones(len(i)), right)

    P = V.copy()
    P[free] -= give(rows.T @ (weight[:, None] * (V - mean @ V)))
    for _ in range(6):
        need = volume - meshops.volume(P, F)
        if abs(need) <= 1e-10 * volume:
            break
        a, b, c = P[F].transpose(1, 0, 2)
        out = np.cross(b - a, c - a) / 6
        gradient = np.zeros_like(P)
        for corners in F.T:
            np.add.at(gradient, corners, out)
        turn = give(gradient[free])
        gain = np.sum(turn * gradient[free])
        if not gain > 0:
            break
        P[free] += turn * (need / gain)
    if not abs(meshops.volume(P, F) - volume) <= 1e-8 * volume:
        raise ValueError("the folded muscle cannot keep the volume of its source")
    return P

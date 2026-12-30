import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import meshops, voxel
from .lattice import H, bounds

LAYER = 0.003
BESIDE = 0.008
CLOSE = 0.0002
BRIDGE, ARCH = 4, 8


def window(body, ids, margin):
    lo, hi = bounds(body.mask(*ids))
    pad = int(round(margin / H))
    return np.maximum(lo - pad, 0), np.minimum(hi + pad, body.label.shape)


def _within(mask, reach):
    return voxel.distance(mask, reach + 1) <= reach


def sealed(occ):
    room = np.pad(occ, 2)
    return voxel.filled(ndimage.binary_closing(room, voxel.ball(1)), levels=False)[2:-2, 2:-2, 2:-2] | occ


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


def cling(body, s):
    reach = s.clings["mm"] / 1000 / H
    near = body.window(*window(body, (s.id,), (reach + 2) * H))
    own = near.mask(s.id)
    bone = near.mask(s.clings["to"])
    over = s.clings.get("over", ())
    layer = ((near.label == 0) | near.mask(*over)) & near.inside & _within(bone, LAYER / H)
    if s.clings.get("behind"):
        first = np.where(bone.any(axis=2), np.argmax(bone, axis=2), 0)
        layer &= np.arange(bone.shape[2]) < ndimage.maximum_filter(first, 5)[:, :, None] + 2
    near.claim(s.id, ndimage.binary_dilation(own, iterations=round(1.5 * reach), mask=own | layer), over)


def laid(V, F, under, heights):
    low, high = (h / 1000 for h in heights)
    out, some = V.copy(), np.flatnonzero(V[:, 1] < high)
    points = np.concatenate([meshops.surface_points(*mesh, 0.001)[0] for mesh in under])
    away, near = cKDTree(points).query(V[some])
    spots = cKDTree(V[some])
    pairs = spots.sparse_distance_matrix(spots, BESIDE, output_type="coo_matrix")
    gap = away.copy()
    np.minimum.at(gap, pairs.row, away[pairs.col])
    share = np.clip((high - V[some, 1]) / (high - low), 0, 1)
    share = share * share * (3 - 2 * share) * np.maximum(gap - CLOSE, 0) / np.maximum(away, 1e-9)
    out[some] += share[:, None] * (points[near] - V[some])
    return out, F

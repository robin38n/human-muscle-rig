import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from . import meshops, voxel
from .lattice import H, bounds

LAYER = 0.003
BESIDE = 0.008
CLOSE = 0.0002
BRIDGE, ARCH = 4, 8
HIDDEN = 2
ROOM, REST = 0.03, 0.018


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


def lapped(own, over, reach):
    hidden = ~_within(~(own | over), HIDDEN)
    return own | over & hidden & _within(own, reach)


def tucked(V, over, by):
    middle = V[:, 0] == 0
    hidden = middle & (V[:, 1] < over[over[:, 0] == 0, 1].max())
    if not hidden.any() or hidden.all():
        raise ValueError("a part tucks its edge under one that covers none of it in the middle")
    return np.where(np.outer(hidden, [True, False, False]), -by, V)


def _level(heights, known, sigma):
    share, total = (
        ndimage.gaussian_filter(a.astype(np.float32), sigma, mode="nearest", truncate=6)
        for a in (known, np.where(known, heights, 0))
    )
    return total / np.maximum(share, 1e-9)


def hemmed(body, s):
    line = np.array(s.hem["line"]) / 1000
    near = body.window(*window(body, (s.id,), ROOM))
    x, y = near.grid.centers(0), near.grid.centers(1)
    own, cover = near.mask(s.id), near.mask(*s.hem["beneath"])
    under = (near.label > 0) & ~own & ~cover
    top = PchipInterpolator(*line[np.argsort(line[:, 0])].T)(np.clip(x, line[:, 0].min(), line[:, 0].max()))
    rim = np.where(own.any(axis=(1, 2)), y[-1 - np.argmax(own.any(axis=2)[:, ::-1], axis=1)], np.inf)
    along = (x > line[:, 0].min()) & (x < line[:, 0].max())
    above = y - rim[:, None]
    within = along[:, None] & (y < top[:, None]) & (above > -REST / 2)
    has, bears = own.any(axis=2), under.any(axis=2)
    thick = round(s.hem["mm"] / 1000 / H)
    goes_on = _level(np.argmax(own, axis=2), has, 5)
    rests = _level(ndimage.minimum_filter(np.where(bears, np.argmax(under, axis=2), own.shape[2]), 5), bears, 2) - thick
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

import numpy as np
import scipy
from scipy import ndimage
from scipy.spatial import ConvexHull

from . import voxel
from .lattice import H

RAW = ("external_oblique",)
REGIONS = {
    "trunk": (("hip_bone", "ribs", "scapula", "humerus"), 0.05),
    "head": (("skull", "mandible"), 0.04),
    "knee": (("patella",), 0.08),
}

ORDER = (
    ("head", "head"),
    ("rectus_abdominis", "trunk"),
    ("thoracolumbar_fascia", "trunk"),
    ("patellar_ligament", "knee"),
)


def _extent(mask, axis):
    other = tuple(a for a in range(3) if a != axis)
    hit = np.flatnonzero(mask.any(axis=other))
    return hit[0], hit[-1]


def _distance(mask, reach):
    return voxel.distance(mask, reach / H + 1) * H


def edges(body, rectus):
    y = body.grid.centers(1)
    row = np.round(body.grid.index(rectus)[:, 1]).astype(int)
    reach = np.zeros(len(y))
    np.maximum.at(reach, row, -rectus[:, 0])
    rows = np.flatnonzero(reach)
    belly = np.interp(np.arange(len(y)), rows, ndimage.gaussian_filter1d(reach[rows], 3, mode="nearest"))
    crest, angle = _top(body, "hip_bone"), _bottom(body, "scapula")
    back = np.interp(y, [crest + 0.02, angle - 0.02, angle + 0.01], [0.072, 0.022, 0.0])
    return {"rectus_abdominis": np.maximum(belly, 0.030), "thoracolumbar_fascia": back}


def _top(body, sid):
    return body.grid.centers(1)[_extent(body.mask(sid), 1)[1]]


def _bottom(body, sid):
    return body.grid.centers(1)[_extent(body.mask(sid), 1)[0]]


def rectus_abdominis(body, s):
    outline = body.coords(0) > -body.edge[s.id].reshape(1, -1, 1)
    sheet = (body.raw["external_oblique"] | body.mask("external_oblique")) & outline
    sheet = _largest(sheet, keep=0.5)
    k = np.arange(sheet.shape[2])
    front = np.where(sheet.any(axis=2), len(k) - 1 - np.argmax(sheet[:, :, ::-1], axis=2), 0)[:, :, None]
    behind = (k > front - body.raw[s.id].sum(axis=2, keepdims=True)) & (k <= front)
    return body.claim(s.id, _largest(sheet | behind, keep=0.5), over=("external_oblique",))


def _largest(region, keep=0.05):
    labels, n = voxel.labelled(region)
    if n < 2:
        return region
    size = np.bincount(labels.ravel())[1:]
    return np.isin(labels, 1 + np.flatnonzero(size >= keep * size.max()))


def _taut(back):
    whole = np.concatenate([back, back[::-1]])
    whole = ndimage.grey_closing(whole, 2 * round(FURROW / H) + 1, mode="nearest")
    level = ndimage.grey_opening(whole, 2 * round(LEVEL / H) + 1, mode="nearest")
    whole = level + np.minimum(whole - level, PROUD / H)
    return ndimage.gaussian_filter(whole, EVEN / H, mode="nearest")[: len(back)]


def _hindmost(mask, none):
    return np.where(mask.any(axis=2), -np.argmax(mask, axis=2), -none).astype(float)


def thoracolumbar_fascia(body, s):
    crest, low = _top(body, "hip_bone"), _bottom(body, "sacrum") + 0.035
    y = body.grid.centers(1)
    border = scipy.interpolate.PchipInterpolator([low, *(crest + np.array(HEIGHTS))], WIDTHS)(
        np.clip(y, low, crest + HEIGHTS[-1])
    )
    border = np.where(y > crest + HEIGHTS[-1], np.maximum(border, body.edge[s.id]), border)
    within = (body.coords(0) > -border.reshape(1, -1, 1))[:, :, 0] & (y > low)
    upper = (
        body.raw[s.id]
        & within[:, :, None]
        & (body.coords(0) > -body.edge[s.id].reshape(1, -1, 1))
        & (body.coords(1) > crest - 0.045)
    )
    lies = upper.any(axis=2) | (within & (y < crest))
    lo, hi = (np.array(ends) for ends in zip(*(_extent(lies[:, :, None], axis) for axis in range(2))))
    lo, hi = np.maximum(lo - ROOM, 0), np.minimum(hi + 1 + ROOM, lies.shape)
    block = tuple(slice(a, b) for a, b in zip(lo, hi))
    upper, within, y = upper[block], within[block], y[block[1]]
    body = body.window([*lo, 0], [*hi, body.label.shape[2]])
    deep = body.label.shape[2]
    upper |= ndimage.binary_closing(np.concatenate([upper, upper[::-1]]), voxel.ball(3))[: len(upper)]
    own = _hindmost(upper, deep)
    new = _taut(np.maximum(_hindmost(body.label > 0, deep), own))
    new = np.maximum(
        new, ndimage.gaussian_filter(ndimage.maximum_filter(_hindmost(body.part > 0, deep), 5) + SKIN / H, 1)
    )
    share = np.clip((crest + BLEND[1] - y) / (BLEND[1] - BLEND[0]), 0, 1)
    share = share * share * (3 - 2 * share)
    k = np.arange(deep)
    back = np.round(-np.where(own > -deep, share * new + (1 - share) * own, new))[:, :, None]
    lower = (
        (within & (y < crest + BLEND[1]))[:, :, None]
        & (share[:, None] > 0)
        & (k >= back)
        & (k < back + round(THICK / H))
    )
    muscles = body.mask(*BACK)
    past = muscles & lower.any(axis=2, keepdims=True) & (k < back)
    body.label[past], body.dist[past] = 0, np.inf
    sheet = _largest(lower | (upper & (k >= np.where(share[:, None] > 0, back, 0))))
    behind = np.logical_or.accumulate(sheet[:, :, ::-1], axis=2)[:, :, ::-1]
    return body.claim(s.id, sheet | (behind & body.mask(*BACK)), over=BACK)


HEIGHTS = -0.080, -0.045, -0.010, 0.020
WIDTHS = 0.012, 0.040, 0.062, 0.072, 0.072
BLEND = -0.010, 0.025
FURROW, LEVEL, PROUD, EVEN = 0.025, 0.045, 0.002, 0.004
THICK, SKIN = 0.004, 0.003
ROOM = 24
BACK = (
    "erector_spinae",
    "deep_spinal_muscles",
    "serratus_posterior_inferior",
    "serratus_anterior",
    "external_oblique",
    "internal_oblique",
    "quadratus_lumborum",
    "intercostals",
)


def _connected(region, seed):
    labels, _ = voxel.labelled(region)
    hit = np.bincount(labels[seed & region])
    hit[0] = 0
    return labels == hit.argmax()


def _shell(body, s, region):
    body.number(s.id)
    body.solid[s.id] = (body.grid, region)
    return region


def _convex(body, mask):
    points = body.grid.world(np.argwhere(mask & ~ndimage.binary_erosion(mask)))
    hull = ConvexHull(np.concatenate([points, points * [-1.0, 1.0, 1.0]]))
    x, y, z = body.coords(0)[:, :, 0], body.coords(1)[:, :, 0], body.grid.centers(2)
    low, high = np.full(mask.shape[:2], -np.inf), np.full(mask.shape[:2], np.inf)
    for a, b, c, d in hull.equations:
        d -= 1e-3 * H
        if abs(c) < 1e-9:
            high[a * x + b * y + d > 0] = -np.inf
        elif c > 0:
            np.minimum(high, -(a * x + b * y + d) / c, out=high)
        else:
            np.maximum(low, -(a * x + b * y + d) / c, out=low)
    return (z >= low[:, :, None]) & (z <= high[:, :, None])


def _chin_line(body):
    jaw, skull = body.bone("mandible"), body.bone("skull")
    front = body.grid.centers(2)[_extent(jaw, 2)[1]]
    chin = (body.grid.centers(1)[_extent(jaw, 1)[0]] - 0.004, front - 0.035)
    nape = (body.grid.centers(1)[_extent(body.bone("skull", "occipital"), 1)[0]] + 0.010,
            body.grid.centers(2)[_extent(skull, 2)[0]] + 0.030)  # fmt: skip
    return chin, nape


def above_chin(body):
    jaw = body.bone("mandible")
    y, z = body.coords(1), body.coords(2)
    front = body.grid.centers(2)[_extent(jaw, 2)[1]]
    chin, nape = _chin_line(body)
    above = y > chin[0] + (nape[0] - chin[0]) * (z - chin[1]) / (nape[1] - chin[1])
    mouth = body.grid.centers(1)[_extent(jaw & (z > front - 0.010), 1)[1]]
    return above, (z > front - 0.045) & (y > mouth)


def head(body, s):
    jaw, skull = body.bone("mandible"), body.bone("skull")
    above, face = above_chin(body)
    bones = _distance(_convex(body, skull | jaw), 0.006) <= 0.006
    skin = _connected(body.inside & above, skull)
    solid = _convex(body, (skin & ~face) | (bones & above)) & above
    muscles = (body.label > 0) & (body.part == 0) & above
    region = (voxel.sdf(solid, H, 0.010 / H) < 0) | (solid & (_distance(muscles, 0.006) < 0.006))
    return _shell(body, s, region)


def patellar_ligament(body, s):
    j0, j1 = _extent(body.mask("patella"), 1)
    low, high = body.grid.centers(1)[[j0, j1]]
    below = body.coords(1) < low + 0.3 * (high - low)
    return body.claim(s.id, body.mask("rectus_femoris") & below, over=("rectus_femoris",))

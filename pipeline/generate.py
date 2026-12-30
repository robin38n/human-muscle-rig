import numpy as np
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
    labels, n = ndimage.label(region)
    if n < 2:
        return region
    size = np.bincount(labels.ravel())[1:]
    return np.isin(labels, 1 + np.flatnonzero(size >= keep * size.max()))


RISE_FROM_BLADE_ANGLE_TO_MIDLINE = (-0.028, 0.005, 0.025, 0.055), (0, 1, 1, 0)
THICK_AT_MUSCLE_AND_EDGE = 0.006, 0.0035
OVERLAP_WITH_MUSCLE = 0.006
OFF_WHAT_IS_BENEATH = 0.0025
COVER = ("trapezius_upper", "trapezius_middle", "trapezius_lower")


def rise(x, blade_angle, rise_mm):
    places, shares = RISE_FROM_BLADE_ANGLE_TO_MIDLINE
    return np.interp(x, blade_angle + np.array(places), shares) * rise_mm / 1000


def raised_edge(body, s):
    x, y, blade = body.grid.centers(0), body.grid.centers(1), body.mask("scapula")
    low = _extent(blade, 1)[0]
    angle = x[_extent(blade[:, low : low + round(0.006 / H)], 0)[0]]
    near = np.abs(y - y[low]) < 0.08
    own = body.mask(s.id)

    def first(mask):
        return np.where(mask.any(axis=2), mask.argmax(axis=2), mask.shape[2])

    beneath = first((body.label > 0) & ~own & ~body.mask(*COVER))
    outermost = (first(own) < beneath) & near
    across = np.flatnonzero(outermost.any(axis=1))
    top = np.interp(np.arange(len(x)), across, len(y) - 1 - np.argmax(outermost[across, ::-1], axis=1))
    asked = rise(x, angle, s.rise_mm) / H
    top, up = ndimage.gaussian_filter1d([top, asked], 0.005 / H, mode="nearest")
    above = np.arange(len(y)) - top[:, None]
    new = (above > -OVERLAP_WITH_MUSCLE / H) & (above <= up[:, None]) & (asked > 0)[:, None] & near

    off = OFF_WHAT_IS_BENEATH / H
    lies = ndimage.minimum_filter(np.where(near, beneath, len(body.grid.centers(2))), round(0.006 / H)) - off
    inner_side_of_outer_layer = first(np.logical_or.accumulate(own, axis=2) & ~own) - 1.0
    membrane = np.where(outermost & ~new, inner_side_of_outer_layer, lies)
    for _ in range(300):
        around = sum(np.roll(membrane, step, axis) for step in (-1, 1) for axis in (0, 1)) / 4
        membrane = np.where(new, np.minimum(0.97 * around + 0.03 * lies, beneath - off), membrane)
    thick = np.interp(above / np.maximum(up, 1)[:, None], [0, 1], np.array(THICK_AT_MUSCLE_AND_EDGE) / H)
    k, inner = np.arange(own.shape[2]), membrane[:, :, None]
    return body.claim(s.id, new[:, :, None] & (k <= inner) & (k > inner - thick[:, :, None]))


def thoracolumbar_fascia(body, s):
    x, y = body.coords(0), body.coords(1)
    crest, low = _top(body, "hip_bone"), _bottom(body, "sacrum") + 0.035
    upper = body.raw[s.id] & (x > -body.edge[s.id].reshape(1, -1, 1)) & (y > crest - 0.045)
    under = body.mask("lumbar_vertebrae", "sacrum", "hip_bone", *BACK)
    free = ~np.logical_or.accumulate(under, axis=2)
    kite = np.interp(y, [low, crest - 0.05, crest - 0.012], [0.012, 0.050, 0.090])
    lower = free & (_distance(under, 0.005) <= 0.005) & (x > -kite) & (y > low) & (y < crest)
    region = ndimage.binary_opening(ndimage.binary_closing(upper | lower, voxel.ball(2)), voxel.ball(1.5)) | upper
    sheet = _largest(region)
    behind = np.logical_or.accumulate(sheet[:, :, ::-1], axis=2)[:, :, ::-1]
    return body.claim(s.id, sheet | (behind & body.mask(*BACK)), over=BACK)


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
    labels, _ = ndimage.label(region)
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

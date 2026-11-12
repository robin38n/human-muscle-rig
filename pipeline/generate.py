"""Structures that BodyParts3D 4.0 lacks, generated as voxel regions from their neighbours.

Each generator receives the half-body lattice and returns the region it claimed.
Distances are in metres; x is negative on the right side, y is up, z points forward.
Outlines are anatomical proportions measured against bone landmarks of the model itself.
"""

import numpy as np
from scipy import ndimage
from scipy.spatial import Delaunay

from . import lattice, voxel
from .lattice import H

# generators run in this order: later ones build on the regions of earlier ones
ORDER = (
    "rectus_abdominis",
    "internal_oblique",
    "transversus_abdominis",
    "quadratus_lumborum",
    "deep_spinal_muscles",
    "latissimus_dorsi",
    "thoracolumbar_fascia",
)


def _extent(mask, axis):
    """Index range that a mask covers along one axis."""
    other = tuple(a for a in range(3) if a != axis)
    hit = np.flatnonzero(mask.any(axis=other))
    return hit[0], hit[-1]


def _y_range(body, mask):
    j0, j1 = _extent(mask, 1)
    return body.grid.centers(1)[[j0, j1]]


def _distance(mask):
    return ndimage.distance_transform_edt(~mask) * H


def _rectus_width(body):
    """Half-width of the rectus strap at each height: wide above the navel, narrowing to the pubis."""
    y0, y1 = _y_range(body, body.raw["external_oblique"])
    t = (body.coords(1) - y0) / (y1 - y0)
    return np.interp(t, [0.0, 0.13, 0.49, 1.0], [0.030, 0.045, 0.080, 0.080])


def rectus_abdominis(body, s):
    """The medial strap of the external-oblique sheet (the anterior rectus sheath), thickened inward.

    BodyParts3D models the six-pack relief on that sheet, so the generated muscle inherits it.
    """
    outline = body.coords(0) > -_rectus_width(body)
    sheet = (body.raw["external_oblique"] | body.mask("external_oblique")) & outline
    region = sheet | (lattice.grow_inward(sheet, body.depth, 0.010) & outline)
    return body.claim(s.id, region, over=("external_oblique",))


def _flank(body, top_margin):
    """Lateral abdominal wall: beside the rectus, between the pelvis and the lower ribs."""
    lowest_rib = body.grid.centers(1)[_extent(body.mask("ribs"), 1)[0]]
    return (body.coords(0) < -_rectus_width(body) + 0.004) & (body.coords(1) < lowest_rib + top_margin)


def _tidy(region, radius=1.5):
    """Remove slivers and close pinholes of a voxel region."""
    return ndimage.binary_opening(ndimage.binary_closing(region, voxel.ball(radius)), voxel.ball(radius))


def internal_oblique(body, s):
    """A layer directly beneath the external oblique on the flank."""
    region = lattice.grow_inward(body.mask("external_oblique"), body.depth, 0.0045) & _flank(body, 0.045)
    return body.claim(s.id, _tidy(region & (body.label == 0)))


def transversus_abdominis(body, s):
    """The innermost layer of the flank, beneath the internal oblique."""
    region = lattice.grow_inward(body.mask("internal_oblique"), body.depth, 0.004) & _flank(body, 0.075)
    return body.claim(s.id, _tidy(region & (body.label == 0)))


def _points(body, mask, step=3):
    idx = np.argwhere(mask)[::step]
    return body.grid.world(idx)


def _hull_region(body, cloud, pad=4):
    """Voxels inside the convex hull of a point cloud."""
    hull = Delaunay(cloud)
    lo = np.maximum(np.floor(body.grid.index(cloud.min(0))).astype(int) - pad, 0)
    hi = np.minimum(np.ceil(body.grid.index(cloud.max(0))).astype(int) + pad + 1, body.label.shape)
    block = np.argwhere(np.ones(tuple(hi - lo), bool)) + lo
    region = np.zeros(body.label.shape, bool)
    region[tuple(block[hull.find_simplex(body.grid.world(block)) >= 0].T)] = True
    return region


def quadratus_lumborum(body, s):
    """Slab between the twelfth rib, the lumbar transverse processes and the back of the iliac crest."""
    x, y, z = body.coords(0), body.coords(1), body.coords(2)
    lumbar, hip, ribs = body.mask("lumbar_vertebrae"), body.mask("hip_bone"), body.mask("ribs")
    crest_top = body.grid.centers(1)[_extent(hip, 1)[1]]
    lumbar_top = _y_range(body, lumbar)[1]
    # tips of the transverse processes: the outermost few millimetres of the lumbar vertebrae at each height
    reach = np.where(
        lumbar.any(axis=(0, 2), keepdims=True), np.argmax(lumbar.any(axis=2, keepdims=True), axis=0)[None], 0
    )
    tips = lumbar & (x < (body.grid.lo[0] + reach + 0.5) * H + 0.006) & (x < -0.030)
    # iliolumbar part of the iliac crest: its top rim, 5 to 8.5 cm from the midline
    crest = hip & (y > crest_top - 0.030) & (x > -0.085) & (x < -0.050) & (z > 0.030) & (z < 0.058)
    # lower border of the twelfth rib, medial half
    rib_low = body.grid.centers(1)[_extent(ribs & (x > -0.075), 1)[0]]
    rib = ribs & (y < rib_low + 0.012) & (x > -0.075) & (x < -0.030)
    cloud = np.concatenate([_points(body, m, step=2) for m in (tips, crest, rib) if m.any()])
    region = ndimage.binary_dilation(_hull_region(body, cloud), voxel.ball(0.003 / H))
    region &= (y > crest_top - 0.02) & (y < lumbar_top + 0.02) & (x < -0.028)
    return body.claim(s.id, region)


def deep_spinal_muscles(body, s):
    """Fill the gaps between the vertebral arches and the erector spinae (multifidus)."""
    x = body.coords(0)
    near_spine = (x > -0.045) & (_distance(body.mask("lumbar_vertebrae", "thoracic_vertebrae", "sacrum")) < 0.03)
    occupied = (body.label > 0) & near_spine
    enclosed = ndimage.binary_closing(occupied, voxel.ball(0.006 / H)) & ~occupied
    region = _tidy(enclosed & near_spine & (body.depth > 0.004), radius=2)
    return body.claim(s.id, region)


def _back_wall(body):
    """Everything the latissimus lies on."""
    return body.mask(
        "ribs",
        "intercostals",
        "thoracic_vertebrae",
        "lumbar_vertebrae",
        "sacrum",
        "hip_bone",
        "erector_spinae",
        "deep_spinal_muscles",
        "serratus_posterior_inferior",
        "serratus_anterior",
        "external_oblique",
        "internal_oblique",
        "quadratus_lumborum",
        "scapula",
        "teres_major",
        "rhomboids",
    )


def _lat_sheet(body):
    """Outline of latissimus dorsi plus its aponeurosis, and the sheet thickness inside it."""
    x, y, z = body.coords(0), body.coords(1), body.coords(2)
    crest = body.grid.centers(1)[_extent(body.mask("hip_bone"), 1)[1]]
    angle = body.grid.centers(1)[_extent(body.mask("scapula"), 1)[0]]  # inferior angle of the scapula
    sacrum_low = body.grid.centers(1)[_extent(body.mask("sacrum"), 1)[0]]
    # upper border: level with the inferior angle near the spine, then up along the lower edge of teres major
    top = angle + 0.004 + np.clip(-x - 0.095, 0, 0.09) * 1.05
    # front border: from the armpit down and back to the iliac crest
    front = np.interp(y, [crest, crest + 0.05, angle - 0.03, angle + 0.09], [0.035, 0.045, 0.078, 0.090])
    # lower border: the iliac crest laterally, the sacrum near the midline
    bottom = np.where(x > -0.05, sacrum_low + 0.05, crest - 0.012)
    outline = (y < top) & (y > bottom) & (z < front)
    # aponeurosis: a wedge beside the lumbar spine, widest at the crest
    wedge = np.interp(y, [crest - 0.03, crest + 0.02, angle - 0.02, angle + 0.01], [0.105, 0.090, 0.022, 0.0])
    fascia = outline & (x > -wedge)
    # muscle thickens from the aponeurosis edge towards the free lateral border
    lateral = np.clip((-x - wedge) / 0.07, 0, 1)
    thickness = np.where(fascia, 0.005, 0.006 + 0.006 * lateral)
    return outline, fascia, thickness


SOFT_BACK_WALL = (
    "erector_spinae",
    "deep_spinal_muscles",
    "serratus_posterior_inferior",
    "serratus_anterior",
    "external_oblique",
    "internal_oblique",
    "quadratus_lumborum",
    "intercostals",
)


def _sheet_over(body, wall, soft, thickness, borrow=0.004, skin_margin=0.002):
    """A sheet lying on the outer surface of `wall`.

    It fills free space up to `thickness` above the wall. Where the skin leaves less room than that,
    it also takes the outer `borrow` of the soft wall tissue, so the sheet never tears.
    """
    d_out, near_wall = ndimage.distance_transform_edt(~wall, return_indices=True)
    outward = body.depth <= body.depth[tuple(near_wall)] - 0.25 * d_out * H
    above = (body.label == 0) & (d_out > 0) & (d_out * H <= thickness) & outward & (body.depth > skin_margin)
    d_in, near_free = ndimage.distance_transform_edt(wall, return_indices=True)
    faces_skin = body.depth[tuple(near_free)] <= body.depth - 0.25 * d_in * H
    below = soft & (d_in > 0) & (d_in * H <= borrow) & faces_skin
    return above | below


def _lat_region(body):
    outline, fascia, thickness = _lat_sheet(body)
    sheet = _sheet_over(body, _back_wall(body), body.mask(*SOFT_BACK_WALL), thickness) & outline
    sheet = ndimage.binary_opening(ndimage.binary_closing(sheet, voxel.ball(2)), voxel.ball(2)) & outline
    return sheet, fascia


def latissimus_dorsi(body, s):
    """A sheet over the back wall from the lumbar aponeurosis towards the humerus."""
    sheet, fascia = _lat_region(body)
    body.sheet_cache = (sheet, fascia)
    return body.claim(s.id, sheet & ~fascia, over=SOFT_BACK_WALL)


def thoracolumbar_fascia(body, s):
    """The aponeurotic part of the same sheet, beside the lumbar spine."""
    sheet, fascia = body.sheet_cache
    return body.claim(s.id, sheet & fascia, over=SOFT_BACK_WALL)

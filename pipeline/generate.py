"""Structures that BodyParts3D 4.0 lacks, generated as voxel regions from their neighbours.

Each generator receives the half-body lattice and returns the region it claimed.
Distances are in metres; x is negative on the right side, y is up, z points forward.
Outlines are anatomical proportions measured against bone landmarks of the model itself.
"""

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, Delaunay

from . import lattice, voxel
from .lattice import H

# source occupancy (before the structures compete for voxels) that generators read
RAW = ("external_oblique",)
# the part of the lattice a generator works on: the structures that span it and a margin in metres
REGIONS = {
    "trunk": (("hip_bone", "ribs", "scapula", "humerus"), 0.05),
    "head": (("skull", "mandible"), 0.04),
    "knee": (("patella",), 0.08),
}

# generators run in this order (later ones build on the regions of earlier ones), each in its region
ORDER = (
    ("head", "head"),
    ("rectus_abdominis", "trunk"),
    ("quadratus_lumborum", "trunk"),
    ("deep_spinal_muscles", "trunk"),
    ("internal_oblique", "trunk"),
    ("transversus_abdominis", "trunk"),
    ("latissimus_dorsi", "trunk"),
    ("thoracolumbar_fascia", "trunk"),
    ("patellar_ligament", "knee"),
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
    # at the loin the sheet's rear border also lies within the strap's width of the midline
    return body.claim(s.id, _largest(region, keep=0.5), over=("external_oblique",))


def _tidy(region, radius=1.5):
    """Remove slivers and close pinholes of a voxel region."""
    return ndimage.binary_opening(ndimage.binary_closing(region, voxel.ball(radius)), voxel.ball(radius))


def _largest(region, keep=0.05):
    """Drop connected pieces smaller than `keep` times the largest one."""
    labels, n = ndimage.label(region)
    if n < 2:
        return region
    size = np.bincount(labels.ravel())[1:]
    return np.isin(labels, 1 + np.flatnonzero(size >= keep * size.max()))


def _fill(values, known, sigma):
    """Smooth a map that is only known in places; also returns how much support each cell had."""
    weight = ndimage.gaussian_filter(known.astype(np.float64), sigma)
    total = ndimage.gaussian_filter(np.where(known, values, 0.0), sigma)
    return total / np.maximum(weight, 1e-9), weight


def _abdominal_wall(body):
    """The flank unrolled about a vertical axis through the abdomen.

    Per voxel: its distance from that axis, the (smoothed, hole-free) radius of the external oblique's
    inner surface in its direction, and whether that direction lies within the muscular flank:
    under the external oblique, below the costal margin, between the rectus and the back muscles.
    """
    if "wall" in body.cache:
        return body.cache["wall"]
    x, z = body.coords(0), body.coords(2)
    eo = body.raw["external_oblique"] | body.mask("external_oblique")
    rows = np.flatnonzero(eo.any(axis=(0, 2)))
    depth_range = np.flatnonzero(body.inside[:, rows[0] : rows[-1] + 1].any(axis=(0, 1)))
    zc = body.grid.centers(2)[[depth_range[0], depth_range[-1]]].mean()
    radius = np.hypot(x, z - zc)[:, 0, :].astype(np.float32)  # (nx, nz)
    bins = int(np.pi * 0.14 / H)  # about one voxel of arc per bin at the wall
    column = np.clip(((np.arctan2(z - zc, -x)[:, 0, :] + np.pi / 2) / np.pi * bins).astype(int), 0, bins - 1)

    # inner surface of the external oblique per (height, direction): its innermost reach nearby, so the
    # layers below never run into the muscle
    i, j, k = np.nonzero(eo)
    inner = np.full((eo.shape[1], bins), np.inf)
    np.minimum.at(inner, (j, column[i, k]), radius[i, k])
    inner = ndimage.minimum_filter(inner, size=9)
    seen = np.isfinite(inner)
    fine, support = _fill(inner, seen, 2.5)
    coarse, _ = _fill(inner, seen, 10)
    surface = np.where(support > 0.2, fine, coarse)

    # costal margin: the lowest rib or cartilage in each direction
    i, j, k = np.nonzero(body.mask("ribs", "costal_cartilage"))
    lowest = np.full(bins, eo.shape[1])
    np.minimum.at(lowest, column[i, k], j)
    known = lowest < eo.shape[1]
    margin = np.interp(np.arange(bins), np.flatnonzero(known), lowest[known])
    margin = ndimage.gaussian_filter1d(ndimage.minimum_filter1d(margin, 15, mode="nearest"), 6, mode="nearest")

    # footprint of the external oblique, closed and carried a little further back to the lumbar fascia
    closed = ndimage.binary_closing(np.pad(seen, 12), iterations=10)[12:-12, 12:-12]
    footprint = closed.copy()
    for step in range(1, int(0.025 / H)):
        footprint[:, :-step] |= closed[:, step:]  # column 0 is the back
    footprint &= np.arange(eo.shape[1])[:, None] < margin[None, :] - 0.002 / H
    footprint = ndimage.binary_opening(footprint, iterations=4)  # no thin tails

    # back muscles end the flank: nothing medial to their lateral border
    back = body.mask("erector_spinae", "quadratus_lumborum")
    reach = np.where(back.any(axis=(0, 2)), np.argmax(back.any(axis=2), axis=0), -1)
    border = np.interp(np.arange(len(reach)), np.flatnonzero(reach >= 0), reach[reach >= 0])
    border = (body.grid.lo[0] + ndimage.gaussian_filter1d(border, 8, mode="nearest") + 0.5) * H
    behind = (z < zc) & (x > border.reshape(1, -1, 1) - 0.002)
    beside_rectus = x < -_rectus_width(body) + 0.004

    def unroll(m):  # (ny, bins) -> (nx, ny, nz)
        return np.transpose(m[:, column], (1, 0, 2))

    wall = {
        "radius": radius[:, None, :],
        "surface": unroll(surface.astype(np.float32)),
        "flank": unroll(footprint) & beside_rectus & ~behind,
    }
    body.cache["wall"] = wall
    return wall


def _wall_layer(body, s, outer, inner):
    """Free voxels of the flank between two depths (metres) below the external oblique's inner surface."""
    wall = _abdominal_wall(body)
    below = wall["surface"] - wall["radius"]
    region = (below > outer) & (below <= inner) & wall["flank"] & (body.label == 0)
    return body.claim(s.id, _largest(ndimage.binary_closing(region, voxel.ball(1.5)) & (body.label == 0)))


IO_THICKNESS = 0.006
TVA_THICKNESS = 0.0045


def internal_oblique(body, s):
    """The layer directly beneath the external oblique on the flank."""
    return _wall_layer(body, s, -0.006, IO_THICKNESS)


def transversus_abdominis(body, s):
    """The innermost layer of the flank, beneath the internal oblique."""
    return _wall_layer(body, s, IO_THICKNESS, IO_THICKNESS + TVA_THICKNESS)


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
        "rhomboids",
    )


def _teres_border(body):
    """Height of the lower border of teres major as seen from behind, for every x of the lattice."""
    teres = body.mask("teres_major").any(axis=2)  # (nx, ny)
    columns = np.flatnonzero(teres.any(axis=1))
    low = body.grid.centers(1)[np.argmax(teres[columns], axis=1)]
    slope = np.polyfit(columns[:12], low[:12], 1)[0]  # the border keeps rising towards the arm
    border = np.interp(np.arange(teres.shape[0]), columns, low)
    lateral = np.arange(teres.shape[0]) < columns[0]
    border[lateral] = low[0] + slope * (np.arange(teres.shape[0])[lateral] - columns[0])
    return border, columns[-1]


def _lat_sheet(body):
    """Outline of latissimus dorsi plus its aponeurosis on the back wall, and the sheet thickness inside it."""
    x, y, z = body.coords(0), body.coords(1), body.coords(2)
    crest = body.grid.centers(1)[_extent(body.mask("hip_bone"), 1)[1]]
    angle = body.grid.centers(1)[_extent(body.mask("scapula"), 1)[0]]  # inferior angle of the scapula
    sacrum_low = body.grid.centers(1)[_extent(body.mask("sacrum"), 1)[0]]
    # upper border: across the inferior angle near the spine, then below teres major, which stays uncovered
    border, medial_end = _teres_border(body)
    border[medial_end + 1 :] = angle + 0.012
    top = ndimage.gaussian_filter1d(border, 3, mode="nearest").reshape(-1, 1, 1) - 0.002
    # front border: from the armpit down and back to the iliac crest
    front = np.interp(y, [crest, crest + 0.05, angle - 0.03, angle + 0.09], [0.035, 0.045, 0.078, 0.090])
    # aponeurosis: a kite beside the spine, widest at the iliac crest, narrowing over the sacrum and towards T7
    kite = np.interp(
        y,
        [sacrum_low + 0.035, crest - 0.05, crest - 0.012, crest + 0.02, angle - 0.02, angle + 0.01],
        [0.012, 0.050, 0.090, 0.090, 0.022, 0.0],
    )
    # lower border: the iliac crest for the muscle, the tip of the kite for the aponeurosis
    outline = (y < top) & (z < front) & ((y > crest - 0.012) | ((x > -kite) & (y > sacrum_low + 0.035)))
    fascia = outline & (x > -kite)
    # muscle thickens from the aponeurosis edge towards the free lateral border
    lateral = np.clip((-x - kite) / 0.07, 0, 1)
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


def _sheet_over(body, wall, soft, thickness, borrow=0.005, skin_margin=0.002):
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


def _lat_tendon(body):
    """Where latissimus dorsi leaves the chest wall: a band winding round the lower border of teres major,
    from behind that muscle at the scapula to in front of it at the humerus."""
    teres = body.mask("teres_major")
    lo, hi = np.argwhere(teres).min(0), np.argwhere(teres).max(0) + 1
    pad = int(0.03 / H)
    lo, hi = np.maximum(lo - pad, 0), np.minimum(hi + pad, teres.shape)
    block = tuple(slice(a, b) for a, b in zip(lo, hi))
    points = body.grid.world(np.argwhere(teres))
    centre = points.mean(0)
    axis = np.linalg.svd(points - centre, full_matrices=False)[2][0]
    axis *= np.sign(axis[1])  # from the scapula up to the humerus
    along = (points - centre) @ axis
    start, end = np.percentile(along, [1, 99])
    below = -np.eye(3)[1] + axis[1] * axis
    below /= np.linalg.norm(below)
    behind = np.cross(below, axis)  # towards the skin of the back
    crop = [tuple(block[b] if b == a else slice(None) for b in range(3)) for a in range(3)]
    rel = [body.coords(a)[crop[a]] - centre[a] for a in range(3)]

    def dot(v):
        return rel[0] * v[0] + rel[1] * v[1] + rel[2] * v[2]

    s = (dot(axis) - start) / (end - start)
    angle = np.degrees(np.arctan2(dot(below), dot(behind)))  # 0 behind the muscle, 90 below, 180 in front
    turn = np.interp(s, [0.0, 0.45, 1.0], [35.0, 100.0, 175.0])
    width = np.interp(s, [0.0, 0.5, 1.0], [75.0, 60.0, 50.0])
    thickness = np.interp(s, [0.0, 0.5, 1.0], [0.009, 0.009, 0.005])
    distance = ndimage.distance_transform_edt(~teres[block]) * H
    band = (distance > 0) & (distance <= thickness) & (np.abs((angle - turn + 180) % 360 - 180) <= width)
    region = np.zeros(teres.shape, bool)
    region[block] = band & (s > -0.08) & (s < 1.04)
    return region


def _lat_region(body):
    outline, fascia, thickness = _lat_sheet(body)
    sheet = _sheet_over(body, _back_wall(body), body.mask(*SOFT_BACK_WALL), thickness) & outline
    sheet = ndimage.binary_opening(ndimage.binary_closing(sheet, voxel.ball(2)), voxel.ball(1.5)) & outline
    free = (body.label == 0) & (body.depth > 0.002)
    sheet = ndimage.binary_closing(sheet | (_lat_tendon(body) & free), voxel.ball(4)) & (sheet | free)
    return sheet, fascia


def latissimus_dorsi(body, s):
    """A sheet over the back wall from the lumbar aponeurosis to the humerus."""
    sheet, fascia = _lat_region(body)
    body.cache["lat"] = (sheet, fascia)
    return body.claim(s.id, _largest(sheet & ~fascia), over=SOFT_BACK_WALL)


def thoracolumbar_fascia(body, s):
    """The aponeurotic part of the same sheet, beside the lumbar spine."""
    sheet, fascia = body.cache["lat"]
    return body.claim(s.id, sheet & fascia, over=SOFT_BACK_WALL)


# ---------------------------------------------------------------------------------------------------------
# Shell: head, hands and feet as plain solids under the skin surface, without anatomical detail.


def _connected(region, seed):
    """The connected piece of `region` that contains most of `seed`."""
    labels, _ = ndimage.label(region)
    hit = np.bincount(labels[seed & region])
    hit[0] = 0
    return labels == hit.argmax()


def _shell(body, s, region, core):
    """Register a shell solid: it is meshed whole, owns the free voxels in it and all soft tissue in its core."""
    body.solid[s.id] = (body.grid, region)
    soft = (body.label > 0) & (body.part == 0)
    body.label[region & core & soft] = body.number(s.id)
    return body.claim(s.id, region)


def _convex(body, mask):
    """Voxels inside the convex hull of a region and its mirror image on the left side."""
    points = body.grid.world(np.argwhere(mask & ~ndimage.binary_erosion(mask)))
    hull = ConvexHull(np.concatenate([points, points * [-1.0, 1.0, 1.0]]))
    # in every column along z the hull is the stretch between its lower and its upper facets
    x, y, z = body.coords(0)[:, :, 0], body.coords(1)[:, :, 0], body.grid.centers(2)
    low, high = np.full(mask.shape[:2], -np.inf), np.full(mask.shape[:2], np.inf)
    for a, b, c, d in hull.equations:  # a x + b y + c z + d <= 0 inside
        d -= 1e-3 * H  # a voxel centre on a facet is inside
        if abs(c) < 1e-9:
            high[a * x + b * y + d > 0] = -np.inf
        elif c > 0:
            np.minimum(high, -(a * x + b * y + d) / c, out=high)
        else:
            np.maximum(low, -(a * x + b * y + d) / c, out=low)
    return (z >= low[:, :, None]) & (z <= high[:, :, None])


def above_chin(body):
    """(the voxels above a plane from the chin to the base of the skull, the face among them: the front of the head
    above the mouth). The chin keeps its skin."""
    jaw, skull = body.bone("mandible"), body.bone("skull")
    y, z = body.coords(1), body.coords(2)
    front = body.grid.centers(2)[_extent(jaw, 2)[1]]
    chin = (body.grid.centers(1)[_extent(jaw, 1)[0]] - 0.004, front - 0.035)
    nape = (body.grid.centers(1)[_extent(body.bone("skull", "occipital"), 1)[0]] + 0.010,
            body.grid.centers(2)[_extent(skull, 2)[0]] + 0.030)  # fmt: skip
    above = y > chin[0] + (nape[0] - chin[0]) * (z - chin[1]) / (nape[1] - chin[1])
    mouth = body.grid.centers(1)[_extent(jaw & (z > front - 0.010), 1)[1]]
    return above, (z > front - 0.045) & (y > mouth)


def head(body, s):
    """A lay figure's head: the rounded convex hull of the skin above a plane from the chin to the base of the skull.

    The skin of the face is left out. There the hull runs from the forehead over the padded bones to the
    chin, so neither eyes nor nose, lips or ears remain.
    """
    jaw, skull = body.bone("mandible"), body.bone("skull")
    above, face = above_chin(body)
    bones = _distance(_convex(body, skull | jaw)) <= 0.006
    skin = _connected(body.inside & above, skull)
    solid = _convex(body, (skin & ~face) | (bones & above)) & above
    # rounding takes the edges off the hull, also the rim that covers the neck muscles: there it stays as it is
    muscles = (body.label > 0) & (body.part == 0) & above
    region = (voxel.sdf(solid, H, 0.010 / H) < 0) | (solid & (_distance(muscles) < 0.006))
    return _shell(body, s, region, np.zeros_like(region))


def patellar_ligament(body, s):
    """The quadriceps tendon below the kneecap, which BodyParts3D models as the end of rectus femoris."""
    j0, j1 = _extent(body.mask("patella"), 1)
    low, high = body.grid.centers(1)[[j0, j1]]
    below = body.coords(1) < low + 0.3 * (high - low)
    return body.claim(s.id, body.mask("rectus_femoris") & below, over=("rectus_femoris",))

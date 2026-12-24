"""Structures that are not in BodyParts3D as this model shows them, made as voxel regions of the lattice.

Each generator receives the half-body lattice, with what the source has of the structure in `body.raw`, and returns the
region it claimed. Distances are in metres; x is negative on the right side, y is up, z points forward. Lines drawn
here are proportions measured against bone landmarks of the model itself.
"""

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from . import voxel
from .lattice import H

# structures whose source occupancy (before they compete for voxels) the generator of another one reads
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
    ("thoracolumbar_fascia", "trunk"),
    ("patellar_ligament", "knee"),
)


def _extent(mask, axis):
    """Index range that a mask covers along one axis."""
    other = tuple(a for a in range(3) if a != axis)
    hit = np.flatnonzero(mask.any(axis=other))
    return hit[0], hit[-1]


def _distance(mask, reach):
    """Metres to the nearest voxel of a mask, up to `reach` of them; beyond that only more."""
    return voxel.distance(mask, reach / H + 1) * H


def edges(body, rectus):
    """{structure: how far from the midline it reaches in each row of the lattice, metres}. Muscles begin there whose
    meshes have the aponeurosis further in in one with them (`beside` in the catalog): the two inner sheets of the belly
    wall, which sheathe the rectus (`rectus`: the points of its surface), and the latissimus, whose aponeurosis is the
    thoracolumbar fascia. The source marks no line there: this one runs beside the spine from T7 down to the iliac
    crest, where the latissimus keeps the outer end of its origin."""
    y = body.grid.centers(1)
    row = np.round(body.grid.index(rectus)[:, 1]).astype(int)
    reach = np.zeros(len(y))
    np.maximum.at(reach, row, -rectus[:, 0])
    rows = np.flatnonzero(reach)
    belly = np.interp(np.arange(len(y)), rows, ndimage.gaussian_filter1d(reach[rows], 3, mode="nearest"))
    crest, angle = _top(body, "hip_bone"), _bottom(body, "scapula")
    back = np.interp(y, [crest + 0.02, angle - 0.02, angle + 0.01], [0.072, 0.022, 0.0])
    # on the pubic crest the front of the rectus' sheath is wider than the end of the muscle
    return {"rectus_abdominis": np.maximum(belly, 0.030), "thoracolumbar_fascia": back}


def _top(body, sid):
    return body.grid.centers(1)[_extent(body.mask(sid), 1)[1]]


def _bottom(body, sid):
    return body.grid.centers(1)[_extent(body.mask(sid), 1)[0]]


def rectus_abdominis(body, s):
    """The source's muscle, brought forward to the front of its sheath.

    Outline and thickness are the muscle's. In front of it lie two sheets, 7 mm together, which this model leaves out:
    the outer one is the external oblique's, whose front shows the muscle's relief and stays the surface.
    """
    outline = body.coords(0) > -body.edge[s.id].reshape(1, -1, 1)
    sheet = (body.raw["external_oblique"] | body.mask("external_oblique")) & outline
    sheet = _largest(sheet, keep=0.5)  # at the loin the sheet's rear border also lies this near the midline
    k = np.arange(sheet.shape[2])
    front = np.where(sheet.any(axis=2), len(k) - 1 - np.argmax(sheet[:, :, ::-1], axis=2), 0)[:, :, None]
    behind = (k > front - body.raw[s.id].sum(axis=2, keepdims=True)) & (k <= front)
    return body.claim(s.id, _largest(sheet | behind, keep=0.5), over=("external_oblique",))


def _largest(region, keep=0.05):
    """Drop connected pieces smaller than `keep` times the largest one."""
    labels, n = ndimage.label(region)
    if n < 2:
        return region
    size = np.bincount(labels.ravel())[1:]
    return np.isin(labels, 1 + np.flatnonzero(size >= keep * size.max()))


def thoracolumbar_fascia(body, s):
    """The aponeurosis of the latissimus, which the source has in one with the muscle, and from the iliac crest down a
    sheet on the back of what lies on the sacrum, into which the aponeurosis would run there."""
    x, y = body.coords(0), body.coords(1)
    crest, low = _top(body, "hip_bone"), _bottom(body, "sacrum") + 0.035
    upper = body.raw[s.id] & (x > -body.edge[s.id].reshape(1, -1, 1)) & (y > crest - 0.045)
    under = body.mask("lumbar_vertebrae", "sacrum", "hip_bone", *BACK)
    free = ~np.logical_or.accumulate(under, axis=2)  # with nothing of it further back, or the sheet would fill the gaps
    kite = np.interp(y, [low, crest - 0.05, crest - 0.012], [0.012, 0.050, 0.090])  # narrowing over the sacrum
    lower = free & (_distance(under, 0.005) <= 0.005) & (x > -kite) & (y > low) & (y < crest)
    region = ndimage.binary_opening(ndimage.binary_closing(upper | lower, voxel.ball(2)), voxel.ball(1.5)) | upper
    sheet = _largest(region)
    behind = np.logical_or.accumulate(sheet[:, :, ::-1], axis=2)[:, :, ::-1]
    # the sheet dips a few millimetres into the muscles it lies on: what of them comes out behind it is its own
    return body.claim(s.id, sheet | (behind & body.mask(*BACK)), over=BACK)


BACK = (  # the muscles it lies on
    "erector_spinae",
    "deep_spinal_muscles",
    "serratus_posterior_inferior",
    "serratus_anterior",
    "external_oblique",
    "internal_oblique",
    "quadratus_lumborum",
    "intercostals",
)


# ---------------------------------------------------------------------------------------------------------
# Shell: the lighter model's head as a plain solid under the skin surface, without anatomical detail.


def _connected(region, seed):
    """The connected piece of `region` that contains most of `seed`."""
    labels, _ = ndimage.label(region)
    hit = np.bincount(labels[seed & region])
    hit[0] = 0
    return labels == hit.argmax()


def _shell(body, s, region):
    """Register a form of the lighter model alone: it takes no voxels, which the anatomy beneath it has here."""
    body.number(s.id)
    body.solid[s.id] = (body.grid, region)
    return region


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


def _chin_line(body):
    """(y, z) of two points of a plane across the head: under the chin and at the base of the skull."""
    jaw, skull = body.bone("mandible"), body.bone("skull")
    front = body.grid.centers(2)[_extent(jaw, 2)[1]]
    chin = (body.grid.centers(1)[_extent(jaw, 1)[0]] - 0.004, front - 0.035)
    nape = (body.grid.centers(1)[_extent(body.bone("skull", "occipital"), 1)[0]] + 0.010,
            body.grid.centers(2)[_extent(skull, 2)[0]] + 0.030)  # fmt: skip
    return chin, nape


def over_chin(body, points):
    """Whether points lie above the plane from the chin to the base of the skull."""
    chin, nape = _chin_line(body)
    return points[:, 1] > chin[0] + (nape[0] - chin[0]) * (points[:, 2] - chin[1]) / (nape[1] - chin[1])


def above_chin(body):
    """(the voxels above a plane from the chin to the base of the skull, the face among them: the front of the head
    above the mouth). The chin keeps its skin."""
    jaw = body.bone("mandible")
    y, z = body.coords(1), body.coords(2)
    front = body.grid.centers(2)[_extent(jaw, 2)[1]]
    chin, nape = _chin_line(body)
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
    bones = _distance(_convex(body, skull | jaw), 0.006) <= 0.006
    skin = _connected(body.inside & above, skull)
    solid = _convex(body, (skin & ~face) | (bones & above)) & above
    # rounding takes the edges off the hull, also the rim that covers the neck muscles: there it stays as it is
    muscles = (body.label > 0) & (body.part == 0) & above
    region = (voxel.sdf(solid, H, 0.010 / H) < 0) | (solid & (_distance(muscles, 0.006) < 0.006))
    return _shell(body, s, region)


def patellar_ligament(body, s):
    """The quadriceps tendon below the kneecap, which BodyParts3D models as the end of rectus femoris."""
    j0, j1 = _extent(body.mask("patella"), 1)
    low, high = body.grid.centers(1)[[j0, j1]]
    below = body.coords(1) < low + 0.3 * (high - low)
    return body.claim(s.id, body.mask("rectus_femoris") & below, over=("rectus_femoris",))

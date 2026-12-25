"""Her breasts (ADR 44): the skin raised over the chest, the fat filling what it raises, and the mammary gland
inside as a structure of the fat layer. Only for a body whose file has `breast` (rig/bodies/<body>.yaml).

Size and place follow the body's own measures and women's ratios (ADR 43). The bust point lies at the height and breadth
over stature that ANSUR measures in women. The bust is as much deeper than his chest as women's is than men's, which
sets how far the breast projects. The footprint has Suh and Park's (2022) radii from the bust point. The breast rises
from an even chest (`filled`), not from the skin over a man's pectoral, whose lower edge showed through across its
middle: straight ahead blended with the chest's own curve, which turns the two a little apart. Above it comes out of the
chest without a border, up and out it runs on into the armpit's front fold, below it is round and meets the chest in a
soft fold. The gland takes the share of the breast's volume that MRI finds dense in young nulliparous women, between
thin layers of fat in front and behind. What lies over the ribs moves with them, and with raised arms a share of it with
the end of trapezius at the collarbone and with the shoulder blade: up and towards the midline.
"""

import functools

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull, cKDTree

from . import bodies, lattice, meshops, parallel
from .paths import BODIES, BODY, build_of

THORAX = ("ribs", "costal_cartilage", "sternum")  # the bones whose weights the breast takes
WEIGHT_FADE = (0.8, 1.15)  # the breast's share of the thorax weights falls from 1 to 0 between these footprint radii
SEARCH = (0.0, 0.12)  # metres of projection searched for the bust's depth
# radii of the footprint within which the chest beneath is taken without the relief of its muscles, and past which it
# keeps all of it
EVEN = 1.0, 1.6
HOLD, TURNS = 0.008, 20  # metres over which that chest holds it up beside what bending costs, and turns to find where
RISES = 1.5  # radii past which nothing rises: less than a twentieth of a millimetre is left there
# metres that an edge of the skin has at most inside the footprint, and at the fold beneath, up to so many radii to
# either side of it: with edges of 9 to 21 mm it was jagged
FACES, FINE, FOLD = 0.012, 0.005, 0.25
STANDS = 0.002  # metres it rises from which on the skin of a raised arm is laid over it as over a muscle
INSIDE = 0.92  # the gland stays within this much of the breast's footprint, where the chest's depot is
ROOM = 0.001  # metres the gland needs between the layers of fat in front of and behind it


@functools.cache
def spec(body=BODY):
    """The body's `breast` (rig/bodies/<body>.yaml), or None: the male body has none."""
    if body == BODIES[0]:
        return None
    return bodies.load(body).get("breast")


# ------------------------------------------------------------------------------------------------- the target


def _depth(inside, grid, ratio):
    """Depth of the trunk of a filled skin (right half) at `ratio` of its stature, metres: back to front."""
    rows = np.flatnonzero(inside.any(axis=(0, 2)))
    ys = grid.centers(1)
    floor, top = ys[rows[0]] - grid.h / 2, ys[rows[-1]] + grid.h / 2
    j = int(np.argmin(np.abs(ys - (floor + ratio * (top - floor)))))
    section = inside[:, j, :]
    label, _ = ndimage.label(np.concatenate([section, section[::-1]], axis=0))
    trunk = np.isin(label, np.unique(label[len(section) - 1 : len(section) + 1])[1:])
    z = np.flatnonzero(trunk.any(axis=0))
    return (z[-1] - z[0] + 1) * grid.h


def depth_target(own):
    """Her bust's depth, metres: his chest's at the nipple, on his skin as the source has it, times women's ratio
    to men's (`depth`)."""
    his = lattice.load(build_of(BODIES[0]))
    return _depth(his.inside, his.grid, own["his_height"]) * own["depth"]


# ------------------------------------------------------------------------------------------------- the footprint


def footprint(V, own, keep):
    """Per vertex of the skin, both sides as the right one: `xn` and `yn`, its place from the bust point towards the
    side and up in footprint radii; `s`, how far out it lies of where the breast has run out into the chest, 1 there;
    `b` and `crease`, the profile's exponent and how softly it ends, and `rounded`, how round its top is; `front`,
    whether it faces the front. `keep`: vertices that may rise."""
    floor, stature = V[:, 1].min(), np.ptp(V[:, 1])
    yb, xb = floor + own["height"] * stature, -own["breadth"] * stature / 2
    x = -np.abs(V[:, 0])
    # the trunk's axis: halfway between front and back in rows 2 cm high of a band 10 cm wide, which always holds
    # vertices of both however finely the front is split
    band = np.abs(V[:, 0]) < 0.05
    rows = np.round(V[band, 1] / 0.02).astype(int)
    axis = {}
    for k in np.unique(rows):
        z = V[band][rows == k, 2]
        axis[k] = (z.min() + z.max()) / 2
    keys = np.array(sorted(axis))
    zaxis = np.interp(V[:, 1] / 0.02, keys, [axis[k] for k in keys])
    u = np.arctan2(-x, V[:, 2] - zaxis) * np.hypot(x, V[:, 2] - zaxis)  # unrolled across the front from the midline
    near = np.exp(-((x - xb) ** 2 + (V[:, 1] - yb) ** 2) / (2 * 0.004**2)) * (keep & (V[:, 2] > zaxis))
    if near.sum() < 0.1:
        raise RuntimeError("No skin at the bust point")
    du, dv = u - near @ u / near.sum(), V[:, 1] - yb

    def towards(numbers):
        """The number for the side and the one for the height that a point lies on."""
        side = np.where(du < 0, numbers["in"], numbers["out"])
        return side, np.where(dv > 0, numbers["up"], numbers["down"])

    radii, reach, tail = towards(own["radii"]), towards(own["reach"]), own["tail"]
    xn, yn = du / (radii[0] * stature), dv / (radii[1] * stature)
    x, y = xn / reach[0], yn / reach[1]
    phi = np.arctan2(y, x)
    axilla = np.exp(-(((np.degrees(phi) - tail["towards"]) / tail["breadth"]) ** 2))
    across, along = np.cos(phi) ** 2, np.sin(phi) ** 2
    mixed = lambda numbers: across * towards(numbers)[0] + along * towards(numbers)[1]  # noqa: E731
    return {
        "s": np.hypot(x, y) / (1 + tail["longer"] * axilla),
        "b": mixed(own["profile"]) + tail["flatter"] * axilla,
        "crease": mixed(own["crease"]),
        "rounded": own["rounded"],
        "front": (V[:, 2] > zaxis) & keep,
        "xn": xn,
        "yn": yn,
    }


def finer(V, F, own):
    """The skin, which is its own mirror image, with finer, even faces inside the footprint, the finest at the fold
    beneath."""

    def near(V):
        foot = footprint(V, own, np.ones(len(V), bool))
        off = np.hypot(foot["xn"], foot["yn"])
        fold = (np.abs(off - 1) < FOLD) & (foot["yn"] < 0)
        return (off < EVEN[1]) & foot["front"], fold & foot["front"]

    for fine, longest in ((False, FACES), (True, FINE)):
        for _ in range(3):
            V, F = meshops.refine(V, F, near(V)[fine], longest)
            V, F = meshops.evened(V, F, near(V)[0])
    return V, F


# ------------------------------------------------------------------------------------------------- raising


def directions(V, F, N, own):
    """Where each vertex moves as the breast rises: its normal smoothed over a few centimetres, turned by
    `axis_share` towards the breast's axis, `outwards` degrees from straight ahead to its side."""
    mean = meshops.neighbour_mean(meshops.adjacent(F)[0], len(V))
    n = N.copy()
    for _ in range(20):
        n = mean @ n
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    out = np.radians(own["outwards"])
    # across the midline the axes of the two sides pass into each other
    side = np.sin(out) * np.clip(V[:, 0] / 0.03, -1, 1)
    axis = np.column_stack([side, np.zeros(len(V)), np.sqrt(1 - side**2)])
    d = (1 - own["axis_share"]) * n + own["axis_share"] * axis
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)  # a back facing away stays still


def heights(foot, projection):
    """Metres each vertex rises: `projection` at the bust point, (1 - s²)^b of it out to the edge, what comes near the
    full height pressed together to a round top. At the edge it runs out as the skin over its fat does, without one."""
    s, soft, top = foot["s"], foot["crease"], foot["rounded"]
    share = (np.logaddexp(0, (1 - s**2) / soft) / np.logaddexp(0, 1 / soft)) ** foot["b"]
    return np.where((s < RISES) & foot["front"], projection * (share - top * share**3) / (1 - top), 0.0)


def apart(V, foot):
    """Metres between the two bust points of a risen skin, the farthest forwards of each side, between its vertices."""
    mine = np.flatnonzero(foot["front"] & (V[:, 0] < 0) & (np.hypot(foot["xn"], foot["yn"]) < 0.7))
    tip = V[mine[V[mine, 2].argmax()]]
    x, y, z = (V[mine[np.linalg.norm(V[mine] - tip, axis=1) < 0.015]] - tip).T
    bow = np.linalg.lstsq(np.column_stack([x**2, x * y, y**2, x, y, np.ones(len(x))]), z, rcond=None)[0]
    return -2 * (tip[0] + np.linalg.solve([[2 * bow[0], bow[1]], [bow[1], 2 * bow[2]]], -bow[3:5])[0])


def filled(V, F, d, foot):
    """Metres along `d` that take the chest inside the footprint to the surface over it that bends least between what
    lies round it, as fat fills the step under the pectoral's edge: a few millimetres there, hardly any off the edge."""
    off = np.hypot(foot["xn"], foot["yn"])
    inside = np.flatnonzero((off < EVEN[1]) & foot["front"])
    ends = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    tips = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    p, q = V[ends[:, 0]] - V[tips], V[ends[:, 1]] - V[tips]
    share = np.einsum("ij,ij->i", p, q) / np.maximum(np.linalg.norm(np.cross(p, q), axis=1), 1e-12)
    share = np.tile(np.clip(share, 0.05, 5) / 2, 2)  # by the angles opposite an edge, as heat runs along a surface
    ends = np.concatenate([ends, ends[:, ::-1]])
    beside = coo_matrix((share, (ends[:, 0], ends[:, 1])), shape=(len(V), len(V))).tocsr()
    size = np.bincount(F.ravel(), np.repeat(meshops.face_areas(V, F) / 3, 3), len(V))  # so the faces make no difference
    bend = diags(size**-0.5) @ (beside - diags(np.asarray(beside.sum(axis=1)).ravel()))
    ways = [bend[:, inside] @ diags(d[inside, axis]) for axis in range(3)]
    system = sum(way.T @ way for way in ways)
    asked = -sum(way.T @ (bend @ V[:, axis]) for axis, way in enumerate(ways))
    out, within = np.zeros(len(V)), np.zeros(len(inside), bool)
    for _ in range(TURNS):  # where it would lie within the chest, that holds it up
        out[inside] = spsolve((system + diags(size[inside] / HOLD**4 * within)).tocsc(), asked)
        if (within == (out[inside] < 0)).all():
            break
        within = out[inside] < 0
    fade = np.clip((EVEN[1] - off) / (EVEN[1] - EVEN[0]), 0, 1)
    return out * fade * fade * (3 - 2 * fade)


def _section(V, F, y, keep):
    """Points where the plane at height y cuts the edges of faces whose corners are all `keep`: (x, z)."""
    d = V[:, 1] - y
    E = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
    E = E[keep[E].all(axis=1)]
    E = E[(d[E[:, 0]] > 0) != (d[E[:, 1]] > 0)]
    t = d[E[:, 0]] / (d[E[:, 0]] - d[E[:, 1]])
    return (V[E[:, 0]] + t[:, None] * (V[E[:, 1]] - V[E[:, 0]]))[:, [0, 2]]


def bust(V, F, keep, own):
    """(depth, tape) of the trunk at the bust point's height, metres, as ANSUR takes them: back to front, and the
    convex hull's perimeter. `keep`: vertices of the trunk, not of the arms."""
    floor, stature = V[:, 1].min(), np.ptp(V[:, 1])
    points = _section(V, F, floor + own["height"] * stature, keep)
    return np.ptp(points[:, 1]), ConvexHull(points).area


def calibrate(V, F, d, foot, keep, own, target):
    """The projection at which the bust is `target` metres deep, by bisection."""
    lo, hi = SEARCH
    for _ in range(30):
        p = (lo + hi) / 2
        depth = bust(V + d * heights(foot, p)[:, None], F, keep, own)[0]
        lo, hi = (p, hi) if depth < target else (lo, p)
    return (lo + hi) / 2


def thorax_weights(V, m):
    """Weights (n, joints) of the points V by the bones of the thorax nearest to them: what lies over the ribs."""
    cells = [inst.cell for inst in m.instances if inst.structure.id in THORAX]
    bones = m.layers["bones"]
    pick = np.flatnonzero(np.isin(bones.cell, cells))
    W = np.zeros((len(V), len(m.skeleton.names)))
    distance, nearest = cKDTree(bones.V[pick].astype(np.float64)).query(V, k=16, workers=parallel.cores())
    share = 1 / np.maximum(distance, 1e-4) ** 2
    share /= share.sum(axis=1, keepdims=True)
    joints, weights = bones.joints[pick][nearest].astype(int), bones.weights[pick][nearest]
    rows = np.repeat(np.arange(len(V)), 16 * 4)
    np.add.at(W, (rows, joints.ravel()), (share[:, :, None] * weights).ravel())
    return W


def weight_share(foot):
    """How much of a vertex's weights are the breast's own (`carried`): all inside it, none past its edge."""
    lo, hi = WEIGHT_FADE
    t = np.clip((hi - foot["s"]) / (hi - lo), 0, 1)
    return np.where(foot["front"], t * t * (3 - 2 * t), 0.0)


def held(foot):
    """How far the skin goes with the ribs alone, so that a raised arm draws none of it along (morphs.py): as its
    weights say, and along the fold beneath the breast, where ligaments hold it, wholly, to a quarter of a radius below.
    """
    t = np.clip((1.25 - foot["s"]) / 0.25, 0, 1) * np.clip(-2 * foot["yn"], 0, 1)
    return np.maximum(weight_share(foot), np.where(foot["front"], t * t * (3 - 2 * t), 0.0))


def carried(V, m, foot, own):
    """Weights (n, joints) of what the breast is made of: those of the thorax beneath, and a share of what a raised arm
    draws along on its side (`lifted`), at the bust point and at the border towards the armpit, where the skin round it
    goes as far. That along the breastbone and the fold beneath stay with the ribs that hold them, and what lies between
    gives way evenly: of the thorax's joints the breast takes the two that count most in it, as a point has four in all,
    and which it kept changed from one to the next."""
    W, sk = thorax_weights(V, m), m.skeleton
    W[:, np.argsort(-W[foot["front"] & (foot["s"] < 1)].sum(axis=0))[2:]] = 0
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-9)
    out = np.clip(np.hypot(foot["xn"], foot["yn"]), 0, 1) ** 1.3
    way = np.arctan2(foot["yn"], foot["xn"]) - np.pi / 4
    drawn = np.zeros_like(W)
    for place, much in (("point", 1 - out), ("axilla", out * np.maximum(np.cos(way), 0) ** 1.5)):
        for joint, share in own["lifted"][place].items():
            for side, here in (("_r", V[:, 0] <= 0), ("_l", V[:, 0] > 0)):
                drawn[here, sk.index(joint + side)] += share * much[here]
    return W * (1 - drawn.sum(axis=1))[:, None] + drawn


# ------------------------------------------------------------------------------------------------- the gland


def _slab(top, bottom, F):
    """Signed volume with the very same walls and diagonals as the exported mesh."""
    used, faces = meshops.shell_faces(F)
    return meshops.volume(np.concatenate([top[used], bottom[used]]), faces)


def _inset(surface, F, direction, length, active, clearance):
    """Travel along each column until even the nearest triangle clears the gland. On a slope that triangle
    can be several columns away. Leave 0.3 mm for the faces between vertices and the compressed position grid."""
    tree = meshops.triangle_tree(surface, F)
    inset = np.full(len(surface), clearance + 0.0003)
    for i in np.flatnonzero(active):
        for _ in range(24):
            point = surface[i] + direction[i] * inset[i]
            gap = clearance + 0.0003 - tree.find_nearest(point)[3]
            if gap < 1e-6 or inset[i] >= length[i]:
                break
            inset[i] += gap
        else:
            inset[i] = length[i]  # no safe point found in this column
    return inset


def gland(skin, inner, F, foot, own):
    """The gland between the skin and the fat's inner face: (its outer face, its inner face, its faces of the skin's
    mesh, its volume, the breast's). The breast is what lies between the two inside the footprint; the gland, a lens
    thickest behind the bust point and drawn out towards the axilla, keeps `gland_back` of fat over the muscles and
    `gland_front` of skin and fat over itself, and lies `gland_depth` of the way from the one to the other in what is
    left, its thickness set so that its volume is `gland` of the breast's."""
    g = own["gland_extent"]
    fx = np.where(foot["xn"] < 0, g["in"], g["out"])
    fy = np.where(foot["yn"] > 0, g["up"], g["down"])
    tail = (foot["xn"] > 0) & (foot["yn"] > 0)  # the upper outer quadrant reaches into the axilla
    fx, fy = np.where(tail, fx * g["tail"], fx), np.where(tail, fy * g["tail"], fy)
    sg = np.hypot(foot["xn"] / fx, foot["yn"] / fy)
    across = skin - inner
    thick = np.linalg.norm(across, axis=1)
    toward = across / np.maximum(thick, 1e-9)[:, None]
    breast = F[(foot["s"][F] < 1).all(axis=1) & foot["front"][F].all(axis=1)]
    # inside the breast alone, where the chest's depot holds the fat round it and there is room for it
    allowed = (sg < 1) & (foot["s"] < INSIDE) & foot["front"]
    back = _inset(inner, F, toward, thick, allowed, own["gland_back"])
    front = _inset(skin, F, -toward, thick, allowed, own["gland_front"])
    room = np.maximum(thick - back - front, 0)
    chosen = (allowed & (room > ROOM))[F].all(axis=1)
    n = len(skin)
    for _ in range(50):  # where its faces meet only at a point the gland gives up the faces round it: walls joined
        rim = meshops.rim(F[chosen], n)
        pinched = np.flatnonzero(np.bincount(rim[:, 0], minlength=n) > 1)
        if not len(pinched):
            break
        chosen &= ~np.isin(F, pinched).any(axis=1)
    else:
        raise RuntimeError("The gland's faces still meet at a point")
    faces = F[chosen]
    whole = _slab(skin, inner, breast)

    def lens(t):
        height = np.maximum(np.minimum(t * np.clip(1 - sg**2, 0, 1) ** 0.7, room), 0.0004)
        bottom = inner + toward * (back + own["gland_depth"] * np.maximum(room - height, 0))[:, None]
        return bottom + toward * height[:, None], bottom

    lo, hi = 0.0, 0.08
    for _ in range(30):
        t = (lo + hi) / 2
        lo, hi = (t, hi) if _slab(*lens(t), faces) < own["gland"] * whole else (lo, t)
    top, bottom = lens((lo + hi) / 2)
    volume = _slab(top, bottom, faces)
    if not np.isclose(volume, own["gland"] * whole, rtol=1e-5, atol=0):
        raise RuntimeError("The requested gland volume does not fit between the clearance surfaces")
    return top, bottom, faces, volume, whole

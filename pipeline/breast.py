"""Her breasts (ADR 44): the skin raised over the chest, the fat filling what it raises, and the mammary gland
inside as a structure of the fat layer. Only for a body whose file has `breast` (rig/bodies/<body>.yaml).

Size and place follow the body's own measures and women's ratios (ADR 43). The bust point lies at the height and breadth
over stature that ANSUR measures in women. The bust is as much deeper than his chest as women's is than men's, which
sets how far the breast projects. The footprint has Suh and Park's (2022) radii from the bust point, the profile is
straight above and round below, and the breast rises straight ahead blended with the chest's own curve, which turns
the two a little apart. The gland takes the share of the breast's volume that MRI finds dense in young nulliparous
women, between thin layers of fat in front and behind. What lies over the ribs moves with them.
"""

import functools

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, diags
from scipy.spatial import ConvexHull, cKDTree

from . import meshops
from .paths import BODIES, BODY, build_of

THORAX = ("ribs", "costal_cartilage", "sternum")  # the bones whose weights the breast takes
WEIGHT_FADE = (0.8, 1.15)  # the breast's share of the thorax weights falls from 1 to 0 between these footprint radii
SEARCH = (0.0, 0.12)  # metres of projection searched for the bust's depth
INSIDE = 0.92  # the gland stays within this much of the breast's footprint, where the chest's depot is
ROOM = 0.001  # metres the gland needs between the layers of fat in front of and behind it


@functools.cache
def spec(body=BODY):
    """The body's `breast` (rig/bodies/<body>.yaml), or None: the male body has none."""
    if body == BODIES[0]:
        return None
    from . import shape

    return shape.load(body).get("breast")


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
    from . import geometry

    his = geometry.load_body(build_of(BODIES[0]))
    return _depth(his[2], his[0], own["his_height"]) * own["depth"]


# ------------------------------------------------------------------------------------------------- the footprint


def footprint(V, own, keep):
    """Per vertex of the skin, both sides as the right one: (s, b, front), the distance from the bust point in
    footprint radii, the profile's exponent and whether the vertex faces the front. `keep`: vertices that may rise."""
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
    near = np.flatnonzero((np.abs(x - xb) < 0.008) & (np.abs(V[:, 1] - yb) < 0.008) & keep)
    if not len(near):
        raise RuntimeError("No skin at the bust point")
    bust = near[np.argmax(V[near, 2])]
    du, dv = u - u[bust], V[:, 1] - V[bust, 1]
    radii, profile = own["radii"], own["profile"]
    ru = np.where(du < 0, radii["in"], radii["out"]) * stature
    rv = np.where(dv > 0, radii["up"], radii["down"]) * stature
    xn, yn = du / ru, dv / rv  # towards the side and up, in footprint radii
    s = np.hypot(xn, yn)
    phi = np.arctan2(yn, xn)
    across, along = np.cos(phi) ** 2, np.sin(phi) ** 2
    b = (
        np.where(du < 0, profile["in"], profile["out"]) * across
        + np.where(dv > 0, profile["up"], profile["down"]) * along
    )
    return {"s": s, "b": b, "front": (V[:, 2] > zaxis) & keep, "xn": xn, "yn": yn}


def refine(V, F, inside):
    """Split the faces with a corner where `inside` once into four, their neighbours into two or three, so that no
    edge has a point in its middle on one side only. Returns (vertices, faces)."""
    n = len(V)
    E = np.sort(np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    edges, which = np.unique(E, axis=0, return_inverse=True)
    which = which.reshape(-1, 3)
    split = np.zeros(len(edges), bool)
    split[which[inside[F].any(axis=1)].ravel()] = True
    index = np.full(len(edges), -1)
    index[split] = n + np.arange(split.sum())
    mid = index[which]  # the middle of edges 01, 12, 20 of each face, -1 where not split
    a, b, c = F.T
    ab, bc, ca = mid.T
    count = (mid >= 0).sum(axis=1)
    faces = [F[count == 0]]
    f = count == 3
    faces += [np.stack(t, 1) for t in ((a[f], ab[f], ca[f]), (ab[f], b[f], bc[f]), (ca[f], bc[f], c[f]),
                                       (ab[f], bc[f], ca[f]))]  # fmt: skip
    for k in range(3):  # one edge split: the edge k's two halves with the opposite corner
        f = (count == 1) & (mid[:, k] >= 0)
        p, q, r = F[f, k], F[f, (k + 1) % 3], F[f, (k + 2) % 3]
        faces += [np.stack([p, mid[f, k], r], 1), np.stack([mid[f, k], q, r], 1)]
    for k in range(3):  # two edges split, all but edge k: the corner between them, the quad by its shorter diagonal
        f = (count == 2) & (mid[:, k] < 0)
        p, q, r = F[f, k], F[f, (k + 1) % 3], F[f, (k + 2) % 3]  # edge pq is whole; qr and rp are split
        m_qr, m_rp = mid[f, (k + 1) % 3], mid[f, (k + 2) % 3]
        faces.append(np.stack([m_rp, m_qr, r], 1))
        to_qr = np.linalg.norm(V[p] - (V[q] + V[r]) / 2, axis=1)
        to_rp = np.linalg.norm(V[q] - (V[r] + V[p]) / 2, axis=1)
        # a tie takes the diagonal through p on the right and through q on the left: the mirror image of a face
        # runs the other way round, so both sides split alike
        first = (to_qr < to_rp) | ((to_qr == to_rp) & (V[p][:, 0] + V[q][:, 0] + V[r][:, 0] <= 0))
        faces += [np.where(first[:, None], np.stack([p, q, m_qr], 1), np.stack([p, q, m_rp], 1)),
                  np.where(first[:, None], np.stack([p, m_qr, m_rp], 1), np.stack([m_rp, q, m_qr], 1))]  # fmt: skip
    i, j = edges[split].T
    return np.concatenate([V, (V[i] + V[j]) / 2]), np.concatenate(faces)


# ------------------------------------------------------------------------------------------------- raising


def _mean(V, F):
    E = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
    E = np.concatenate([E, E[:, ::-1]])
    A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(V), len(V))).tocsr()
    return diags(1 / np.asarray(A.sum(axis=1)).ravel()) @ A


def directions(V, F, N, own):
    """Where each vertex moves as the breast rises: its normal smoothed over a few centimetres, turned by
    `axis_share` towards straight ahead."""
    mean = _mean(V, F)
    n = N.copy()
    for _ in range(20):
        n = mean @ n
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    d = (1 - own["axis_share"]) * n + own["axis_share"] * np.array([0.0, 0.0, 1.0])
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)  # a back facing away stays still


def heights(s, b, front, projection):
    """Metres each vertex rises: `projection` at the bust point, (1 - s²)^b of it out to the footprint's edge."""
    return np.where((s < 1) & front, projection * np.clip(1 - s**2, 0, 1) ** b, 0.0)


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


def calibrate(V, F, d, s, b, front, keep, own, target):
    """The projection at which the bust is `target` metres deep, by bisection."""
    lo, hi = SEARCH
    for _ in range(30):
        p = (lo + hi) / 2
        depth = bust(V + d * heights(s, b, front, p)[:, None], F, keep, own)[0]
        lo, hi = (p, hi) if depth < target else (lo, p)
    return (lo + hi) / 2


def thorax_weights(V, m):
    """Weights (n, joints) of the points V by the bones of the thorax nearest to them: what lies over the ribs."""
    cells = [inst.cell for inst in m.instances if inst.structure.id in THORAX]
    bones = m.layers["bones"]
    pick = np.flatnonzero(np.isin(bones.cell, cells))
    W = np.zeros((len(V), len(m.skeleton.names)))
    distance, nearest = cKDTree(bones.V[pick].astype(np.float64)).query(V, k=16, workers=-1)
    share = 1 / np.maximum(distance, 1e-4) ** 2
    share /= share.sum(axis=1, keepdims=True)
    joints, weights = bones.joints[pick][nearest].astype(int), bones.weights[pick][nearest]
    rows = np.repeat(np.arange(len(V)), 16 * 4)
    np.add.at(W, (rows, joints.ravel()), (share[:, :, None] * weights).ravel())
    return W


def weight_share(s, front):
    """How much of a vertex's weights are the thorax's: all inside the breast, none past its edge."""
    lo, hi = WEIGHT_FADE
    t = np.clip((hi - s) / (hi - lo), 0, 1)
    return np.where(front, t * t * (3 - 2 * t), 0.0)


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

"""Her outline (ADR 44): the skin of a body carried from the male one moved to the measures of its own.

What the carrying brings along is his skin at her size, with room for his fat. Women have more of it and elsewhere, and
other girths. So her skin first moves out by what her fat is thicker than his at every place (subcutis.targets), and
then out or in, evenly round the trunk and each limb, until at every height she has his measures there times the ratio
of women's to men's, as every measure of hers is made (ADR 43); `outline` in rig/bodies/<body>.yaml gives which heights
of the two answer to each other and the ratios, which run smoothly between them. The girths are taken as ANSUR's tape
does, as the convex hull of a section. Head, hands and feet stay.
"""

import functools

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from . import meshops, subcutis
from .paths import BODIES, BODY

EVERY = 0.006  # shares of her stature between the heights she is measured at
ROUNDS = 10  # rounds of measuring and moving
MOST = 0.04  # metres
SHARE = 0.42  # of a gap to another part of the skin that one side may take
FAR = 0.05  # metres: a limit farther off is none
LIMIT_EVEN = 0.01  # metres over which the limits of a move are evened out
EVEN = 0.035  # metres over which the difference of the fat is evened out along the skin


@functools.cache
def spec(body=BODY):
    """The body's `outline` (rig/bodies/<body>.yaml), or None: the male body keeps its source's."""
    if body == BODIES[0]:
        return None
    from . import shape

    return shape.load(body).get("outline")


# ------------------------------------------------------------------------------------------------- measuring


def _size(points):
    """(breadth, depth, girth) of points of a section, x and z."""
    return np.ptp(points[:, 0]), np.ptp(points[:, 1]), ConvexHull(points).area


def _loops(V, F, y):
    """The closed lines in which a mesh meets the height y: [(points, their faces)]."""
    above = V[:, 1] > y
    cut = np.flatnonzero(above[F].any(axis=1) & ~above[F].all(axis=1))
    E = np.stack([F[cut], np.roll(F[cut], -1, axis=1)], axis=2)
    crossing = above[E[..., 0]] != above[E[..., 1]]  # two of the three edges of every face cut
    i, j = E[crossing].T
    t = (y - V[i, 1]) / (V[j, 1] - V[i, 1])
    P = V[i] + t[:, None] * (V[j] - V[i])
    key = np.unique(np.minimum(i, j) * len(V) + np.maximum(i, j), return_inverse=True)[1].reshape(-1, 2)
    n = key.max() + 1
    _, label = connected_components(coo_matrix((np.ones(len(key)), key.T), shape=(n, n)), directed=False)
    of_face = label[key[:, 0]]
    P = P.reshape(-1, 2, 3)
    return [P[of_face == k].reshape(-1, 3)[:, [0, 2]] for k in range(label.max() + 1)]


def _section(V, F, share, limb):
    """The section of a skin's trunk, or of its right leg or arm, at a share of its stature."""
    y, found = V[:, 1].min() + share * np.ptp(V[:, 1]), []
    for points in _loops(V, F, y):
        x = points[:, 0]
        middle = x.min() < 0 < x.max()
        if (limb == "trunk") == middle and (middle or x.max() <= 1e-6):
            found.append(points)
    if not found:
        raise ValueError(f"outline: no {limb} at {share:.3f} of the stature")
    if limb == "arm":  # the outermost
        return min(found, key=lambda p: p[:, 0].mean())
    return max(found, key=lambda p: ConvexHull(p).area if limb == "trunk" else p[:, 0].mean())


@functools.cache
def _his_skin():
    """The male body's own skin as built: (vertices, faces)."""
    from . import cover

    skin = cover.build(body=BODIES[0]).layers["skin"]
    return skin.V.astype(np.float64), skin.F.astype(np.int64)


def _asked(limb, places):
    """[(limb, share of her stature, (breadth, depth) or twice the girth, share of the depth taken behind)]: his section
    at every height, all along between the `places` of the file, times the ratio there."""
    order = np.argsort(places[:, 1])
    to_his, ratio = (PchipInterpolator(places[order, 1], places[order][:, columns]) for columns in (0, slice(2, None)))
    out = []
    for height in np.arange(places[:, 1].min(), places[:, 1].max() + 1e-9, EVERY):
        breadth, depth, girth = _size(_section(*_his_skin(), float(to_his(height)), limb))
        wide, *deep = ratio(height)
        trunk = limb == "trunk"
        out.append((limb, height, (breadth * wide, depth * deep[0]) if trunk else (girth * wide,) * 2,
                    deep[1] if trunk else 0.5))  # fmt: skip
    return out


# ------------------------------------------------------------------------------------------------- moving


def _between(V, N, levels, even, arm):
    """Metres out for every vertex: `even` at the levels of its limb, smoothly between them and running out beyond, by
    how far it faces to the side, to the front or to the back."""
    still, out, height = spec()["still"], np.zeros(len(V)), (V[:, 1] - V[:, 1].min()) / np.ptp(V[:, 1])
    side, ahead = N[:, [0, 2]].T / np.maximum(np.linalg.norm(N[:, [0, 2]], axis=1), 1e-9)
    faces = np.column_stack([side**2, np.maximum(ahead, 0) ** 2, np.maximum(-ahead, 0) ** 2])
    for mine, limbs, ends in ((~arm, ("trunk", "leg"), still["body"]), (arm, ("arm",), still["arm"])):
        at = [(share, even[k, 0], 2 * (1 - behind) * even[k, 1], 2 * behind * even[k, 1])
              for k, (limb, share, _, behind) in enumerate(levels) if limb in limbs]  # fmt: skip
        at = np.array(sorted(at + [(end, 0.0, 0.0, 0.0) for end in ends]))
        here = PchipInterpolator(at[:, 0], at[:, 1:])(np.clip(height[mine], at[0, 0], at[-1, 0]))
        out[mine] = (here * faces[mine]).sum(axis=1)
    return out


def cleft(V, N):
    """How much of the cleft between the buttocks every vertex belongs to, 0 to 1."""
    low, high = spec()["cleft"]
    height = (V[:, 1] - V[:, 1].min()) / np.ptp(V[:, 1])
    t = np.clip(np.minimum(height - low, high - height) / 0.015, 0, 1)
    return np.exp(-((V[:, 0] / 0.012) ** 2)) * t * (N[:, 2] < 0.2)


def shaped(V, F, N, mirror, moves, inward, segment, skeleton, diffuse, log=print):
    """Her skin moved to her outline. `N`: its normals, evened out; `moves`: how much every vertex takes part, 0 on
    head, hands and feet; `inward`: the metres it can go in at most; `segment`: its segment (subcutis.SEGMENTS);
    `diffuse(values, metres)` evens out along the skin."""
    from . import shape

    own, ratio = spec(), shape.load(skeleton.body)["stature"]
    area = np.bincount(F.ravel(), weights=np.repeat(meshops.face_areas(V, F) / 3, 3))
    hers, his = (sum(subcutis.targets(V, area, segment, skeleton, body)) for body in (skeleton.body, BODIES[0]))
    more = diffuse((hers - his * ratio) * moves, EVEN)
    levels = [level for limb in ("trunk", "leg", "arm") for level in _asked(limb, np.array(own[limb]))]
    arm = np.isin(segment, [subcutis.SEGMENTS.index(s) for s in ("upper_arm", "forearm", "hand")])
    surface, room = meshops.triangle_tree(V, F), np.full(len(V), np.inf)
    for k in np.flatnonzero(moves > 0):  # across a gap to another part of the skin each takes less than half of it
        gap = surface.ray_cast(V[k] + 1e-5 * N[k], N[k], 0.08)[3]
        if gap is not None:
            room[k] = SHARE * gap
    i, j = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).T

    def under(limit):
        """A limit that jumps from point to point brought to an even one that lies under it."""
        low = np.minimum(limit, FAR)
        for _ in range(4):
            least = low.copy()
            np.minimum.at(least, i, low[j])
            np.minimum.at(least, j, low[i])
            low = least
        low = np.minimum(diffuse(low, LIMIT_EVEN), limit)
        return np.minimum(low, low[mirror])

    room, inward = under(room), under(inward)

    def lifted(metres):
        out = V + N * np.clip(metres, -inward, np.maximum(room, -inward))[:, None]
        return (out + out[mirror] * [-1, 1, 1]) / 2

    even = np.zeros((len(levels), 2))  # metres further out at each level, at its sides and at its front and back
    for _ in range(ROUNDS):
        metres = more + _between(V, N, levels, even, arm) * moves
        moved, off = lifted(metres), []
        for k, (limb, height, asked, _) in enumerate(levels):
            breadth, depth, girth = _size(_section(moved, F, height, limb))
            missing = np.subtract(asked, (breadth, depth)) / 2 if limb == "trunk" else (asked[0] - girth) / (2 * np.pi)
            off.append(np.abs(missing).max() * 2)
            even[k] = np.clip(even[k] + 0.8 * missing, -MOST, MOST)
    for limb in ("trunk", "leg", "arm"):
        worst = max((missing, height) for (name, height, *_), missing in zip(levels, off) if name == limb)
        log(f"outline: her {limb} within {worst[0] * 1000:.1f} mm of what is asked, worst at {worst[1]:.3f} of stature")
    for _ in range(40):  # what now reaches into another part of the skin goes back
        crossing = meshops.crossing(moved, F)
        if not len(crossing):
            return moved
        there = np.zeros(len(V))
        there[crossing] = 1
        back = np.maximum(np.clip(3 * diffuse(there, LIMIT_EVEN), 0, 1), there)  # with the skin round it
        back = np.maximum(back, back[mirror])
        room, metres = room * (1 - 0.4 * back), metres * (1 - 0.4 * back)
        moved = lifted(metres)
    raise RuntimeError(f"Her outline crosses itself at {(moved[crossing[:5]] * 1000).round(1).tolist()} mm")

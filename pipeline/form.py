"""Her outline (ADR 44): the skin of a body carried from the male one moved to the measures of its own.

What the carrying brings along is his skin at her size, with room for his fat. Women have more of it and elsewhere, and
other girths. So her skin first moves out by what her fat is thicker than his at every place (subcutis.targets), and
then out or in, evenly round the trunk and each limb, until at every height she has his measures there times the ratio
of women's to men's, as every measure of hers is made (ADR 43); `outline` in rig/bodies/<body>.yaml gives which heights
of the two answer to each other and the ratios, which run smoothly between them. The girths are taken as ANSUR's tape
does, as the convex hull of a section. Nowhere does it move in so far that less than KEEP of her fat stays: a height
whose measure would take more keeps what it has over. Head, hands and feet stay.
"""

import functools
import pickle

import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from . import bodies, cover_steps, kept, meshops, subcutis, trace
from .paths import BODIES, BODY

EVERY = 0.006  # shares of her stature between the heights she is measured at
WAIST = 0.018  # shares of her stature over which what is asked is evened out, so that her waist is no corner
BEND = 0.012  # shares of her stature over which the move is evened out along the body, where its levels end too
ROUNDS = 10  # rounds of measuring and moving
MOST = 0.04  # metres
SETTLE = 4  # and more of them, in which what her fat refuses is spread along the trunk
SHARE = 0.42  # of a gap to another part of the skin that one side may take
OPEN = 0.003  # metres of it that stay between them besides, so that arm and flank do not close the armpit's fold
FAR = 0.05  # metres: a limit farther off is none
LIMIT_EVEN = 0.01  # metres over which the limits of a move are evened out
KEEP = 0.6  # the share of her fat that stays at least wherever her measures ask for less
ROUND = 0.01, 2  # metres over which the move is evened out where it has come to a limit, and how often
TOGETHER = 0.012  # metres over which its direction is: a fold stays open, as both walls go the same way at its end
EVEN = 0.035  # metres over which the difference of the fat is evened out along the skin


@functools.cache
def spec(body=BODY):
    """The body's `outline` (rig/bodies/<body>.yaml), or None: the male body keeps its source's."""
    if body == BODIES[0]:
        return None
    return bodies.load(body).get("outline")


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
    with trace.aside():  # she takes this file of his cover alone: his hair and his light are no part of her outline
        *_, surface = cover_steps.run(body=BODIES[0])
    trace.took(kept.where("cover", BODIES[0]), [surface])
    V, F = pickle.loads(surface.read_bytes())
    return V.astype(np.float64), F.astype(np.int64)


def _asked(limb, places):
    """[(limb, share of her stature, (breadth, depth) or twice the girth, share of the depth taken behind)]: his section
    at every height, all along between the `places` of the file, times the ratio there."""
    order = np.argsort(places[:, 1])
    to_his, ratio = (PchipInterpolator(places[order, 1], places[order][:, columns]) for columns in (0, slice(2, None)))
    heights = np.arange(places[:, 1].min(), places[:, 1].max() + 1e-9, EVERY)
    his = np.array([_size(_section(*_his_skin(), float(to_his(height)), limb)) for height in heights])
    if limb == "trunk":
        asked, behind = his[:, :2] * ratio(heights)[:, :2], ratio(heights)[:, 2]
    else:
        asked, behind = his[:, [2, 2]] * ratio(heights)[:, :1], np.full(len(heights), 0.5)
    asked = ndimage.gaussian_filter1d(asked, WAIST / EVERY, axis=0, mode="nearest")
    return [(limb, *level) for level in zip(heights, asked, behind)]


# ------------------------------------------------------------------------------------------------- moving


def _between(V, N, levels, even, arm):
    """Metres out for every vertex: `even` (side, front, back) at the levels of its limb, smoothly between them and
    running out beyond, by how far it faces to the side, to the front or to the back."""
    still, out, height = spec()["still"], np.zeros(len(V)), (V[:, 1] - V[:, 1].min()) / np.ptp(V[:, 1])
    side, ahead = N[:, [0, 2]].T / np.maximum(np.linalg.norm(N[:, [0, 2]], axis=1), 1e-9)
    faces = np.column_stack([side**2, np.maximum(ahead, 0) ** 2, np.maximum(-ahead, 0) ** 2])
    for mine, limbs, ends in ((~arm, ("trunk", "leg"), still["body"]), (arm, ("arm",), still["arm"])):
        at = [(share, *even[k]) for k, (limb, share, *_) in enumerate(levels) if limb in limbs]
        at = np.array(sorted(at + [(end, 0.0, 0.0, 0.0) for end in ends]))
        grid = np.linspace(at[0, 0], at[-1, 0], 400)
        along = PchipInterpolator(at[:, 0], at[:, 1:])(grid)
        along = ndimage.gaussian_filter1d(along, BEND / (grid[1] - grid[0]), axis=0, mode="nearest")
        here = np.column_stack([np.interp(height[mine], grid, column) for column in along.T])
        out[mine] = (here * faces[mine]).sum(axis=1)
    return out


def cleft(V, N):
    """How much of the cleft between the buttocks every vertex belongs to, 0 to 1."""
    low, high = spec()["cleft"]
    height = (V[:, 1] - V[:, 1].min()) / np.ptp(V[:, 1])
    t = np.clip(np.minimum(height - low, high - height) / 0.015, 0, 1)
    return np.exp(-((V[:, 0] / 0.012) ** 2)) * t * (N[:, 2] < 0.2)


def _outermost(V, height, share, mine):
    """The vertices of the right half that give a section at a share of the stature its breadth and its depth: those
    farthest to the side, to the front and to the back."""
    near = np.flatnonzero(mine & (V[:, 0] <= 0) & (np.abs(height - share) < EVERY))
    return [near[np.argsort(way)[:3]] for way in (V[near, 0], -V[near, 2], V[near, 2])]


def shaped(V, F, N, mirror, moves, went, room, thinnest, segment, skeleton, diffuse, log=print):
    """Her skin moved to her outline. `N`: its normals, evened out; `moves`: how much every vertex takes part, 0 on
    head, hands and feet; `went`: how far it already lies on what is beneath it, with room for her own fat; `room`: the
    metres from under the skin to what is beneath, of which it leaves `thinnest` everywhere; `segment`: its segment
    (subcutis.SEGMENTS); `diffuse(values, metres)` evens out along the skin."""
    own, ratio = spec(), bodies.load(skeleton.body)["stature"]
    area = np.bincount(F.ravel(), weights=np.repeat(meshops.face_areas(V, F) / 3, 3))
    (skin, fat), his = (subcutis.targets(V, area, segment, skeleton, body) for body in (skeleton.body, BODIES[0]))
    more = diffuse((skin + fat - sum(his) * ratio) * moves * (1 - went), EVEN)
    levels = [level for limb in ("trunk", "leg", "arm") for level in _asked(limb, np.array(own[limb]))]
    arm = np.isin(segment, [subcutis.SEGMENTS.index(s) for s in ("upper_arm", "forearm", "hand")])
    surface, most = meshops.triangle_tree(V, F), np.full(len(V), np.inf)
    for k in np.flatnonzero(moves > 0):  # across a gap to another part of the skin each takes less than half of it
        _, _, face, gap = surface.ray_cast(V[k] + 1e-5 * N[k], N[k], 0.08)
        if gap is not None:
            # and its share too where that stays, as a hand does
            most[k] = SHARE * max(gap - OPEN, 0) * (2 - moves[F[face]].mean())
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

    # on the whole KEEP of her fat stays, less of it only over a bone or a muscle that stands out
    most, floor = under(most), -under(np.maximum(room - thinnest, 0))
    least = np.maximum(floor, diffuse(KEEP * fat - np.minimum(room, FAR), EVEN / 2))

    def within(metres):
        return np.clip(metres, np.minimum(least, most) * moves, most)

    def lifted(metres):
        for _ in range(ROUND[1]):  # no edge where a limit begins
            metres = diffuse(within(metres), ROUND[0])
        out = V + diffuse(N * metres[:, None], TOGETHER)
        return (out + out[mirror] * [-1, 1, 1]) / 2

    height = (V[:, 1] - V[:, 1].min()) / np.ptp(V[:, 1])
    even = np.zeros((len(levels), 3))  # metres further out at each level, at its sides, its front and its back
    trunk = np.array([limb == "trunk" for limb, *_ in levels])
    aims = sizes = np.array([asked for _, _, asked, _ in levels])
    for turn in range(ROUNDS + SETTLE):
        if turn == ROUNDS:  # what her fat refuses would leave a corner in her waist: it runs out along the trunk
            over = ndimage.gaussian_filter1d((sizes - aims)[trunk], WAIST / EVERY, axis=0, mode="nearest")
            aims, least = aims.copy(), floor
            aims[trunk] += over
        metres = more + _between(V, N, levels, even, arm) * moves
        moved, sizes = lifted(metres), np.zeros_like(aims)
        for k, (limb, share, _, behind) in enumerate(levels):
            breadth, depth, girth = _size(_section(moved, F, share, limb))
            sizes[k] = (breadth, depth) if limb == "trunk" else girth
            if limb == "trunk":
                wide, deep = (aims[k] - sizes[k]) / 2
                missing = np.array([wide, 2 * (1 - behind) * deep, 2 * behind * deep])
                # what its limits refuse is asked no further, or the skin beside it would go in for it
                stuck = [(metres[v] <= least[v] * moves[v]).all() for v in _outermost(moved, height, share, ~arm)]
                stuck[1] = stuck[2] = stuck[1] or stuck[2]
                missing[(missing < 0) & stuck] = 0
            else:
                missing = np.full(3, (aims[k, 0] - girth) / (2 * np.pi))
            even[k] = np.clip(even[k] + 0.8 * missing, -MOST, MOST)
    for limb in ("trunk", "leg", "arm"):
        mine = np.array([(*(size - asked) * 1000, share)
                         for (name, share, asked, _), size in zip(levels, sizes) if name == limb])  # fmt: skip
        what = [("breadth", 0), ("depth", 1)] if limb == "trunk" else [("girth", 0)]
        worst = [(name, *mine[np.abs(mine[:, k]).argmax()][[k, 2]]) for name, k in what]
        log(f"outline: her {limb} off what is asked by at most "
            + ", ".join(f"{by:+.1f} mm in {name} at {at:.3f} of stature" for name, by, at in worst))  # fmt: skip
    for _ in range(40):  # what now reaches into another part of the skin goes back
        crossing = meshops.crossing(moved, F)
        if not len(crossing):
            return moved
        there = np.zeros(len(V))
        there[crossing] = 1
        back = np.maximum(np.clip(3 * diffuse(there, LIMIT_EVEN), 0, 1), there)  # with the skin round it
        back = np.maximum(back, back[mirror])
        most, metres = most * (1 - 0.4 * back), metres * (1 - 0.4 * back)
        moved = lifted(metres)
    raise RuntimeError(f"Her outline crosses itself at {(moved[crossing[:5]] * 1000).round(1).tolist()} mm")

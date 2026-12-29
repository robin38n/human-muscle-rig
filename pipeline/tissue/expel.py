"""What two bones closed on goes out of them again as they part (ADR 64).

Where two bones that move against each other all but meet, or lie in each other, nothing is asked to keep clear of their
faces (`region.Region.shut`), and flesh between them comes to lie in one of them. When the bones have parted the contact
cannot hold it there: it keeps apart what is apart, and presses a point that lies inside further in. So the places on
the faces of such flesh are drawn out first, each to a plane before the nearest place at which the bone lies open, until
nothing passes through it any more and the contact takes over.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .. import meshops
from . import measure, touch

SIDE, COARSE = 8, 3  # parts that each side of a face is cut into for the places that are drawn, and to find their way
CLEAR = 0.0003  # metres before the bone to which they are drawn: there the contact begins
STEP = 0.001  # metres that they are drawn on by at most before the planes are looked for anew
ROOM = 0.004  # metres round the open faces within which a place is looked at
THROUGH = 0.008  # metres that the way out through a bone may be long
ASIDE = 0.01  # metres within which the faces of a body go out of a bone on the same way
STAYS = 0.001  # metres by which a place has to lie nearer to a face that is still closed to stay there
CELL = 0.006  # metres, of the grid by which faces near them are found
# metres round the closed faces of a bone within which what passes through it belongs to the joint: flesh that is fixed
# beside a joint reaches into it, and its faces are longer than that
RIM = 0.003


@dataclass
class Out:
    """Places on faces of soft bodies, each on its way out of a bone."""

    pairs: np.ndarray  # (n, 4) the corners of the face, and a point of the bone
    shares: np.ndarray  # (n, 4) of the corners in the place; -1 for the bone
    ways: np.ndarray  # (n, 3) out of the bone
    levels: np.ndarray  # (n,) metres along that way from which on nothing draws any more
    firm: np.ndarray  # N/m

    def pressed(self, P, stiffness=True):
        """(energy, forces (n, 4, 3), stiffness (n, 12, 12)) with the points at P: a spring that never pushes back."""
        at = np.einsum("nk,nki->ni", self.shares[:, :3], P[self.pairs[:, :3]])
        short = np.maximum(self.levels - np.einsum("ni,ni->n", at, self.ways), 0.0)
        pull = self.shares[:, :, None] * self.ways[:, None]
        g = -(self.firm * short)[:, None, None] * pull
        if not stiffness:
            return 0.5 * float((self.firm * short**2).sum()), g, None
        flat = pull.reshape(-1, 12)
        H = (self.firm * (short > 0))[:, None, None] * flat[:, :, None] * flat[:, None]
        return 0.5 * float((self.firm * short**2).sum()), g, H

    def part(self, goes, number):
        """Those with a corner that `goes` (p,), by the new `number` (p,) of each point."""
        own = goes[self.pairs].any(1)
        its = {k: getattr(self, k)[own] for k in ("shares", "ways", "levels", "firm")}
        return replace(self, pairs=np.ascontiguousarray(number[self.pairs[own]]), **its) if own.any() else None


def places(on, P, late, closed, stress, by=(), found=None):
    """The places to be drawn out (Out) of the bones' faces `late` (f,), which are left out of the contact though no
    other bone lies over them any more, with the points at P; None for none. What is nearer by STAYS to a face that is
    still `closed` (f,) stays where it is. `stress`: Pa, of the contact where it begins to press. `by`: [(points,
    number of a bone)] of flesh that is let go past a bone: it is drawn out through every face that is not closed.
    `found`: what passes through a bone (measure.crossings), including grazes between two of the places on an edge."""
    soft, body, asked = on.rigid[on.faces[:, 0]] == 0, on.body[on.faces[:, 0]], []  # (bone, flesh, where it gets out)
    if late.any():
        lowest, highest, _ = touch._boxes(P, P, on.faces)
        some = touch.around(lowest[late] - ROOM, highest[late] + ROOM, lowest, highest, CELL)
        for b in np.unique(body[late]):
            asked.append((b, some & soft & ~(on.tied[on.faces] == b).any((1, 2)), late & (body == b), False))
    for b in {b for _, b in by}:
        let = np.zeros(len(P), bool)
        let[np.concatenate([points for points, other in by if other == b])] = True
        fixed = (on.tied[on.faces] == b).any(2) & ~let[on.faces]
        asked.append((b, soft & let[on.faces].any(1) & ~fixed.any(1), (body == b) & ~closed, True))
    out = []
    missed = _missed(on, P, found) if asked and found is not None and len(found) else {}
    for b, own, open_, released in asked:
        for m in np.unique(body[own]):
            gates = open_
            if on.inside and not released:  # flesh let by a bone may still use all its open faces
                gates = open_ & (on.bare | on.inside.get(m, False))
            pair = on, P, own & (body == m), body == m, body == b, gates, closed & (body == b), stress
            one = _drawn(*pair, extra=missed.get((m, b), ()))
            if one is None and found is not None and len(found):
                one = _drawn(*pair, found)
            if one is not None:
                out.append(one)
    return Out(*(np.ascontiguousarray(np.concatenate(q)) for q in zip(*out))) if out else None


def _crossed(P, edges, corners):
    """Share along each edge at which it crosses its face and the sign of the crossing (positive on leaving).
    measure.crossings has excluded parallel edges."""
    p, q = np.moveaxis(P[edges], 1, 0)
    a, b, c = np.moveaxis(P[corners], 1, 0)
    normal = np.cross(b - a, c - a)
    sense = np.einsum("ni,ni->n", q - p, normal)
    return np.einsum("ni,ni->n", a - p, normal) / sense, sense


def _missed(on, P, found):
    """{(flesh, bone): [(edge, share along it)]} in the middle of each stretch inside a bone between samples of
    `_spread`. Both faces beside the edge may already be drawn elsewhere, as on the triceps over the humerus."""
    edges, faces = found.T
    corners = on.faces[faces]
    take = (on.rigid[on.edges[edges, 0]] == 0) & (on.rigid[corners[:, 0]] > 0)
    if take.sum() < 2:
        return {}
    edges, corners = edges[take], corners[take]
    bone = on.body[corners[:, 0]]
    at, sense = _crossed(P, on.edges[edges], corners)
    order = np.lexsort((at, bone, edges))
    i, j = order[:-1], order[1:]
    # Pair an entry with its next exit, also where an edge passes through the same bone twice.
    inside = (edges[i] == edges[j]) & (bone[i] == bone[j]) & (sense[i] < 0) & (sense[j] > 0)
    between = (at[i] < at[j]) & (np.floor(SIDE * at[i]) + 1 >= SIDE * at[j])
    out = {}
    for k in np.flatnonzero(inside & between):
        edge = on.edges[edges[i[k]]]
        pair = on.body[edge[0]], bone[i[k]]
        out.setdefault(pair, []).append((edge, (at[i[k]] + at[j[k]]) / 2))
    return out


def within(on, P, found, late):
    """{body: (f,) which faces of bone lie inside this body} among `late` (f,): beside those that the flesh passes
    through by the crossings `found` (measure.crossings), and on from there. The contact knows no side: met from
    within, such a face would hold the flesh in the bone."""
    out, body = {}, on.body[on.faces[:, 0]]
    ours, theirs = on.edges[found[:, 0]], on.faces[found[:, 1]]
    hard = on.rigid[ours[:, 0]] > 0
    bone, flesh = (np.where(hard, *(on.body[q[:, 0]] for q in pair)) for pair in ((ours, theirs), (theirs, ours)))
    for b, m in np.unique(np.stack([bone, flesh], axis=1)[on.rigid[ours[:, 0]] != on.rigid[theirs[:, 0]]], axis=0):
        those = (bone == b) & (flesh == m)
        reached = np.zeros(len(P), bool)
        reached[ours[those & hard]] = reached[theirs[those & ~hard]] = True
        rest, its = late & (body == b), on.faces[body == m]
        while (ring := np.flatnonzero(rest & reached[on.faces].any(1))).size:
            rest[ring], reached[:] = False, False
            ring = ring[measure.winding(P[on.faces[ring]].mean(1), P, its) > 0.5]
            if len(ring):
                if m not in out:
                    out[m] = np.zeros(len(on.faces), bool)
                out[m][ring] = reached[on.faces[ring]] = True
    return out or None


def _grazed(on, P, found, own, bone):
    """(faces, shares (n, 3) of their corners) of the places on the faces `own` (f,) half way between those at which an
    edge of them goes into the `bone` (f,) and out again, or edges of the bone go through one. A rim that only grazes
    another has none of the places in it that are spread over a face, and stayed caught by its edges alone."""
    faces, shares = [], []
    ours, theirs = on.edges[found[:, 0]], on.faces[found[:, 1]]
    for e in np.unique(found[bone[found[:, 1]], 0]):
        some, (u, v) = (found[:, 0] == e) & bone[found[:, 1]], on.edges[e]
        beside = np.flatnonzero(own & (on.faces == u).any(1) & (on.faces == v).any(1))
        if some.sum() > 1 and len(beside):
            way = _crossed(P, ours[some], theirs[some])[0]
            half, corners = (way.min() + way.max()) / 2, on.faces[beside[0]]
            faces.append(beside[0])
            shares.append(np.where(corners == u, 1 - half, np.where(corners == v, half, 0.0)))
    points = np.unique(on.faces[bone])
    hard = np.isin(ours[:, 0], points)
    for f in np.unique(found[hard & own[found[:, 1]], 1]):
        some = hard & (found[:, 1] == f)
        if some.sum() > 1:
            way, (p, q) = _crossed(P, ours[some], theirs[some])[0][:, None], np.moveaxis(P[ours[some]], 1, 0)
            middle = (p + way * (q - p)).mean(0)
            faces.append(f)
            shares.append(
                np.linalg.lstsq(np.vstack([P[on.faces[f]].T, np.ones(3)]), np.append(middle, 1.0), rcond=None)[0]
            )
    return np.array(faces, int), np.array(shares).reshape(-1, 3)


def _drawn(on, P, own, flesh, bone, open_, shut, stress, found=(), extra=()):
    """What an Out holds of the faces `own` (f,) of one body of `flesh` (f,) that lie in a `bone` (f,), on their way
    through those of its faces that are `open_` (f,), None for none. `extra`: samples between the regular ones.
    `found`: only of the places by its crossings, as a last resort."""
    if len(found):
        grazed = _grazed(on, P, found, own, bone)
        own = own & np.isin(np.arange(len(own)), grazed[0])
    own, open_, shut = (np.flatnonzero(q) for q in (own, open_, shut))
    if not len(own) or not len(open_):
        return None
    corners, gates = P[on.faces[own]], P[on.faces[open_]]
    lowest, highest = gates.min((0, 1)) - ROOM, gates.max((0, 1)) + ROOM
    near = ((corners.max(1) > lowest) & (corners.min(1) < highest)).all(1)
    own, corners = own[near], corners[near]
    if not len(own):
        return None
    shares, body = _spread(SIDE), P[on.faces[flesh]]
    count, face = len(shares), np.repeat(np.arange(len(own)), len(shares))
    regular = len(face)
    shares = np.tile(shares, (len(own), 1))
    if len(found):
        there = np.isin(grazed[0], own)  # each stands for its whole face, as no other place does
        face, shares, count = np.searchsorted(own, grazed[0][there]), grazed[1][there], 1
    elif extra:
        # Share the same area among all the samples, including the ones on missed edges of this face.
        triangles, faces, weights = on.faces[own], [face], [shares]
        for (u, v), t in extra:
            beside = np.flatnonzero((triangles == u).any(1) & (triangles == v).any(1))
            faces.append(beside)
            weights.append((triangles[beside] == u) * (1 - t) + (triangles[beside] == v) * t)
        face, shares = np.concatenate(faces), np.concatenate(weights)
        count = np.bincount(face)
    Q = np.einsum("nk,nki->ni", shares, corners[face])
    ways, far, of = _back(corners, body, gates)[face], np.full(len(Q), np.inf), np.zeros(len(Q), np.intp)
    if len(some := np.flatnonzero(ways.any(1))):
        far[some], of[some] = _leaves(Q[some], ways[some], gates, body)
    # what lies in the bone without such a way goes to the nearest place at which it is open, if not against the others
    lost, middle = np.flatnonzero(np.isinf(far) & ((Q > lowest) & (Q < highest)).all(1)), gates.mean(1)
    if len(lost):
        reach = ROOM + float(np.linalg.norm(gates - middle[:, None], axis=2).max())
        lost = lost[np.isfinite(cKDTree(middle).query(Q[lost], distance_upper_bound=reach)[0])]
    if len(lost):
        d, to, which = _nearest(Q[lost], P, on.faces[open_])
        T = gates[which]
        flat = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-300)
        way = np.where((d > 1e-6)[:, None], (to - Q[lost]) / np.maximum(d, 1e-300)[:, None], flat)
        fits = np.flatnonzero((d < ROOM) & (np.einsum("ni,ni->n", way, ways[lost]) >= 0))
        fits = fits[measure.winding(Q[lost[fits]], P, on.faces[bone]) > 0.5]
        far[lost[fits]], of[lost[fits]], ways[lost[fits]] = d[fits], which[fits], way[fits]
    due = np.flatnonzero(np.isfinite(far))
    if len(shut) and len(due):
        due = due[_nearest(Q[due], P, on.faces[shut])[0] + STAYS >= far[due]]
    # Where no regular place is drawn, keep _grazed: its places stand for their whole faces.
    if not len(due) or (extra and due[0] >= regular):
        return None
    levels = np.einsum("ni,ni->n", Q[due], ways[due]) + np.minimum(far[due] + CLEAR, STEP)
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    pairs = np.concatenate([on.faces[own[face[due]]], on.faces[open_[of[due]], :1]], axis=1)
    held = np.concatenate([shares[due], np.full((len(due), 1), -1.0)], axis=1)
    return pairs, held, ways[due], levels, (area / count)[face[due]] * stress / CLEAR


def _spread(side):
    """(n, 3) shares of a face's corners in places spread evenly over it, its sides cut into so many parts."""
    i, j = np.array([(i, j) for i in range(side + 1) for j in range(side + 1 - i)]).T
    return np.stack([side - i - j, i, j], axis=1) / side


def _back(corners, body, gates):
    """(n, 3) the way on which each of the faces `corners` (n, 3, 3) of a `body` (m, 3, 3) goes out of a bone that is
    open at the `gates` (k, 3, 3): back into its own flesh, as the others round it do; 0 where none of them has to.
    Over a thin rim the nearest way out leads half of a face to one side and half to the other, and it stayed caught.
    So those that lie together all go to the side from which most of them have the shorter way."""
    flat = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size, middle, shares = np.linalg.norm(flat, axis=1), corners.mean(1), _spread(COARSE)
    back = -flat / np.maximum(size, 1e-300)[:, None]
    Q = np.einsum("sk,fki->fsi", shares, corners).reshape(-1, 3)
    far = _leaves(Q, np.repeat(back, len(shares), axis=0), gates, body)[0].reshape(-1, len(shares))
    worth = size * (1 / (far + 2 * CLEAR) ** 2).mean(1)
    some = np.flatnonzero(worth > 0)
    if not len(some):
        return np.zeros_like(back)
    tree = cKDTree(middle[some])
    group = connected_components(tree.sparse_distance_matrix(tree, ASIDE), directed=False)[1]
    whole = np.stack([np.bincount(group, worth[some] * back[some, k]) for k in range(3)], axis=1)
    some = some[np.einsum("ni,ni->n", back[some], whole[group]) > 0]
    d = np.linalg.norm(middle[:, None] - middle[some], axis=2)
    out = (np.exp(-((d / ASIDE) ** 2)) * (d < 2 * ASIDE) * worth[some]) @ back[some]
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-300)


def _leaves(Q, ways, gates, body):
    """(metres (n,) along its way (n, 3) after which each point of Q is out of the bone, inf for none within THROUGH;
    by which of the `gates` (k, 3, 3)). Only a bone that lies in the `body` (m, 3, 3) of the points counts, not one
    that the way comes to when it has left that."""
    t, out, which = _along(Q, ways, gates)
    own, leaves, _ = _along(Q, ways, body)
    ends = np.where(leaves & (own > -1e-6), own, np.inf).min(1, keepdims=True)
    stop = np.where(~out & (t >= ends), t, THROUGH).min(1, keepdims=True)
    t = np.where(out & (t > -CLEAR) & (t < stop), t, -np.inf)
    last = np.arange(len(Q)), t.argmax(1)
    return np.where(np.isfinite(t[last]), t[last], np.inf), which[last]


def _along(Q, ways, T, around=32):
    """(metres (n, k) along its way (n, 3) at which each point of Q passes through the faces T nearest to it, NaN for a
    miss; whether it goes out of a body there; which they are)."""
    k = min(around, len(T))
    which = cKDTree(T.mean(1)).query(Q + ways * THROUGH / 2, k=k)[1].reshape(len(Q), k)
    a, b, c = np.moveaxis(T[which], 2, 0)
    dot = lambda x, y: np.einsum("nki,nki->nk", x, y)  # noqa: E731
    flat, way = np.cross(b - a, c - a), np.broadcast_to(ways[:, None], a.shape)
    rise, size = dot(flat, way), np.maximum(dot(flat, flat), 1e-300)
    level = np.abs(rise) <= 1e-9 * np.sqrt(size)
    t = dot(flat, a - Q[:, None]) / np.where(level, 1.0, rise)
    at = Q[:, None] + t[:, :, None] * way - a
    s, r = dot(flat, np.cross(at, c - a)) / size, dot(flat, np.cross(b - a, at)) / size
    return np.where(~level & (s >= -1e-9) & (r >= -1e-9) & (s + r <= 1 + 1e-9), t, np.nan), rise > 0, which


def at_joints(on, P, found, gives=None, parted=None, tight=None):
    """(n,) which of the crossings `found` (measure.crossings) are of flesh with a bone where there is no room for it:
    within RIM of the bone's closed faces, those that are `bare`, or of those (f,) near which another bone leaves too
    little (region.WIDER): the `parted` ones, and for flesh that `gives` (p,) the `tight` ones as well."""
    ours, theirs = on.edges[found[:, 0]], on.faces[found[:, 1]]
    edge = on.rigid[ours[:, 0]] > 0
    # An intersection can be a whole face away from its centre. crossings has excluded parallel edges.
    p, q = P[ours[:, 0]], P[ours[:, 1]]
    a, b, c = (P[theirs[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    along = ((a - p) * normal).sum(1) / ((q - p) * normal).sum(1)
    at = p + along[:, None] * (q - p)
    bones = np.where(edge, on.body[ours[:, 0]], on.body[theirs[:, 0]])
    out, soft = np.zeros(len(found), bool), np.zeros(len(found), bool)
    if tight is not None and gives is not None:
        soft = gives[ours].any(1) | gives[theirs].any(1)
    shuts = on.bare if parted is None else on.bare | parted
    for b in np.unique(bones[edge | (on.rigid[theirs[:, 0]] > 0)]):
        for faces, some in ((shuts, bones == b), (tight, (bones == b) & soft)):
            shut = on.faces[faces & (on.body[on.faces[:, 0]] == b)] if some.any() else ()
            if len(shut):
                # Bound each triangle by a ball, then measure to the triangle itself.
                T = P[shut]
                middle = T.mean(1)
                radius = np.linalg.norm(T - middle[:, None], axis=2).max(1)
                hits = cKDTree(at[some]).query_ball_point(middle, radius + RIM)
                i = np.repeat(np.arange(len(T)), [len(h) for h in hits])
                if len(i):
                    j = np.flatnonzero(some)[np.concatenate(hits).astype(np.intp)]
                    near = meshops.on_triangles(at[j], T[i])
                    out[j[np.linalg.norm(near - at[j], axis=1) < RIM]] = True
    return out


def _nearest(Q, P, faces, around=12):
    """(metres, place, which) of the `faces` is nearest to each of the points Q, asked of those with the nearest
    middles."""
    T, k = P[faces], min(around, len(faces))
    which = cKDTree(T.mean(1)).query(Q, k=k)[1].reshape(len(Q), k)
    to = meshops.on_triangles(np.repeat(Q, k, axis=0), T[which.ravel()]).reshape(len(Q), k, 3)
    d = np.linalg.norm(to - Q[:, None], axis=2)
    best = d.argmin(1), np.arange(len(Q))
    return d[best[1], best[0]], to[best[1], best[0]], which[best[1], best[0]]

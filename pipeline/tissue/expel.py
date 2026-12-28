"""What two bones closed on goes out of them again as they part (ADR 62).

Where two bones that move against each other all but meet, or lie in each other, nothing is asked to keep clear of their
faces (`region.Region.shut`), and flesh between them comes to lie in one of them. When the bones have parted the contact
cannot hold it there: it keeps apart what is apart, and presses a point that lies inside further in. So the places on
the faces of such flesh are drawn out first, each to a plane before the nearest place at which the bone lies open, until
nothing passes through it any more and the contact takes over.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from .. import meshops
from . import measure, touch

SIDE = 8  # parts that each side of a face is cut into for the places that are drawn
CLEAR = 0.0003  # metres before the bone to which they are drawn: there the contact begins
STEP = 0.001  # metres that they are drawn on by at most before the planes are looked for anew
ROOM = 0.004  # metres round the open faces within which a place is looked at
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


def places(on, P, late, closed, stress, by=()):
    """The places to be drawn out (Out) of the bones' faces `late` (f,), which are left out of the contact though no
    other bone lies over them any more, with the points at P; None for none. What is nearer by STAYS to a face that is
    still `closed` (f,) stays where it is. `stress`: Pa, of the contact where it begins to press. `by`: [(points,
    number of a bone)] of flesh that is let go past a bone: it is drawn out through every face that is not closed."""
    soft, body, asked = on.rigid[on.faces[:, 0]] == 0, on.body[on.faces[:, 0]], []  # (bone, flesh, where it gets out)
    if late.any():
        lowest, highest, _ = touch._boxes(P, P, on.faces)
        some = touch.around(lowest[late] - ROOM, highest[late] + ROOM, lowest, highest, CELL)
        for b in np.unique(body[late]):
            asked.append((b, some & soft & ~(on.tied[on.faces] == b).any((1, 2)), late & (body == b)))
    for b in {b for _, b in by}:
        let = np.zeros(len(P), bool)
        let[np.concatenate([points for points, other in by if other == b])] = True
        fixed = (on.tied[on.faces] == b).any(2) & ~let[on.faces]
        asked.append((b, soft & let[on.faces].any(1) & ~fixed.any(1), (body == b) & ~closed))
    out = [_drawn(on, P, own, body == b, open_, closed & (body == b), stress) for b, own, open_ in asked]
    out = [one for one in out if one is not None]
    return Out(*(np.ascontiguousarray(np.concatenate(q)) for q in zip(*out))) if out else None


def _drawn(on, P, own, bone, open_, shut, stress):
    """What an Out holds of the faces `own` (f,) of flesh that lie in a `bone` (f,), on their way through those of its
    faces that are `open_` (f,), None for none."""
    i, j = np.array([(i, j) for i in range(SIDE + 1) for j in range(SIDE + 1 - i)]).T
    shares = np.stack([SIDE - i - j, i, j], axis=1) / SIDE
    own, open_, shut = (np.flatnonzero(q) for q in (own, open_, shut))
    if not len(own) or not len(open_):
        return None
    corners, ends = P[on.faces[own]], P[on.faces[open_]].reshape(-1, 3)
    Q = np.einsum("sk,fki->fsi", shares, corners).reshape(-1, 3)
    face, place = np.repeat(np.arange(len(own)), len(shares)), np.tile(np.arange(len(shares)), len(own))
    near = np.flatnonzero(((Q > ends.min(0) - ROOM) & (Q < ends.max(0) + ROOM)).all(1))
    if not len(near):
        return None
    far, to, of = _nearest(Q[near], P, on.faces[open_])
    goes = far < ROOM
    if len(shut):
        goes &= _nearest(Q[near], P, on.faces[shut])[0] + STAYS >= far
    near, far, to, of = (a[goes] for a in (near, far, to, of))
    inside = measure.winding(Q[near], P, on.faces[bone]) > 0.5
    due = inside | (far < CLEAR)
    near, far, to, of, inside = (a[due] for a in (near, far, to, of, inside))
    if not len(near):
        return None
    T = P[on.faces[open_[of]]]
    flat = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-300)
    ways = np.where(inside[:, None], to - Q[near], Q[near] - to) / np.maximum(far, 1e-300)[:, None]
    ways = np.where((far > 1e-6)[:, None], ways, flat)
    now = np.einsum("ni,ni->n", Q[near], ways)
    levels = np.minimum(np.einsum("ni,ni->n", to, ways) + CLEAR, now + STEP)
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    pairs = np.concatenate([on.faces[own[face[near]]], on.faces[open_[of], :1]], axis=1)
    held = np.concatenate([shares[place[near]], np.full((len(near), 1), -1.0)], axis=1)
    return pairs, held, ways, levels, area[face[near]] / len(shares) * stress / CLEAR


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

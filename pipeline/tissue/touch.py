import weakref
from dataclasses import dataclass, field

import numpy as np
import warp as wp

from . import contact, device
from .contact import EDGE, FACE, SLACK
from .contact import PARALLEL as PARALLEL
from .elements import Matrix, Vector, f
from .near import Search

TIES = 8
SIDES = np.array([[0, 1], [1, 2], [2, 0]])
REUSE, MARGIN = 0.00009, 0.00002
RUN = 4096
ACROSS = 2 * np.sqrt(3)


@dataclass
class Surfaces:
    faces: np.ndarray
    edges: np.ndarray
    body: np.ndarray
    rigid: np.ndarray
    tied: np.ndarray
    reach: np.ndarray
    area: np.ndarray
    edge_area: np.ndarray
    length: np.ndarray
    gives: np.ndarray
    bare: np.ndarray = None
    inside: dict = None
    tight: np.ndarray = None
    sent: device.Mirror = field(default_factory=device.Mirror, repr=False)
    _lists: dict = field(default_factory=dict, repr=False)
    _gone = None, None, None, None

    @classmethod
    def of(cls, X, faces, body, rigid, tied, reach):
        faces = np.ascontiguousarray(faces, np.int64)
        edges = np.unique(
            np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0
        )
        whole = np.linalg.norm(np.cross(X[faces[:, 1]] - X[faces[:, 0]], X[faces[:, 2]] - X[faces[:, 0]]), axis=1) / 2
        area = np.bincount(faces.ravel(), np.repeat(whole / 3, 3), len(X))
        key = lambda e: np.minimum(e[:, 0], e[:, 1]) * len(X) + np.maximum(e[:, 0], e[:, 1])  # noqa: E731
        of_edge = np.zeros(len(edges))
        for side in ([0, 1], [1, 2], [2, 0]):
            of_edge += np.bincount(np.searchsorted(key(edges), key(faces[:, side])), whole / 3, len(edges))
        length = np.linalg.norm(X[edges[:, 1]] - X[edges[:, 0]], axis=1)
        bonds = np.full((len(X), TIES), -1)
        bonds[:, : np.shape(tied)[1]] = tied
        of = lambda a, kind: np.ascontiguousarray(a, kind)  # noqa: E731
        return cls(faces, of(edges, np.int64), of(body, np.int64), of(rigid, np.int64), of(bonds, np.int64),
                   of(reach, np.float64), area, of_edge, length, np.zeros(len(X), bool))  # fmt: skip

    def __getstate__(self):
        return {key: value for key, value in vars(self).items() if key != "_gone"} | {"_lists": {}}

    def changed(self):
        self.sent, self._lists = device.Mirror(), {}

    def retied(self):
        for lists in self._lists.values():
            lists.forget()

    @property
    def lists(self):
        here = device.here().alias
        if here not in self._lists:
            self._lists[here] = Lists(weakref.proxy(self))
        return self._lists[here]

    def all_bare(self):
        return np.logical_or.reduce([self.bare, *self.inside.values()]) if self.inside else self.bare

    def _covered(self, bare):
        points, left = np.zeros(len(self.body), bool), self.faces[~bare]
        points[self.faces[bare]] = True
        some, beside = np.flatnonzero(points[self.edges].all(1)), left[points[left].sum(1) > 1]
        points[left] = False
        edges = np.zeros(len(self.edges), bool)
        edges[some] = ~np.isin(self.key(self.edges[some]), self.key(beside[:, SIDES]))
        return points, edges, bare

    def covered(self):
        given = self.bare, self.inside, self.tight
        if self._gone[3] is None or any(one is not other for one, other in zip(given, self._gone)):
            shared = self._covered(self.bare) if self.bare is not None and self.bare.any() else None
            inside = {m: self._covered(self.bare | faces) for m, faces in (self.inside or {}).items()}
            tight = self._covered(self.bare | self.tight) if self.tight is not None and self.tight.any() else None
            self._gone = *given, (shared, inside, tight)
        return self._gone[3]

    def key(self, edges):
        return edges.min(-1) * len(self.body) + edges.max(-1)


class Lists:
    def __init__(self, on):
        self.on, self.search, s = on, Search(on), contact.Surface()
        s.reach, s.area = on.sent("reach", on.reach, f), on.sent("area", on.area, f)
        s.edge_area, s.length = on.sent("edge_area", on.edge_area, f), on.sent("length", on.length, f)
        s.rigid = on.sent("rigid", on.rigid, wp.int32)
        self.surface, self.tiny = s, device.given(np.full(len(on.body), 1e-9), f)
        self.least = float(on.reach[on.area > 0].min(initial=np.inf))
        self.none, self.all = device.zeros(0, Vector), device.zeros(0, wp.int32)
        self.forget()

    def forget(self):
        self.near = self.before = self.short = self.search.ruled = None

    def _fitted(self, x, within, move=None):
        moved, drift = self.none if move is None else move, np.inf
        if self.near is not None and self.near.ruled is self.on.covered():
            told, before = device.zeros(2, f), self.none if self.before is None else self.before
            device.run(contact.outside, len(x), x, moved, within, self.near.low, self.near.high, before, told)
            left, drift = told.numpy()
            if not left:
                return drift if self.before is not None else np.inf
        self.near, self.before = self.search.near(x, moved, within), None
        self.surface.pairs, self.surface.sides = self.near.pairs, self.near.sides
        self.surface.faces = self.near.faces
        return np.inf

    def _closer(self, x, which, many, margin):
        count, found = device.zeros(1, wp.int32), device.empty(many, wp.int32)
        device.listed(contact.closing, many, self.surface, x, which, margin, count=count, lists=[found])
        return device.cut(found, 0, device.number(count))

    def shortened(self, x):
        if self._fitted(x, self.surface.reach) > REUSE:
            self.short, self.before = self._closer(x, self.all, self.near.many, ACROSS * REUSE + MARGIN), x
        return self.short

    def rows(self, which):
        out = device.empty((len(which), 4), wp.int32)
        device.run(contact.rows, len(which), self.near.pairs, which, out)
        return out.numpy()

    def within(self, x, margin):
        short = self.shortened(x)
        return self.rows(self._closer(x, short, len(short), margin))

    def press(self, x, size, told, pushed):
        self.surface.size, which, none = size, self.shortened(x), self.all
        nothing = none, device.zeros((0, 4), wp.int32), *[device.zeros((0, 0), Matrix)] * 2
        device.run(contact.press, len(which), self.surface, x, which, told, pushed, *nothing)

    def bend(self, x, size, many, soft):
        self.surface.size, which, count = size, self.shortened(x), device.zeros(1, wp.int32)
        points = device.empty((many, 4), wp.int32)
        sharp, projected = (device.empty((many if asked else 0, 10), Matrix) for asked in (True, soft))
        given = device.zeros(0, f), self.none, count, points, sharp, projected
        device.run(contact.bend, len(which), self.surface, x, which, *given)
        return points, sharp, projected

    def _near_enough(self, move, drift):
        speed = 1.5 * ACROSS * np.abs(move).max(initial=0)
        return drift <= REUSE and speed <= (1 - SLACK) * (self.least + ACROSS * (REUSE - drift))

    def advance(self, x, move, bow=None, told=None):
        told = device.given(np.array([1.0, 0.0]), f) if told is None else told
        X, D = self.on.sent("P", x, Vector), device.given(move, Vector)
        far = device.zeros(0, f) if bow is None else device.given(bow, f)
        drift = self._fitted(X, self.tiny if bow is None else device.given(2 * bow + 1e-9, f), D)
        which = self.short if bow is None and self._near_enough(move, drift) else self.all
        many = len(which) if which is self.short else self.near.many
        found, times = device.empty(many, wp.int32), device.empty(many, f)
        device.listed(contact.advance, many, self.surface, X, D, far, which, count=told, lists=[found, times])
        least, count = told.numpy()
        return float(least), (self.near, found, times, int(count))

    def met(self, way):
        near, found, times, many = way
        found, times = found.numpy()[:many], times.numpy()[:many]
        order = np.argsort(found)
        found, kinds = found[order], np.where(found[order] < near.faces, FACE, EDGE)
        run = (found - near.faces * kinds) // RUN + len(found) * kinds
        met = [np.minimum.accumulate(own) for own in np.split(times[order], np.flatnonzero(np.diff(run)) + 1)]
        times = np.concatenate(met)
        some = np.flatnonzero(times < 1)
        pairs = device.empty((len(some), 4), wp.int32)
        device.run(contact.rows, len(some), near.pairs, device.given(found[some], wp.int32), pairs)
        return pairs.numpy(), kinds[some], times[some]

    def pressing(self, x):
        X = self.on.sent("P", x, Vector)
        which = self.shortened(X)
        pairs, kinds = self.rows(which), np.where(which.numpy() < self.near.faces, FACE, EDGE)
        far = np.empty(len(pairs))
        for kind in (FACE, EDGE):
            far[kinds == kind] = distances(kind, x, pairs[kinds == kind])
        near = far < self.on.reach[pairs].min(1, initial=np.inf)
        return pairs[near], kinds[near], far[near]


def _placed(kind, x, pairs, some):
    pairs = np.reshape(pairs, (-1, 4))
    with device.on("cpu"):
        far, shares = device.zeros(len(pairs), f), device.zeros(len(pairs) * some, contact.Arms)
        ways = device.zeros(len(pairs) * some, wp.int32)
        given = device.given(pairs, wp.int32), device.given(x, Vector), far, shares, ways
        device.run(contact.places, len(pairs), kind, *given)
    return far.numpy(), shares.numpy(), ways.numpy()


def nearest(kind, x, pairs):
    return _placed(kind, x, pairs, True)


def distances(kind, x, pairs):
    return _placed(kind, x, pairs, False)[0]


def near(on, x, within, move=None):
    given = device.given(x, Vector), device.zeros(0, Vector) if move is None else device.given(move, Vector)
    found = on.lists.search.near(*given, device.given(np.broadcast_to(np.asarray(within, float), len(x)), f), 0.0)
    pairs, sides = found.pairs.numpy(), found.sides.numpy()
    return pairs[: found.faces], pairs[found.faces :], sides[: found.faces], sides[found.faces :]


def meeting(on, x, move, way):
    pairs, kinds, t = on.lists.met(way)
    faces = kinds == FACE
    one = np.where(faces, pairs[:, 0], pairs[:, 0].astype(np.int64) * len(x) + pairs[:, 1])
    other = on.body[np.where(faces, pairs[:, 1], pairs[:, 2])]
    order = np.lexsort((t, other, one, kinds))
    first = np.ones(len(order), bool)
    first[1:] = np.diff(np.stack([kinds, one, other])[:, order], axis=1).any(0)
    some = order[first]
    pairs, kinds, t = pairs[some], kinds[some], t[some]
    share, gap = np.empty((len(some), 4)), np.empty(len(some))
    at = x[pairs] + t[:, None, None] * move[pairs]
    for kind in (FACE, EDGE):
        own = np.flatnonzero(kinds == kind)
        share[own] = nearest(kind, at[own].reshape(-1, 3), np.arange(4 * len(own)))[1]
        gap[own] = distances(kind, x, pairs[own])
    way = np.einsum("nk,nki->ni", share, at)
    far = np.linalg.norm(way, axis=1)
    good = far > 1e-12
    return pairs[good], share[good], way[good] / far[good, None], gap[good], t[good]


def stopping(on, x, move, bow=None):
    pairs, _, t = on.lists.met(on.lists.advance(x, move, bow)[1])
    return pairs[int(t.argmin())].astype(np.int64) if len(t) else None

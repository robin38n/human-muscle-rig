import functools
import itertools
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .. import native, parallel
from . import law

CORNERS = np.array(list(itertools.product((0, 1), repeat=3)))


def _kuhn():
    tets = []
    for order in itertools.permutations(range(3)):
        at, way = np.zeros(3, int), [0]
        for axis in order:
            at[axis] = 1
            way.append(int(at @ [4, 2, 1]))
        even = np.linalg.det(np.eye(3)[list(order)]) > 0
        tets.append(way if even else [way[0], way[2], way[1], way[3]])
    return np.array(tets)


KUHN = _kuhn()


def locate(u):
    order = np.argsort(-u, axis=1, kind="stable")
    high, middle, low = np.take_along_axis(u, order, axis=1).T
    shares = np.stack([1 - high, high - middle, middle - low, low], axis=1)
    number = np.array([0, 1, 2, 3, 4, 5])[2 * order[:, 0] + (order[:, 1] > order[:, 2])]
    odd = np.isin(number, ODD)
    shares[odd] = shares[odd][:, [0, 2, 1, 3]]
    return number, shares


ODD = (1, 2, 5)
RUN = 512
SPARE, TOE = 0.04, 0.08
FLAT = 0.25


@dataclass
class Cells:
    X: np.ndarray
    corners: np.ndarray
    volume: np.ndarray
    S: np.ndarray
    a: np.ndarray
    k: np.ndarray
    bulk: np.ndarray
    loose: np.ndarray
    firm: np.ndarray = None
    lift: np.ndarray = None
    lifts: np.ndarray = None
    padding: np.ndarray = None

    def __post_init__(self):
        self.corners = np.ascontiguousarray(self.corners, np.int64)
        self.firm = np.zeros(len(self.corners)) if self.firm is None else self.firm
        self.lift = np.zeros(len(self.corners)) if self.lift is None else self.lift
        self.lifts = np.zeros((len(self.corners), 6)) if self.lifts is None else self.lifts
        if self.padding is not None:
            self.padding = np.ascontiguousarray(self.padding, np.float64)
        for name in ("X", "volume", "S", "a", "k", "bulk", "loose", "firm", "lift", "lifts"):
            setattr(self, name, np.ascontiguousarray(getattr(self, name), np.float64))
        on = self.volume > 0
        at = self.X[self.corners][:, KUHN]
        edges = np.where(on[..., None, None], at[:, :, 1:] - at[:, :, :1], np.eye(3))
        self.inverse = np.ascontiguousarray(np.swapaxes(np.linalg.inv(edges), -1, -2))
        self.whole = np.where(on, np.linalg.det(edges) / 6, 0.0)
        if (self.whole[on] <= 0).any():
            raise ValueError("a tetrahedron lies inside out at rest")

    def __getstate__(self):
        return {key: value for key, value in vars(self).items() if key not in ("_root", "_of", "_gather")}

    @property
    def held(self):
        return self.corners >= 0

    def support(self, stress):
        extra = np.maximum(0, self.whole - self.volume)
        self.padding = stress * np.divide(extra, self.volume, out=np.zeros_like(extra), where=self.volume > 0)


def gradients(cells, x, some=slice(None)):
    at = x[cells.corners[some]][:, KUHN]
    F = np.einsum("ctai,ctaj->ctij", at[:, :, 1:] - at[:, :, :1], cells.inverse[some])
    return np.where((cells.volume[some] > 0)[..., None, None], F, np.eye(3))


def tet_gradients(cells, x, selected):
    cube, tet = np.divmod(selected, 6)
    points = x[cells.corners[cube[:, None], KUHN[tet]]]
    F = np.einsum("nai,naj->nij", points[:, 1:] - points[:, :1], cells.inverse[cube, tet])
    return np.where((cells.volume[cube, tet] > 0)[:, None, None], F, np.eye(3))


def volumes(cells, x):
    J = np.linalg.det(gradients(cells, x))
    return J, (cells.volume * J).sum(1) / cells.volume.sum(1)


@functools.cache
def _contained():
    return native.compiled("volumes", "contained")


@dataclass
class Content:
    index: np.ndarray
    share: np.ndarray
    rest: np.ndarray
    base: np.ndarray
    target: np.ndarray

    @classmethod
    def of(cls, cells, first, gives):
        body = np.repeat(np.arange(len(first) - 1), np.diff(first))
        on = np.zeros(len(first) - 1, bool)
        on[body[gives < 1]] = True
        if not on.any():
            return None
        index = np.where(on, on.cumsum() - 1, -1)[body].astype(np.int64)
        share = np.divide(cells.volume, 6 * cells.whole, out=np.zeros_like(cells.volume), where=cells.whole > 0)
        rest = np.bincount(body, cells.volume.sum(1), minlength=len(on))[on]
        return cls(index, share, rest, rest, rest)

    def measured(self, c, x, stiffness):
        count = len(self.rest)
        total = np.zeros(count)
        gradient = np.zeros((count, len(x), 3)) if stiffness else np.empty(1)
        if kernel := _contained():
            kernel(
                len(self.index),
                c.corners,
                np.ascontiguousarray(KUHN, np.int64),
                self.index,
                np.ascontiguousarray(x, float),
                self.share,
                len(x),
                total,
                gradient,
                int(stiffness),
            )
        else:
            row, part = np.nonzero((self.index[:, None] >= 0) & (self.share > 0))
            to, nodes = self.index[row], c.corners[row[:, None], KUHN[part]]
            at, share = x[nodes], self.share[row, part]
            edges = at[:, 1:] - at[:, :1]
            total = np.bincount(to, share * np.linalg.det(edges), minlength=count)
            if stiffness:
                g = share[:, None, None] * law.cofactor(edges)
                np.add.at(gradient, (to[:, None], nodes[:, 1:]), g)
                np.add.at(gradient, (to, nodes[:, 0]), -g.sum(1))
        return total, gradient

    def part(self, cells, x, cubes, local, y):
        which = self.index[cubes]
        muscles = np.unique(which[which >= 0])
        if not len(muscles):
            return None
        to = np.full(len(self.rest) + 1, -1, np.int64)
        to[muscles] = np.arange(len(muscles))
        index = to[which]
        base = np.bincount(index[index >= 0], local.volume[index >= 0].sum(1), minlength=len(muscles))
        sub = Content(index, self.share[cubes], self.rest[muscles], base, self.target[muscles])
        sub.target += sub.measured(local, y, False)[0] - self.measured(cells, x, False)[0][muscles]
        return sub

    def pressure(self, c, x, stiffness, bulk):
        total, gradient = self.measured(c, x, stiffness)
        change, firm = total - self.target, bulk / self.rest
        p = firm * change
        energy = p @ (self.base - self.target - 0.5 * change)
        return np.append(p, 0.0)[self.index], energy, list(zip(firm, gradient)) if stiffness else []


def off(cells, J):
    held, flat = law.beyond(J - 1, SPARE, TOE)[0], law.flattened(np.maximum(J, 1e-6), FLAT)[0]
    return cells.volume * (cells.firm[:, None] * held + cells.bulk[:, None] * flat)


@functools.cache
def _straying():
    return native.compiled("volumes", "straying")


def straying(cells, x):
    if (kernel := _straying()) is None:
        return off(cells, volumes(cells, x)[0])
    out = np.empty_like(cells.volume)
    kernel(
        np.ascontiguousarray(x, float),
        cells.corners,
        np.ascontiguousarray(KUHN, np.int64),
        cells.inverse,
        cells.volume,
        cells.firm,
        cells.bulk,
        SPARE,
        TOE,
        FLAT,
        len(out),
        out,
    )
    return out


def reference(cells, x, project=True, lift=None):
    lift = cells.lift if lift is None else lift
    c = len(cells.corners)
    F, v = gradients(cells, x), cells.volume
    J = np.linalg.det(F)
    mean = (v * J).sum(1) / v.sum(1)
    cof = law.cofactor(F)
    W, P, A = law.isochoric(F.reshape(-1, 3, 3), *(q.reshape(-1, *q.shape[2:]) for q in (cells.S, cells.a, cells.k)))
    if cells.padding is not None and cells.padding.any():
        ids = np.flatnonzero(cells.padding)
        n = len(ids)
        eye = np.broadcast_to(np.eye(3), (n, 3, 3))
        value, stress, tangent = law.isochoric(F.reshape(-1, 3, 3)[ids], eye, np.empty((n, 0, 3)), np.empty((n, 0)))
        excess = np.maximum(0, value)
        weight = cells.padding.ravel()[ids]
        W[ids] += weight * excess**2
        P[ids] += (2 * weight * excess)[:, None, None] * stress
        vector = stress.reshape(n, 9)
        A[ids] += (2 * weight)[:, None, None] * (
            (value > 0)[:, None, None] * vector[:, :, None] * vector[:, None, :] + excess[:, None, None] * tangent
        )
    push = (cells.bulk - cells.loose) * (mean - 1) + lift
    held, flat_ = law.beyond(J - 1, SPARE, TOE), law.flattened(J, FLAT)
    w, w1, w2 = (cells.firm[:, None] * p + cells.bulk[:, None] * q for p, q in zip(held, flat_))
    each = cells.loose[:, None] * (J - 1) + cells.lifts + push[:, None] + w1
    energy = (v.ravel() * W).sum() + ((0.5 * cells.loose[:, None] * (J - 1) + cells.lifts) * v * (J - 1) + v * w).sum()
    energy += ((0.5 * (cells.bulk - cells.loose) * (mean - 1) + lift) * v.sum(1) * (mean - 1)).sum()
    P = P.reshape(c, 6, 3, 3) + each[..., None, None] * cof
    flat = cof.reshape(-1, 9)
    A = A + (cells.loose[:, None] + w2).reshape(-1, 1, 1) * flat[:, :, None] * flat[:, None, :]
    A += each.reshape(-1, 1, 1) * law.bent(F).reshape(-1, 9, 9)
    if project:
        A = law.positive(A)
    N = np.concatenate([-cells.inverse.sum(2, keepdims=True), cells.inverse], axis=2)
    pull = np.einsum("ct,ctij,ctaj->ctai", v, P, N)
    grow = np.einsum("ct,ctij,ctaj->ctai", v, cof, N)
    A = np.einsum("ct,ctijkl,ctaj,ctbl->ctaibk", v, A.reshape(c, 6, 3, 3, 3, 3), N, N, optimize=True)
    force, g, K = np.zeros((c, 8, 3)), np.zeros((c, 8, 3)), np.zeros((c, 8, 3, 8, 3))
    for t, tet in enumerate(KUHN):
        for a, i in enumerate(tet):
            force[:, i] += pull[:, t, a]
            g[:, i] += grow[:, t, a]
            for b, j in enumerate(tet):
                K[:, i, :, j] += A[:, t, a, :, b]
    g = g.reshape(c, 24)
    K = K.reshape(c, 24, 24) + ((cells.bulk - cells.loose) / v.sum(1))[:, None, None] * g[:, :, None] * g[:, None, :]
    total = np.zeros_like(x)
    on = cells.held
    np.add.at(total, cells.corners[on], force[on])
    return energy, total, K


@functools.cache
def _kernel():
    return native.compiled("elastic", "cells")


def evaluate(cells, x, stiffness=True, *, need_exact=True, pressure=None, defer=False):
    lift = cells.lift if pressure is None else cells.lift + pressure
    kernel = _kernel()
    if kernel is None:
        if volumes(cells, x)[0].min() <= 0:
            return np.inf, None, None, None
        if stiffness and need_exact and defer:
            energy, gradient, exact = reference(cells, x, False, lift)
            return energy, gradient, None, exact
        energy, gradient, K = reference(cells, x, lift=lift)
        exact = reference(cells, x, False, lift)[2] if stiffness and need_exact else None
        return energy, gradient, K if stiffness else None, exact
    c, x, own = len(cells.corners), np.ascontiguousarray(x, np.float64), vars(cells)
    padding = np.empty((0, 6)) if cells.padding is None else cells.padding
    if own.get("_of") is not cells.S:
        own["_root"], own["_of"] = np.cbrt(np.linalg.det(cells.S)), cells.S
    if "_gather" not in own:
        on = cells.held
        at = cells.corners[on], np.flatnonzero(on)
        own["_gather"] = sparse.csr_matrix((np.ones(len(at[0])), at), shape=(len(x), 8 * c))
    energy, force = np.empty(c), np.empty((c, 24))
    mode = (3 if need_exact else 1) if stiffness else 0
    if mode == 3 and defer:
        mode = 2
    K = np.empty((c, 24, 24) if stiffness else (1, 1, 1))
    exact = np.empty_like(K) if mode == 3 else np.empty((1, 1, 1))
    tets = np.ascontiguousarray(KUHN, np.int64)

    def evaluate_part(at):
        kernel(x, cells.corners[at], tets, cells.inverse[at], cells.volume[at], cells.S[at], cells._root[at],
               cells.a[at], cells.k[at], cells.bulk[at], cells.loose[at], cells.firm[at], padding[at],
               lift[at], cells.lifts[at], SPARE, TOE, FLAT, law.TOES, mode,
               energy[at], force[at], K[at], exact[at])  # fmt: skip

    if parallel.cores() == 1 or c <= RUN:
        evaluate_part(slice(None))
    else:
        parallel.tmap(evaluate_part, parallel.runs(c, RUN))
    if not np.isfinite(total := float(energy.sum())):
        return np.inf, None, None, None
    gradient = cells._gather @ force.reshape(8 * c, 3)
    if mode == 2:
        return total, gradient, None, K
    return total, gradient, K if stiffness else None, exact if mode == 3 else None


KEPT = 0.2


def _polynomial(cells, x, move):
    F, D = gradients(cells, x), gradients(cells, x + move) - gradients(cells, x)
    return np.stack([np.linalg.det(F), (law.cofactor(F) * D).sum((2, 3)), (law.cofactor(D) * F).sum((2, 3)),
                     np.linalg.det(D)])  # fmt: skip


@functools.cache
def _keeps():
    return native.compiled("volumes", "keeps")


def safe_step(cells, x, move, rounds=60):
    if (kernel := _keeps()) is not None and len(cells.corners):
        x, move = (np.ascontiguousarray(q, np.float64) for q in (x, move))
        given = x, move, cells.corners, np.ascontiguousarray(KUHN, np.int64), cells.inverse, cells.volume, KEPT
        runs = parallel.runs(len(cells.corners), RUN)
        return float(min(parallel.tmap(lambda part: kernel(*given, part.start, part.stop), runs)))
    c = _polynomial(cells, x, move).reshape(4, -1)
    c = c[:, (cells.volume > 0).ravel()]
    slope = np.abs(c[1]) + 2 * np.abs(c[2]) + 3 * np.abs(c[3])
    t = np.zeros(c.shape[1])
    open_ = np.flatnonzero((1 - KEPT) * c[0] < slope)
    t[:] = 1.0
    t[open_] = 0.0
    for _ in range(rounds):
        if not len(open_):
            break
        a, at = c[:, open_], t[open_]
        left = a[0] * (1 - KEPT) + at * (a[1] + at * (a[2] + at * a[3]))
        ahead = np.minimum(at + np.maximum(left, 0) / slope[open_], 1.0)
        t[open_] = ahead
        open_ = open_[(ahead < 1) & (ahead - at > 1e-6 * ahead)]
    return float(t.min(initial=1.0))

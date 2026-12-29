"""Volume elements of soft tissue: cubes of six tetrahedra whose mean change of volume is held (ADR 63).

A cube is cut along its diagonal from corner 0 to corner 7 into the six tetrahedra of `KUHN`; corner 4i + 2j + k lies at
(i, j, k). A tetrahedron outside the tissue has no volume and is left out, one that the surface cuts has the volume
the tissue fills of it. Linear tetrahedra that each keep their volume lock, so the volume term is

    sum over cubes of (bulk - loose)/2 v (mean J - 1)^2 + sum over tetrahedra of loose/2 v (J - 1)^2,

the mixed form with one pressure p = bulk (1 - mean J) a cube, eliminated, and with `loose` holding the tetrahedra to
the mean of their cube. That has to be weak: at 0.4 of `bulk` a bar two cubes thick was 40 times too stiff to bend, at
0.003 twice. So that no tetrahedron strays far, one that gives or takes more than SPARE of its volume is held by `firm`,
and one that is pressed to less than FLAT of it by what grows without end: flesh between closing bones was pressed to
0.002 of its volume, from where every step that does not turn it inside out is as small.
"""

import ctypes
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
    """The tetrahedron of a cube that holds each point u (n, 3), 0 to 1 along every side, and the point's shares (n, 4)
    of its four corners as KUHN lists them: none is negative, and they carry every affine motion exactly."""
    order = np.argsort(-u, axis=1, kind="stable")
    high, middle, low = np.take_along_axis(u, order, axis=1).T
    shares = np.stack([1 - high, high - middle, middle - low, low], axis=1)
    number = np.array([0, 1, 2, 3, 4, 5])[2 * order[:, 0] + (order[:, 1] > order[:, 2])]
    odd = np.isin(number, ODD)
    shares[odd] = shares[odd][:, [0, 2, 1, 3]]
    return number, shares


# those of KUHN, in the order of itertools.permutations, whose two middle corners change places
ODD = (1, 2, 5)
RUN = 512  # cubes a thread looks at at once
# share of its volume that a tetrahedron may give to the others of its cube, and over how much more `firm` comes in: the
# limit for the 99th percentile is 0.08. Where it comes in at once, over 0.02, a step shoots past it in a few cubes and
# is cut to a tenth for all of them: a place took 65 steps to come to rest, and 45 with this
SPARE, TOE = 0.04, 0.08
FLAT = 0.25  # share of its volume below which a tetrahedron resists being pressed flat, by `bulk` at first


@dataclass
class Cells:
    """The cubes of one or more bodies on common nodes."""

    X: np.ndarray  # (n, 3) nodes at rest
    corners: np.ndarray  # (c, 8) nodes of each cube, -1 where no tetrahedron asks for one
    volume: np.ndarray  # (c, 6) tissue in each tetrahedron, 0 for one that is left out
    S: np.ndarray  # (c, 6, 3, 3) matrix, as law.matrix gives it
    a: np.ndarray  # (c, 6, 2, 3) fibres of muscle and tendon
    k: np.ndarray  # (c, 6, 2)
    bulk: np.ndarray  # (c,) stiffness against a change of the cube's volume
    loose: np.ndarray  # (c,) the same of each of its tetrahedra
    firm: np.ndarray = None  # (c,) and that of one which is off by more than SPARE; None for none
    # pressures (c,) and (c, 6) that go with a cube and a tetrahedron beside what their volumes ask for (equilibrium.py)
    lift: np.ndarray = None
    lifts: np.ndarray = None

    def __post_init__(self):
        self.corners = np.ascontiguousarray(self.corners, np.int64)
        self.firm = np.zeros(len(self.corners)) if self.firm is None else self.firm
        self.lift = np.zeros(len(self.corners)) if self.lift is None else self.lift
        self.lifts = np.zeros((len(self.corners), 6)) if self.lifts is None else self.lifts
        for name in ("X", "volume", "S", "a", "k", "bulk", "loose", "firm", "lift", "lifts"):
            setattr(self, name, np.ascontiguousarray(getattr(self, name), np.float64))
        on = self.volume > 0
        at = self.X[self.corners][:, KUHN]  # a corner that is -1 is read only where no volume asks for it
        edges = np.where(on[..., None, None], at[:, :, 1:] - at[:, :, :1], np.eye(3))
        # rows are the gradients of the shape functions of the last three corners
        self.inverse = np.ascontiguousarray(np.swapaxes(np.linalg.inv(edges), -1, -2))
        self.whole = np.where(on, np.linalg.det(edges) / 6, 0.0)  # volume of the tetrahedra, tissue or not
        if (self.whole[on] <= 0).any():
            raise ValueError("a tetrahedron lies inside out at rest")

    def __getstate__(self):
        return {key: value for key, value in vars(self).items() if key not in ("_root", "_of", "_gather")}

    @property
    def held(self):
        """The nodes of each cube that count, (c, 8)."""
        return self.corners >= 0


def gradients(cells, x, some=slice(None)):
    """F (c, 6, 3, 3) of every tetrahedron, or of `some` of the cubes; the identity where one is left out."""
    at = x[cells.corners[some]][:, KUHN]
    F = np.einsum("ctai,ctaj->ctij", at[:, :, 1:] - at[:, :, :1], cells.inverse[some])
    return np.where((cells.volume[some] > 0)[..., None, None], F, np.eye(3))


def volumes(cells, x):
    """(J of every tetrahedron (c, 6), mean J of every cube (c,))."""
    J = np.linalg.det(gradients(cells, x))
    return J, (cells.volume * J).sum(1) / cells.volume.sum(1)


def off(cells, J):
    """(c, 6) the energy of every tetrahedron at the volumes J for being off its own by more than SPARE, or pressed to
    less than FLAT."""
    held, flat = law.beyond(J - 1, SPARE, TOE)[0], law.flattened(np.maximum(J, 1e-6), FLAT)[0]
    return cells.volume * (cells.firm[:, None] * held + cells.bulk[:, None] * flat)


@functools.cache
def _straying():
    real, whole = native.REALS, native.WHOLES
    return native.compiled(
        "tissue/kernels", "straying", real, whole, whole, *4 * [real], *3 * [native.REAL], native.WHOLE, real
    )


def straying(cells, x):
    """(c, 6) what `off` asks of each tetrahedron with the nodes at x, to tell which a step has to heed
    (`System._strays`): without the forces, the stiffness and the mean of the cube it takes a sixteenth of the time."""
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


def reference(cells, x, project=True):
    """(energy, forces' negative (n, 3), stiffness (c, 24, 24)) in NumPy; with `project` each element's stiffness has no
    negative eigenvalue, without it it is the exact second derivative."""
    c = len(cells.corners)
    F, v = gradients(cells, x), cells.volume
    J = np.linalg.det(F)
    mean = (v * J).sum(1) / v.sum(1)
    cof = law.cofactor(F)
    W, P, A = law.isochoric(F.reshape(-1, 3, 3), *(q.reshape(-1, *q.shape[2:]) for q in (cells.S, cells.a, cells.k)))
    push = (cells.bulk - cells.loose) * (mean - 1) + cells.lift
    held, flat_ = law.beyond(J - 1, SPARE, TOE), law.flattened(J, FLAT)
    w, w1, w2 = (cells.firm[:, None] * p + cells.bulk[:, None] * q for p, q in zip(held, flat_))
    each = cells.loose[:, None] * (J - 1) + cells.lifts + push[:, None] + w1
    energy = (v.ravel() * W).sum() + ((0.5 * cells.loose[:, None] * (J - 1) + cells.lifts) * v * (J - 1) + v * w).sum()
    energy += ((0.5 * (cells.bulk - cells.loose) * (mean - 1) + cells.lift) * v.sum(1) * (mean - 1)).sum()
    P = P.reshape(c, 6, 3, 3) + each[..., None, None] * cof
    flat = cof.reshape(-1, 9)
    A = A + (cells.loose[:, None] + w2).reshape(-1, 1, 1) * flat[:, :, None] * flat[:, None, :]
    A += each.reshape(-1, 1, 1) * law.bent(F).reshape(-1, 9, 9)
    if project:
        A = law.positive(A)
    N = np.concatenate([-cells.inverse.sum(2, keepdims=True), cells.inverse], axis=2)  # (c, 6, 4, 3)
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
    real, whole, number = native.REALS, native.WHOLES, ctypes.c_int
    given = [number, real, whole, whole, *11 * [real], *3 * [native.REAL], real, native.WHOLE, number]
    return native.compiled("tissue/kernels", "cells", *given, *4 * [real])


def evaluate(cells, x, stiffness=True):
    """`reference`, compiled where there is a compiler: (energy, gradient (n, 3), stiffness (c, 24, 24) without negative
    eigenvalues, the exact one), the last two None unless asked for. The energy is infinite where a tetrahedron is flat
    or inside out."""
    kernel = _kernel()
    if kernel is None:
        if volumes(cells, x)[0].min() <= 0:
            return np.inf, None, None, None
        energy, gradient, K = reference(cells, x)
        return energy, gradient, *((K, reference(cells, x, False)[2]) if stiffness else (None, None))
    c, x, own = len(cells.corners), np.ascontiguousarray(x, np.float64), vars(cells)
    if own.get("_of") is not cells.S:  # the matrix at rest, from which the energy counts, changes with the load alone
        own["_root"], own["_of"] = np.cbrt(np.linalg.det(cells.S)), cells.S
    if "_gather" not in own:
        on = cells.held
        at = cells.corners[on], np.flatnonzero(on)
        own["_gather"] = sparse.csr_matrix((np.ones(len(at[0])), at), shape=(len(x), 8 * c))
    energy, force = np.empty(c), np.empty((c, 24))
    K, exact = (np.empty((c, 24, 24) if stiffness else (1, 1, 1)) for _ in range(2))
    kernel(parallel.cores(), x, cells.corners, np.ascontiguousarray(KUHN, np.int64), cells.inverse, cells.volume,
           cells.S, cells._root, cells.a, cells.k, cells.bulk, cells.loose, cells.firm, cells.lift, cells.lifts, SPARE,
           TOE, FLAT, np.array(law.TOES), c, 3 if stiffness else 0, energy, force, K, exact)  # fmt: skip
    if not np.isfinite(total := float(energy.sum())):
        return np.inf, None, None, None
    return total, cells._gather @ force.reshape(8 * c, 3), *((K, exact) if stiffness else (None, None))


KEPT = 0.2  # share of its volume that a tetrahedron keeps at least on the way of one step


def _polynomial(cells, x, move):
    """Coefficients (4, c, 6) of J of every tetrahedron along x + t move, a cubic in t."""
    F, D = gradients(cells, x), gradients(cells, x + move) - gradients(cells, x)
    return np.stack([np.linalg.det(F), (law.cofactor(F) * D).sum((2, 3)), (law.cofactor(D) * F).sum((2, 3)),
                     np.linalg.det(D)])  # fmt: skip


@functools.cache
def _keeps():
    real, whole = native.REALS, native.WHOLES
    found = native.compiled("tissue/kernels", "keeps", real, real, whole, whole, real, real, native.REAL, native.WHOLE,
                            native.WHOLE)  # fmt: skip
    if found is not None:
        found.restype = native.REAL
    return found


def safe_step(cells, x, move, rounds=60):
    """How far along `move` (0 to 1) every tetrahedron surely keeps KEPT of its volume, all the way and not only at the
    end: J is a cubic in t whose slope no t in 0..1 takes beyond the sum of its coefficients', so a step of what is left
    of J over that slope never passes the first root."""
    if (kernel := _keeps()) is not None and len(cells.corners):
        x, move = (np.ascontiguousarray(q, np.float64) for q in (x, move))
        given = x, move, cells.corners, np.ascontiguousarray(KUHN, np.int64), cells.inverse, cells.volume, KEPT
        runs = parallel.runs(len(cells.corners), RUN)
        return float(min(parallel.tmap(lambda part: kernel(*given, part.start, part.stop), runs)))
    c = _polynomial(cells, x, move).reshape(4, -1)
    c = c[:, (cells.volume > 0).ravel()]
    slope = np.abs(c[1]) + 2 * np.abs(c[2]) + 3 * np.abs(c[3])
    t = np.zeros(c.shape[1])
    open_ = np.flatnonzero((1 - KEPT) * c[0] < slope)  # the others keep it wherever they go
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

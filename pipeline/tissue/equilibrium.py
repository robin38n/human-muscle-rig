"""The shape of soft bodies between moving bones, at rest at every place of a movement (ADR 46).

A `System` holds soft bodies in their cages, some of their nodes fixed to bones, and the surfaces that may touch.
`follow` takes it along a path: a step moves the bones a little and the tissue as the tangent stiffness answers, no
further than nothing meets and no tetrahedron turns inside out, and `settle` brings it to rest there by damped Newton
steps under the same bounds. A step that does not settle is taken back and halved; where halving no longer helps the
place is not reached, and that is what `follow` says.
"""

import functools
import time
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import sparse

from .. import meshops, native
from . import cells, fronts, measure, sheet, touch

FORCE = 1e-4  # unbalanced force left at rest, over the greater of the internal force and stress times section
MOVE = 1e-5  # last move at rest, over the length of the bodies
STEPS = 15  # Newton steps at most that a place on the way is given
MARGIN = 0.0001  # metres beyond the reach of the contact up to which surfaces count as neighbours in the matrix
# Pa/m, the stiffness over its area of what binds a muscle's end to its bone (K_b of specification 2.3): with a quarter
# of it the tendon of the biceps femoris came 0.14 mm off the fibula with the knee at 100 degrees, of the 0.2 allowed
BOND = 2e10
# share of it at the rim of such an end, at points with a neighbour that is free: there 50 kPa make a millimetre, so
# that two ends on bones that move against each other can pass
RIM = 0.0025
# times the scale of the stress, the pressure of the contact where its distance is about half its reach. With 1 a
# pressed pair came to within a hundredth of it, and a gap of a micrometre lets the bones move by 0.2 degrees at a time;
# with 20 a block slid 0.3 mm further between two plates than its mirror image, whose cubes are cut the other way, and
# with this 0.02 mm
CONTACT = 200.0
MOST_GIVEN = 30  # contacts given up on a path after which it ends
AFTER = 200  # Newton steps to come to rest once one is given up, and at a place that was asked for
GROWN = 1.15  # times the work of the best order of elimination from which on another one is looked for
LEAST = 2e-5  # share of a path's step that is no longer halved
# unbalanced force with which a place on the way is left for the next, whatever the last move: nothing meets and no
# element turns there either, but only the places asked for are at rest
PASSING = 0.2, None
# where the next steps are barred: how often a place takes some more steps towards such a rest (EASED), and how many;
# then it comes to rest altogether, and only after that is a contact given up
EASES, EASING, EASED = 4, 8, (2e-3, None)
TRIES = 2  # shorter ways tried before that
# rounds in which a step is told of the contacts it runs into, how many at a time, and what share of their reach they
# are asked to keep (System._ahead)
AHEAD, MET, LEFT = 4, 60, 0.95
STRIDE = 0.004  # metres that a node goes at most in one Newton step
IDLE = 12  # steps one after the other that take next to nothing off the energy, after which a place is given up
CORRECTIONS, BETTER = 6, 0.6  # moves by the same factor after a step, and what they have to bring the forces down to
FURTHEST = 3.0  # times the move of a step that it may become longer by these
FINE = 1 / 256  # share of the longest step below which none is tried before it
GROWTH = (2, 2.0), (8, 1.5), (16, 1.0), (np.inf, 0.7)  # by how much the next step is longer after so many Newton steps
NEAR = 0.3  # unbalanced force from which on more of the exact stiffness is tried; further off it says little
# shares of the stiffness without negative eigenvalues in that which a step is taken with, the least first that the
# matrix can bear: with all of it the way to rest is several times as long, with none the energy may not fall
BLENDS = 0.0, 0.03, 0.15, 0.5, 1.0
ROUNDS = 8  # of conjugate gradients for what stands beside the factor (System._solved)
POWERS = 30  # of the stiffness beside its factor, to find a way that it does not bear (System._off_the_ridge)
# times the stress, against a change of the volume that the visible surface of a closed body holds: the cubes keep the
# tissue's volume, yet the flat faces of a coarse surface cut across them and lost up to 3 % of it in a bend. One
# pressure for the whole body, 1 % of its volume at 20 kPa
WHOLE = 2000.0
# On the way from place to place the volumes are held by this share of their stiffness, beside pressures that are held
# fixed while a place is eased and are then drawn on to what the volumes have come to: all of it at once leaves an error
# in the volume after each step that is worth more than what the step was made for. A place that was asked for comes to
# rest with all of the stiffness and no pressure beside it.
EASY = 0.1
# A load that the tissue's own form decides (`follow`): how often at most it comes to rest anew under what its last rest
# asks for, the most that may still change of an element's own length, and the unbalanced force and last move with which
# such a rest is left for the next
TURNS, STILL, NEARLY = 40, 4e-3, (1e-2, 1e-3)
# times the pressure of the contact (CONTACT): what bars the way under so much is crushed, to some 3 % of its reach, and
# `follow` may give it up; a pair that only comes near fast asks for smaller steps
CRUSHED = 30.0


@dataclass
class Soft:
    """A deformable body in its cage."""

    name: str
    V: np.ndarray  # (p, 3) its surface at rest
    F: np.ndarray
    cells: cells.Cells  # on the nodes of its own cage
    nodes: np.ndarray  # (p, 4) and `share`: what carries the points of the surface
    share: np.ndarray
    cell: np.ndarray  # (p,) cube of each point
    held: np.ndarray  # (n,) number of the bone each node is fixed to, -1 for a free one
    bound: np.ndarray = None  # (p,) number of the bone each point is bound to by a stiff bond, -1 for none
    shell: sheet.Sheet = None  # what it is made of where it is thin and has no cage
    loose: bool = False  # whether all its bonds are as soft as those of a rim
    tied: np.ndarray = (
        None  # (p, up to touch.TIES) numbers of the bodies a point is joined to (bones count on after the soft ones)
    )


def thin(name, V, F, thick, mu, bound=None, tied=None):
    """A Soft that is a shell: its points are its nodes, and no cube carries them."""
    none = np.zeros
    empty = none((0, 6)), none((0, 6, 3, 3)), none((0, 6, 2, 3)), none((0, 6, 2)), none(0), none(0)
    own = cells.Cells(V, np.zeros((0, 8), np.int64), *empty)
    nodes, share = np.repeat(np.arange(len(V))[:, None], 4, axis=1), np.tile([1.0, 0, 0, 0], (len(V), 1))
    return Soft(name, V, F, own, nodes, share, np.full(len(V), -1), np.full(len(V), -1), bound,
                sheet.Sheet.of(V, F, thick, mu), True, tied)  # fmt: skip


@dataclass
class Bone:
    name: str
    V: np.ndarray
    F: np.ndarray
    tied: np.ndarray = None  # as of a Soft: the bodies that a point of it does not press on


def _volume(P, F):
    """The volume within the faces F of the points P, and its gradient (f, 3, 3) on their corners."""
    middle = P[F[:, 0]].mean(0)
    a, b, c = (P[F[:, k]] - middle for k in range(3))
    g = np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], axis=1) / 6
    return float((a * g[:, 0]).sum()), g


def _turning(P, F):
    """The second derivative (f, 9, 9) of the volume within the faces F by their corners."""
    middle = P[F[:, 0]].mean(0)
    out = np.zeros((len(F), 9, 9))
    for i, j, k, sign in ((0, 1, 2, -1), (1, 2, 0, -1), (2, 0, 1, -1), (0, 2, 1, 1), (1, 0, 2, 1), (2, 1, 0, 1)):
        x, y, z = ((P[F[:, k]] - middle) * sign / 6).T
        for a, b, value in ((0, 1, -z), (0, 2, y), (1, 0, z), (1, 2, -x), (2, 0, -y), (2, 1, x)):
            out[:, 3 * i + a, 3 * j + b] = value
    return out


@functools.cache
def _kernel():
    real, whole = native.REALS, native.WHOLE
    return native.compiled("tissue/kernels", "pushes", real, real, real, whole, whole, native.REAL)


def _pushed(A, b, rounds=200, tight=1e-9):
    """The pushes f, none of them negative, for which A f reaches b where one is, and is no less elsewhere."""
    A = np.ascontiguousarray(A + 1e-6 * np.diag(np.diag(A)) + 1e-300 * np.eye(len(A)))
    f, own = np.zeros(len(b)), np.diag(A)
    if (kernel := _kernel()) is not None:
        kernel(A, np.ascontiguousarray(b, np.float64), f, len(b), rounds, tight)
        return f
    for _ in range(rounds):
        most = 0.0
        for k in range(len(b)):
            new = max(f[k] + (b[k] - A[k] @ f) / own[k], 0.0)
            most = max(most, abs(new - f[k]) * own[k])
            f[k] = new
        if most < tight:
            break
    return f


def points_of(softs):
    return np.concatenate([b.V for b in softs])


@dataclass
class Report:
    """How a place of the path was reached, or why not."""

    at: float
    settled: bool
    why: str = ""
    steps: int = 0
    residual: float = np.nan
    move: float = np.nan
    least_volume: float = np.nan  # smallest J of any tetrahedron
    gap: float = np.nan  # smallest distance of two surfaces, metres; infinite where none is within reach
    slip: float = 0.0  # metres that a point in the core of an end lies off its place on the bone, at most
    contacts: int = 0
    seconds: float = 0.0
    where: dict = field(default_factory=dict)  # the bodies in which the least J, the gap and the slip lie


@dataclass
class Given:
    """A contact given up on the way, as the bones left it no room: from there on the two may pass through each other
    round these points, and no place after it counts as free of that."""

    at: float
    bodies: tuple
    points: list
    gap: float  # metres between the two when they were let go
    pressure: float  # Pa, by the barrier


@dataclass
class State:
    energy: float
    gradient: np.ndarray  # (n, 3)
    elastic: np.ndarray  # (n, 3) the part of the elements
    K: np.ndarray | None  # (c, 24, 24)
    contacts: list = field(default_factory=list)  # [(pairs, their stiffness)]
    pushed: np.ndarray | None = None  # (p, 3) gradient on the points of the surfaces
    count: int = 0
    # what the volumes of whole bodies add to the stiffness: the sum of c v v' over (c, v (n, 3))
    wide: list = field(default_factory=list)
    # [(faces, (f, 9, 9))]: how that pressure's push changes as the surface turns, also beside the factor
    turned: list = field(default_factory=list)
    # K and the stiffness of each of `contacts` as they are; in those no element and no pair has a negative eigenvalue
    exact: tuple = None


class System:
    def __init__(self, softs, bones, stress, reach, glue=()):
        """`stress`: Pa, the scale of the contact's pressure and of the residual, the matrix's shear stiffness; `reach`:
        metres, or one for each point, from which on surfaces are pressed apart; `glue`: pairs of nodes, numbered
        through all bodies, that are one."""
        self.softs, self.bones, self.stress = softs, bones, stress
        first = np.cumsum([0, *(len(b.cells.X) for b in softs)])
        X = np.concatenate([b.cells.X for b in softs])
        merged = np.arange(len(X))
        for a, b in glue:
            merged[max(a, b)] = min(a, b)
        while (merged[merged] != merged).any():
            merged = merged[merged]
        used, small = np.unique(merged, return_inverse=True)
        self.of_soft = [small[a:b] for a, b in zip(first, first[1:])]  # the nodes of each body
        self.X, self.n = X[used], len(used)
        join = lambda name: np.concatenate([getattr(b.cells, name) for b in softs])  # noqa: E731
        corners = np.concatenate([np.where(b.cells.corners >= 0, own[b.cells.corners], -1)
                                  for b, own in zip(softs, self.of_soft)])  # fmt: skip
        names = "volume", "S", "a", "k", "bulk", "loose", "firm"
        self.cells = cells.Cells(self.X, corners, *(join(name) for name in names))
        self.first_cell = np.cumsum([0, *(len(b.cells.corners) for b in softs)])
        self.held = np.full(self.n, -1)
        for b, own in zip(softs, self.of_soft):
            self.held[own[b.held >= 0]] = b.held[b.held >= 0]
        self.free = self.held < 0

        # the surfaces: the soft ones first, then the bones
        points = [*(b.V for b in softs), *(b.V for b in bones)]
        start = np.cumsum([0, *map(len, points)])
        self.start, self.soft_points = start, start[len(softs)]
        number = np.repeat(np.arange(len(points)), np.diff(start))
        # each bound point has an anchor, a point of the bone at its place that no face has and nothing touches
        bound = np.concatenate([np.full(len(b.V), -1) if b.bound is None else b.bound for b in softs])
        ours = np.flatnonzero(bound >= 0)
        self.bonds = np.stack([ours, *3 * [start[-1] + np.arange(len(ours))]], axis=1).astype(np.int64)
        self.rest = np.concatenate([*points, points_of(softs)[ours]])
        number = np.concatenate([number, bound[ours] + len(softs)])
        self.nodes, self.share = np.full((len(self.rest), 4), -1), np.zeros((len(self.rest), 4))
        self.cell = np.full(len(self.rest), -1)
        tied = np.full((len(self.rest), touch.TIES), -1)
        for k, (b, own) in enumerate(zip(softs, self.of_soft)):
            at = slice(start[k], start[k + 1])
            self.nodes[at], self.share[at], self.cell[at] = own[b.nodes], b.share, b.cell + self.first_cell[k]
        for k, b in enumerate([*softs, *bones]):
            if b.tied is not None:
                tied[start[k] : start[k + 1], : b.tied.shape[1]] = b.tied
        self.bone_of = number - len(softs)  # of each point; below 0 for the soft ones
        faces = np.concatenate([b.F + s for b, s in zip([*softs, *bones], start)])
        reach = np.broadcast_to(np.asarray(reach, float), start[-1])
        reach = np.concatenate([reach, np.zeros(len(ours))])
        self.on = touch.Surfaces.of(self.rest, faces, number, number >= len(softs), tied, reach)
        self.on.bare = np.zeros(len(faces), bool)
        self.first_face = np.cumsum([0, *(len(b.F) for b in [*softs, *bones])])
        rows = np.repeat(np.arange(self.soft_points), 4)
        self.carry = sparse.csr_matrix(
            (self.share[: self.soft_points].ravel(), (rows, self.nodes[: self.soft_points].ravel())),
            shape=(len(self.rest), self.n),
        )
        free = np.zeros(len(self.rest), bool)
        free[: self.soft_points] = bound < 0
        rim = np.zeros(len(self.rest), bool)
        for a, b in ((0, 1), (1, 0)):
            rim[self.on.edges[free[self.on.edges[:, a]], b]] = True
        self.core = ~rim[ours]  # of the bound points those that no free one is beside
        self.core &= ~np.concatenate([np.full(len(b.V), b.loose) for b in softs])[ours]
        firm = BOND * self.on.area[ours] * np.where(self.core, 1.0, RIM)
        self.shells = [(start[k], b.shell) for k, b in enumerate(softs) if b.shell is not None]
        self.whole = []  # (faces, their volume at rest) of the bodies whose surface is closed
        for k, b in enumerate(softs):
            if b.shell is None and 2 * len(meshops.adjacent(b.F)[0]) == 3 * len(b.F):
                self.whole.append((b.F + start[k], _volume(self.rest, b.F + start[k])[0]))
        # the stiffness against a change of volume of cubes, tetrahedra and whole bodies, with the pressures drawn so
        # far, and that against single tetrahedra that stray too far, which has none
        self.firmness = (self.cells.bulk - self.cells.loose, self.cells.loose[:, None], WHOLE * stress)
        self.straying = self.cells.firm.copy()
        self._hold([np.zeros(len(corners)), np.zeros((len(corners), 6)), np.zeros(len(self.whole))])
        self.firm = np.zeros((len(ours), 12, 12))
        for i in range(3):
            self.firm[:, i, i] = self.firm[:, i + 3, i + 3] = firm
            self.firm[:, i, i + 3] = self.firm[:, i + 3, i] = -firm
        low, high = self.X.min(0), self.X.max(0)
        self.length = float(np.linalg.norm(high - low))
        self.force = stress * float(self.cells.volume.sum()) / self.length  # stress times the mean section
        self.matrix, self._order, self._least = None, None, np.inf
        self.given = []  # contacts given up on the way (Given)
        self._last, self._turned = (None, None), []
        self._blend, self._wide, self._tied = len(BLENDS) - 1, None, self.on.tied.copy()

    # ---- where everything is

    def placed(self, T, x=None):
        """The nodes with those that are held where the bones' matrices T (b, 4, 4) take them, and the points of all
        surfaces."""
        x = np.array(self.X if x is None else x, dtype=np.float64)
        on = ~self.free
        own = T[self.held[on]]
        x[on] = np.einsum("nij,nj->ni", own[:, :3, :3], self.X[on]) + own[:, :3, 3]
        return x, self.points(x, T)

    def points(self, x, T):
        P = self.carry @ x
        own = T[self.bone_of[self.soft_points :]]
        P[self.soft_points :] = np.einsum("nij,nj->ni", own[:, :3, :3], self.rest[self.soft_points :]) + own[:, :3, 3]
        return P

    # ---- energy, forces and stiffness

    def _pairs(self, P):
        """[(kind, pairs, reach, weight, limit of parallel)] of what presses on each other. Kept for the points it was
        asked last, as energy, stiffness and report ask in turn."""
        if self._last[0] is P:
            return self._last[1]
        faces, edges, a, b = touch.about(self.on, P, self.on.reach)
        out = []
        for kind, pairs, of in ((touch.FACE, faces, a), (touch.EDGE, edges, b)):
            reach = self.on.reach[pairs].min(1)
            close = touch.distances(kind, P, pairs) < reach
            pairs, reach, of = np.ascontiguousarray(pairs[close]), reach[close], of[close]
            if kind == touch.FACE:
                area, below = self.on.area[pairs[:, 0]] / 2, np.zeros(len(pairs))
            else:
                area = (self.on.edge_area[of[:, 0]] + self.on.edge_area[of[:, 1]]) / 4
                below = touch.PARALLEL * (self.on.length[of[:, 0]] * self.on.length[of[:, 1]]) ** 2
            weight = CONTACT * self.stress * area * reach
            out.append((kind, pairs, reach, weight, below))
        self._last = P, out
        return out

    def state(self, x, P, stiffness=True):
        energy, gradient, K, exact = cells.evaluate(self.cells, x, stiffness)
        if not np.isfinite(energy):
            return State(np.inf, None, None, None)
        pushed, contacts, count, sharp = np.zeros_like(P), [], 0, []
        for kind, pairs, *given in self._pairs(P):
            E, g, H = touch.pressed(kind, P, pairs, *given, stiffness)
            energy += float(E.sum())
            for i in range(3):
                pushed[:, i] += np.bincount(pairs.ravel(), g[:, :, i].ravel(), len(P))
            contacts.append((pairs, H if stiffness else None))
            sharp.append(touch.pressed(kind, P, pairs, *given, True, False)[2] if stiffness else None)
            count += len(pairs)
        for first, shell in self.shells:
            its = P[first : first + int(shell.faces.max()) + 1]
            E, g, H = sheet.stretch(shell, its, stiffness)
            if not np.isfinite(E):
                return State(np.inf, None, None, None)
            E2, g2, H2 = sheet.bend(shell, its, stiffness)
            energy += E + E2
            faces, hinges = first + shell.faces, first + shell.hinges
            for index, push in ((faces, g), (hinges, g2)):
                for i in range(3):
                    pushed[:, i] += np.bincount(index.ravel(), push[:, :, i].ravel(), len(P))
            if stiffness:
                own, wide = np.zeros((2, len(faces), 12, 12))
                own[:, :9, :9], wide[:, :9, :9] = sheet.stretch(shell, its, True, False)[2], H
                contacts += (np.concatenate([faces, faces[:, 2:]], axis=1), wide), (hinges, H2)
                sharp += own, H2
        wide, turned = [], []
        for (faces, rest), lent in zip(self.whole, self.lent):
            volume, g = _volume(P, faces)
            stiff, off = self.firmness[2] * self.taken, volume / rest - 1
            energy += (0.5 * stiff * off + lent) * rest * off
            push = stiff * off + lent
            own = np.zeros_like(P)
            for i in range(3):
                own[:, i] = np.bincount(faces.ravel(), g[:, :, i].ravel(), len(P))
            pushed += push * own
            if stiffness:
                wide.append((stiff / rest, self.carry.T @ own))
                turned.append((faces, push * _turning(P, faces)))
        if len(self.bonds):
            ours, anchor = self.bonds[:, 0], self.bonds[:, 1]
            pull = self.firm[:, :1, 0] * (P[ours] - P[anchor])
            energy += 0.5 * float((pull * (P[ours] - P[anchor])).sum())
            pushed[ours] += pull
            pushed[anchor] -= pull
            contacts.append((self.bonds, self.firm if stiffness else None))
            sharp.append(self.firm)
        return State(energy, gradient + self.carry.T @ pushed, gradient, K, contacts, pushed, count, wide, turned,
                     (exact, sharp))  # fmt: skip

    def _product(self, state, d, D):
        """The stiffness times a move d of the nodes and D of the points: the forces it asks for on the nodes."""
        corners, out = self.cells.corners, np.zeros_like(d)
        on = corners >= 0
        own = np.where(on[:, :, None], d[corners], 0).reshape(len(corners), 24)
        moved = np.abs(own).max(1) > 0
        f = np.zeros_like(own)
        f[moved] = np.einsum("cij,cj->ci", state.K[moved], own[moved])
        f = f.reshape(-1, 8, 3)[on]
        pushed = np.zeros_like(D)
        for pairs, H in state.contacts:
            g = np.einsum("pij,pj->pi", H, D[pairs].reshape(-1, 12)).reshape(-1, 4, 3)
            for i in range(3):
                pushed[:, i] += np.bincount(pairs.ravel(), g[:, :, i].ravel(), len(D))
        for i in range(3):
            out[:, i] = np.bincount(corners[on], f[:, i], self.n)
        for c, v in state.wide:
            out += c * float((v * d).sum()) * v
        return out + self.carry.T @ pushed

    def _pattern(self, x, P):
        """A matrix in which the surfaces that press on each other now, or soon will, act on each other. The order of
        elimination is kept from one to the next while it serves: contacts come and go, the bodies stay."""
        sets = [self.cells.corners, *(self.nodes[first + shell.hinges, 0] for first, shell in self.shells)]
        for kind, pairs in zip((touch.FACE, touch.EDGE), touch.about(self.on, P, self.on.reach + MARGIN)[:2]):
            close = touch.distances(kind, P, pairs) < self.on.reach[pairs].min(1) + MARGIN
            sets.append(self.nodes[pairs[close]].reshape(-1, 16))
        self.matrix = fronts.Matrix(self.free, sets, self._order)
        if self._order is not None and self.matrix.work.sum() > GROWN * self._least:
            self.matrix = fronts.Matrix(self.free, sets)
            self._least = np.inf
        self._order = self.matrix.fronts
        self._least = min(self._least, float(self.matrix.work.sum()))

    def _factorized(self, state, x, P):
        for again in (False, True):
            if self.matrix is None or again:
                self._pattern(x, P)
            self.matrix.clear()
            try:
                self.matrix.add_cells(self.cells.corners, state.K)
                for pairs, H in state.contacts:
                    self.matrix.add_pairs(pairs, H, self.nodes, self.share)
                break
            except KeyError:  # the surfaces have slid past those they were near
                if again:
                    raise
        self.matrix.factorize()
        # the volumes of whole bodies join every point of one to every other: they go beside the factor (Woodbury)
        self._wide, self._turned = None, []
        if state.wide:
            v = np.stack([np.where(self.free[:, None], own, 0) for _, own in state.wide])
            half = self.matrix.half(v)
            v, z = (q.reshape(len(q), -1) for q in (v, self.matrix.solve_all(v)))
            self._wide = v, z, np.linalg.inv(np.diag([1 / c for c, _ in state.wide]) + v @ z.T), half

    def _stiffened(self, state, x, P, near):
        """The factor of as exact a stiffness as has none but positive eigenvalues (BLENDS). What served last is where
        it starts, one better at a time."""
        if near:
            K, sharp = state.exact
            # what says that a place is at rest is a step by the exact one, which alone tells how far off it still is
            level = 0 if self.residual(state) <= 10 * FORCE else max(self._blend - 1, 0)
            while BLENDS[level] < 1:
                share = BLENDS[level]
                mixed = lambda H, soft: H + share * (soft - H) if share else H  # noqa: B023, E731
                contacts = [(pairs, mixed(H, soft)) for (pairs, soft), H in zip(state.contacts, sharp)]
                now = State(0.0, None, None, mixed(K, state.K), contacts, wide=state.wide, turned=state.turned)
                try:
                    self._factorized(now, x, P)
                    # far from rest the pressure it goes with says nothing yet, and it may leave no stiffness
                    self._blend, self._turned = level, state.turned
                    return
                except fronts.NotPositive:
                    level += 1
        self._blend = len(BLENDS) - 1
        self._factorized(state, x, P)

    def _solved(self, b):
        """The move of the nodes that the forces b ask for. The surfaces' turning (State.turned) joins points far apart
        and tripled the work of the factor: it is met by a few rounds of conjugate gradients on that factor."""
        b = np.where(self.free[:, None], b, 0)
        x = z = self._by_factor(b)
        if not self._turned:
            return x
        x, r, p, Mp, rz = np.zeros_like(b), b, z, b, float((b * z).sum())
        for _ in range(ROUNDS):
            Ap = Mp + self._turning_of(p)
            bend = float((p * Ap).sum())
            if bend <= 1e-3 * float((p * Mp).sum()):  # it falls away in this direction: what there is points down
                return x if x.any() else z
            step = rz / bend
            x, r = x + step * p, r - step * Ap
            if np.linalg.norm(r) <= 1e-3 * np.linalg.norm(b):
                break
            z = self._by_factor(r)
            now = float((r * z).sum())
            p, Mp, rz = z + now / rz * p, r + now / rz * Mp, now
        return x

    def _turning_of(self, p):
        D, out = self.carry @ p, np.zeros((len(self.rest), 3))
        for faces, H in self._turned:
            g = np.einsum("fij,fj->fi", H, D[faces].reshape(-1, 9)).reshape(-1, 3, 3)
            for i in range(3):
                out[:, i] += np.bincount(faces.ravel(), g[:, :, i].ravel(), len(D))
        return np.where(self.free[:, None], self.carry.T @ out, 0)

    def _by_factor(self, b):
        """What the forces b (n, 3), or each of (m, n, 3), ask for by the factor and what stands beside it for good."""
        many = b if b.ndim == 3 else b[None]
        x = self.matrix.solve_all(many)
        if self._wide is not None:
            v, z, small, _ = self._wide
            x -= (((x.reshape(len(x), -1) @ v.T) @ small) @ z).reshape(x.shape)
        return x if b.ndim == 3 else x[0]

    def allowed(self, x, move, P, D, bow=0.0):
        """How far along a move of nodes and points nothing meets and no tetrahedron turns inside out; nowhere along one
        that is no move of a body."""
        if not np.abs(D).max(initial=0) < self.length:
            return 0.0
        return min(cells.safe_step(self.cells, x, move), touch.safe_step(self.on, P, D, bow))

    def _ahead(self, x, P, move, D, bow, share=0.0):
        """(move of the nodes, of the points, how far it can be gone) with the contacts that a step by the tangent runs
        into: the tangent knows what presses, not what is about to. Of all that meets on the way a distance is asked for
        at its end, by pushes that never pull; what then meets instead is added, some rounds over. What goes furthest of
        these and of the move itself, whose `share` is, is taken."""
        first, there, bones, best = move, D, D[self.soft_points :].copy(), (move, D, share)
        pairs, shares, ways, now = np.zeros((0, 4), np.int64), np.zeros((0, 4)), np.zeros((0, 3)), np.zeros(0)
        halves, matrix = [], np.zeros((0, 0))  # round by round, a push of 1 that parts each pair (fronts.Matrix.half)
        for _ in range(AHEAD):
            met = touch.meeting(self.on, P, D, bow)
            order = np.argsort(np.concatenate([t for *_, t in met]))[:MET] if met else []
            if not len(order):
                break
            *new, far = [np.concatenate(q)[order] for q in list(zip(*met))[:4]]
            pairs, shares, ways, now = (np.concatenate(q) for q in zip((pairs, shares, ways, now), (*new, far)))
            halves.append(self.matrix.half(self._pushes(np.ones(len(order)), *new, apart=True)))
            block = np.concatenate([self._across(halves[-1], half) for half in halves], axis=1)
            matrix = np.block([[matrix, block[:, : len(matrix)].T], [block]])  # how far each push parts every pair
            gap = np.einsum("nk,nki,ni->n", shares, (P + there)[pairs], ways)
            # what presses already is held where it is: asked for more, a step would lead uphill
            push = _pushed(matrix, np.minimum(LEFT * self.on.reach[pairs].min(1), now) - gap)
            other = first + self._by_factor(self._pushes(push, pairs, shares, ways))
            if not np.abs(other).max() <= FURTHEST * max(np.abs(first).max(), STRIDE):
                break  # no way round what it runs into
            D = self.carry @ other
            D[self.soft_points :] = bones
            share = self.allowed(x, other, P, D, bow)
            if share > best[2]:
                best = other, D, share
            if share >= 1:
                break
        return best

    def _across(self, a, b):
        """`fronts.Matrix.across` with what stands beside the factor for good."""
        out = self.matrix.across(a, b)
        if self._wide is not None:
            *_, small, half = self._wide
            out -= self.matrix.across(a, half) @ small @ self.matrix.across(b, half).T
        return out

    def _pushes(self, size, pairs, shares, ways, apart=False):
        """The forces (n, 3) on the free nodes of pushes of a `size` that part these pairs, or `apart` those of each."""
        nodes, on = self.nodes[pairs], self.nodes[pairs] >= 0  # (m, 4, 4)
        push = (size[:, None, None] * shares[:, :, None] * self.share[pairs])[..., None] * ways[:, None, None]
        out = np.zeros((len(pairs) if apart else 1, self.n, 3))
        np.add.at(out, (np.nonzero(on)[0] * apart, nodes[on]), push[on])
        out *= self.free[:, None]
        return out if apart else out[0]

    def residual(self, state):
        return float(np.linalg.norm(state.gradient[self.free])) / max(np.linalg.norm(state.elastic), self.force)

    # ---- coming to rest

    # ---- the pressures that hold the volumes

    def _off(self, x, P):
        """By how much the volumes of cubes, tetrahedra and whole bodies are off those at rest."""
        J, mean = cells.volumes(self.cells, x) if len(self.cells.corners) else (np.zeros((0, 6)), np.zeros(0))
        J = np.where(self.cells.volume > 0, J - 1, 0.0)
        return mean - 1, J, np.array([_volume(P, faces)[0] / rest - 1 for faces, rest in self.whole])

    def _hold(self, pressures=None):
        """Holds the volumes by a share of their stiffness beside these pressures, or by all of it and none."""
        self.pressures, self.taken = pressures, 1.0 if pressures is None else EASY / (1 + EASY)
        beside = [0.0 * q for q in self._off(self.X, self.rest)] if pressures is None else pressures
        self.cells.lift, self.cells.lifts, self.lent = (np.ascontiguousarray(p / (1 + EASY)) for p in beside)
        self.cells.bulk = (self.firmness[0] + self.firmness[1][:, 0]) * self.taken
        self.cells.loose = self.firmness[1][:, 0] * self.taken
        self.cells.firm = self.straying * self.taken

    def _held_at(self, x, P):
        """The pressures that the volumes at x ask for."""
        return [firm * q for firm, q in zip(self.firmness, self._off(x, P))]

    def _draw(self, x, P):
        """Draws the pressures on to what the volumes at x have come to."""
        self._hold([(EASY * firm * q + p) / (1 + EASY)
                    for firm, q, p in zip(self.firmness, self._off(x, P), self.pressures)])  # fmt: skip

    def settle(self, x, T, at=0.0, most=AFTER, force=FORCE, move=MOVE):
        """(x, Report) at rest with the bones where they are; without a last `move` asked for only as far as the forces
        say, the volumes held as on the way."""
        P = self.points(x, T)
        if move is None:
            if self.pressures is None:
                self._hold(self._held_at(x, P))
            x, report = self._come(x, T, at, most, force, move)
            self._draw(x, self.points(x, T))
        else:
            self._hold()
            x, report = self._come(x, T, at, most, force, move)
            self._hold(self._held_at(x, self.points(x, T)))
        return x, report

    def _come(self, x, T, at, most, force, move):
        """`settle` with the volumes held as they are."""
        begin, P = time.perf_counter(), self.points(x, T)
        last, idle = np.inf, 0
        for n in range(most):
            state = self.state(x, P)
            residual = self.residual(state)
            if residual <= force and move is None:
                return x, self.report(x, P, state, at, True, "", n, residual, last, begin)
            self._stiffened(state, x, P, residual <= NEAR)
            d = self._solved(-state.gradient)
            last = float(np.abs(d).max()) / self.length
            if residual <= force and move is not None and last <= move:
                if self._blend == 0 or (down := self._off_the_ridge(x, P, state)) is None:
                    return x, self.report(x, P, state, at, True, "", n, residual, last, begin)
                x, P = down
                continue
            d *= min(1.0, STRIDE / max(float(np.abs(d).max()), 1e-300))
            D = self.carry @ d
            found, ways, whole = None, [(d, D, self.allowed(x, d, P, D))], 0.0
            if ways[0][2] < 1:  # what it would run into kept apart, and where that leads nowhere as far as it goes
                ways.insert(0, self._ahead(x, P, d, D, 0.0, ways[0][2]))
            for d, D, share in ways:
                whole = max(whole, share)
                one = self._downhill(x, P, state, residual, d, D, share)
                if one and (found is None or one[2].energy < found[2].energy):
                    found = one
                if one and one[3] >= 0.1 * share:
                    break
            if found is None:
                why = "contact leaves no way" if whole < 1e-8 else "the energy no longer falls"
                return x, self.report(x, P, state, at, False, why, n, residual, last, begin)
            idle = idle + 1 if state.energy - found[2].energy < 1e-9 * abs(state.energy) and residual > 1e-2 else 0
            if idle > IDLE:
                why = "the energy hardly falls and the forces do not"
                return x, self.report(x, P, state, at, False, why, n, residual, last, begin)
            x, P = self._corrected(*found[:3])
        state = self.state(x, P, stiffness=False)
        why = f"not at rest after {most} steps"
        return x, self.report(x, P, state, at, False, why, most, self.residual(state), last, begin)

    def _off_the_ridge(self, x, P, state):
        """(nodes, points) a step down from where the forces balance and the tissue would yet leave at the least push,
        as a bar does that is pressed together and still straight; None where the exact stiffness bears every move. The
        way is the one that it bears least of all beside the factor at hand, found by powers of the two."""
        K, sharp = state.exact
        exact = State(0.0, None, None, K, [(pairs, H) for (pairs, _), H in zip(state.contacts, sharp)], wide=state.wide)
        bears = lambda v: self._product(exact, v, self.carry @ v) + self._turning_of(v)  # noqa: E731
        v = np.where(self.free[:, None], np.random.default_rng(0).normal(size=x.shape), 0.0)
        for _ in range(POWERS):
            v = v - self._by_factor(np.where(self.free[:, None], bears(v), 0.0))
            v /= np.abs(v).max()
        if float((v * bears(v)).sum()) >= 0:
            return None
        best = None
        for d in (STRIDE / 4 * v, -STRIDE / 4 * v):
            D, share = self.carry @ d, 1.0
            share = self.allowed(x, d, P, D)
            while share > 1e-3:
                there = self.state(x + share * d, P + share * D, stiffness=False)
                if there.energy < state.energy and (best is None or there.energy < best[0]):
                    best = there.energy, x + share * d, P + share * D
                    break
                share /= 2
        return best and best[1:]

    def _downhill(self, x, P, state, residual, d, D, share):
        """(nodes, points, state, share of the move d) as far along it as the energy falls enough, None for nowhere."""
        slope = float((state.gradient * d).sum())
        while share > 1e-10:
            ahead = self.state(x + share * d, P + share * D, stiffness=False)
            # close to rest the energy no longer tells its last digits: there the force has to fall
            small = abs(slope) * share < 1e-11 * max(abs(state.energy), abs(ahead.energy), 1e-30)
            if ahead.energy <= state.energy + 1e-4 * share * slope or (
                small and self.residual(ahead) <= residual * (1 + 1e-9)
            ):
                return x + share * d, P + share * D, ahead, share
            share /= 2
        return None

    def _corrected(self, x, P, state):
        """(x, P) moved on by the factor at hand as long as that takes off most of the forces that a step has left. A
        step goes straight on where what keeps its volume or its length would turn, and is off by the square of its
        size; that is stiff but near, and the factor of the place before still knows it."""
        left = self.residual(state)
        for _ in range(CORRECTIONS):
            d = self._solved(-state.gradient)
            D = self.carry @ d
            if np.abs(d).max() > STRIDE / 4 or self.allowed(x, d, P, D) < 1:  # what presses now is not in the factor
                break
            there = P + D
            ahead = self.state(x + d, there, stiffness=False)
            now = self.residual(ahead)
            if not (ahead.energy <= state.energy and now < BETTER * left):
                break
            x, P, state, left = x + d, there, ahead, now
        return x, P

    def report(self, x, P, state, at, settled, why, steps, residual, move, begin):
        names, where = [b.name for b in [*self.softs, *self.bones]], {}
        J = np.where(self.cells.volume > 0, cells.volumes(self.cells, x)[0], np.inf)
        least = int(J.argmin()) // J.shape[1]
        where["volume"] = names[int(np.searchsorted(self.first_cell, least, "right")) - 1]
        gap = np.inf
        for kind, pairs, *_ in self._pairs(P):
            if len(pairs) and (d := touch.distances(kind, P, pairs)).min() < gap:
                pair, gap = pairs[int(d.argmin())], float(d.min())
                other = pair[1] if kind == touch.FACE else pair[2]
                where["gap"] = names[self.on.body[pair[0]]], names[self.on.body[other]]
        off, slip = np.linalg.norm(P[self.bonds[:, 0]] - P[self.bonds[:, 1]], axis=1) * self.core, 0.0
        if len(off):
            point, slip = self.bonds[int(off.argmax()), 0], float(off.max())
            where["slip"] = names[self.on.body[point]], names[self.on.body[self.bonds[int(off.argmax()), 1]]]
        return Report(at, settled, why, steps, residual, move, float(J.min()), gap, slip, state.count,
                      time.perf_counter() - begin, where)  # fmt: skip

    def again(self, x, T, load=None, at=1.0, shut=None):
        """(x, Report) at rest from where the nodes lay in the same pose before some number changed, or None where they
        cannot begin there: something passes through something else, or a tetrahedron is inside out."""
        x, P = self.placed(T, x)
        if self._unfit(x, P, shut and shut(T)):
            return None
        x, report = self._evened(*self.settle(x, T, at, AFTER, *(NEARLY if load else (FORCE, MOVE))), T, load)
        return (x, report) if report.settled else None

    def _unfit(self, x, P, faces=None):
        """Why nothing can begin with the nodes at x and the points at P, or "" where it can. `faces`: those that are
        left out of the contact there (`cover`); with them go those of bones that something passes through now."""
        if faces is not None:
            self.on.bare = self.on.rigid[self.on.faces[:, 0]] > 0
            self.uncover(faces, P)
        J = cells.volumes(self.cells, x)[0][self.cells.volume > 0]
        if not np.isfinite(x).all() or J.min(initial=np.inf) <= 0:
            return "a tetrahedron is flat or inside out where it begins"
        found = measure.between(self.on, measure.crossings(self.on, P))
        names = [b.name for b in [*self.softs, *self.bones]]
        pairs = ", ".join(sorted({f"{names[a]} and {names[b]}" for a, b in found}))
        return f"surfaces pass through each other where it begins: {pairs}" if found else ""

    def _evened(self, x, report, T, load):
        """(x, Report) at rest under a `load` that the form decides (`follow`), from nearly at rest (NEARLY): in turns
        until neither changes."""
        if load is None:
            return x, report
        steps, made = report.steps, None
        for _ in range(TURNS):
            if not report.settled:
                break
            made = load(x, report.at, STILL)
            if made is not None:
                self.cells.S, self.cells.a = made
            elif report.residual <= FORCE and report.move <= MOVE:
                break
            x, report = self.settle(x, T, report.at, AFTER, *(NEARLY if made is not None else (FORCE, MOVE)))
            steps += report.steps
        else:
            report = replace(report, settled=False, why="the load that the form asks for does not come to rest")
        return x, replace(report, steps=steps)

    # ---- along a path

    def follow(self, path, x, start=0.0, stop=1.0, step=0.05, stations=(), most=0.2, log=None, yielding=False,
               load=None, shut=None):  # fmt: skip
        """Takes the tissue along `path(s)` (the bones' matrices, or those and the elements' (S, a) there) from its rest
        x at `start` to `stop`. Yields (s, x, Report) at rest at each of the `stations` and at `stop`, and last, where
        it cannot go on, the place it reached with a report that says why. `log` is given a report of every place on the
        way, which are at rest only so far that the next can follow (PASSING). `yielding`: a contact that is crushed
        and leaves the bones no way is given up and written down in `given`, instead of ending there. `load(x, s)`:
        gives the elements' (S, a) for where the nodes are, None where they need no change; asked at every place, and
        at those that are yielded until the two agree. `shut(T)`: (f,) the faces of bones that nothing has to keep
        clear of with the bones at T."""

        def there(s):
            given = path(s)
            return given if isinstance(given, tuple) else (given, None)

        s, sign = start, np.sign(stop - start)
        ends = sorted({float(q) for q in (*stations, stop) if sign * (q - start) > 0}, key=lambda q: sign * q)
        T, made = there(s)
        if made is not None:
            self.cells.S, self.cells.a = made
        x, P = self.placed(T, x)
        if why := self._unfit(x, P, shut and shut(T)):
            nothing = State(np.inf, None, None, None)
            yield s, x, self.report(x, P, nothing, s, False, why, 0, np.nan, np.nan, time.perf_counter())
            return
        self._hold(self._held_at(x, P))
        # how often a shorter way was tried from here, and how often it has been eased (EASES); one more for rest
        state, tries, eased = None, 0, EASES + 1
        while ends:
            step = min(step, most)
            ahead = s + sign * min(step, abs(ends[0] - s))
            if abs(ends[0] - ahead) < 0.2 * step:
                ahead = ends[0]
            T1, made = there(ahead)
            if shut and self.cover(self.on.bare | shut(T1)):
                state = None
            if state is None:
                state = self.state(x, P)
                try:
                    self._factorized(state, x, P)
                except fronts.NotPositive:
                    now, why = time.perf_counter(), "a body is held so little that it turns or slides as a whole"
                    yield s, x, self.report(x, P, state, s, False, why, 0, self.residual(state), np.nan, now)
                    return
            half, _ = there((s + ahead) / 2)
            x1, P1 = self.placed(T1, x)
            d = x1 - x
            D = self.carry @ d
            D[self.soft_points :] = (P1 - P)[self.soft_points :]
            middle = self.points(x, half)[self.soft_points :] - (P + D / 2)[self.soft_points :]
            bow = np.zeros(len(P))  # metres off the chord halfway, and some more: far from the axis of a turn the most
            bow[self.soft_points :] = 1.5 * np.linalg.norm(middle, axis=1)
            along, rest = self._solved(-self._product(state, d, D)) + d, self._solved(-state.gradient)
            bones, why = D[self.soft_points :].copy(), "contact leaves the bones no way"
            # with the answer to the bones' way goes what is left of the forces, unless that bars it: then it stays
            for move in (along + rest, along):
                D = self.carry @ move
                D[self.soft_points :] = bones
                share = self.allowed(x, move, P, D, bow)
                if share < 1:
                    move, D, share = self._ahead(x, P, move, D, bow, share)
                if share >= 1:
                    break
            if share >= 1:
                before = self.cells.S, self.cells.a
                if made is not None:
                    self.cells.S, self.cells.a = made
                asked = ahead == ends[0]
                how = (AFTER, *(NEARLY if load else (FORCE, MOVE))) if asked else (STEPS, *PASSING)
                y, report = self.settle(x1 + (move - d), T1, ahead, *how)
                if shut and (report.settled or not asked) and self.uncover(shut(T1), self.points(y, T1)) and asked:
                    y, report = self.settle(y, T1, ahead, *how)
                if asked:
                    y, report = self._evened(y, report, T1, load)
                if report.settled or not asked:  # on the way what is left of the forces is taken along
                    s, x, state, tries = ahead, y, None, 0
                    eased = EASES + 1 if asked else 0
                    T, P = T1, self.points(x, T1)
                    if load is not None and not asked and (own := load(x, s)) is not None:
                        self.cells.S, self.cells.a = own
                    if log:
                        log(report)
                    if asked:
                        ends.pop(0)
                        yield s, x, report
                    # what barred a step is mostly a contact that had not begun: once it presses, the way is free again
                    step *= next(more for steps, more in GROWTH if report.steps <= steps)
                    continue
                self.cells.S, self.cells.a = before
                share, why = 0.5, report.why
                state = None  # the matrix is that of the place that did not settle
            elif tries < TRIES and step > FINE * most:  # the same answer of the tissue for a shorter way
                step, tries = abs(ahead - s) * max(0.1, 0.8 * share), tries + 1
                continue
            elif eased <= EASES:  # what is left of the forces may bar the way: some steps towards rest, then rest
                how = (AFTER, *NEARLY) if eased == EASES else (EASING, *EASED)
                y, report = self.settle(x, T, s, *how)
                eased, tries, state = EASES if report.settled and eased < EASES else eased + 1, 0, None
                if report.settled or eased <= EASES:
                    x, P = y, self.points(y, T)
                    continue
            step = abs(ahead - s) * max(0.25, min(0.8 * share, 0.5))
            last = step < LEAST * abs(stop - start)  # the way is barred, however little is asked
            if (
                yielding
                and eased > EASES
                and state is not None
                and self._give_up(s, P, D, bow, 0.0 if last else CRUSHED)
            ):
                y, report = self.settle(x, T, s, AFTER, *NEARLY)
                if report.settled:
                    x, state, step = y, None, abs(ahead - s)
                    P = self.points(x, T)
                    continue
                why = f"not at rest after a contact was given up: {report.why}"
            if step < LEAST * abs(stop - start):
                state = self.state(x, P, stiffness=False)
                last = self.report(x, P, state, s, False, why, 0, self.residual(state), np.nan, time.perf_counter())
                if (pair := touch.stopping(self.on, P, D, bow)) is not None:
                    names = [b.name for b in [*self.softs, *self.bones]]
                    last.where["stop"] = sorted({names[self.on.body[p]] for p in pair})
                yield s, x, last
                return

    def cover(self, faces):
        """Leaves these `faces` (f,) of the surfaces out of the contact, and no others; whether that changes any."""
        if np.array_equal(faces, self.on.bare):
            return False
        self.on.bare, self.on.looked, self._last = faces, None, (None, None)
        return True

    def uncover(self, faces, P):
        """`cover` with the points at P, where what lay bare and is asked for again stays out while something still
        passes through it."""
        late, changed = self.on.bare & ~faces, self.cover(faces)
        while late.any():
            found, on = measure.crossings(self.on, P), self.on
            still = np.isin(on.key(on.faces[:, touch.SIDES]), on.key(on.edges[found[:, 0]])).any(1)
            still[found[:, 1]] = True
            if not (still & late & ~on.bare).any():
                break
            changed |= self.cover(on.bare | (still & late))
        return changed

    def _give_up(self, at, P, D, bow, least):
        """Leaves out of the contact what bars the way D of the points under at least so many times the pressure of the
        contact, and writes it down; False where nothing does."""
        pair = touch.stopping(self.on, P, D, bow)
        if pair is None or len(self.given) >= MOST_GIVEN:
            return False
        kind = touch.FACE if self.on.body[pair[1]] == self.on.body[pair[2]] and self._is_face(pair[1:]) else touch.EDGE
        first = pair[:1] if kind == touch.FACE else pair[:2]
        second = pair[len(first) :]
        a, b = int(self.on.body[first[0]]), int(self.on.body[second[0]])
        gap = float(touch.distances(kind, P, pair[None])[0])
        z = min(gap / max(float(self.on.reach[pair].min()), 1e-300), 1.0)
        pressure = CONTACT * self.stress * ((1 - z) ** 2 / z - 2 * (1 - z) * np.log(z)) if z > 0 else np.inf
        if pressure < least * CONTACT * self.stress:
            return False
        names = [body.name for body in [*self.softs, *self.bones]]
        self.let_go([Given(float(at), (names[a], names[b]), pair.tolist(), gap, float(pressure))])
        return True

    def let_go(self, given):
        """Leaves these contacts (Given) out from here on: the points of each no longer press on the other's body."""
        for one in given:
            for p in one.points:
                for q in one.points:
                    other, free = self.on.body[q], np.flatnonzero(self.on.tied[p] < 0)
                    if other != self.on.body[p] and other not in self.on.tied[p] and len(free):
                        self.on.tied[p, free[0]] = other
        self.given += given
        self._last, self.on.looked = (None, None), None

    def begin(self, given=()):
        """Forgets a path it was taken along: the contacts are those at rest, without the `given` ones."""
        self.on.tied[:], self.given, self.matrix, self._last = self._tied, [], None, (None, None)
        self._blend, self.on.bare = len(BLENDS) - 1, np.zeros(len(self.on.faces), bool)
        self.let_go(list(given))

    def _is_face(self, points):
        return bool((np.sort(self.on.faces, axis=1) == np.sort(points)).all(1).any())

    # ---- what comes out

    def reactions(self, x, T):
        """{bone: (force (3,), moment (3,) about the middle of its points)} by which the tissue pulls and presses it."""
        P = self.points(x, T)
        state, out = self.state(x, P, stiffness=False), {}
        for k, bone in enumerate(self.bones):
            points = np.flatnonzero(self.bone_of == k)
            middle = P[points].mean(0)
            own = np.flatnonzero(self.held == k)
            force = -np.concatenate([state.gradient[own], state.pushed[points]])
            at = np.concatenate([x[own], P[points]])
            out[bone.name] = force.sum(0), np.cross(at - middle, force).sum(0)
        return out

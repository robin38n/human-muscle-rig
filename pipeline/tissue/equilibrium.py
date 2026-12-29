"""The shape of soft bodies between moving bones, at rest at every place of a movement (ADR 64).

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
from scipy.spatial import cKDTree

from .. import meshops, native
from . import cells, expel, fronts, law, measure, sheet, touch

FORCE = 1e-4  # unbalanced force left at rest, over the greater of the internal force and stress times section
MOVE = 1e-5  # last move at rest, over the length of the bodies
STEPS = 15  # Newton steps at most that a place on the way is given
# metres beyond the reach of the contact up to which surfaces count as neighbours in the matrix. With five times as much
# it had to be made anew less often, and each factor took twice the work
MARGIN = 0.00002
# Pa/m, the stiffness over its area of what binds a muscle's end to its bone (K_b of specification 2.3): with a tenth of
# it the triceps came 0.23 mm off the ulna with the elbow at 135 degrees, of the 0.2 allowed, with two fifths 0.18
BOND = 5e11
# share of it at the rim of such an end, at points with a neighbour that is free: there 125 kPa make a millimetre,
# so that two ends on bones that move against each other can pass. An end of a few points is all rim, and that of the
# triceps slid 4 mm off the ulna with the elbow at 120 degrees: so many of each hold as if they were not, but for those
# in a joint: held to the femur there the lateral head of the calf was crushed by the tibia from 132 degrees on
RIM, HOLD = 0.00025, 3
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
MORE = 0.02  # by which a round has to make it longer: after two that do not, no other is tried
# the same for tetrahedra that a step takes off their volume: from which share on of what it is worth that counts, and
# how far beyond what they may freely go (cells.SPARE) they are asked to stay (System._strays)
STRAYS, EDGE = 0.01, 0.005
# share of what the slope promises that a step has to bring for one twice as long to be tried (System._further)
STRAIGHT = 0.75
# share of a barred step from which on that much of it is taken, and how much less far than it could go
WORTH, SHORT = 0.25, 0.9
# times as hard as at the place that was asked for it is drawn out of a bone on the way: flesh that gives needs little,
# and with a tenth a place on the way of the knee took 15 steps instead of 5
LEAD = 0.002
# share of the longest step by which a way has to get on in so many steps, or what is caught between the bones bars it:
# then all comes nearly to rest first, with the bones held, and what still bars the way after that is let go past them,
# so many metres round that place (System._let_by), in turns and so often in all before the way ends there. Without that
# rest the lower end of the shoulder blade crept on over the seventh rib by hundredths of a degree for half an hour, and
# what was let by at once stayed caught in the humerus
CREEPS, PATIENCE, ROUND, ENOUGH = 1 / 32, 6, 0.008, 12
STEADY = 1.0  # times the matrix's shear stiffness that flesh which gives has on the way (System._steadied)
STRIDE = 0.004  # metres that a node goes at most in one Newton step
IDLE = 12  # steps one after the other that take next to nothing off the energy, after which a place is given up
LOOKS = 8  # times at most that a place at rest is looked over for what draws its neighbours now, and goes on from there
CORRECTIONS, BETTER = 6, 0.6  # moves by the same factor after a step, and what they have to bring the forces down to
FURTHEST = 3.0  # times the move of a step that it may become longer by these
FINE = 1 / 256  # share of the longest step below which none is tried before it
GROWTH = (2, 2.0), (8, 1.5), (16, 1.0), (np.inf, 0.7)  # by how much the next step is longer after so many Newton steps
# unbalanced force from which on more of the exact stiffness is tried; further off it says little, and with 0.3 nearly
# every second factor failed
NEAR = 0.05
# shares of the stiffness without negative eigenvalues in that which a step is taken with, of the elements and of the
# contacts, the least first that the matrix can bear: with all of it the way to rest is several times as long, with none
# the energy may not fall. A contact always has some, as what it presses may slide off, and most elements have none:
# with one share for both a single muscle took 25 steps where it takes 7
BLENDS = (0.0, 0.0), (0.0, 1.0), (0.03, 1.0), (0.15, 1.0), (0.5, 1.0), (1.0, 1.0)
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
# The most that a load which the tissue's own form decides (`follow`) may still change of an element's own length at
# rest. It follows the form at every step: in turns, each time to rest under what the last rest asked for, that took
# half as many steps again
STILL = 4e-3
NEARLY = 1e-2, 1e-3  # unbalanced force and last move with which a place counts as at rest where the way is barred
# After some Newton steps of all nodes most of them are at rest and a few go on, where two muscles slide or a fold
# opens: a hundredth of the nodes had four fifths of what the next step was worth. So after SOON of them steps of those
# alone follow each one of all, the others held, and of the fewer that go on after them, on two levels: what is still to
# be moved by more than so many metres, so many nodes at least, so many steps at most
SOON = 6
LEVELS = (5e-5, 600, 4), (2e-4, 150, 15)
FAR, LITTLE = 0.008, 0.0005  # metres that a point may go in these steps, in which they know what is held; too few
CELL = 0.006  # metres, of the grid by which that is found
# what a step costs, in seconds: any, each cube, and each operation of the factor. A level is left when a step of it
# takes less energy off a second than the last one of the level above
COST = 0.003, 8e-6, 1 / 1.2e11
# times the pressure of the contact (CONTACT): what bars the way under so much is crushed, to some 3 % of its reach, and
# `follow` may give it up; a pair that only comes near fast asks for smaller steps
CRUSHED = 30.0
# times at most that tissue is drawn on out of a bone at a place that was asked for (`expel`), each so much harder and
# how hard at most, that all comes to rest after that, as what met the bone again may have to be drawn once more, and
# rounds without any progress after which it is left. As long as something is caught only that is progress: faces beside
# it came back round after round, until it was drawn 16000 times as hard and no rest was found
DRAWN, HARDER, HARDEST, LAST, STUCK = 14, 2.0, 128.0, 3, 3
# steps of such a round while something still passes through a bone in the open, and how much one without progress
# counts: the planes that it is drawn to are of use only near where they were laid, and drawn harder and harder it comes
# out in eight rounds of six steps, but in none of fifty
BRIEF, LESS = 6, 0.35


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
    weak: np.ndarray = None  # (p,) which points lie in flesh that a joint leaves no room, where nothing can be held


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


def _volume(P, F, middle=None):
    """The volume within the faces F of the points P, and its gradient (f, 3, 3) on their corners. `middle`: a place
    that stays, for some faces of a closed surface: what the others hold is then the same wherever these go."""
    middle = P[F[:, 0]].mean(0) if middle is None else middle
    a, b, c = (P[F[:, k]] - middle for k in range(3))
    g = np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], axis=1) / 6
    return float((a * g[:, 0]).sum()), g


def _turning(P, F, middle=None):
    """The second derivative (f, 9, 9) of the volume within the faces F by their corners."""
    middle = P[F[:, 0]].mean(0) if middle is None else middle
    out = np.zeros((len(F), 9, 9))
    for i, j, k, sign in ((0, 1, 2, -1), (1, 2, 0, -1), (2, 0, 1, -1), (0, 2, 1, 1), (1, 0, 2, 1), (2, 1, 0, 1)):
        x, y, z = ((P[F[:, k]] - middle) * sign / 6).T
        for a, b, value in ((0, 1, -z), (0, 2, y), (1, 0, z), (1, 2, -x), (2, 0, -y), (2, 1, x)):
            out[:, 3 * i + a, 3 * j + b] = value
    return out


def _enclosed(P, F, middle=None):
    """The volume within the faces F, as `_volume` sees it, and its gradient (p, 3) on all the points P."""
    middle, out = P[F[:, 0]].mean(0) if middle is None else middle, np.zeros_like(P)
    if (kernel := _kernel("enclosed")) is not None:
        return kernel(P, np.ascontiguousarray(F), len(F), middle, out), out
    volume, g = _volume(P, F, middle)
    for i in range(3):
        out[:, i] = np.bincount(F.ravel(), g[:, :, i].ravel(), len(P))
    return volume, out


@functools.cache
def _kernel(name):
    real, whole = native.REALS, native.WHOLE
    takes = {
        "pushes": [real, real, real, whole, whole, native.REAL],
        "enclosed": [real, native.WHOLES, whole, real, real],
    }[name]
    found = native.compiled("tissue/kernels", name, *takes)
    if found is not None and name == "enclosed":
        found.restype = native.REAL
    return found


def _pushed(A, b, rounds=200, tight=1e-9):
    """The pushes f, none of them negative, for which A f reaches b where one is, and is no less elsewhere."""
    A = np.ascontiguousarray(A + 1e-6 * np.diag(np.diag(A)) + 1e-300 * np.eye(len(A)))
    f, own = np.zeros(len(b)), np.diag(A)
    if (kernel := _kernel("pushes")) is not None:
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
    joint: bool = False  # whether it is of flesh that has no room between two bones (region._squeezed)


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
    # [(faces, the push of that pressure, the place it is seen from)]: how it changes as the surface turns, also beside
    # the factor (System._turned)
    turned: list = field(default_factory=list)
    # K and the stiffness of each of `contacts` as they are; in those no element and no pair has a negative eigenvalue
    exact: tuple = None


class System:
    epimysium = None  # what flesh that gives has against being creased (sheet.Epimysium)
    areolar = None  # what lies between neighbours (areolar.Areolar)
    drawn = None  # and how it draws them now (areolar.Pull)
    out = None  # what is on its way out of a bone (expel.Out)
    through = 0  # how often something passes through an open face of one, away from its closed ones
    met = None  # and what passes through its faces that are asked for again (measure.crossings)
    passing = False  # whether it comes to a place on the way, for which `_steadied` helps
    _steady = None  # (which cubes that is for, the stiffness they are given)
    tight = None, None  # (f,) faces of bones near which there is no room for flesh, and for such that gives
    by = ()  # (points, number of the bone) of flesh that is let go past a bone on the way (_let_by)

    def __init__(self, softs, bones, stress, reach, glue=()):
        """`stress`: Pa, the scale of the contact's pressure and of the residual, the matrix's shear stiffness; `reach`:
        metres, or one for each point, from which on surfaces are pressed apart; `glue`: pairs of nodes, numbered
        through all bodies, that are one."""
        self.softs, self.bones, self.stress = softs, bones, stress
        first = np.cumsum([0, *(len(b.cells.X) for b in softs)])
        X = np.concatenate([b.cells.X for b in softs])
        merged = np.arange(len(X))
        for a, b in glue:  # where three meet in a node all are one, in whatever order the pairs come
            while merged[a] != a:
                a = merged[a]
            while merged[b] != b:
                b = merged[b]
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
        loose = np.concatenate([np.full(len(b.V), b.loose) for b in softs])[ours]
        weak = np.concatenate([np.zeros(len(b.V), bool) if b.weak is None else b.weak for b in softs])[ours]
        pairs = np.stack([number[ours], number[start[-1] :]], axis=1)
        self.ends = np.unique(pairs, axis=0, return_inverse=True)[1].ravel()  # which end of a body on a bone each is of
        for end in range(self.ends.max(initial=-1) + 1):
            own = np.flatnonzero(self.ends == end)  # one that is nearly all rim is held by those near its middle too
            far = np.linalg.norm(self.rest[ours[own]] - self.rest[ours[own]].mean(0), axis=1)
            first = own[np.lexsort((far, ~self.core[own], weak[own]))[:HOLD]]
            self.core[first] = True
        self.core &= ~(loose | weak)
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
        self.yields = np.zeros(len(self.rest), bool)  # the points of flesh that has to give (region._squeezed)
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

    def _looked(self, P, share=1.0):
        """The points P, once it is found anew what lies before each of them, and draws it by `share` (areolar)."""
        if self.areolar is not None:
            self.areolar.look(P, share)
            self.drawn = self.areolar.glide(P)
        return P

    def _drawn_anew(self, x, P, force, share):
        """Whether the nodes at x are no longer at rest once what lies before each point is found anew; then it draws
        them by `share`."""
        if self.areolar is None:
            return False
        before = self.areolar.pulls
        self._looked(P)
        if self.residual(self.state(x, P, stiffness=False)) <= force:
            return False
        if share < 1:
            self.areolar.pulls = before
            self._looked(P, share)
        return True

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

    def _pressed(self, P, stiffness):
        """`touch.contacts`, in NumPy where there is no compiler."""
        if (found := touch.contacts(self.on, P, CONTACT * self.stress, stiffness)) is not None:
            return found
        parts = []
        for kind, pairs, *given in self._pairs(P):
            E, g, H = touch.pressed(kind, P, pairs, *given, stiffness)
            parts.append((pairs, E, g, H, touch.pressed(kind, P, pairs, *given, True, False)[2]))
        return [np.concatenate(q) for q in zip(*parts)]

    def state(self, x, P, stiffness=True, along=False):
        """The State with the nodes at x and the points at P. `along`: its stiffness is asked for a way of the bones:
        there neighbours go together, and what draws them does not hold them to where they are."""
        if stiffness and self.areolar is not None:  # a step is judged by the faces that its beginning is drawn to
            self.drawn = self.areolar.glide(P)
        energy, gradient, K, exact = cells.evaluate(self.cells, x, stiffness)
        if not np.isfinite(energy):
            return State(np.inf, None, None, None)
        pairs, E, g, soft, sharp = self._pressed(P, stiffness)
        pushed, energy, count = np.zeros_like(P), energy + float(E.sum()), len(pairs)
        for i in range(3):
            pushed[:, i] += np.bincount(pairs.ravel(), g[:, :, i].ravel(), len(P))
        contacts, sharp = [(pairs, soft if stiffness else None)], [sharp if stiffness else None]
        for first, shell in self.shells:
            its = P[first : first + int(max(shell.faces.max(), shell.hinges.max(initial=0))) + 1]
            E, g, H = sheet.stretch(shell, its, stiffness, None)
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
                wide[:, :9, :9], own[:, :9, :9] = H
                contacts += (np.concatenate([faces, faces[:, 2:]], axis=1), wide), (hinges, H2)
                sharp += own, H2
        wide, turned = [], []
        for (faces, rest, *part), lent in zip(self.whole, self.lent):
            middle, others = part or (None, 0.0)  # of a part of the system: what the faces that are held enclose
            volume, own = _enclosed(P, faces, middle)
            volume += others
            stiff, off = self.firmness[2] * self.taken, volume / rest - 1
            energy += (0.5 * stiff * off + lent) * rest * off
            push = stiff * off + lent
            pushed += push * own
            if stiffness:
                wide.append((stiff / rest, self.carry.T @ own))
                turned.append((faces, push, middle))
        if len(self.bonds):
            ours, anchor = self.bonds[:, 0], self.bonds[:, 1]
            pull = self.firm[:, :1, 0] * (P[ours] - P[anchor])
            energy += 0.5 * float((pull * (P[ours] - P[anchor])).sum())
            pushed[ours] += pull
            pushed[anchor] -= pull
            contacts.append((self.bonds, self.firm if stiffness else None))
            sharp.append(self.firm)
        for one in self._layers:
            E, g, H = one.pressed(P, stiffness)
            H = np.zeros_like(H) if along and one is self.drawn else H
            energy += E
            for i in range(3):
                pushed[:, i] += np.bincount(one.pairs.ravel(), g[:, :, i].ravel(), len(P))
            contacts.append((one.pairs, H))
            sharp.append(H)
        return State(energy, gradient + self.carry.T @ pushed, gradient, K, contacts, pushed, count, wide, turned,
                     (exact, sharp))  # fmt: skip

    @property
    def _layers(self):
        """What holds four points at a time beside the contact."""
        return [one for one in (self.epimysium, self.out, self.drawn) if one is not None]

    def _product(self, state, d, D):
        """The stiffness times a move d of the nodes and D of the points: the forces it asks for on the nodes."""
        corners, out = self.cells.corners, np.zeros_like(d)
        on = corners >= 0
        own = np.where(on[:, :, None], d[corners], 0).reshape(len(corners), 24)
        moved = np.abs(own).max(1) > 0
        moved = slice(None) if moved.all() else moved  # a choice of them is a copy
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

    def _steadied(self, state):
        """`state` with flesh that gives as hard to shear as if its cubes were full of other flesh (STEADY), for the
        way: beside a rim a corner of such a cube has next to no stiffness by itself. It was foretold to go by up to 20
        mm where the bones go by a tenth of one, into what lies beside it, and no step was left."""
        if self._steady is None:
            c, own = self.cells, self.straying.any() * (self.straying == 0) * (self.cells.volume > 0).any(1)
            some = np.flatnonzero(own)
            ways = np.concatenate([-c.inverse[some].sum(2, keepdims=True), c.inverse[some]], axis=2)
            each = np.einsum("ct,ctia,ctja->ctij", STEADY * self.stress * c.whole[some], ways, ways)
            shear = np.zeros((len(some), 8, 8))
            for t, corners in enumerate(cells.KUHN):
                shear[:, corners[:, None], corners] += each[:, t]
            self._steady = some, np.einsum("cij,ab->ciajb", shear, np.eye(3)).reshape(-1, 24, 24)
        some, more = self._steady
        if len(some):
            state.K = state.K.copy()
            state.K[some] += more
        return state

    def _pattern(self, x, P):
        """A matrix in which the surfaces that press on each other now, or soon will, act on each other. The order of
        elimination is kept from one to the next while it serves: contacts come and go, the bodies stay."""
        sets = [self.cells.corners, *(self.nodes[first + shell.hinges, 0] for first, shell in self.shells)]
        for kind, pairs in zip((touch.FACE, touch.EDGE), touch.about(self.on, P, self.on.reach + MARGIN)[:2]):
            close = touch.distances(kind, P, pairs) < self.on.reach[pairs].min(1) + MARGIN
            sets.append(self.nodes[pairs[close]].reshape(-1, 16))
        sets += [self.nodes[one.pairs].reshape(-1, 16) for one in self._layers]
        self.matrix = fronts.Matrix(self.free, sets, self._order)
        if self._order is not None and self.matrix.work.sum() > GROWN * self._least:
            self.matrix = fronts.Matrix(self.free, sets)
            self._least = np.inf
        self._order = self.matrix.fronts
        self._least = min(self._least, float(self.matrix.work.sum()))

    def _factorized(self, state, x, P, shares=(1.0, 1.0)):
        """The factor of the stiffness without negative eigenvalues, or of `shares` of it, of the elements and of the
        contacts, and the rest of the exact."""
        K, sharp = state.exact
        for again in (False, True):
            if self.matrix is None or again:
                self._pattern(x, P)
            self.matrix.clear()
            try:
                self.matrix.add_cells(self.cells.corners, state.K, K, shares[0])
                for (pairs, H), exact in zip(state.contacts, sharp):
                    self.matrix.add_pairs(pairs, H, self.nodes, self.share, exact, shares[1])
                break
            except KeyError:  # the surfaces have slid past those they were near
                if again:
                    raise
        self.matrix.factorize()
        # the volumes of whole bodies join every point of one to every other: they go beside the factor (Woodbury)
        self._wide, self._turned = None, []
        if state.wide:
            half = self.matrix.half(np.stack([np.where(self.free[:, None], own, 0) for _, own in state.wide]))
            ease = np.diag([1 / c for c, _ in state.wide])
            self._wide = np.linalg.inv(ease + self.matrix.across(half, half)), half

    def _stiffened(self, state, x, P, near):
        """The factor of as exact a stiffness as has none but positive eigenvalues (BLENDS). What served last is where
        it starts, one better at a time."""
        if near:
            # what says that a place is at rest is a step by the exact one, which alone tells how far off it still is
            level = 0 if self.residual(state) <= 10 * FORCE else max(self._blend - 1, 0)
            while level < len(BLENDS) - 1:
                try:
                    self._factorized(state, x, P, BLENDS[level])
                    # far from rest the pressure it goes with says nothing yet, and it may leave no stiffness
                    self._blend = level
                    self._turned = [(faces, push * _turning(P, faces, middle)) for faces, push, middle in state.turned]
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
        if self._wide is None:
            x = self.matrix.solve_all(many)
        else:  # it is taken off half the way there
            small, half = self._wide
            own = self.matrix.half(many)
            x = self.matrix.back(own - np.tensordot(self.matrix.across(own, half) @ small, half, 1))
        return x if b.ndim == 3 else x[0]

    def allowed(self, x, move, P, D, bow=0.0, checked=None):
        """How far along a move of nodes and points nothing meets and no tetrahedron turns inside out; nowhere along one
        that is no move of a body."""
        if not np.abs(D).max(initial=0) < self.length:
            return 0.0
        return min(cells.safe_step(self.cells, x, move), touch.safe_step(self.on, P, D, bow, checked))

    def _ahead(self, x, P, move, D, bow, share=0.0, worth=np.inf, checked=None):
        """(move of the nodes, of the points, how far it can be gone) with the contacts that a step by the tangent runs
        into: the tangent knows what presses, not what is about to. Of all that meets on the way a distance is asked for
        at its end, and of the tetrahedra that it takes off their volume for more than the energy `worth` that they stay
        near it (`_strays`), by pushes that never pull; what then does so instead is added, some rounds over. What goes
        furthest of these and of the move itself, whose `share` is, is taken. `checked`: what `allowed` found on it."""
        first, there, bones, best = move, D, D[self.soft_points :].copy(), (move, D, share)
        pairs, shares, ways, now = np.zeros((0, 4), np.int64), np.zeros((0, 4)), np.zeros((0, 3)), np.zeros(0)
        tets, nodes, turns = np.zeros(0, np.int64), np.zeros((0, 4), np.int64), np.zeros((0, 4, 3))
        side, level = np.zeros(0), np.zeros(0)
        penalty = cells.straying(self.cells, x) if worth < np.inf else None
        # round by round, a push of 1 that parts each pair (fronts.Matrix.half), and which are for tetrahedra
        halves, matrix, push, own, other, idle = [], np.zeros((0, 0)), np.zeros(0), np.zeros(0, bool), move, 0
        across = []
        for _ in range(AHEAD):
            met = touch.meeting(self.on, P, D, bow, checked)
            order = np.argsort(np.concatenate([t for *_, t in met]))[:MET] if met else []
            new, far, *of = self._strays(x, other, penalty, tets, worth)
            if not len(order) and not len(new):
                break
            asked = []
            if len(order):
                *more, gap = [np.concatenate(q)[order] for q in list(zip(*met))[:4]]
                pairs, shares, ways, now = (np.concatenate(q) for q in zip((pairs, shares, ways, now), (*more, gap)))
                asked.append(self._pushes(np.ones(len(order)), *more, apart=True))
            if len(new):
                asked.append(of[:2])
                tets, nodes, turns, side, level = (
                    np.concatenate(q) for q in zip((tets, nodes, turns, side, level), (new, *of))
                )
            own = np.concatenate([own, np.arange(len(order) + len(new)) >= len(order)])
            for one in asked:
                halves.append(self.matrix.half_at(*one))
                if self._wide is not None:  # what stands beside the factor, once for each group of pushes
                    small, wide = self._wide
                    across.append(self.matrix.across(halves[-1], wide))
                    own_wide = across[-1] @ small
                blocks = []
                for j, half in enumerate(halves):
                    block = self.matrix.across(halves[-1], half)
                    if self._wide is not None:
                        block -= own_wide @ across[j].T
                    blocks.append(block)
                block = np.concatenate(blocks, axis=1)
                matrix = np.block([[matrix, block[:, : len(matrix)].T], [block]])  # how far each parts every pair
            gap, wanted = np.empty(len(own)), np.empty(len(own))
            gap[~own] = np.einsum("nk,nki,ni->n", shares, (P + there)[pairs], ways)
            # what presses already is held where it is: asked for more, a step would lead uphill
            wanted[~own] = np.minimum(LEFT * self.on.reach[pairs].min(1), now)
            # a volume does not go with the move but bends: what is left of that is seen at the end of the last one
            gap[own], wanted[own] = side * far - matrix[own, : len(push)] @ push, level
            push = _pushed(matrix, wanted - gap)
            force = self._pushes(push[~own], pairs, shares, ways)
            np.add.at(force, nodes, push[own, None, None] * turns)
            other = first + self._by_factor(np.where(self.free[:, None], force, 0.0))
            if not np.abs(other).max() <= FURTHEST * max(np.abs(first).max(), STRIDE):
                break  # no way round what it runs into
            D = self.carry @ other
            D[self.soft_points :] = bones
            checked = []  # what bars this move tells the pushes of the next round, and nothing of any other move
            share = self.allowed(x, other, P, D, bow, checked)
            if not share and not checked:
                checked = None
            idle = idle + 1 if share < best[2] + MORE else 0
            if share > best[2] or len(tets) and share == best[2]:
                best = other, D, share
            if share >= 1 and not len(new) or share < 1 and idle == 2:
                break
        return best

    def _strays(self, x, move, before, known, worth):
        """(numbers of the tetrahedra that the `move` takes off their volume for more energy than `worth`, but for the
        `known` ones; the volumes at its end of these and then of the new ones; their nodes (m, 4); how each grows with
        these (m, 4, 3), times the side from which it is held; and the level it is held at, times that). `before`: what
        `cells.straying` says at x. Up to SPARE nothing holds one, and the tangent does not know that something will:
        two to thirty small ones at the rim of a cage cut the steps of a whole region to an eighth."""
        own, none = self.cells, np.zeros(0)
        if before is None:
            return none.astype(np.int64), none, np.zeros((0, 4), np.int64), np.zeros((0, 4, 3)), none, none
        there = x + move
        rise = (cells.straying(own, there) - before).ravel()
        rise[known] = 0.0
        some = np.argsort(-rise)[:MET]
        some = some[rise[some] > worth]
        held = np.concatenate([known, some])
        far = np.linalg.det(cells.gradients(own, there, held // 6)[np.arange(len(held)), held % 6])
        if not len(some):
            return some, far, np.zeros((0, 4), np.int64), np.zeros((0, 4, 3)), none, none
        c, t = some // 6, some % 6
        F = cells.gradients(own, x + move / 2, c)[np.arange(len(c)), t]
        inverse = own.inverse[c, t]
        grows = np.einsum("nij,nkj->nki", law.cofactor(F), np.concatenate([-inverse.sum(1, keepdims=True), inverse], 1))
        now = np.linalg.det(cells.gradients(own, x, c)[np.arange(len(c)), t])
        then, firm = far[len(known) :], own.firm[c] > 0
        side = np.where(then < now, 1.0, -1.0)
        low = np.where(firm, np.minimum(1 - cells.SPARE - EDGE, now), 0.8 * np.minimum(cells.FLAT, now))
        level = side * np.where(then < now, low, np.maximum(1 + cells.SPARE + EDGE, now))
        return some, far, own.corners[c[:, None], cells.KUHN[t]], side[:, None, None] * grows, side, level

    def _pushes(self, size, pairs, shares, ways, apart=False):
        """The forces (n, 3) on the free nodes of pushes of a `size` that part these pairs, or `apart` those of each at
        the nodes that carry it: (nodes (m, 16), forces (m, 16, 3))."""
        nodes = self.nodes[pairs].reshape(-1, 16)
        push = (size[:, None, None] * shares[:, :, None] * self.share[pairs])[..., None] * ways[:, None, None]
        push = push.reshape(-1, 16, 3)
        if apart:
            return nodes, push
        out = np.zeros((self.n, 3))
        np.add.at(out, nodes[nodes >= 0], push[nodes >= 0])
        return out * self.free[:, None]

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

    def settle(self, x, T, at=0.0, most=AFTER, force=FORCE, move=MOVE, load=None):
        """(x, Report) at rest with the bones where they are; without a last `move` asked for only as far as the forces
        say, the volumes held as on the way. `load` (as of `follow`) is asked before every step."""
        P = self._looked(self.points(x, T))
        if move is None:
            if self.pressures is None:
                self._hold(self._held_at(x, P))
            x, report = self._come(x, T, at, most, force, move)
            self._draw(x, self.points(x, T))
        else:
            self._hold()
            x, report = self._come(x, T, at, most, force, move, load)
            self._hold(self._held_at(x, self.points(x, T)))
        return x, report

    def _come(self, x, T, at, most, force, move, load=None):
        """`settle` with the volumes held as they are."""
        begin, P = time.perf_counter(), self.points(x, T)
        last, idle, looks = np.inf, 0, LOOKS
        for n in range(most):
            # what the tissue's own form decides goes along with it, step by step: at rest both are
            if load is not None and (made := load(x, at, STILL)) is not None:
                self.cells.S, self.cells.a = made
            state = self.state(x, P)
            state = self._steadied(state) if self.passing else state
            residual = self.residual(state)
            if residual <= force and move is None:
                return x, self.report(x, P, state, at, True, "", n, residual, last, begin)
            self._stiffened(state, x, P, residual <= NEAR)
            asked = self._solved(-state.gradient)
            last = float(np.abs(asked).max()) / self.length
            if residual <= force and move is not None and last <= move:
                if self._blend == 0 or move > MOVE or (down := self._off_the_ridge(x, P, state)) is None:
                    if looks and self._drawn_anew(x, P, force, 1.0 if looks == LOOKS else 0.5):
                        looks -= 1
                        continue
                    return x, self.report(x, P, state, at, True, "", n, residual, last, begin)
                x, P = down
                continue
            found, whole = self._stepped(x, P, state, residual, asked)
            if found is None:
                why = "contact leaves no way" if whole < 1e-8 else "the energy no longer falls"
                return x, self.report(x, P, state, at, False, why, n, residual, last, begin)
            idle = idle + 1 if state.energy - found[2].energy < 1e-9 * abs(state.energy) and residual > 1e-2 else 0
            if idle > IDLE:
                why = "the energy hardly falls and the forces do not"
                return x, self.report(x, P, state, at, False, why, n, residual, last, begin)
            x, P, energy = self._corrected(*found[:3])
            # by then most of it is at rest; and close to rest all of it goes there together, faster with every step
            if n >= SOON and residual > 10 * FORCE:
                x, P = self._eased(x, P, state, asked, (state.energy - energy) / self._cost())
        state = self.state(x, P, stiffness=False)
        why = f"not at rest after {most} steps"
        return x, self.report(x, P, state, at, False, why, most, self.residual(state), last, begin)

    def _stepped(self, x, P, state, residual, asked):
        """(what `_downhill` finds along the move that was `asked` for, None for nothing; how far that may be gone)."""
        d = asked * min(1.0, STRIDE / max(float(np.abs(asked).max()), 1e-300))
        D = self.carry @ d
        checked = []
        slope, share, whole, found = (
            float((state.gradient * d).sum()),
            self.allowed(x, d, P, D, checked=checked),
            0.0,
            None,
        )
        there = self.state(x + d, P + D, stiffness=False) if share == 1 else None
        ways = [(d, D, share, there)]
        # what it would run into kept apart, and where that leads nowhere as far as it goes
        if there is None or there.energy > state.energy + 1e-4 * slope:
            seen = checked if share or checked else None
            ways.insert(0, (*self._ahead(x, P, d, D, 0.0, share, STRAYS * 0.5 * abs(slope), seen), None))
        for d, D, share, there in ways:
            whole = max(whole, share)
            one = self._downhill(x, P, state, residual, d, D, share, there)
            if one and (found is None or one[2].energy < found[2].energy):
                found = one
            if one and one[3] >= 0.1 * share:
                break
        return found, whole

    # ---- the few that go on

    def _cost(self):
        """Seconds that a step of all its nodes takes, reckoned and not measured: a run has to come out as the last."""
        some, cube, operation = COST
        return some + cube * len(self.cells.corners) + operation * (self.matrix.total if self.matrix else 0.0)

    def _eased(self, x, P, state, asked, rate, level=0, room=FAR):
        """(x, P) after steps of the nodes alone that the last step `asked` to move, the others held: as long as these
        take more energy off for their cost than that one did, at the `rate`. The bounds of every step are the same, and
        no point goes further than `room`: beyond may lie what the part, or the one it is a part of, does not know."""
        if level == len(LEVELS) or room < LITTLE:
            return x, P
        least, count, steps = LEVELS[level]
        moved = np.where(self.free, np.linalg.norm(asked, axis=1), 0.0)
        if not moved.any():
            return x, P
        on = moved > min(least, 0.3 * moved.max())
        many = int(np.clip(on.sum(), min(count, len(moved)), max(len(moved) // 4, 1)))
        on = self._beside(moved >= max(np.partition(moved, -many)[-many], 1e-300)) & self.free
        if on.sum() > 0.8 * self.free.sum():
            return x, P
        part, nodes, points = self._part(on, P, state)
        y, Q = x[nodes], P[points]
        begin = Q.copy()
        for _ in range(steps):
            now = part.state(y, Q)
            residual = part.residual(now)
            part._stiffened(now, y, Q, residual <= NEAR)
            own = part._solved(-now.gradient)
            found, _ = part._stepped(y, Q, now, residual, own)
            if found is None:
                break
            z, R, energy = part._corrected(*found[:3])
            if (gone := float(np.abs(R - begin).max())) > room:
                break
            y, Q, its = z, R, (now.energy - energy) / part._cost()
            y, Q = part._eased(y, Q, now, own, its, level + 1, room - gone)
            if its < rate:
                break
        x, P = x.copy(), P.copy()
        x[nodes], P[points] = y, Q
        return x, P

    def _beside(self, on):
        """The nodes `on` (n,) and those that share a cube or a hinge of a shell with one of them."""
        corners, out = self.cells.corners, on.copy()
        some = corners[(on[corners] & (corners >= 0)).any(1)]
        out[some[some >= 0]] = True
        for first, shell in self.shells:
            hinges = self.nodes[first + shell.hinges, 0]
            some = hinges[(on[hinges] & (hinges >= 0)).any(1)]
            out[some[some >= 0]] = True
        return out

    def _part(self, on, P, state):
        """(a System of the nodes `on` alone, its nodes and its points among these): it has the cubes, faces, bonds and
        volumes that move with them, and of the others the faces and edges that lie within FAR of those, held."""
        c, s, corners = self.cells, self.on, self.cells.corners
        cubes = np.flatnonzero((on[corners] & (corners >= 0)).any(1))
        goes = (on[self.nodes] & (self.nodes >= 0) & (self.share > 0)).any(1)
        kept, chosen, near = [], [], FAR + float(s.reach.max()) + touch.PAD
        moving = [np.flatnonzero(goes[of].any(1)) for of in (s.faces, s.edges)]
        boxes = [touch._boxes(P, P, of)[:2] for of in (s.faces, s.edges)]
        low, high = (np.concatenate([b[k][m] for b, m in zip(boxes, moving)]) for k in (0, 1))
        for of, m, (lowest, highest) in zip((s.faces, s.edges), moving, boxes):
            some = touch.around(low - near, high + near, lowest, highest, CELL)
            some[m] = True
            chosen.append(some)
            some = of[some]
            # one that moves comes first: by its first point the search tells what moves from what is held
            first = goes[some].argmax(1)
            kept.append(some[np.arange(len(some))[:, None], (first[:, None] + np.arange(of.shape[1])) % of.shape[1]])
        points, nodes = goes.copy(), np.zeros(self.n, bool)
        for own in kept:
            points[own] = True
        bonds = np.flatnonzero(goes[self.bonds[:, 0]])
        points[self.bonds[bonds]] = True
        for one in self._layers:
            points[one.pairs[goes[one.pairs].any(1)]] = True
        shells = []
        for first, shell in self.shells:
            f, h = (np.flatnonzero(goes[first + of].any(1)) for of in (shell.faces, shell.hinges))
            if len(f):
                shells.append((first, shell, f, h))
                points[first + shell.hinges[h]] = True
        its = corners[cubes]
        nodes[its[its >= 0]] = True
        nodes[self.nodes[goes][self.nodes[goes] >= 0]] = True
        nodes, points = np.flatnonzero(nodes), np.flatnonzero(points)
        node, point = np.full(self.n + 1, -1), np.full(len(goes), -1)
        node[nodes], point[points] = np.arange(len(nodes)), np.arange(len(points))

        q = object.__new__(System)
        q.n, q.free, q.X, q.rest = len(nodes), on[nodes], self.X[nodes], self.rest[points]
        q.stress, q.length = self.stress, self.length
        q.force = max(float(np.linalg.norm(state.elastic)), self.force)  # as large as in the whole
        q.cells = object.__new__(cells.Cells)
        q.cells.corners = np.ascontiguousarray(node[its])
        for name in "volume", "S", "a", "k", "bulk", "loose", "firm", "lift", "lifts", "inverse", "whole":
            setattr(q.cells, name, np.ascontiguousarray(getattr(c, name)[cubes]))
        q.nodes = np.where(goes[points][:, None], node[self.nodes[points]], -1)
        q.share = np.where(q.nodes >= 0, self.share[points], 0.0)
        rows, columns = np.nonzero(q.nodes >= 0)
        q.carry = sparse.csr_matrix((q.share[rows, columns], (rows, q.nodes[rows, columns])), shape=(len(points), q.n))
        q.soft_points = int(np.searchsorted(points, self.soft_points))
        of = lambda a: np.ascontiguousarray(a[points])  # noqa: E731
        held = np.ascontiguousarray(~goes[points], np.int64)
        faces, edges = (np.ascontiguousarray(point[own]) for own in kept)
        q.on = touch.Surfaces(faces, edges, of(s.body), held, of(s.tied), of(s.reach), of(s.area),
                              s.edge_area[chosen[1]], s.length[chosen[1]], None, s.bare[chosen[0]])  # fmt: skip
        if s.inside:
            q.on.inside = {m: faces[chosen[0]] for m, faces in s.inside.items() if faces[chosen[0]].any()}
        q.bonds, q.firm = np.ascontiguousarray(point[self.bonds[bonds]]), self.firm[bonds]
        layers = self.out, self.epimysium, self.drawn
        q.out, q.epimysium, q.drawn = (one and one.part(goes, point) for one in layers)
        q.shells = [(0, replace(
            shell, faces=np.ascontiguousarray(point[first + shell.faces[f]]), inverse=shell.inverse[f],
            volume=shell.volume[f], hinges=np.ascontiguousarray(point[first + shell.hinges[h]]), angle=shell.angle[h],
            stiff=shell.stiff[h])) for first, shell, f, h in shells]  # fmt: skip
        q.whole, q.lent = [], []
        for (faces, rest, *part), lent in zip(self.whole, self.lent):
            if len(m := np.flatnonzero(goes[faces].any(1))):
                middle, others = part or (P[faces[:, 0]].mean(0), 0.0)
                others += _volume(P, faces, middle)[0] - _volume(P, faces[m], middle)[0]
                q.whole.append((point[faces[m]], rest, middle, others))
                q.lent.append(lent)
        q.firmness, q.taken = self.firmness, self.taken
        q.matrix, q._order, q._least, q._last, q._turned = None, None, np.inf, (None, None), []
        q._blend, q._wide, q.given = self._blend, None, []
        return q, nodes, points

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

    def _downhill(self, x, P, state, residual, d, D, share, ahead=None):
        """(nodes, points, state, share of the move d) as far along it as the energy falls enough, None for nowhere.
        `ahead`: the state at that `share` of it, where it is known."""
        slope = float((state.gradient * d).sum())
        while share > 1e-10:
            ahead = ahead or self.state(x + share * d, P + share * D, stiffness=False)
            # close to rest the energy no longer tells its last digits: there the force has to fall
            small = abs(slope) * share < 1e-11 * max(abs(state.energy), abs(ahead.energy), 1e-30)
            if ahead.energy <= state.energy + 1e-4 * share * slope or (
                small and self.residual(ahead) <= residual * (1 + 1e-9)
            ):
                return (
                    self._further(x, P, state, d, D, ahead, slope)
                    if share == 1
                    else (x + share * d, P + share * D, ahead, share)
                )
            share, ahead = share / 2, None
        return None

    def _further(self, x, P, state, d, D, ahead, slope):
        """What `_downhill` finds, on along the move d from its end `ahead` as long as the energy falls nearly as it did
        at the beginning. Along a valley a stiffness without negative eigenvalues asks for far too little: 57 steps one
        after the other went the same way."""
        times = 1.0
        while state.energy - ahead.energy > STRAIGHT * times * -slope and 2 * times * np.abs(d).max() < STRIDE:
            if self.allowed(x, 2 * times * d, P, 2 * times * D) < 1:
                break
            more = self.state(x + 2 * times * d, P + 2 * times * D, stiffness=False)
            if not more.energy < ahead.energy:
                break
            times, ahead = 2 * times, more
        return x + times * d, P + times * D, ahead, times

    def _corrected(self, x, P, state):
        """(x, P, energy) moved on by the factor at hand as long as that takes off most of the forces that a step has
        left. A step goes straight on where what keeps its volume or its length would turn, and is off by the square of
        its size; that is stiff but near, and the factor of the place before still knows it."""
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
        return x, P, state.energy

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
        closed, self.tight = (shut(T), (shut(T, "parted"), shut(T, "tight"))) if shut else (None, (None, None))
        if self._unfit(x, P, closed) or self.through:
            return None
        rest = self._cleared(x, T, at, closed, load) if shut else self.settle(x, T, at, AFTER, FORCE, MOVE, load)
        return rest if rest[1].settled else None

    def _unfit(self, x, P, faces=None):
        """Why nothing can begin with the nodes at x and the points at P, or "" where it can. `faces`: those that are
        left out of the contact there (`cover`); with them go those of bones that something passes through now."""
        self.out, self.through = None, 0
        if self.by:
            self._held_again()
        if faces is not None:
            self.meet(faces, P)
        else:
            self.cover(np.zeros(len(self.on.faces), bool))
        J = cells.volumes(self.cells, x)[0][self.cells.volume > 0]
        if not np.isfinite(x).all() or J.min(initial=np.inf) <= 0:
            return "a tetrahedron is flat or inside out where it begins"
        found = measure.between(self.on, measure.crossings(self.on, P))
        names = [b.name for b in [*self.softs, *self.bones]]
        pairs = ", ".join(sorted({f"{names[a]} and {names[b]}" for a, b in found}))
        return f"surfaces pass through each other where it begins: {pairs}" if found else ""

    # ---- along a path

    def follow(self, path, x, start=0.0, stop=1.0, step=0.05, stations=(), most=0.2, log=None, yielding=False,
               load=None, shut=None):  # fmt: skip
        """Takes the tissue along `path(s)` (the bones' matrices, or those and the elements' (S, a) there) from its rest
        x at `start` to `stop`. Yields (s, x, Report) at rest at each of the `stations` and at `stop`, and last, where
        it cannot go on, the place it reached with a report that says why. `log` is given a report of every place on the
        way, which are at rest only so far that the next can follow (PASSING). `yielding`: a contact that is crushed
        and leaves the bones no way is given up and written down in `given`, instead of ending there. `load(x, s)`:
        gives the elements' (S, a) for where the nodes are, None where they need no change; asked at every place, and
        at those that are yielded until the two agree. `shut(T, how)`: (f,) the faces of bones that nothing has to keep
        clear of with the bones at T; what lay between them goes out of the bones again as they part (`expel`)."""

        def there(s):
            given = path(s)
            return given if isinstance(given, tuple) else (given, None)

        s, sign = start, np.sign(stop - start)
        ends = sorted({float(q) for q in (*stations, stop) if sign * (q - start) > 0}, key=lambda q: sign * q)
        T, made = there(s)
        if made is not None:
            self.cells.S, self.cells.a = made
        x, P = self.placed(T, x)
        self.tight = None, None
        if why := self._unfit(x, P, shut and shut(T)):
            nothing = State(np.inf, None, None, None)
            yield s, x, self.report(x, P, nothing, s, False, why, 0, np.nan, np.nan, time.perf_counter())
            return
        self._hold(self._held_at(x, self._looked(P)))
        # how often a shorter way was tried from here, and how often it has been eased (EASES); one more for rest
        state, tries, eased, trail, soothed, stuck = None, 0, EASES + 1, [], np.inf, (np.inf, 0)
        while ends:
            step = min(step, most)
            ahead = s + sign * min(step, abs(ends[0] - s))
            if abs(ends[0] - ahead) < 0.2 * step:
                ahead = ends[0]
            T1, made = there(ahead)
            bare, inside = self.on.bare, self.on.inside
            closed = shut(T1) if shut else None
            if shut and self.cover(bare | closed, inside):
                state = None
            if state is None:
                state = self._steadied(self.state(x, P, along=True))
                try:
                    self._factorized(state, x, P)
                except fronts.NotPositive:
                    self.cover(bare, inside)
                    now, why = time.perf_counter(), "a body is held so little that it turns or slides as a whole"
                    yield s, x, self.report(x, P, state, s, False, why, 0, self.residual(state), np.nan, now)
                    return
            x1, d, D, bow = self._carried(there, s, ahead, x, P)
            along, rest = self._solved(-self._product(state, d, D)) + d, self._solved(-state.gradient)
            bones, why, best = D[self.soft_points :].copy(), "contact leaves the bones no way", (None, None, -1.0)
            # with the answer to the bones' way goes what is left of the forces, unless that bars it: then it stays
            for move in (along + rest, along):
                D = self.carry @ move
                D[self.soft_points :] = bones
                share = self.allowed(x, move, P, D, bow)
                if share < 1:
                    move, D, share = self._ahead(x, P, move, D, bow, share)
                if share > best[2]:
                    best = move, D, share
                if share >= 1:
                    break
            trail = [*trail[-PATIENCE:], s]
            slow = min(CREEPS * most, WORTH * abs(ends[0] - trail[0]))  # before the end every step is short
            if shut and len(trail) > PATIENCE and abs(s - trail[0]) < slow:
                self.cover(bare, inside)
                stuck = (stuck[0], stuck[1] + 1) if abs(s - stuck[0]) < CREEPS * most else (s, 1)
                if stuck[1] > ENOUGH:
                    state, why = self.state(x, P, stiffness=False), "the bones hardly get on"
                    now = time.perf_counter()
                    yield s, x, self.report(x, P, state, s, False, why, 0, self.residual(state), np.nan, now)
                    return
                step, state, trail = max(step, CREEPS * most), None, []
                if abs(s - soothed) < CREEPS * most:
                    self._let_by(x, P, *best[:2], bow, shut(T1, "parted"), shut(T1, "tight"))
                    soothed = np.inf
                    continue
                # with the bones held most of what is caught between them gets out of the way by itself
                pressures, soothed = self.pressures, s
                y, report = self.settle(x, T, s, AFTER, *NEARLY)
                if report.settled:
                    x, P = y, self.points(y, T)
                else:
                    self._hold(pressures)
                continue
            move, D, share = best
            if WORTH <= best[2] < 1:  # as far as that goes, a little less far: nothing new is asked
                near = s + sign * SHORT * best[2] * abs(ahead - s)
                x2, d2, D2, bow2 = self._carried(there, s, near, x, P)
                move2 = np.where(self.free[:, None], SHORT * best[2] * best[0], d2)
                D2 = np.concatenate([(self.carry @ move2)[: self.soft_points], D2[self.soft_points :]])
                T2, made2 = there(near)
                if shut:
                    closed = shut(T2)
                    if self.cover(bare | closed, inside):
                        state = None
                if near != s and self.allowed(x, move2, P, D2, bow2) >= 1:
                    ahead, x1, d, move, D, bow, share = near, x2, d2, move2, D2, bow2, 1.0
                    T1, made = T2, made2
            blocked = share < 1
            if blocked and self.cover(bare, inside):
                state = None
            if share >= 1:
                before = self.cells.S, self.cells.a, self.on.tied.copy(), self.by, self.out
                pressures, tight, through = self.pressures, self.tight, self.through
                previous = getattr(load, "r", None)  # region.Taut remembers the length that made S and a
                if made is not None:
                    self.cells.S, self.cells.a = made
                asked, y = ahead == ends[0], x1 + (move - d)
                if shut and asked:
                    self.tight = shut(T1, "parted"), shut(T1, "tight")
                    y, report = self._cleared(y, T1, ahead, closed, load)
                elif shut:
                    parted = shut(T1, "parted") | closed
                    self._draw_out(self.points(y, T1), parted, LEAD)
                    self.passing = True
                    try:
                        y, report = self.settle(y, T1, ahead, STEPS, *PASSING)
                    finally:
                        self.passing = False
                    P1 = self.points(y, T1)
                    self.uncover(parted, P1)
                    self._draw_out(P1, parted, LEAD)
                else:
                    y, report = self.settle(y, T1, ahead, *(AFTER, FORCE, MOVE, load) if asked else (STEPS, *PASSING))
                if report.settled or not asked:  # on the way what is left of the forces is taken along
                    # from what was gone, not from what was asked: that went wrong twice over
                    step, s, x, state, tries = abs(ahead - s), ahead, y, None, 0
                    eased = EASES + 1 if asked else 0
                    T, P = T1, self.points(x, T1)
                    if load is not None and not asked and (own := load(x, s)) is not None:
                        self.cells.S, self.cells.a = own
                    if log:
                        log(report)
                    if asked:
                        ends.pop(0)
                        trail, soothed, stuck = [], np.inf, (np.inf, 0)
                        yield s, x, report
                    # what barred a step is mostly a contact that had not begun: once it presses, the way is free again
                    step *= next(more for steps, more in GROWTH if report.steps <= steps)
                    continue
                self.cells.S, self.cells.a, self.on.tied, self.by, self.out = before
                self.on.bare, self.on.inside, self.tight, self.through = bare, inside, tight, through
                self._hold(pressures)
                if previous is not None:
                    load.r = previous
                self._last, self.on.looked = (None, None), None
                share, why = 0.5, report.why
                state = None  # the matrix is that of the place that did not settle
            elif tries < TRIES and step > FINE * most:  # the same answer of the tissue for a shorter way
                step, tries = abs(ahead - s) * max(0.1, 0.8 * share), tries + 1
                continue
            elif eased <= EASES:  # what is left of the forces may bar the way: some steps towards rest, then rest
                how = (AFTER, *NEARLY) if eased == EASES else (EASING, *EASED)
                pressures = self.pressures
                y, report = self.settle(x, T, s, *how)
                eased, tries, state = EASES if report.settled and eased < EASES else eased + 1, 0, None
                if report.settled or eased <= EASES:
                    x, P = y, self.points(y, T)
                    continue
                self._hold(pressures)
            step = abs(ahead - s) * max(0.25, min(0.8 * share, 0.5))
            last = step < LEAST * abs(stop - start)  # the way is barred, however little is asked
            if yielding and eased > EASES and blocked:
                tied, pressures, given = self.on.tied.copy(), self.pressures, len(self.given)
                if self._give_up(s, P, D, bow, 0.0 if last else CRUSHED):
                    y, report = self.settle(x, T, s, AFTER, *NEARLY)
                    state = None  # the factor is for the released contact, even on failure
                    if report.settled:
                        x, step = y, abs(ahead - s)
                        P = self.points(x, T)
                        continue
                    del self.given[given:]
                    self.on.tied, self._last, self.on.looked = tied, (None, None), None
                    self._hold(pressures)
                    why = f"not at rest after a contact was given up: {report.why}"
            if step < LEAST * abs(stop - start):
                state = self.state(x, P, stiffness=False)
                last = self.report(x, P, state, s, False, why, 0, self.residual(state), np.nan, time.perf_counter())
                if (pair := touch.stopping(self.on, P, D, bow)) is not None:
                    names = [b.name for b in [*self.softs, *self.bones]]
                    last.where["stop"] = sorted({names[self.on.body[p]] for p in pair})
                yield s, x, last
                return

    def _carried(self, there, s, ahead, x, P):
        """What the bones' way from `s` to `ahead` takes along by itself: (the nodes there, their move, that of the
        points, by how many metres that of each may leave the straight one)."""
        x1, P1 = self.placed(there(ahead)[0], x)
        d = x1 - x
        D = self.carry @ d
        D[self.soft_points :] = (P1 - P)[self.soft_points :]
        middle = self.points(x, there((s + ahead) / 2)[0])[self.soft_points :] - (P + D / 2)[self.soft_points :]
        bow = np.zeros(len(P))  # metres off the chord halfway, and some more: far from the axis of a turn the most
        bow[self.soft_points :] = 1.5 * np.linalg.norm(middle, axis=1)
        return x1, d, D, bow

    def _same_cover(self, faces, inside):
        here = self.on.inside
        if not np.array_equal(faces, self.on.bare):
            return False
        if here is inside:
            return True
        here, inside = here or {}, inside or {}
        return here.keys() == inside.keys() and all(np.array_equal(inside[m], here[m]) for m in here)

    def cover(self, faces, inside=None):
        """Leaves these `faces` (f,) out of contact with everyone, and the faces in `inside` only with the body
        surrounding them. Whether that changes any."""
        if self._same_cover(faces, inside):
            return False
        self.on.bare, self.on.inside = faces, inside
        self.on.looked, self._last = None, (None, None)
        return True

    def uncover(self, faces, P):
        """`cover` with the points at P, where what lay bare and is asked for again stays out while something still
        passes through it. Counts in `through` what does so away from the closed joints (`expel.at_joints`): there
        what lies inside of such flesh stays out for it alone (`expel.within`)."""
        on = self.on
        before, late = (on.bare, on.inside), on.all_bare() & ~faces
        self.through, self.met, inside = 0, None, None
        self.cover(faces)
        while late.any():
            found = measure.crossings(on, P)
            self.met = found if self.met is None else self.met
            if not (on.bare & ~faces).any():
                away = found[~expel.at_joints(on, P, found, self.yields, *self.tight)]
                self.through, inside = len(away), expel.within(on, P, away, late)
            still = np.isin(on.key(on.faces[:, touch.SIDES]), on.key(on.edges[found[:, 0]])).any(1)
            still[found[:, 1]] = True
            if not (still & late & ~on.bare).any():
                break
            self.cover(on.bare | (still & late), inside)
        return not self._same_cover(*before)

    @functools.cached_property
    def beds(self):
        """(p,) number of the bone that a point of flesh which `yields` lies nearest to at rest, -1 for the others."""
        out, bones = np.full(len(self.rest), -1), np.flatnonzero((self.on.rigid > 0) & (self.on.area > 0))
        some = np.flatnonzero(self.yields)
        if len(some) and len(bones):
            out[some] = self.on.body[bones[cKDTree(self.rest[bones]).query(self.rest[some])[1]]]
        return out

    def _let_by(self, x, P, move, D, bow, parted, tight):
        """Lets flesh go past a bone round the place where it bars the bones' way D, up to the place that was asked for
        (`_held_again`); whether that is new for any. What gives (`yields`) may where another bone is as near as at the
        `tight` faces (f,), other flesh only right beside `parted` ones. The rim of a closed cleft faces nothing and
        pushed such flesh along before itself, until no way was left: the lower end of the shoulder blade over the ribs
        at 52 degrees, the shin at 150. First the bone that it lies on lets it in (`beds`), as one that comes along
        would go through a thin sheet of it, and only where that is not enough the others."""
        on, pair = self.on, touch.stopping(self.on, P, D, bow)
        if pair is None:
            flat = np.where(self.cells.volume > 0, cells.volumes(self.cells, x + move)[0], np.inf)
            corners = self.cells.corners[int(flat.argmin()) // flat.shape[1]]
            place = x[corners[corners >= 0]].mean(0)
        else:
            place = P[pair].mean(0)
        flesh = self.yields & (np.linalg.norm(P - place, axis=1) < ROUND)
        if pair is not None:  # and what is caught there beside it
            flesh[pair[on.rigid[pair] == 0]] = True
        flesh = np.flatnonzero(flesh)
        faces, around = (tight, ROUND) if self.yields[flesh].any() else (parted, expel.RIM)
        near = on.faces[faces]
        corners = np.concatenate([P[near], P[near].mean(1, keepdims=True)], axis=1)
        bones = np.unique(on.body[near[(np.linalg.norm(corners - place, axis=2) < around).any(1), 0]])
        for b in sorted(bones, key=lambda b: -(self.beds[flesh] == b).sum()):
            new = flesh[(on.tied[flesh] != b).all(1) & (on.tied[flesh] < 0).any(1)]
            if len(new):
                on.tied[new, (on.tied[new] < 0).argmax(1)] = b
                self.by, self._last, on.looked = (*self.by, (new, b)), (None, None), None
                return True
        return False

    def _held_again(self):
        """Ends what `_let_by` began: every bone is asked for again, but for what something passes through now."""
        for points, b in self.by:
            self.on.tied[points] = np.where(self.on.tied[points] == b, -1, self.on.tied[points])
        self.by, self._last, self.on.looked = (), (None, None), None
        self.on.bare, self.on.inside = self.on.rigid[self.on.faces[:, 0]] > 0, None

    def meet(self, faces, P):
        """The contact as it is where the points came to rest at P: without the closed `faces` (f,), and without those
        of bones that something passes through there, out of which it is drawn."""
        self.cover(self.on.rigid[self.on.faces[:, 0]] > 0)
        self.uncover(faces, P)
        self._draw_out(P, faces)

    def _draw_out(self, P, closed, times=1.0, found=None):
        """Finds anew what is to go out of the bones: the points at P that lie in faces which lie bare though they are
        no longer `closed` (f,). `times`: how much harder than usual it is drawn; `found`: what passes through them
        (measure.crossings), by which it is drawn where nothing else says that it lies in a bone."""
        hard = times * CONTACT * self.stress
        self.out = expel.places(self.on, P, self.on.all_bare() & ~closed, closed, hard, self.by, found)

    def _cleared(self, x, T, at, closed, load):
        """(x, Report) at rest at a place that was asked for, once nothing passes through a face of a bone that is not
        `closed` (f,), but beside those that are, and each of them is met again. As long as something is drawn out of a
        bone or a face comes back all comes nearly to rest, the drawing harder each time, and then altogether. What does
        not come out in DRAWN rounds, or in STUCK none of it, is left where it is, drawn no harder than at first, for
        the judge to find."""
        briefly, nearly, strictly = (BRIEF, *NEARLY, load), (AFTER, *NEARLY, load), (AFTER, FORCE, MOVE, load)
        times, how, rounds, tries, least, idle = 1.0, nearly, 0, 0, None, 0
        if self.by:
            self._held_again()
        while tries < LAST:
            P = self.points(x, T)
            changed = self.uncover(closed, P)
            goes_on = changed or self.through > 0
            left = self.through, int((self.on.bare & ~closed).sum()) if not self.through else 0
            least, idle = (
                (left, 0) if least is None or left < least else (least, idle + (LESS if how is briefly else 1))
            )
            if how is strictly and not changed and (not goes_on or idle >= STUCK):
                break
            if how is not strictly:
                how = briefly if self.through else nearly
            if rounds >= DRAWN or idle >= STUCK or not goes_on and (rounds or not left[1]):
                how = strictly
            if how is strictly or not self.through:
                times = 1.0
            self._draw_out(P, closed, times, self.met if self.through else None)
            x, report = self.settle(x, T, at, *how)
            if not report.settled and (how is not briefly or report.steps < BRIEF):
                break
            rounds, tries = rounds + 1, tries + (how is strictly)
            # a tendon drawn tight over the bone asks for more than the first; once out the contact holds it
            times = min(times * HARDER, HARDEST)
        return x, report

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
        joint = bool(self.yields[pair].any())
        self.let_go([Given(float(at), (names[a], names[b]), pair.tolist(), gap, float(pressure), joint)])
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
        self._order, self._least = None, np.inf  # or a worker's way would hang on the one it took before
        self._blend, self.on.bare, self.on.inside = len(BLENDS) - 1, np.zeros(len(self.on.faces), bool), None
        self.out, self.through, self.by, self.tight, self.drawn = None, 0, (), (None, None), None
        self.let_go(list(given))

    def _is_face(self, points):
        return bool((np.sort(self.on.faces, axis=1) == np.sort(points)).all(1).any())

    # ---- what comes out

    def reactions(self, x, T):
        """{bone: (force (3,), moment (3,) about the middle of its points)} by which the tissue pulls and presses it."""
        P = self._looked(self.points(x, T))
        state, out = self.state(x, P, stiffness=False), {}
        for k, bone in enumerate(self.bones):
            points = np.flatnonzero(self.bone_of == k)
            middle = P[points].mean(0)
            own = np.flatnonzero(self.held == k)
            force = -np.concatenate([state.gradient[own], state.pushed[points]])
            at = np.concatenate([x[own], P[points]])
            out[bone.name] = force.sum(0), np.cross(at - middle, force).sum(0)
        return out

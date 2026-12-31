import functools
import time
from dataclasses import dataclass, field, replace

import numpy as np

from .. import graph, meshops, native
from ..tree import Tree
from . import cells, expel, fronts, law, measure, sheet, touch

FORCE = 1e-4
MOVE = 1e-5
STEPS = 15
MARGIN = 0.00002
BOND = 5e11
RIM, HOLD = 0.00025, 3
CONTACT = 200.0
MOST_GIVEN = 30
UNRESISTED = "the stiffness has a direction it does not resist"
AFTER = 200
GROWN = 1.15
LEAST = 2e-5
PASSING = 0.2, None
EASES, EASING, EASED = 4, 8, (2e-3, None)
TRIES = 2
AHEAD, MET, LEFT = 4, 60, 0.95
MORE = 0.02
STRAYS, EDGE = 0.01, 0.005
STRAIGHT = 0.75
WORTH, SHORT = 0.25, 0.9
LEAD = 0.002
CREEPS, PATIENCE, ROUND, ENOUGH = 1 / 32, 6, 0.008, 12
STEADY = 1.0
STRIDE = 0.004
IDLE = 12
CORRECTIONS, BETTER = 6, 0.6
FURTHEST = 3.0
FINE = 1 / 256
GROWTH = (2, 2.0), (8, 1.5), (16, 1.0), (np.inf, 0.7)
NEAR = 0.05
BLENDS = (0.0, 0.0), (0.0, 1.0), (0.03, 1.0), (0.15, 1.0), (0.5, 1.0), (1.0, 1.0)
ROUNDS = 8
POWERS = 30
WHOLE = 2000.0
EASY = 0.1
STILL = 4e-3
NEARLY = 1e-2, 1e-3
SOON = 6
DAMPING = 0.25
LEVELS = (5e-5, 600, 4), (2e-4, 150, 15)
FAR, LITTLE = 0.008, 0.0005
CELL = 0.006
COST = 0.003, 8e-6, 1 / 1.2e11
CRUSHED = 30.0
DRAWN, HARDER, HARDEST, LAST, STUCK = 14, 2.0, 128.0, 3, 3
BRIEF, LESS = 6, 0.35


def _slope(step, old, asked):
    if np.vdot(asked, old) >= 0:
        return 0.0
    change = old - asked
    return np.vdot(step, change) / np.vdot(change, change)


def _fraction(step, old, asked, share):
    slope = _slope(step, old, asked)
    return min(share, max(share / 4, slope)) if slope > 0 else share


def _returning(step, asked):
    over = np.vdot(step, asked)
    return over < 0 and -2 * over > max(np.vdot(step, step), np.vdot(asked, asked))


def _shorter(step, old, asked):
    if old is not None and 0 < (slope := _slope(step, old, asked)) < 1:
        return slope
    return 0.5 if _returning(step, asked) else None


def masks(shut, T):
    tight = shut(T, "tight")
    return shut(T), shut(T, "parted"), tight


@dataclass
class Soft:
    name: str
    V: np.ndarray
    F: np.ndarray
    cells: cells.Cells
    nodes: np.ndarray
    share: np.ndarray
    cell: np.ndarray
    held: np.ndarray
    bound: np.ndarray = None
    shell: sheet.Sheet = None
    loose: bool = False
    tied: np.ndarray = None
    weak: np.ndarray = None


def thin(name, V, F, thick, mu, bound=None, tied=None):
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
    tied: np.ndarray = None


def _largest_penalties(rise, worth):
    which = np.flatnonzero(rise > worth)
    if len(which) <= 1:
        return which
    if len(which) < len(rise) // 4 and np.isfinite(rise).all():
        ordered = which[np.argsort(-rise[which])]
        if np.all(rise[ordered[:-1]] > rise[ordered[1:]]):
            return ordered[:MET]
    some = np.argsort(-rise)[:MET]
    return some[rise[some] > worth]


def _closed_surface(F):
    if not len(F):
        return None
    F = np.asarray(F, np.int64)
    _, edge = meshops.edges_of(F)
    direction = np.sign(np.roll(F, -1, axis=1) - F)
    net = np.bincount(edge.ravel(), weights=direction.ravel())
    if not net.any():
        return F
    degree = np.bincount(edge.ravel())[edge]
    fin = ((degree == 1).sum(1) == 1) & ((degree > 2).sum(1) == 2) & (direction == net[edge]).all(1)
    if not fin.any() or fin.all():
        return None
    if np.bincount(edge[~fin].ravel(), weights=direction[~fin].ravel()).any():
        return None
    return F[~fin]


def _volume(P, F, middle=None):
    middle = P[F[:, 0]].mean(0) if middle is None else middle
    a, b, c = (P[F[:, k]] - middle for k in range(3))
    g = np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], axis=1) / 6
    return float((a * g[:, 0]).sum()), g


def _turning(P, F, middle=None):
    middle = P[F[:, 0]].mean(0) if middle is None else middle
    out = np.zeros((len(F), 9, 9))
    for i, j, k, sign in ((0, 1, 2, -1), (1, 2, 0, -1), (2, 0, 1, -1), (0, 2, 1, 1), (1, 0, 2, 1), (2, 1, 0, 1)):
        x, y, z = ((P[F[:, k]] - middle) * sign / 6).T
        for a, b, value in ((0, 1, -z), (0, 2, y), (1, 0, z), (1, 2, -x), (2, 0, -y), (2, 1, x)):
            out[:, 3 * i + a, 3 * j + b] = value
    return out


def _pressure_turns(P, turns):
    if not turns or (kernel := _kernel("pressure_turns")) is None:
        return [(faces, push * _turning(P, faces, middle)) for faces, push, middle in turns]
    P = np.ascontiguousarray(P, float)
    faces = np.ascontiguousarray(np.concatenate([f for f, _, _ in turns]), np.int64)
    H, start = np.zeros((len(faces), 9, 9)), 0
    for f, push, middle in turns:
        if middle is None:
            middle = P[f[:, 0]].mean(0)
        kernel(P, faces[start:], len(f), np.ascontiguousarray(middle, float), push, H[start:])
        start += len(f)
    return [(faces, H)]


def _enclosed(P, F, middle=None):
    middle, out = P[F[:, 0]].mean(0) if middle is None else middle, np.zeros_like(P)
    if (kernel := _kernel("enclosed")) is not None:
        return kernel(P, np.ascontiguousarray(F), len(F), middle, out), out
    volume, g = _volume(P, F, middle)
    for i in range(3):
        out[:, i] = np.bincount(F.ravel(), g[:, :, i].ravel(), len(P))
    return volume, out


@functools.cache
def _kernel(name):
    return native.compiled("volumes", name)


def _pushed(A, b, rounds=200, tight=1e-9):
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
    at: float
    settled: bool
    why: str = ""
    steps: int = 0
    residual: float = np.nan
    move: float = np.nan
    least_volume: float = np.nan
    gap: float = np.nan
    slip: float = 0.0
    contacts: int = 0
    seconds: float = 0.0
    where: dict = field(default_factory=dict)


@dataclass
class Given:
    at: float
    bodies: tuple
    points: list
    gap: float
    pressure: float
    joint: bool = False


@dataclass
class State:
    energy: float
    gradient: np.ndarray
    elastic: np.ndarray
    K: np.ndarray | None
    contacts: list = field(default_factory=list)
    pushed: np.ndarray | None = None
    count: int = 0
    wide: list = field(default_factory=list)
    turned: list = field(default_factory=list)
    exact: tuple = None
    pressure: np.ndarray | None = None


def attachments(on, bound):
    free = np.zeros(len(on.body), bool)
    free[: len(bound)] = bound < 0
    rim = np.zeros(len(on.body), bool)
    for a, b in ((0, 1), (1, 0)):
        rim[on.edges[free[on.edges[:, a]], b]] = True
    ours = np.flatnonzero(bound >= 0)
    return ~rim[ours], on.area[ours]


class System:
    content = None
    epimysium = None
    membrane = None
    areolar = None
    drawn = None
    out = None
    through = 0
    met = None
    passing = False
    _steady = None
    tight = None, None
    by = ()
    given = ()

    def __init__(self, softs, bones, stress, reach, glue=(), anchors=None):
        self.softs, self.bones, self.stress = softs, bones, stress
        first = np.cumsum([0, *(len(b.cells.X) for b in softs)])
        X = np.concatenate([b.cells.X for b in softs])
        merged = np.arange(len(X))
        for a, b in glue:
            while merged[a] != a:
                a = merged[a]
            while merged[b] != b:
                b = merged[b]
            merged[max(a, b)] = min(a, b)
        while (merged[merged] != merged).any():
            merged = merged[merged]
        used, small = np.unique(merged, return_inverse=True)
        self.of_soft = [small[a:b] for a, b in zip(first, first[1:])]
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

        points = [*(b.V for b in softs), *(b.V for b in bones)]
        start = np.cumsum([0, *map(len, points)])
        self.start, self.soft_points = start, start[len(softs)]
        number = np.repeat(np.arange(len(points)), np.diff(start))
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
        self.bone_of = number - len(softs)
        faces = np.concatenate([b.F + s for b, s in zip([*softs, *bones], start)])
        reach = np.broadcast_to(np.asarray(reach, float), start[-1])
        reach = np.concatenate([reach, np.zeros(len(ours))])
        self.on = touch.Surfaces.of(self.rest, faces, number, number >= len(softs), tied, reach)
        self.on.bare = np.zeros(len(faces), bool)
        self.first_face = np.cumsum([0, *(len(b.F) for b in [*softs, *bones])])
        rows = np.repeat(np.arange(self.soft_points), 4)
        self.carry = graph.Rows.summed(
            rows, self.nodes[: self.soft_points].ravel(), self.share[: self.soft_points].ravel(), len(self.rest), self.n
        )
        self.core, bonded = attachments(self.on, bound) if anchors is None else anchors
        loose = np.concatenate([np.full(len(b.V), b.loose) for b in softs])[ours]
        weak = np.concatenate([np.zeros(len(b.V), bool) if b.weak is None else b.weak for b in softs])[ours]
        pairs = np.stack([number[ours], number[start[-1] :]], axis=1)
        self.ends = np.unique(pairs, axis=0, return_inverse=True)[1].ravel()
        for end in range(self.ends.max(initial=-1) + 1):
            own = np.flatnonzero(self.ends == end)
            far = np.linalg.norm(self.rest[ours[own]] - self.rest[ours[own]].mean(0), axis=1)
            first = own[np.lexsort((far, ~self.core[own], weak[own]))[:HOLD]]
            self.core[first] = True
        self.core &= ~(loose | weak)
        firm = BOND * bonded * np.where(self.core, 1.0, RIM)
        self.shells = [(start[k], b.shell) for k, b in enumerate(softs) if b.shell is not None]
        self.whole = []
        for k, b in enumerate(softs):
            if b.shell is None and (boundary := _closed_surface(b.F)) is not None:
                faces = boundary + start[k]
                self.whole.append((faces, _volume(self.rest, faces)[0]))
        self.firmness = (self.cells.bulk - self.cells.loose, self.cells.loose[:, None], WHOLE * stress)
        self.straying = self.cells.firm.copy()
        self._hold([np.zeros(len(corners)), np.zeros((len(corners), 6)), np.zeros(len(self.whole))])
        self.firm = np.zeros((len(ours), 12, 12))
        for i in range(3):
            self.firm[:, i, i] = self.firm[:, i + 3, i + 3] = firm
            self.firm[:, i, i + 3] = self.firm[:, i + 3, i] = -firm
        low, high = self.X.min(0), self.X.max(0)
        self.length = float(np.linalg.norm(high - low))
        self.force = stress * float(self.cells.volume.sum()) / self.length
        self.matrix, self._order, self._least = None, None, np.inf
        self.given = []
        self.yields = np.zeros(len(self.rest), bool)
        self._last, self._turned = (None, None), []
        self._blend, self._wide, self._tied = len(BLENDS) - 1, None, self.on.tied.copy()

    def placed(self, T, x=None):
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
        if self.areolar is not None:
            self.areolar.look(P, share)
            self.drawn = self.areolar.glide(P)
        return P

    def _refreshed_residual(self, x, P, force, share):
        before = self.areolar.pulls
        self._looked(P)
        residual = self.residual(self.state(x, P, stiffness=False))
        if residual <= force:
            return residual
        if share < 1:
            self.areolar.pulls = self.areolar.mixed(self.areolar.pulls, before, share)
            self.drawn = self.areolar.glide(P)
        return None

    def _pairs(self, P):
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
        if (found := touch.contacts(self.on, P, CONTACT * self.stress, stiffness)) is not None:
            return found
        parts = []
        for kind, pairs, *given in self._pairs(P):
            E, g, H = touch.pressed(kind, P, pairs, *given, stiffness)
            parts.append((pairs, E, g, H, touch.pressed(kind, P, pairs, *given, True, False)[2]))
        return [np.concatenate(q) for q in zip(*parts)]

    @functools.cached_property
    def _enclosures(self):
        bounds = []
        for faces, *_ in self.whole:
            span = slice(faces.min(), faces.max() + 1)
            bounds.append((span, faces - span.start, self.carry[span].T))
        return bounds

    def state(self, x, P, stiffness=True, along=False, projected=False, defer=False):
        if stiffness and self.areolar is not None:
            self.drawn = self.areolar.glide(P)
        pressure, extra, internal = None, 0.0, []
        if self.content is not None:
            pressure, extra, internal = self.content.pressure(self.cells, x, stiffness, self.firmness[2])
        energy, gradient, K, exact = cells.evaluate(
            self.cells, x, stiffness, need_exact=not (along or projected), pressure=pressure, defer=defer
        )
        energy += extra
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
        for (faces, rest, *part), lent, (span, local, carry) in zip(self.whole, self.lent, self._enclosures):
            middle, others = part or (None, 0.0)
            volume, own = _enclosed(P[span], local, middle)
            volume += others
            stiff, off = self.firmness[2] * self.taken, volume / rest - 1
            energy += (0.5 * stiff * off + lent) * rest * off
            push = stiff * off + lent
            pushed[span] += push * own
            if stiffness:
                wide.append((stiff / rest, carry @ own))
                turned.append((faces, push, middle))
        wide.extend(internal)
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
                     (exact, sharp), pressure if defer else None)  # fmt: skip

    @property
    def _layers(self):
        return [one for one in (self.epimysium, self.membrane, self.out, self.drawn) if one is not None]

    def _product(self, state, d, D):
        corners, out = self.cells.corners, np.zeros_like(d)
        if d.any():
            on = corners >= 0
            own = np.where(on[:, :, None], d[corners], 0).reshape(len(corners), 24)
            moved = np.abs(own).max(1) > 0
            moved = slice(None) if moved.all() else moved
            f = np.zeros_like(own)
            f[moved] = np.einsum("cij,cj->ci", state.K[moved], own[moved])
            f = f.reshape(-1, 8, 3)[on]
            indices = corners[on]
            for i in range(3):
                out[:, i] = np.bincount(indices, f[:, i], self.n)
        pushed = np.zeros_like(D)
        for pairs, H in state.contacts:
            g = np.einsum("pij,pj->pi", H, D[pairs].reshape(-1, 12)).reshape(-1, 4, 3)
            for i in range(3):
                pushed[:, i] += np.bincount(pairs.ravel(), g[:, :, i].ravel(), len(D))
        for c, v in state.wide:
            out += c * float((v * d).sum()) * v
        return out + self.carry.T @ pushed

    def _steadied(self, state):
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
            state.K[some] += more
        return state

    def _pattern(self, x, P):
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
        K, sharp = state.exact
        if state.K is None and shares[0] != 0:
            state.K = cells.evaluate(self.cells, x, need_exact=False, pressure=state.pressure)[2]
        for again in (False, True):
            if self.matrix is None or again:
                self._pattern(x, P)
            self.matrix.clear()
            try:
                if shares[0] == 0:
                    self.matrix.add_cells(self.cells.corners, K)
                else:
                    self.matrix.add_cells(self.cells.corners, state.K, K, shares[0])
                self.matrix.add_contacts(state.contacts, self.nodes, self.share, sharp, shares[1])
                break
            except KeyError:
                if again:
                    raise
        self.matrix.factorize()
        self._wide, self._turned = None, []
        if state.wide:
            half = self.matrix.half(np.stack([own for _, own in state.wide]))
            ease = np.diag([1 / c for c, _ in state.wide])
            self._wide = np.linalg.inv(ease + self.matrix.across(half, half)), half

    def _stiffened(self, state, x, P, near):
        if near:
            level = 0 if self.residual(state) <= 10 * FORCE else max(self._blend - 1, 0)
            while level < len(BLENDS) - 1:
                try:
                    self._factorized(state, x, P, BLENDS[level])
                    self._blend = level
                    self._turned = _pressure_turns(P, state.turned)
                    return
                except fronts.NotPositive:
                    level += 1
        self._blend = len(BLENDS) - 1
        self._factorized(state, x, P)

    def _solved(self, b):
        b = np.where(self.free[:, None], b, 0)
        x = z = self._by_factor(b)
        if not self._turned:
            return x
        x, r, p, Mp, rz = np.zeros_like(b), b, z, b, float((b * z).sum())
        for _ in range(ROUNDS):
            Ap = Mp + self._turning_of(p)
            bend = float((p * Ap).sum())
            if bend <= 1e-3 * float((p * Mp).sum()):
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
        many = b if b.ndim == 3 else b[None]
        if self._wide is None:
            x = self.matrix.solve_all(many)
        else:
            small, half = self._wide
            own = self.matrix.half(many)
            x = self.matrix.back(own - np.tensordot(self.matrix.across(own, half) @ small, half, 1))
        return x if b.ndim == 3 else x[0]

    def allowed(self, x, move, P, D, bow=0.0, checked=None):
        if not np.abs(D).max(initial=0) < self.length:
            return 0.0
        return min(cells.safe_step(self.cells, x, move), touch.safe_step(self.on, P, D, bow, checked))

    def _ahead(self, x, P, move, D, bow, share=0.0, worth=np.inf, checked=None):
        first, there, bones, best = move, D, D[self.soft_points :].copy(), (move, D, share)
        pairs, shares, ways, now = np.zeros((0, 4), np.int64), np.zeros((0, 4)), np.zeros((0, 3)), np.zeros(0)
        tets, nodes, turns = np.zeros(0, np.int64), np.zeros((0, 4), np.int64), np.zeros((0, 4, 3))
        side, level = np.zeros(0), np.zeros(0)
        penalty = cells.straying(self.cells, x) if worth < np.inf else None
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
                if self._wide is not None:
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
                matrix = np.block([[matrix, block[:, : len(matrix)].T], [block]])
            gap, wanted = np.empty(len(own)), np.empty(len(own))
            gap[~own] = np.einsum("nk,nki,ni->n", shares, (P + there)[pairs], ways)
            wanted[~own] = np.minimum(LEFT * self.on.reach[pairs].min(1), now)
            gap[own], wanted[own] = side * far - matrix[own, : len(push)] @ push, level
            push = _pushed(matrix, wanted - gap)
            force = self._pushes(push[~own], pairs, shares, ways)
            np.add.at(force, nodes, push[own, None, None] * turns)
            other = first + self._by_factor(np.where(self.free[:, None], force, 0.0))
            if not np.abs(other).max() <= FURTHEST * max(np.abs(first).max(), STRIDE):
                break
            D = self.carry @ other
            D[self.soft_points :] = bones
            checked = []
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
        own, none = self.cells, np.zeros(0)
        if before is None:
            return none.astype(np.int64), none, np.zeros((0, 4), np.int64), np.zeros((0, 4, 3)), none, none
        there = x + move
        rise = (cells.straying(own, there) - before).ravel()
        rise[known] = 0.0
        some = _largest_penalties(rise, worth)
        held = np.concatenate([known, some])
        far = np.linalg.det(cells.tet_gradients(own, there, held))
        if not len(some):
            return some, far, np.zeros((0, 4), np.int64), np.zeros((0, 4, 3)), none, none
        c, t = some // 6, some % 6
        F = cells.tet_gradients(own, x + move / 2, some)
        inverse = own.inverse[c, t]
        grows = np.einsum("nij,nkj->nki", law.cofactor(F), np.concatenate([-inverse.sum(1, keepdims=True), inverse], 1))
        now = np.linalg.det(cells.tet_gradients(own, x, some))
        then, firm = far[len(known) :], own.firm[c] > 0
        side = np.where(then < now, 1.0, -1.0)
        low = np.where(firm, np.minimum(1 - cells.SPARE - EDGE, now), 0.8 * np.minimum(cells.FLAT, now))
        level = side * np.where(then < now, low, np.maximum(1 + cells.SPARE + EDGE, now))
        return some, far, own.corners[c[:, None], cells.KUHN[t]], side[:, None, None] * grows, side, level

    def _pushes(self, size, pairs, shares, ways, apart=False):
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

    def _off(self, x, P):
        J, mean = cells.volumes(self.cells, x) if len(self.cells.corners) else (np.zeros((0, 6)), np.zeros(0))
        J = np.where(self.cells.volume > 0, J - 1, 0.0)
        return mean - 1, J, np.array([_volume(P, faces)[0] / rest - 1 for faces, rest in self.whole])

    def _hold(self, pressures=None):
        self.pressures, self.taken = pressures, 1.0 if pressures is None else EASY / (1 + EASY)
        beside = [0.0 * q for q in self._off(self.X, self.rest)] if pressures is None else pressures
        self.cells.lift, self.cells.lifts, self.lent = (np.ascontiguousarray(p / (1 + EASY)) for p in beside)
        self.cells.bulk = (self.firmness[0] + self.firmness[1][:, 0]) * self.taken
        self.cells.loose = self.firmness[1][:, 0] * self.taken
        self.cells.firm = self.straying * self.taken

    def _held_at(self, x, P):
        return [firm * q for firm, q in zip(self.firmness, self._off(x, P))]

    def _draw(self, x, P):
        self._hold([(EASY * firm * q + p) / (1 + EASY)
                    for firm, q, p in zip(self.firmness, self._off(x, P), self.pressures)])  # fmt: skip

    def settle(self, x, T, at=0.0, most=AFTER, force=FORCE, move=MOVE, load=None, joint=None):
        P = self._looked(self.points(x, T))
        if move is None:
            if self.pressures is None:
                self._hold(self._held_at(x, P))
            x, report = self._come(x, T, at, most, force, move)
            self._draw(x, self.points(x, T))
        else:
            self._hold()
            x, report = self._come(x, T, at, most, force, move, load, joint)
            self._hold(self._held_at(x, self.points(x, T)))
        return x, report

    def _come(self, x, T, at, most, force, move, load=None, joint=None):
        begin, P = time.perf_counter(), self.points(x, T)
        last, idle, share, fresh = np.inf, 0, 1.0, False
        prior, mixed = None, False
        previous, refresh = None, None
        for n in range(most):
            if n and joint is not None:
                self.out = joint.at(P)
            if load is not None and (made := load(x, at, STILL)) is not None:
                self.cells.S, self.cells.a = made
            defer = self._blend <= 1 and not self.passing
            state = self.state(x, P, projected=move is None and force >= NEAR, defer=defer)
            residual = self.residual(state)
            if residual <= force and move is None:
                return x, self.report(x, P, state, at, True, "", n, residual, last, begin)
            if self.passing:
                self._steadied(state)
            try:
                self._stiffened(state, x, P, residual <= NEAR or move is not None and n >= SOON)
            except fronts.NotPositive:
                return x, self.report(x, P, state, at, False, UNRESISTED, n, residual, np.inf, begin)
            asked = self._solved(-state.gradient)
            last = float(np.abs(asked).max()) / self.length
            if residual <= force and move is not None and last <= move and not mixed:
                if self.areolar is not None and not fresh:
                    P = self.points(x, T)
                    if joint is not None:
                        self.out = joint.at(P)
                    prior = self.areolar.pulls if share < 1 else None
                    fresh = self._refreshed_residual(x, P, force, share) is not None
                    share = 0.5
                    continue
                if self._blend == 0 or move > MOVE or (down := self._off_the_ridge(x, P, state)) is None:
                    return x, self.report(x, P, state, at, True, "", n, residual, last, begin)
                fresh = False
                x, P = down
                continue
            if fresh and last > move:
                ratio = share
                if refresh is not None and n >= 2 * SOON:
                    old_x, old = refresh
                    ratio = _fraction(x - old_x, old, asked, share)
                refresh = x, asked
                if prior is not None:
                    self.areolar.pulls = self.areolar.mixed(self.areolar.pulls, prior, ratio)
                    fresh, mixed = False, True
                    continue
            fresh, mixed = False, False
            fraction = _shorter(x - previous[0], previous[1], asked) if previous is not None else None
            if n >= SOON and joint is not None and self.out is not None and residual > NEARLY[0]:
                fraction = min(fraction or 1.0, DAMPING)
            if move is not None and self.areolar is not None:
                previous = x, asked if joint is not None else None
            if fraction is not None:
                d = fraction * asked
                D = self.carry @ d
                if np.abs(d).max() < STRIDE and self.allowed(x, d, P, D) == 1:
                    ahead = self.state(x + d, P + D, stiffness=False)
                    if ahead.energy <= state.energy + 1e-4 * np.vdot(state.gradient, d):
                        x, P = x + d, P + D
                        del state, ahead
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
            if n >= SOON and residual > 10 * FORCE:
                x, P = self._eased(x, P, state, asked, (state.energy - energy) / self._cost())
            del state, found
        state = self.state(x, P, stiffness=False)
        why = f"not at rest after {most} steps"
        return x, self.report(x, P, state, at, False, why, most, self.residual(state), last, begin)

    def _stepped(self, x, P, state, residual, asked):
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

    def _cost(self):
        some, cube, operation = COST
        return some + cube * len(self.cells.corners) + operation * (self.matrix.total if self.matrix else 0.0)

    def _eased(self, x, P, state, asked, rate, level=0, room=FAR):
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
        part, nodes, points = self._part(on, x, P, state)
        y, Q = x[nodes], P[points]
        begin = Q.copy()
        for _ in range(steps):
            now = part.state(y, Q, defer=part._blend <= 1)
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
        corners, out = self.cells.corners, on.copy()
        some = corners[(on[corners] & (corners >= 0)).any(1)]
        out[some[some >= 0]] = True
        for first, shell in self.shells:
            hinges = self.nodes[first + shell.hinges, 0]
            some = hinges[(on[hinges] & (hinges >= 0)).any(1)]
            out[some[some >= 0]] = True
        return out

    def _part(self, on, x, P, state):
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
        q.force = max(float(np.linalg.norm(state.elastic)), self.force)
        q.cells = object.__new__(cells.Cells)
        q.cells.corners = np.ascontiguousarray(node[its])
        for name in "volume", "S", "a", "k", "bulk", "loose", "firm", "lift", "lifts", "inverse", "whole":
            setattr(q.cells, name, np.ascontiguousarray(getattr(c, name)[cubes]))
        if c.padding is not None:
            q.cells.padding = np.ascontiguousarray(c.padding[cubes])
        if self.content is not None:
            q.content = self.content.part(c, x, cubes, q.cells, x[nodes])
        q.nodes = np.where(goes[points][:, None], node[self.nodes[points]], -1)
        q.share = np.where(q.nodes >= 0, self.share[points], 0.0)
        rows, columns = np.nonzero(q.nodes >= 0)
        q.carry = graph.Rows.summed(rows, q.nodes[rows, columns], q.share[rows, columns], len(points), q.n)
        q.soft_points = int(np.searchsorted(points, self.soft_points))
        of = lambda a: np.ascontiguousarray(a[points])  # noqa: E731
        held = np.ascontiguousarray(~goes[points], np.int64)
        faces, edges = (np.ascontiguousarray(point[own]) for own in kept)
        q.on = touch.Surfaces(faces, edges, of(s.body), held, of(s.tied), of(s.reach), of(s.area),
                              s.edge_area[chosen[1]], s.length[chosen[1]], None, s.bare[chosen[0]])  # fmt: skip
        if s.inside:
            q.on.inside = {m: faces[chosen[0]] for m, faces in s.inside.items() if faces[chosen[0]].any()}
        q.bonds, q.firm = np.ascontiguousarray(point[self.bonds[bonds]]), self.firm[bonds]
        layers = self.out, self.epimysium, self.membrane, self.drawn
        q.out, q.epimysium, q.membrane, q.drawn = (one and one.part(goes, point) for one in layers)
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
        slope = float((state.gradient * d).sum())
        while share > 1e-10:
            ahead = ahead or self.state(x + share * d, P + share * D, stiffness=False)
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
        left = self.residual(state)
        for _ in range(CORRECTIONS):
            d = self._solved(-state.gradient)
            D = self.carry @ d
            if np.abs(d).max() > STRIDE / 4 or self.allowed(x, d, P, D) < 1:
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
        x, P = self.placed(T, x)
        closed, parted, tight = masks(shut, T) if shut else (None, None, None)
        self.tight = parted, tight
        if self._unfit(x, P, closed) or self.through:
            return None
        rest = self._cleared(x, T, at, closed, load) if shut else self.settle(x, T, at, AFTER, FORCE, MOVE, load)
        return rest if rest[1].settled else None

    def _unfit(self, x, P, faces=None):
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

    def follow(self, path, x, start=0.0, stop=1.0, step=0.05, stations=(), most=0.2, log=None, yielding=False,
               load=None, shut=None):  # fmt: skip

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
        state, tries, eased, trail, soothed, stuck = None, 0, EASES + 1, [], np.inf, (np.inf, 0)
        while ends:
            step = min(step, most)
            ahead = s + sign * min(step, abs(ends[0] - s))
            if abs(ends[0] - ahead) < 0.2 * step:
                ahead = ends[0]
            T1, made = there(ahead)
            bare, inside = self.on.bare, self.on.inside
            if shut and ahead == ends[0]:
                closed, parted, tightest = masks(shut, T1)
            else:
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
            slow = min(CREEPS * most, WORTH * abs(ends[0] - trail[0]))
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
                pressures, soothed = self.pressures, s
                y, report = self.settle(x, T, s, AFTER, *NEARLY)
                if report.settled:
                    x, P = y, self.points(y, T)
                else:
                    self._hold(pressures)
                continue
            move, D, share = best
            if WORTH <= best[2] < 1:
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
                state = None
                before = self.cells.S, self.cells.a, self.on.tied.copy(), self.by, self.out
                pressures, tight, through = self.pressures, self.tight, self.through
                previous = getattr(load, "r", None)
                if made is not None:
                    self.cells.S, self.cells.a = made
                asked, y = ahead == ends[0], x1 + (move - d)
                if shut and asked:
                    self.tight = parted, tightest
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
                if report.settled or (not asked and report.why != UNRESISTED):
                    step, s, x, tries = abs(ahead - s), ahead, y, 0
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
                    step *= next(more for steps, more in GROWTH if report.steps <= steps)
                    continue
                self.cells.S, self.cells.a, self.on.tied, self.by, self.out = before
                self.on.bare, self.on.inside, self.tight, self.through = bare, inside, tight, through
                self._hold(pressures)
                if previous is not None:
                    load.r = previous
                self._last, self.on.looked = (None, None), None
                share, why = 0.5, report.why
            elif tries < TRIES and step > FINE * most:
                step, tries = abs(ahead - s) * max(0.1, 0.8 * share), tries + 1
                continue
            elif eased <= EASES:
                how = (AFTER, *NEARLY) if eased == EASES else (EASING, *EASED)
                pressures = self.pressures
                y, report = self.settle(x, T, s, *how)
                eased, tries, state = EASES if report.settled and eased < EASES else eased + 1, 0, None
                if report.settled or eased <= EASES:
                    x, P = y, self.points(y, T)
                    continue
                self._hold(pressures)
            step = abs(ahead - s) * max(0.25, min(0.8 * share, 0.5))
            last = step < LEAST * abs(stop - start)
            if yielding and eased > EASES and blocked:
                tied, pressures, given = self.on.tied.copy(), self.pressures, len(self.given)
                if self._give_up(s, P, D, bow, 0.0 if last else CRUSHED):
                    y, report = self.settle(x, T, s, AFTER, *NEARLY)
                    state = None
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
        x1, P1 = self.placed(there(ahead)[0], x)
        d = x1 - x
        D = self.carry @ d
        D[self.soft_points :] = (P1 - P)[self.soft_points :]
        middle = self.points(x, there((s + ahead) / 2)[0])[self.soft_points :] - (P + D / 2)[self.soft_points :]
        bow = np.zeros(len(P))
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
        if self._same_cover(faces, inside):
            return False
        self.on.bare, self.on.inside = faces, inside
        self.on.looked, self._last = None, (None, None)
        return True

    def uncover(self, faces, P):
        on = self.on
        before, late = (on.bare, on.inside), on.all_bare() & ~faces
        self.through, self.met, inside = 0, None, None
        self.cover(faces)
        while late.any():
            found = measure.crossings(on, P)
            self.met = found if self.met is None else self.met
            if not (on.bare & ~faces).any():
                away = found[~expel.at_joints(on, P, found, self.yields, *self.tight)]
                self.through = len(away)
                if self.through:
                    late = (on.rigid[on.faces[:, 0]] > 0) & ~faces
                inside = expel.within(on, P, away, late)
            still = np.isin(on.key(on.faces[:, touch.SIDES]), on.key(on.edges[found[:, 0]])).any(1)
            still[found[:, 1]] = True
            if not (still & late & ~on.bare).any():
                break
            self.cover(on.bare | (still & late), inside)
        return not self._same_cover(*before)

    @functools.cached_property
    def beds(self):
        out, bones = np.full(len(self.rest), -1), np.flatnonzero((self.on.rigid > 0) & (self.on.area > 0))
        some = np.flatnonzero(self.yields)
        if len(some) and len(bones):
            out[some] = self.on.body[bones[Tree(self.rest[bones]).query(self.rest[some])[1]]]
        return out

    def _let_by(self, x, P, move, D, bow, parted, tight):
        on, pair = self.on, touch.stopping(self.on, P, D, bow)
        if pair is None:
            flat = np.where(self.cells.volume > 0, cells.volumes(self.cells, x + move)[0], np.inf)
            corners = self.cells.corners[int(flat.argmin()) // flat.shape[1]]
            place = x[corners[corners >= 0]].mean(0)
        else:
            place = P[pair].mean(0)
        flesh = self.yields & (np.linalg.norm(P - place, axis=1) < ROUND)
        if pair is not None:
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
        for points, b in self.by:
            self.on.tied[points] = np.where(self.on.tied[points] == b, -1, self.on.tied[points])
        self.by, self._last, self.on.looked = (), (None, None), None
        self.on.bare, self.on.inside = self.on.rigid[self.on.faces[:, 0]] > 0, None

    def meet(self, faces, P):
        self.cover(self.on.rigid[self.on.faces[:, 0]] > 0)
        self.uncover(faces, P)
        return self._draw_out(P, faces)

    @functools.cached_property
    def _areas(self):
        return meshops.face_areas(self.rest, self.on.faces)

    def _draw_out(self, P, closed, times=1.0, found=None):
        hard = times * CONTACT * self.stress
        late = self.on.all_bare() & ~closed
        if times == 1.0 and not self.through and not self.by and late.any() and not self.on.inside:
            pressure = expel.Pressure(self.on, P, late, self._areas, hard)
            self.out = pressure.at(P)
            return pressure
        self.out = expel.places(self.on, P, late, closed, hard, self.by, found)

    def _cleared(self, x, T, at, closed, load):
        briefly, nearly, strictly = (BRIEF, *NEARLY, load), (AFTER, *NEARLY, load), (AFTER, FORCE, MOVE, load)
        times, how, rounds, tries, least, idle = 1.0, nearly, 0, 0, None, 0
        if self.by or self.given:
            self._held_again()
            for one in self.given:
                self.on.tied[one.points] = self._tied[one.points]
        while tries < LAST:
            P = self.points(x, T)
            changed = self.uncover(closed, P)
            goes_on = changed or self.through > 0
            left = self.through, int((self.on.bare & ~closed).sum()) if not self.through else 0
            least, idle = (
                (left, 0) if least is None or left < least else (least, idle + (LESS if how is briefly else 1))
            )
            if how is strictly and not goes_on:
                break
            if how is strictly and self.through and (idle >= STUCK or rounds >= DRAWN):
                times, how, rounds, idle = 1.0, briefly, 0, 0
            if how is not strictly:
                how = briefly if self.through else nearly
            if rounds >= DRAWN or idle >= STUCK or not goes_on and (rounds or not left[1]):
                how = strictly
            if how is strictly or not self.through:
                times = 1.0
            joint = self._draw_out(P, closed, times, self.met if self.through else None)
            x, report = self.settle(x, T, at, *how, joint)
            if not report.settled and (how is not briefly or report.steps < BRIEF):
                break
            rounds, tries = rounds + 1, tries + (how is strictly)
            times = min(times * HARDER, HARDEST)
        else:
            changed = self.uncover(closed, self.points(x, T))
            if self.through or changed:
                why = "surfaces still crossing" if self.through else "contact changed after the last rest"
                report = replace(report, settled=False, why=why)
        return x, report

    def _give_up(self, at, P, D, bow, least):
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
        for one in given:
            for p in one.points:
                for q in one.points:
                    other, free = self.on.body[q], np.flatnonzero(self.on.tied[p] < 0)
                    if other != self.on.body[p] and other not in self.on.tied[p] and len(free):
                        self.on.tied[p, free[0]] = other
        self.given += given
        self._last, self.on.looked = (None, None), None

    def begin(self, given=()):
        self.on.tied[:], self.given, self.matrix, self._last = self._tied, [], None, (None, None)
        self._order, self._least = None, np.inf
        self._blend, self.on.bare, self.on.inside = len(BLENDS) - 1, np.zeros(len(self.on.faces), bool), None
        self.out, self.through, self.by, self.tight, self.drawn = None, 0, (), (None, None), None
        self.let_go(list(given))

    def _is_face(self, points):
        return bool((np.sort(self.on.faces, axis=1) == np.sort(points)).all(1).any())

    def reactions(self, x, T):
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

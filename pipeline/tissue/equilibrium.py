"""The shape of soft bodies between moving bones, at rest at every place of a movement (ADR 46).

A `System` holds soft bodies in their cages, some of their nodes fixed to bones, and the surfaces that may touch.
`follow` takes it along a path: a step moves the bones a little and the tissue as the tangent stiffness answers, no
further than nothing meets and no tetrahedron turns inside out, and `settle` brings it to rest there by damped Newton
steps under the same bounds. A step that does not settle is taken back and halved; where halving no longer helps the
place is not reached, and that is what `follow` says.
"""

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from . import cells, fronts, sheet, touch

FORCE = 1e-4  # unbalanced force left at rest, over the greater of the internal force and stress times section
MOVE = 1e-5  # last move at rest, over the length of the bodies
STEPS = 60  # Newton steps before a place counts as not settled
MARGIN = 0.0001  # metres beyond the reach of the contact up to which surfaces count as neighbours in the matrix
# Pa/m, the stiffness over its area of what binds a muscle's end to its bone (K_b of specification 2.3): some 8000
# times that of the matrix over a cube of 8 mm, so that a pull of 100 kPa takes an end 0.1 mm off its place
BOND = 1e9
# share of it at the rim of such an end, at points with a neighbour that is free: there 10 kPa make a millimetre, so
# that two ends on bones that move against each other can pass
RIM = 0.01
# times the scale of the stress, the pressure of the contact where its distance is about half its reach. With 1 a
# pressed pair came to within a hundredth of it, and a gap of a micrometre lets the bones move by 0.2 degrees at a time
CONTACT = 20.0
MOST_GIVEN = 30  # contacts given up on a path after which it ends
AFTER = 200  # Newton steps to come to rest once one is given up, and at a place that was asked for
GROWN = 1.5  # times the work of the best order of elimination from which on another one is looked for
LEAST = 2e-5  # share of a path's step that is no longer halved
# unbalanced force with which a place on the way is left for the next, whatever the last move: nothing meets and no
# element turns there either, but only the places asked for are at rest
PASSING = 1e-2, None
NEAR = 1e-2  # unbalanced force from which on the exact stiffness is tried, which may let the energy rise further off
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
        self.cells = cells.Cells(self.X, corners, *(join(name) for name in ("volume", "S", "a", "k", "bulk", "loose")))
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
        self.firm = np.zeros((len(ours), 12, 12))
        for i in range(3):
            self.firm[:, i, i] = self.firm[:, i + 3, i + 3] = firm
            self.firm[:, i, i + 3] = self.firm[:, i + 3, i] = -firm
        low, high = self.X.min(0), self.X.max(0)
        self.length = float(np.linalg.norm(high - low))
        self.force = stress * float(self.cells.volume.sum()) / self.length  # stress times the mean section
        self.matrix, self._order, self._least = None, None, np.inf
        self.given = []  # contacts given up on the way (Given)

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
        """[(kind, pairs, reach, weight, limit of parallel)] of what presses on each other."""
        faces, edges, a, b = touch.near(self.on, P, self.on.reach)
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
            out.append((kind, pairs, reach, CONTACT * self.stress * area * reach, below))
        return out

    def state(self, x, P, stiffness=True, project=True):
        energy, gradient, K = cells.evaluate(self.cells, x, stiffness, project)
        if not np.isfinite(energy):
            return State(np.inf, None, None, None)
        pushed, contacts, count = np.zeros_like(P), [], 0
        for kind, pairs, reach, weight, below in self._pairs(P):
            E, g, H = touch.pressed(kind, P, pairs, reach, weight, below, stiffness, project)
            energy += float(E.sum())
            for i in range(3):
                pushed[:, i] += np.bincount(pairs.ravel(), g[:, :, i].ravel(), len(P))
            contacts.append((pairs, H if stiffness else None))
            count += len(pairs)
        for first, shell in self.shells:
            its = P[first : first + int(shell.faces.max()) + 1]
            E, g, H = sheet.stretch(shell, its, stiffness, project)
            if not np.isfinite(E):
                return State(np.inf, None, None, None)
            E2, g2, H2 = sheet.bend(shell, its, stiffness)
            energy += E + E2
            faces, hinges = first + shell.faces, first + shell.hinges
            for index, push in ((faces, g), (hinges, g2)):
                for i in range(3):
                    pushed[:, i] += np.bincount(index.ravel(), push[:, :, i].ravel(), len(P))
            if stiffness:
                wide = np.zeros((len(faces), 12, 12))
                wide[:, :9, :9] = H
                contacts.append((np.concatenate([faces, faces[:, 2:]], axis=1), wide))
                contacts.append((hinges, H2))
        if len(self.bonds):
            ours, anchor = self.bonds[:, 0], self.bonds[:, 1]
            pull = self.firm[:, :1, 0] * (P[ours] - P[anchor])
            energy += 0.5 * float((pull * (P[ours] - P[anchor])).sum())
            pushed[ours] += pull
            pushed[anchor] -= pull
            contacts.append((self.bonds, self.firm if stiffness else None))
        return State(energy, gradient + self.carry.T @ pushed, gradient, K, contacts, pushed, count)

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
        return out + self.carry.T @ pushed

    def _pattern(self, x, P):
        """A matrix in which the surfaces that press on each other now, or soon will, act on each other. The order of
        elimination is kept from one to the next while it serves: contacts come and go, the bodies stay."""
        groups = [(self.cells.corners, self.cells.corners)]
        for first, shell in self.shells:
            nodes = self.nodes[first + shell.hinges, 0]
            groups.append((nodes, nodes))
        for kind, pairs in zip((touch.FACE, touch.EDGE), touch.near(self.on, P, self.on.reach + MARGIN)[:2]):
            close = touch.distances(kind, P, pairs) < self.on.reach[pairs].min(1) + MARGIN
            nodes = self.nodes[pairs[close]].reshape(-1, 16)
            groups.append((nodes, nodes))
        self.matrix = fronts.Matrix(x, self.free, groups, self._order)
        if self._order is not None and self.matrix.work.sum() > GROWN * self._least:
            self.matrix = fronts.Matrix(x, self.free, groups)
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

    def allowed(self, x, move, P, D, bow=0.0):
        """How far along a move of nodes and points nothing meets and no tetrahedron turns inside out."""
        return min(cells.safe_step(self.cells, x, move), touch.safe_step(self.on, P, D, bow))

    def residual(self, state):
        return float(np.linalg.norm(state.gradient[self.free])) / max(np.linalg.norm(state.elastic), self.force)

    # ---- coming to rest

    def settle(self, x, T, at=0.0, most=STEPS, force=FORCE, move=MOVE):
        """(x, Report) at rest with the bones where they are."""
        begin, P, exact = time.perf_counter(), self.points(x, T), True
        last, whole_step = np.inf, True
        for n in range(most):
            state = self.state(x, P)
            residual = self.residual(state)
            if residual <= force and move is None:
                return x, self.report(x, P, state, at, True, "", n, residual, last, begin)
            if exact and residual <= NEAR and whole_step:
                state = self.state(x, P, project=False)
                try:
                    self._factorized(state, x, P)
                except fronts.NotPositive:  # a stiffness without negative eigenvalues lets the energy fall
                    exact, state = False, self.state(x, P)
                    self._factorized(state, x, P)
            else:
                self._factorized(state, x, P)
            d = self.matrix.solve(-state.gradient)
            last = float(np.abs(d).max()) / self.length
            if residual <= force and move is not None and last <= move:
                return x, self.report(x, P, state, at, True, "", n, residual, last, begin)
            D = self.carry @ d
            slope, share = float((state.gradient * d).sum()), self.allowed(x, d, P, self.carry @ d)
            whole = share
            while share > 1e-10:
                ahead = self.state(x + share * d, P + share * D, stiffness=False)
                # close to rest the energy no longer tells its last digits: there the force has to fall
                small = abs(slope) * share < 1e-11 * max(abs(state.energy), abs(ahead.energy), 1e-30)
                if ahead.energy <= state.energy + 1e-4 * share * slope or (
                    small and self.residual(ahead) <= residual * (1 + 1e-9)
                ):
                    break
                share /= 2
            else:
                why = "contact leaves no way" if whole < 1e-8 else "the energy no longer falls"
                return x, self.report(x, P, state, at, False, why, n, residual, last, begin)
            x = x + share * d
            P = self.points(x, T)
            whole_step = share >= 1
        state = self.state(x, P, stiffness=False)
        why = f"not at rest after {most} steps"
        return x, self.report(x, P, state, at, False, why, most, self.residual(state), last, begin)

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

    # ---- along a path

    def follow(self, path, x, start=0.0, stop=1.0, step=0.05, stations=(), most=0.2, log=None, yielding=False):
        """Takes the tissue along `path(s)` (the bones' matrices, or those and the elements' (S, a) there) from its rest
        x at `start` to `stop`. Yields (s, x, Report) at rest at each of the `stations` and at `stop`, and last, where
        it cannot go on, the place it reached with a report that says why. `log` is given a report of every place on the
        way, which are at rest only so far that the next can follow (PASSING). `yielding`: a contact that is crushed
        and leaves the bones no way is given up and written down in `given`, instead of ending there."""

        def there(s):
            given = path(s)
            return given if isinstance(given, tuple) else (given, None)

        s, sign = start, np.sign(stop - start)
        ends = sorted({float(q) for q in (*stations, stop) if sign * (q - start) > 0}, key=lambda q: sign * q)
        T, _ = there(s)
        x, P = self.placed(T, x)
        state, firm = None, True  # whether the place is at rest to the full
        while ends:
            if state is None:
                state = self.state(x, P)
                try:
                    self._factorized(state, x, P)
                except fronts.NotPositive:
                    now, why = time.perf_counter(), "a body is held so little that it turns or slides as a whole"
                    yield s, x, self.report(x, P, state, s, False, why, 0, self.residual(state), np.nan, now)
                    return
            step = min(step, most)
            ahead = s + sign * min(step, abs(ends[0] - s))
            if abs(ends[0] - ahead) < 0.2 * step:
                ahead = ends[0]
            T1, made = there(ahead)
            half, _ = there((s + ahead) / 2)
            x1, P1 = self.placed(T1, x)
            d = x1 - x
            D = self.carry @ d
            D[self.soft_points :] = (P1 - P)[self.soft_points :]
            middle = self.points(x, half)[self.soft_points :] - (P + D / 2)[self.soft_points :]
            bow = 1.5 * float(np.linalg.norm(middle, axis=1).max(initial=0))  # off the chord halfway, and some more
            move = self.matrix.solve(-state.gradient - self._product(state, d, D)) + d
            bones = D[self.soft_points :].copy()
            D = self.carry @ move
            D[self.soft_points :] = bones
            share, why = self.allowed(x, move, P, D, bow), "contact leaves the bones no way"
            if share >= 1:
                before = self.cells.S, self.cells.a
                if made is not None:
                    self.cells.S, self.cells.a = made
                asked = ahead == ends[0]
                how = (AFTER, FORCE, MOVE) if asked else (STEPS, *PASSING)
                y, report = self.settle(x1 + (move - d), T1, ahead, *how)
                if report.settled:
                    s, x, state, firm = ahead, y, None, asked
                    T, P = T1, self.points(x, T1)
                    if log:
                        log(report)
                    if asked:
                        ends.pop(0)
                        yield s, x, report
                    step *= 1.5 if report.steps <= 8 else 1.0 if report.steps <= 16 else 0.7
                    continue
                self.cells.S, self.cells.a = before
                share, why = 0.5, report.why
                state = None  # the matrix is that of the place that did not settle
            elif not firm:  # what is left of the forces where it is tight may be what bars the way
                y, report = self.settle(x, T, s)
                firm = True
                if report.settled:
                    x, state = y, None
                    P = self.points(x, T)
                    continue
            step = abs(ahead - s) * max(0.25, min(0.8 * share, 0.5))
            last = step < LEAST * abs(stop - start)  # the way is barred, however little is asked
            if yielding and firm and state is not None and self._give_up(s, P, D, bow, 0.0 if last else CRUSHED):
                y, report = self.settle(x, T, s, AFTER)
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
        for points, other in ((first, b), (second, a)):
            for p in points:
                free = np.flatnonzero(self.on.tied[p] < 0)
                if other not in self.on.tied[p] and len(free):
                    self.on.tied[p, free[0]] = other
        self.given.append(Given(at, (names[a], names[b]), pair.tolist(), gap, float(pressure)))
        return True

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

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

from . import cells, fronts, touch

FORCE = 1e-4  # unbalanced force left at rest, over the greater of the internal force and stress times section
MOVE = 1e-5  # last move at rest, over the length of the bodies
STEPS = 60  # Newton steps before a place counts as not settled
MARGIN = 0.0001  # metres beyond the reach of the contact up to which surfaces count as neighbours in the matrix
# Pa/m, the stiffness over its area of what binds a muscle's end to its bone (K_b of specification 2.3): some 800 times
# that of the matrix over a cube of 8 mm, so that a pull of 10 kPa takes an end 0.1 mm off its place
BOND = 1e8
GROWN = 1.5  # times the work of the best order of elimination from which on another one is looked for
LEAST = 1e-4  # share of a path's step that is no longer halved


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
    tied: np.ndarray = (
        None  # (p, up to touch.TIES) numbers of the bodies a point is joined to (bones count on after the soft ones)
    )


@dataclass
class Bone:
    name: str
    V: np.ndarray
    F: np.ndarray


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
    slip: float = 0.0  # metres that the point furthest off its bond lies from its place on the bone
    contacts: int = 0
    seconds: float = 0.0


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
            if b.tied is not None:
                tied[at, : b.tied.shape[1]] = b.tied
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
        firm = BOND * self.on.area[ours]
        self.firm = np.zeros((len(ours), 12, 12))
        for i in range(3):
            self.firm[:, i, i] = self.firm[:, i + 3, i + 3] = firm
            self.firm[:, i, i + 3] = self.firm[:, i + 3, i] = -firm
        low, high = self.X.min(0), self.X.max(0)
        self.length = float(np.linalg.norm(high - low))
        self.force = stress * float(self.cells.volume.sum()) / self.length  # stress times the mean section
        self.matrix, self._order, self._least = None, None, np.inf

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
            out.append((kind, pairs, reach, self.stress * area * reach, below))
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
        begin, P, project = time.perf_counter(), self.points(x, T), False
        residual = last = np.inf
        for n in range(most):
            state = self.state(x, P, project=project)
            residual = self.residual(state)
            try:
                self._factorized(state, x, P)
            except fronts.NotPositive:  # not near rest: a stiffness that lets the energy fall
                project = True
                state = self.state(x, P)
                self._factorized(state, x, P)
            d = self.matrix.solve(-state.gradient)
            last = float(np.abs(d).max()) / self.length
            if residual <= force and last <= move:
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
            project = project and share < 1  # the exact stiffness again after a whole step
        state = self.state(x, P, stiffness=False)
        why = f"not at rest after {most} steps"
        return x, self.report(x, P, state, at, False, why, most, self.residual(state), last, begin)

    def report(self, x, P, state, at, settled, why, steps, residual, move, begin):
        J = cells.volumes(self.cells, x)[0][self.cells.volume > 0]
        near = [touch.distances(kind, P, pairs).min() for kind, pairs, *_ in self._pairs(P) if len(pairs)]
        gap = min(near, default=np.inf)
        slip = float(np.linalg.norm(P[self.bonds[:, 0]] - P[self.bonds[:, 1]], axis=1).max(initial=0))
        return Report(at, settled, why, steps, residual, move, float(J.min()), float(gap), slip, state.count,
                      time.perf_counter() - begin)  # fmt: skip

    # ---- along a path

    def follow(self, path, x, start=0.0, stop=1.0, step=0.05, stations=(), most=0.2, log=None):
        """Takes the tissue along `path(s)` (the bones' matrices, or those and the elements' (S, a) there) from its rest
        x at `start` to `stop`. Yields (s, x, Report) at each place it settles, among them `stations`, and last, where
        it cannot go on, the place it reached with a report that says why."""

        def there(s):
            given = path(s)
            return given if isinstance(given, tuple) else (given, None)

        s, sign = start, np.sign(stop - start)
        ends = sorted({float(q) for q in (*stations, stop) if sign * (q - start) > 0}, key=lambda q: sign * q)
        T, _ = there(s)
        x, P = self.placed(T, x)
        state = None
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
                y, report = self.settle(x1 + (move - d), T1, ahead)
                if report.settled:
                    s, x, state = ahead, y, None
                    T, P = T1, self.points(x, T1)
                    if log:
                        log(report)
                    if s == ends[0]:
                        ends.pop(0)
                    yield s, x, report
                    step *= 1.5 if report.steps <= 8 else 1.0 if report.steps <= 16 else 0.7
                    continue
                self.cells.S, self.cells.a = before
                share, why = 0.5, report.why
                state = None  # the matrix is that of the place that did not settle
            step = abs(ahead - s) * max(0.25, min(0.8 * share, 0.5))
            if step < LEAST * abs(stop - start):
                state = self.state(x, P, stiffness=False)
                now = time.perf_counter()
                yield s, x, self.report(x, P, state, s, False, why, 0, self.residual(state), np.nan, now)
                return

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

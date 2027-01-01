import functools

import numpy as np
import warp as wp

from .. import blas, graph, native
from . import blocks, device
from .elements import Matrix, f


class NotPositive(ArithmeticError):
    pass


@functools.cache
def _kernel(name):
    return native.compiled("fronts", name)


def beside(count, first, member, low=False):
    begin, room = np.empty(count + 1, np.int64), 64
    while True:
        out = np.empty(room * count, np.int64)
        found = _kernel("beside")(first, member, low, begin, out)
        if found <= len(out):
            return begin, out[:found]
        room = found // max(count, 1) + 1


def ordered(count, begin, beside, together):
    order, first = np.empty(count, np.int64), np.empty(count + 1, np.int64)
    found = _kernel("ordered")(begin, beside, together, order, first)
    return np.split(order, first[1:found])


class Unknowns(device.Sent):
    def __init__(self, free, nodes, share, held=()):
        first = np.concatenate([[0], np.cumsum(free)]).astype(np.int64)
        self.count = int(first[-1])
        self.nodes = first, np.arange(self.count), np.ones(self.count)
        if len(held):
            self.nodes = self._turned(np.ascontiguousarray(free, bool), nodes[held], share[held])
        self.points = self._carried(nodes, share)

    def _turned(self, free, nodes, share):
        room = 2 * len(free)
        given = np.ascontiguousarray(nodes, np.int64), np.ascontiguousarray(share, np.float64), free
        while True:
            first, to, much = np.empty(len(free) + 1, np.int64), np.empty(room, np.int64), np.empty(room)
            many = native.compiled("card", "turned")(*given, first, to, much)
            if many <= room:
                return first, self.nodes[0][to[:many]], much[:many].copy()
            room = many

    def _carried(self, nodes, share):
        first, to, much = self.nodes
        room = int(np.append(np.diff(first), 0)[nodes].sum())
        out = np.zeros(len(nodes) + 1, np.int64), np.empty(room, np.int64), np.empty(room)
        given = np.ascontiguousarray(nodes, np.int64), np.ascontiguousarray(share, np.float64)
        many = _kernel("carried")(*given, first, to, much, *out)
        return out[0], out[1][:many].copy(), out[2][:many].copy()

    def members(self, cubes, pairs):
        given = [(cubes, *self.nodes[:2]), *((own, *self.points[:2]) for own in pairs)]
        room = sum(int(np.append(np.diff(first), 0)[own].sum()) for own, first, _ in given)
        firsts, member, at = [np.empty(len(own), np.int64) for own, *_ in given], np.empty(room, np.int64), 0
        for (own, first, to), begin in zip(given, firsts):
            own = np.ascontiguousarray(own, np.int64)
            at = _kernel("together")(own.ravel(), own.shape[1], first, to, begin, member, at)
        return np.concatenate([*firsts, [at]]), member[:at]

    def of(self, name):
        out, (first, to, much) = blocks.Unknowns(), getattr(self, name)
        out.first, out.to = self.sent(f"{name} first", first, wp.int32), self.sent(f"{name} to", to, wp.int32)
        out.much, out.count = self.sent(f"{name} much", much, f), self.count
        return out


class Pattern:
    def __init__(self, unknowns, cubes, pairs, together, order=None):
        self.unknowns, n = unknowns, unknowns.count
        first, member = unknowns.members(cubes, pairs)
        if order is None:
            order = ordered(n, *beside(n, first, member), together)
        self.fronts, self.place = order, np.empty(n, np.int64)
        self.place[np.concatenate(order)] = np.arange(n)
        self.start, self.rows = beside(n, first, self.place[member], low=True)
        self.first = np.concatenate([[0], np.cumsum([len(own) for own in order])]).astype(np.int64)
        parent = self._reached()
        size, beyond, kids = np.diff(self.first), np.diff(self.reach), np.flatnonzero(parent >= 0)
        self.child = np.append(kids[np.argsort(parent[kids], kind="stable")], 0)
        self.children = np.zeros(len(size) + 1, np.int64)
        self.children[1:] = np.cumsum(np.bincount(parent[kids], minlength=len(size)))
        self.work = 27.0 * (size**3 / 3 + size**2 * beyond + size * beyond**2)
        self.total, self.parent = float(self.work.sum()), parent

    def _reached(self):
        count, room, found = len(self.fronts), 4 * len(self.rows) + 1, -1
        parent, self.reach = np.full(count, -1), np.zeros(count + 1, np.int64)
        while found == -1:
            bound = np.zeros(room, np.int64)
            found = _kernel("reaches")(self.first, self.start, self.rows, parent, self.reach, bound)
            room *= 2
        self.bound = bound[: found + 1].copy()
        return parent


def _empty(pattern):
    out = blocks.Blocks()
    out.place, out.first = device.given(pattern.place, wp.int32), device.given(pattern.start, wp.int32)
    out.rows, out.lost = device.given(pattern.rows, wp.int32), device.zeros(1, wp.int32)
    out.values = device.zeros(len(pattern.rows), Matrix)
    return out


class Assembly:
    def __init__(self, pattern, filled=None):
        self.pattern, self.blocks = pattern, filled or _empty(pattern)

    def gather(self, corners, K, families, shares=(1.0, 1.0)):
        nodes, points = self.pattern.unknowns.of("nodes"), self.pattern.unknowns.of("points")
        self.blocks.values.zero_()
        self.blocks.lost.zero_()
        device.run(blocks.added, (len(corners), 36), corners, *K, shares[0], nodes, self.blocks)
        for pairs, sharp, soft in families:
            share = 0.0 if soft is sharp else shares[1]
            device.run(blocks.added, (len(pairs), 10), pairs, sharp, soft, share, points, self.blocks)
        if lost := device.number(self.blocks.lost):
            raise KeyError(f"{lost} blocks lie outside the pattern of the matrix")

    @functools.cached_property
    def doubled(self):
        return Factor(self.pattern, self.blocks)


class Factor(Assembly):
    TOGETHER = 2e5
    _retry = _wide = None

    def __init__(self, pattern, filled=None):
        super().__init__(pattern, filled)
        size, beyond, (first, to, much) = np.diff(pattern.first), np.diff(pattern.reach), pattern.unknowns.nodes
        self.carry, self.many = graph.Rows(first, pattern.place[to], much, len(pattern.place)), 3 * len(pattern.place)
        self.panel = np.concatenate([[0], np.cumsum(9 * size * (size + beyond))]).astype(np.int64)
        self.widest = int(3 * max(beyond.max(initial=0), size.max(initial=0))) + 1
        self._levels(pattern.first, pattern.parent, pattern.work)
        self._lu = np.empty(int(self.panel[-1]))

    def _levels(self, first, parent, work):
        total = work.copy()
        for s, p in enumerate(parent):
            if p >= 0:
                total[p] += total[s]
        most, branch = total.max(initial=0) / 24, np.full(len(parent), -1)
        for s in range(len(parent) - 1, -1, -1):
            up = parent[s]
            if up >= 0 and branch[up] >= 0:
                branch[s] = branch[up]
            elif total[s] <= most:
                branch[s] = s
        order = np.argsort(branch, kind="stable")
        trunk = np.flatnonzero(branch < 0)
        cuts = np.flatnonzero(np.diff(branch[order])) + 1
        branches = [own for own in np.split(order, cuts) if len(own) and branch[own[0]] >= 0]
        branches.sort(key=lambda own: -work[own].sum())
        self.branch, self.trunk = np.concatenate([*branches, trunk]).astype(np.int64), len(trunk)
        self.branches = np.concatenate([[0], np.cumsum([len(own) for own in branches])]).astype(np.int64)
        size = np.diff(first)[trunk]
        own = np.repeat(first[trunk] - np.cumsum(size) + size, size) + np.arange(size.sum())
        self.compact = np.full(first[-1], -1)
        self.compact[own] = np.arange(len(own))
        self.inside = 3 * len(own)

    def factorize(self):
        functions, p = blas.addresses("dpotrf", "dtrsm", "dsyrk", "dgemm"), self.pattern
        branch, branches = self._retry or (self.branch, self.branches)
        self._retry = self._wide = None
        with blas.undivided():
            failed = _kernel("factorize")(
                p.first, p.reach, p.bound, p.children, p.child, self.panel, p.start, p.rows,
                self.blocks.values.numpy(), self._lu, branch, branches[-1], *functions)  # fmt: skip
        if failed < 0:
            raise MemoryError("no room for a front")
        if failed:
            at = np.flatnonzero(self.branch == failed - 1)[0]
            i = np.searchsorted(self.branches, at, side="right") - 1
            if 0 < i < len(self.branches) - 1:
                a, b = self.branches[i : i + 2]
                branch, branches = self.branch.copy(), self.branches.copy()
                branch[:b] = np.roll(branch[:b], b - a)
                branches[1 : i + 1] = self.branches[:i] + (b - a)
                self._retry = branch, branches
            raise NotPositive("the stiffness has a direction it does not resist")

    def widen(self, firm, slopes):
        half = self._half(slopes.numpy())
        self._wide = np.linalg.inv(np.diag(1 / firm) + half @ half.T), half

    def solve(self, b):
        x = (self.carry.T @ b)[None]
        if self._wide is None:
            x = self._substituted(x, 0)
        else:
            small, wide = self._wide
            x = self._substituted(x, 1)
            x = self._substituted(x - (x @ wide.T @ small) @ wide, -1)
        return self.carry @ x.reshape(-1, 3)

    def _substituted(self, x, way):
        x = np.ascontiguousarray(x).reshape(len(x), self.many)
        if len(x):
            functions, p = blas.addresses("dtrsm", "dgemm", "dtrsv", "dgemv"), self.pattern
            with blas.undivided():
                failed = _kernel("substitute")(
                    p.first, p.reach, p.bound, self.panel, self.branch, self.branches, self.compact,
                    self.widest, self.inside, self._lu, x, len(x), way, *functions)  # fmt: skip
            if failed:
                raise MemoryError("no room to solve")
        return x

    def _half(self, b):
        return self._substituted((self.carry.T @ b.swapaxes(0, 1)).swapaxes(0, 1), 1)

    def release(self):
        self._halves, self._felt = np.zeros((0, self.many)), np.zeros((0, 0))

    def press(self, nodes, forces):
        loads, on = np.zeros((len(nodes), self.carry.shape[0], 3)), nodes >= 0
        np.add.at(loads, (np.nonzero(on)[0], nodes[on]), forces[on])
        new, before = self._half(loads), len(self._halves)
        self._halves = np.concatenate([self._halves, new])
        rows = new @ self._halves.T
        if self._wide is not None:
            small, wide = self._wide
            rows -= new @ wide.T @ small @ (self._halves @ wide.T).T
        self._felt = np.block([[self._felt, rows[:, :before].T], [rows]])
        return self._felt

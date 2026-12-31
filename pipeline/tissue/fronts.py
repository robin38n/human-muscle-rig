import functools

import numpy as np
import warp as wp

from .. import blas, native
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
    def __init__(self, free, nodes, share):
        first = np.concatenate([[0], np.cumsum(free)]).astype(np.int64)
        self.count = int(first[-1])
        self.nodes = first, np.arange(self.count), np.ones(self.count)
        self.points = self._carried(nodes, share)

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
        out.much = self.sent(f"{name} much", much, f)
        return out


class Pattern:
    together = 2e5

    def __init__(self, unknowns, cubes, pairs=(), order=None):
        self.unknowns, n = unknowns, unknowns.count
        first, member = unknowns.members(cubes, pairs)
        if order is None:
            order = ordered(n, *beside(n, first, member), self.together)
        self.fronts, place = order, np.empty(n, np.int64)
        place[np.concatenate(order)] = np.arange(n)
        self.start, self.rows = beside(n, first, place[member], low=True)
        self.first = np.concatenate([[0], np.cumsum([len(own) for own in order])]).astype(np.int64)
        parent = self._reached()
        size, beyond, kids = np.diff(self.first), np.diff(self.reach), np.flatnonzero(parent >= 0)
        self.child = np.append(kids[np.argsort(parent[kids], kind="stable")], 0)
        self.children = np.zeros(len(size) + 1, np.int64)
        self.children[1:] = np.cumsum(np.bincount(parent[kids], minlength=len(size)))
        self.work = 27.0 * (size**3 / 3 + size**2 * beyond + size * beyond**2)
        self.total, self.parent = float(self.work.sum()), parent
        self.blocks = out = blocks.Blocks()
        out.place, out.first = device.given(place, wp.int32), device.given(self.start, wp.int32)
        out.rows, out.lost = device.given(self.rows, wp.int32), device.zeros(1, wp.int32)
        out.values = device.zeros(len(self.rows), Matrix)

    def _reached(self):
        count, room, found = len(self.fronts), 4 * len(self.rows) + 1, -1
        parent, self.reach = np.full(count, -1), np.zeros(count + 1, np.int64)
        while found == -1:
            bound = np.zeros(room, np.int64)
            found = _kernel("reaches")(self.first, self.start, self.rows, parent, self.reach, bound)
            room *= 2
        self.bound = bound[: found + 1].copy()
        return parent

    def gather(self, corners, K, families, shares=(1.0, 1.0)):
        nodes, points = self.unknowns.of("nodes"), self.unknowns.of("points")
        self.blocks.values.zero_()
        self.blocks.lost.zero_()
        device.run(blocks.added, (len(corners), 36), corners, *K, shares[0], nodes, self.blocks)
        for pairs, sharp, soft in families:
            share = 0.0 if soft is sharp else shares[1]
            device.run(blocks.added, (len(pairs), 10), pairs, sharp, soft, share, points, self.blocks)
        if lost := device.number(self.blocks.lost):
            raise KeyError(f"{lost} blocks lie outside the pattern of the matrix")


class Factor(Pattern):
    _retry = _wide = None

    def __init__(self, unknowns, cubes, pairs=(), order=None):
        super().__init__(unknowns, cubes, pairs, order)
        size, beyond = np.diff(self.first), np.diff(self.reach)
        self.order = np.flatnonzero(np.diff(unknowns.nodes[0]))[np.concatenate(self.fronts)]
        self.place = np.full(len(unknowns.nodes[0]), -1)
        self.place[self.order] = np.arange(len(self.order))
        self.panel = np.concatenate([[0], np.cumsum(9 * size * (size + beyond))]).astype(np.int64)
        self.widest = int(3 * max(beyond.max(initial=0), size.max(initial=0))) + 1
        self._levels(self.parent)
        self._lu = np.empty(int(self.panel[-1]))

    def _levels(self, parent):
        total = self.work.copy()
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
        branches.sort(key=lambda own: -self.work[own].sum())
        self.branch, self.trunk = np.concatenate([*branches, trunk]).astype(np.int64), len(trunk)
        self.branches = np.concatenate([[0], np.cumsum([len(own) for own in branches])]).astype(np.int64)
        size = np.diff(self.first)[trunk]
        own = np.repeat(self.first[trunk] - np.cumsum(size) + size, size) + np.arange(size.sum())
        self.compact = np.full(self.first[-1], -1)
        self.compact[own] = np.arange(len(own))
        self.inside = 3 * len(own)

    def factorize(self):
        functions = blas.addresses("dpotrf", "dtrsm", "dsyrk", "dgemm")
        branch, branches = self._retry or (self.branch, self.branches)
        self._retry = self._wide = None
        with blas.undivided():
            failed = _kernel("factorize")(
                self.first, self.reach, self.bound, self.children, self.child, self.panel, self.start, self.rows,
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
        x = np.take(b[None], self.order, axis=1)
        if self._wide is None:
            x = self._substituted(x, 0)
        else:
            small, wide = self._wide
            x = self._substituted(x, 1)
            x = self._substituted(x - (x @ wide.T @ small) @ wide, -1)
        out = np.zeros_like(b)
        out[self.order] = x.reshape(-1, 3)
        return out

    def _substituted(self, x, way):
        x = x.reshape(len(x), 3 * len(self.order))
        if len(x):
            functions = blas.addresses("dtrsm", "dgemm", "dtrsv", "dgemv")
            with blas.undivided():
                failed = _kernel("substitute")(
                    self.first, self.reach, self.bound, self.panel, self.branch, self.branches, self.compact,
                    self.widest, self.inside, self._lu, x, len(x), way, *functions)  # fmt: skip
            if failed:
                raise MemoryError("no room to solve")
        return x

    def _half(self, b):
        return self._substituted(np.take(b, self.order, axis=1), 1)

    def release(self):
        self._halves, self._felt = np.zeros((0, 3 * len(self.order))), np.zeros((0, 0))

    def press(self, nodes, forces):
        x, on = np.zeros((len(nodes), len(self.order), 3)), self.place[nodes] >= 0
        np.add.at(x, (np.nonzero(on)[0], self.place[nodes][on]), forces[on])
        new, before = self._substituted(x, 1), len(self._halves)
        self._halves = np.concatenate([self._halves, new])
        rows = new @ self._halves.T
        if self._wide is not None:
            small, wide = self._wide
            rows -= new @ wide.T @ small @ (self._halves @ wide.T).T
        self._felt = np.block([[self._felt, rows[:, :before].T], [rows]])
        return self._felt

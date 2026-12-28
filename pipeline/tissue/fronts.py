"""The stiffness of a region as a sparse matrix, and its Cholesky factor (ADR 46).

The nodes are eliminated by nested dissection: a region is cut into two halves that only the nodes of the cut join, as
few as it takes, those come last, and each half is cut again. So the factor is worked out in dense fronts, one for
each cut, by the BLAS that SciPy brings; a limb is long and thin and its cuts are small. Where nothing compiles, SciPy's
SuperLU solves the same matrix.
"""

import ctypes
import functools

import numpy as np
from scipy import sparse
from scipy.linalg import cython_blas, cython_lapack
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse.linalg import splu

from .. import native, parallel

LEAF = 40  # nodes that are no longer cut
SIDES = 8  # right-hand sides that a thread takes at least


class NotPositive(ArithmeticError):
    """The matrix has a direction without stiffness."""


def _address(module, name):
    """Where SciPy's own BLAS or LAPACK has a function."""
    api, capsule = ctypes.pythonapi, module.__pyx_capi__[name]
    api.PyCapsule_GetName.restype, api.PyCapsule_GetName.argtypes = ctypes.c_char_p, [ctypes.py_object]
    api.PyCapsule_GetPointer.restype = ctypes.c_void_p
    api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return api.PyCapsule_GetPointer(capsule, api.PyCapsule_GetName(capsule))


@functools.cache
def _kernel(name):
    whole, wholes, reals, pointer = native.WHOLE, native.WHOLES, native.REALS, ctypes.c_void_p
    takes = {
        "gather_cells": [reals, wholes, whole, wholes, wholes, reals],
        "gather_pairs": [reals, wholes, whole, wholes, reals, wholes, wholes, reals],
        "factorize": [wholes, whole, *8 * [wholes], reals, reals, *4 * [pointer]],
        "release": [pointer, whole],
        "substitute": [whole, *4 * [wholes], reals, reals, whole, reals, ctypes.c_int, pointer, pointer],
    }[name]
    found = native.compiled("tissue/kernels", name, *takes)
    if found is not None and name in ("gather_cells", "gather_pairs", "factorize"):
        found.restype = whole
    return found


def _ranges(start, stop):
    """The numbers of every range start..stop, one range after the other."""
    size = stop - start
    return np.arange(size.sum()) - np.repeat(np.cumsum(size) - size - start, size)


def _cover(a, b, count_a, count_b):
    """(which of A, which of B) the fewest nodes that every pair (a, b) has one of: Koenig's cover from a greatest
    matching, by the nodes that ways alternating between its pairs and others reach from those without a partner."""
    links = sparse.csr_matrix((np.ones(len(a), np.int8), (a, b)), shape=(count_a, count_b))
    partner = maximum_bipartite_matching(links, perm_type="column")  # of each of A, or -1
    owner = np.full(count_b, -1)
    owner[partner[partner >= 0]] = np.flatnonzero(partner >= 0)
    reached_a, reached_b = partner < 0, np.zeros(count_b, bool)
    fresh = reached_a.copy()
    while fresh.any():
        ahead = (links.T @ fresh.astype(np.int32) > 0) & ~reached_b
        reached_b |= ahead
        back = owner[ahead]
        fresh = np.zeros(count_a, bool)
        fresh[back[back >= 0]] = True
        fresh &= ~reached_a
        reached_a |= fresh
    return ~reached_a & (partner >= 0), reached_b


def dissect(X, begin, beside):
    """The nodes in fronts, [(nodes, the front they are eliminated into or -1)], children first. `begin`, `beside`: the
    neighbours of node i are beside[begin[i]:begin[i + 1]]."""
    fronts, side, number = [], np.zeros(len(X), np.int8), np.zeros(len(X), np.int64)

    def cut(nodes):
        """Adds the fronts of some nodes and returns the numbers of those without a parent yet."""
        if len(nodes) <= LEAF:
            if not len(nodes):
                return []
            fronts.append([nodes, -1])
            return [len(fronts) - 1]
        at, best = X[nodes], None
        for axis in np.argsort(-np.ptp(at, axis=0), kind="stable")[: 3 if len(nodes) > 4 * LEAF else 1]:
            order = np.argsort(at[:, axis], kind="stable")
            for share in (0.5, 0.42, 0.58):
                first = int(share * len(nodes))
                ours, theirs = nodes[order[:first]], nodes[order[first:]]
                side[theirs] = 1
                number[theirs] = np.arange(len(theirs))
                size = begin[ours + 1] - begin[ours]
                to = beside[_ranges(begin[ours], begin[ours + 1])]
                over = side[to] == 1
                side[theirs] = 0
                a, b = _cover(np.repeat(np.arange(len(ours)), size)[over], number[to[over]], len(ours), len(theirs))
                cost = (a.sum() + b.sum()) * (1 + 2 * abs(share - 0.5))
                if best is None or cost < best[0]:
                    best = cost, ours[~a], theirs[~b], np.concatenate([ours[a], theirs[b]])
        _, *halves, between = best
        roots = cut(halves[0]) + cut(halves[1])
        if not len(between):
            return roots
        fronts.append([between, -1])
        for root in roots:
            fronts[root][1] = len(fronts) - 1
        return [len(fronts) - 1]

    cut(np.arange(len(X)))
    return fronts


class Matrix:
    """A symmetric matrix of 3 x 3 blocks over the free nodes of a region, for one set of nodes that may act on each
    other: made once, filled and factorized often."""

    def __init__(self, X, free, groups, order=None):
        """X (n, 3): the nodes' places, by which they are cut; free (n,): whether a node may move; groups: pairs of
        arrays (g, a), (g, b) of nodes, each row of the one acting on the same row of the other, -1 for none.
        `order`: the fronts of another matrix on the same nodes, to be eliminated in the same order."""
        n = len(X)
        self.nodes = np.flatnonzero(free)
        count, small = len(self.nodes), np.full(n + 1, -1)
        small[self.nodes] = np.arange(count)
        keys = [np.arange(count) * (count + 1)]
        for one, other in groups:
            a, b = np.broadcast_arrays(small[one][:, :, None], small[other][:, None, :])
            both = (a >= 0) & (b >= 0)
            a, b = a[both], b[both]
            keys += [np.unique(a * count + b), np.unique(b * count + a)]
        keys = np.unique(np.concatenate(keys))
        row, column = keys // count, keys % count
        begin = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=count))])
        self.fronts = order or [nodes for nodes, _ in dissect(X[self.nodes], begin, column)]
        order = np.concatenate(self.fronts)
        place = np.empty(count, np.int64)
        place[order] = np.arange(count)
        self.order = self.nodes[order]  # node of each place in the order of elimination
        self.place = np.full(n + 1, -1, np.int64)  # place of each node, -1 for one that is held; the last for none
        self.place[self.order] = np.arange(count)
        a, b = place[row], place[column]
        low = a >= b
        keys = np.sort(b[low] * count + a[low])
        self.rows = keys % count
        self.start = np.concatenate([[0], np.cumsum(np.bincount(keys // count, minlength=count))]).astype(np.int64)
        self.values = np.zeros((len(self.rows), 3, 3))
        self._analyse()
        self._lu = None

    def _analyse(self):
        """What each front reaches beyond its own nodes, and where its columns stand in the factor."""
        count = len(self.fronts)
        self.first = np.concatenate([[0], np.cumsum([len(nodes) for nodes in self.fronts])]).astype(np.int64)
        parent, bound, kids = np.full(count, -1), [], [[] for _ in range(count)]
        for s in range(count):
            begin, end = self.first[s], self.first[s + 1]
            reach = self.rows[self.start[begin] : self.start[end]]
            reach = np.unique(np.concatenate([reach, *(bound[k] for k in kids[s])]))
            bound.append(reach[reach >= end])
            if len(bound[s]):  # it goes into the front that holds the first node it reaches
                parent[s] = np.searchsorted(self.first, bound[s][0], "right") - 1
                kids[parent[s]].append(s)
        size = np.diff(self.first)
        self.children = np.concatenate([[0], np.cumsum([len(k) for k in kids])]).astype(np.int64)
        self.child = np.array([k for own in kids for k in own] or [0], np.int64)
        self.reach = np.concatenate([[0], np.cumsum([len(b) for b in bound])]).astype(np.int64)
        self.bound = np.concatenate([*bound, [0]]).astype(np.int64)
        beyond = np.diff(self.reach)
        self.panel = np.concatenate([[0], np.cumsum(9 * size * (size + beyond))]).astype(np.int64)
        self.widest = int(3 * beyond.max(initial=0)) + 1
        self.work = 27.0 * (size**3 / 3 + size**2 * beyond + size * beyond**2)
        self._levels(parent)

    def _levels(self, parent):
        """Which fronts are worked out by threads beside each other: whole branches of the tree, and then its trunk."""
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
        self.branches = [own for own in np.split(order, cuts) if len(own) and branch[own[0]] >= 0]
        self.branches.sort(key=lambda own: -self.work[own].sum())
        self.trunk = trunk

    def clear(self):
        self.values[:] = 0

    def add_cells(self, corners, K):
        """Adds the stiffness (c, 24, 24) of cubes with these corners."""
        at = np.ascontiguousarray(self.place[corners])
        if (kernel := _kernel("gather_cells")) is None:
            return self._add(at, K.reshape(len(K), 8, 3, 8, 3))
        self._found(kernel(K, at, len(at), self.start, self.rows, self.values))

    def add_pairs(self, pairs, H, nodes, share):
        """Adds the stiffness (p, 12, 12) of pairs of points, each carried by its `nodes` (n, 4) with its `share`."""
        if not len(pairs):
            return
        at = np.ascontiguousarray(self.place[nodes])
        if (kernel := _kernel("gather_pairs")) is None:
            own, part = at[pairs].reshape(len(pairs), 16), share[pairs].reshape(len(pairs), 16)
            wide = np.repeat(np.repeat(H.reshape(-1, 4, 3, 4, 3), 4, 1), 4, 3)
            return self._add(own, part[:, :, None, None, None] * wide * part[:, None, None, :, None])
        self._found(kernel(H, np.ascontiguousarray(pairs), len(pairs), at, share, self.start, self.rows, self.values))

    def _add(self, at, blocks):
        """In NumPy: adds blocks (g, k, 3, k, 3) between the places `at` (g, k)."""
        count, keys = len(self.order), np.repeat(np.arange(len(self.order)), np.diff(self.start))
        keys = keys * count + self.rows
        for i in range(at.shape[1]):
            for j in range(at.shape[1]):
                on = (at[:, i] >= at[:, j]) & (at[:, j] >= 0)
                key = at[on, j] * count + at[on, i]
                where = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
                some = np.abs(blocks[on, i, :, j]).max((1, 2), initial=0) > 0
                self._found(int((keys[where] != key)[some].sum()))
                np.add.at(self.values, where[some], blocks[on, i, :, j][some])

    @staticmethod
    def _found(lost):
        if lost:
            raise KeyError(f"{lost} blocks lie outside the pattern of the matrix")

    def whole(self):
        """The matrix as SciPy holds one, in the order of elimination."""
        n = len(self.order)
        turned = np.swapaxes(self.values, 1, 2)  # column by column it is the transposed matrix, row by row
        low = sparse.bsr_matrix((turned, self.rows, self.start), shape=(3 * n, 3 * n)).T.tocsr()
        return sparse.tril(low) + sparse.tril(low, -1).T

    def factorize(self):
        """Works out the factor of the matrix as it is; NotPositive where there is none."""
        kernel = _kernel("factorize")
        if kernel is None:
            self._lu = splu(self.whole().tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0,
                            options={"SymmetricMode": True})  # fmt: skip
            if (self._lu.U.diagonal() <= 0).any():
                raise NotPositive("the stiffness has a direction it does not resist")
            return
        if self._lu is None:
            self._lu = np.empty(int(self.panel[-1]))
        update = (ctypes.c_void_p * len(self.fronts))()
        lapack = [_address(cython_lapack, "dpotrf"), _address(cython_blas, "dtrsm"), _address(cython_blas, "dsyrk")]

        def run(own):
            return kernel(np.ascontiguousarray(own, np.int64), len(own), self.first, self.reach, self.bound,
                          self.children, self.child, self.panel, self.start, self.rows, self.values, self._lu, update,
                          *lapack)  # fmt: skip

        failed = [*parallel.tmap(run, self.branches)]
        if not any(failed):
            failed.append(run(self.trunk))
        if any(failed):
            _kernel("release")(update, len(self.fronts))
            if min(failed) < 0:
                raise MemoryError("no room for a front")
            raise NotPositive("the stiffness has a direction it does not resist")

    def solve(self, b):
        """x (n, 3) with K x = b on the free nodes, 0 on the others."""
        return self.solve_all(b[None])[0]

    def solve_all(self, b):
        """`solve` for each of b (m, n, 3) at once, which takes far less than one after the other."""
        out = np.zeros_like(b, dtype=np.float64)
        if isinstance(self._lu, np.ndarray):
            out[:, self.order] = self._substituted(b, False).reshape(len(b), -1, 3)
        elif len(b):
            y = self._lu.solve(b[:, self.order].reshape(len(b), -1).T)
            out[:, self.order] = y.T.reshape(len(b), -1, 3)
        return out

    def _substituted(self, b, half):
        """Each of b (m, n, 3) worked through the factor, in the order of elimination, or half the way."""
        blas = [_address(cython_blas, "dtrsm"), _address(cython_blas, "dgemm")]
        out = np.ascontiguousarray(b[:, self.order], np.float64).reshape(len(b), 3 * len(self.order))

        def run(part):
            held = np.empty(self.widest * (part.stop - part.start))
            _kernel("substitute")(len(self.fronts), self.first, self.reach, self.bound, self.panel, self._lu, out[part],
                                  part.stop - part.start, held, half, *blas)  # fmt: skip

        size = max(SIDES, -(-len(b) // parallel.cores()))
        parallel.tmap(run, [slice(k, min(k + size, len(b))) for k in range(0, len(b), size)])
        return out

    def half(self, b):
        """What `across` asks of each of b (m, n, 3): half the way to its answer, for far less than all of it."""
        return self._substituted(b, True) if isinstance(self._lu, np.ndarray) else b

    def across(self, a, b):
        """(m, k): how far each of the forces a (their `half`) goes along with what each of b asks for."""
        if isinstance(self._lu, np.ndarray):
            return a @ b.T
        return a.reshape(len(a), -1) @ self.solve_all(b).reshape(len(b), -1).T

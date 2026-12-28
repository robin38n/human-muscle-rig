"""The stiffness of a region as a sparse matrix, and its Cholesky factor (ADR 46).

The nodes are eliminated in an order of least degree, those with the same neighbours together, so that the factor is
worked out in dense fronts by the BLAS that SciPy brings. Muscles lie beside each other as thin layers that few nodes
join: this order takes a sixth of the work of cutting a limb into halves. Where nothing compiles, SciPy's SuperLU solves
the same matrix.
"""

import ctypes
import functools

import numpy as np
from scipy import sparse
from scipy.linalg import cython_blas, cython_lapack
from scipy.sparse.linalg import splu

from .. import native, parallel

TOGETHER = 2e5  # operations more at which a front is still worked out together with the one it goes into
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
        "beside": [whole, whole, wholes, wholes, ctypes.c_int, wholes, wholes, whole],
        "reaches": [whole, *6 * [wholes], whole],
        "ordered": [whole, wholes, wholes, native.REAL, wholes, wholes],
    }[name]
    found = native.compiled("tissue/kernels", name, *takes)
    if found is not None and name not in ("release", "substitute"):
        found.restype = whole
    return found


def beside(count, sets, low=False):
    """(begin, beside) which of `count` nodes stand beside each other in a row of one of the arrays `sets` (g, k), -1
    for none: those of node i, itself among them, are beside[begin[i]:begin[i + 1]], rising; with `low` only those from
    itself on."""
    if (kernel := _kernel("beside")) is None:
        keys = [np.arange(count) * (count + 1)]
        for own in sets:
            a, b = np.broadcast_arrays(own[:, :, None], own[:, None, :])
            both = (a >= 0) & (b >= a if low else b >= 0)
            keys.append(np.unique(a[both] * count + b[both]))
        keys = np.unique(np.concatenate(keys))
        return np.concatenate([[0], np.cumsum(np.bincount(keys // count, minlength=count))]), keys % count
    member = np.ascontiguousarray(np.concatenate([np.zeros(0, np.int64), *(own.ravel() for own in sets)]))
    wide = np.concatenate([np.zeros(0, np.int64), *(np.full(len(own), own.shape[1]) for own in sets)])
    first, begin, room = np.concatenate([[0], np.cumsum(wide)]).astype(np.int64), np.empty(count + 1, np.int64), 64
    while True:
        out = np.empty(room * count, np.int64)
        found = kernel(count, len(wide), first, member, low, begin, out, len(out))
        if found < 0:
            raise MemoryError("no room for the pattern of the matrix")
        if found <= len(out):
            return begin, out[:found]
        room = found // max(count, 1) + 1


def ordered(count, begin, beside):
    """The nodes in fronts, children first, in an order of elimination that keeps the factor small: one of least degree.
    `begin`, `beside`: which nodes stand beside each other. Where nothing compiles, one front: SuperLU orders itself."""
    if (kernel := _kernel("ordered")) is None:
        return [np.arange(count)]
    order, first = np.empty(count, np.int64), np.empty(count + 1, np.int64)
    found = kernel(count, begin, beside, TOGETHER, order, first)
    if found < 0:
        raise MemoryError("no room for the order of elimination")
    return np.split(order, first[1:found])


class Matrix:
    """A symmetric matrix of 3 x 3 blocks over the free nodes of a region, for one set of nodes that may act on each
    other: made once, filled and factorized often."""

    def __init__(self, free, sets, order=None):
        """free (n,): whether a node may move; sets: arrays (g, k) of nodes, those of each row acting on each other, -1
        for none. `order`: the fronts of another matrix on the same nodes, to be eliminated in the same order."""
        n = len(free)
        self.nodes = np.flatnonzero(free)
        count = len(self.nodes)
        self.place = np.full(n + 1, -1, np.int64)  # place of each node, -1 for one that is held; the last for none
        if order is None:
            self.place[self.nodes] = np.arange(count)
            order = ordered(count, *beside(count, [self.place[own] for own in sets]))
        self.fronts = order
        self.order = self.nodes[np.concatenate(order)]  # node of each place in the order of elimination
        self.place[self.order] = np.arange(count)
        self.start, self.rows = beside(count, [self.place[own] for own in sets], low=True)
        self.values = np.zeros((len(self.rows), 3, 3))
        self._analyse()
        self._lu = None

    def _analyse(self):
        """What each front reaches beyond its own nodes, and where its columns stand in the factor."""
        self.first = np.concatenate([[0], np.cumsum([len(nodes) for nodes in self.fronts])]).astype(np.int64)
        parent = self._reached()
        size, beyond, kids = np.diff(self.first), np.diff(self.reach), np.flatnonzero(parent >= 0)
        self.child = np.append(kids[np.argsort(parent[kids], kind="stable")], 0)
        self.children = np.zeros(len(size) + 1, np.int64)
        self.children[1:] = np.cumsum(np.bincount(parent[kids], minlength=len(size)))
        self.panel = np.concatenate([[0], np.cumsum(9 * size * (size + beyond))]).astype(np.int64)
        self.widest = int(3 * beyond.max(initial=0)) + 1
        self.work = 27.0 * (size**3 / 3 + size**2 * beyond + size * beyond**2)
        self._levels(parent)

    def _reached(self):
        """Sets what each front reaches (`reach`, `bound`); returns the front it goes into, that of the first node it
        reaches, or -1."""
        count, kernel = len(self.fronts), _kernel("reaches")
        parent, self.reach = np.full(count, -1), np.zeros(count + 1, np.int64)
        if kernel is not None:
            room, found = 4 * len(self.rows) + 1, -1
            while found == -1:
                self.bound = np.zeros(room, np.int64)
                found = kernel(count, self.first, self.start, self.rows, parent, self.reach, self.bound, room)
                room *= 2
            if found < 0:
                raise MemoryError("no room for the fronts of the matrix")
            self.bound = self.bound[: found + 1].copy()
            return parent
        bound, kids = [], [[] for _ in range(count)]
        for s in range(count):
            begin, end = self.first[s], self.first[s + 1]
            reach = self.rows[self.start[begin] : self.start[end]]
            reach = np.unique(np.concatenate([reach, *(bound[k] for k in kids[s])]))
            bound.append(reach[reach >= end])
            if len(bound[s]):
                parent[s] = np.searchsorted(self.first, bound[s][0], "right") - 1
                kids[parent[s]].append(s)
        self.reach[1:] = np.cumsum([len(b) for b in bound])
        self.bound = np.concatenate([*bound, [0]]).astype(np.int64)
        return parent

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
            self._lu = splu(self.whole().tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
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

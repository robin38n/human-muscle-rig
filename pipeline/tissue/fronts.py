"""The stiffness of a region as a sparse matrix, and its Cholesky factor (ADR 64).

The nodes are eliminated in an order of least degree, those with the same neighbours together, so that the factor is
worked out in dense fronts by the BLAS that SciPy brings. Muscles lie beside each other as thin layers that few nodes
join: this order takes a sixth of the work of cutting a limb into halves. Where nothing compiles, SciPy's SuperLU solves
the same matrix.
"""

import contextlib
import ctypes
import functools
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import cython_blas, cython_lapack
from scipy.sparse.linalg import splu

from .. import native, parallel

TOGETHER = 2e5  # operations more at which a front is still worked out together with the one it goes into
ALONE = 3e7  # operations up to which one thread does it by itself


class NotPositive(ArithmeticError):
    """The matrix has a direction without stiffness."""


@functools.cache
def _address(module, name):
    """Where SciPy's own BLAS or LAPACK has a function."""
    api, capsule = ctypes.pythonapi, module.__pyx_capi__[name]
    api.PyCapsule_GetName.restype, api.PyCapsule_GetName.argtypes = ctypes.c_char_p, [ctypes.py_object]
    api.PyCapsule_GetPointer.restype = ctypes.c_void_p
    api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return api.PyCapsule_GetPointer(capsule, api.PyCapsule_GetName(capsule))


@functools.cache
def _kernel(name):
    whole, wholes, reals, pointer, number = native.WHOLE, native.WHOLES, native.REALS, ctypes.c_void_p, ctypes.c_int
    takes = {
        "gather": [number, pointer, pointer, native.REAL, pointer, pointer, wholes, whole, wholes, wholes, reals],
        "factorize": [number, whole, *8 * [wholes], reals, reals, wholes, wholes, whole, whole, *4 * [pointer]],
        "substitute": [number, whole, *7 * [wholes], *4 * [whole], reals, reals, whole, number, *4 * [pointer]],
        "beside": [whole, whole, wholes, wholes, ctypes.c_int, wholes, wholes, whole],
        "reaches": [whole, *6 * [wholes], whole],
        "ordered": [whole, wholes, wholes, native.REAL, wholes, wholes],
        "lent": [],
        "spared": [],
    }[name]
    found = native.compiled("tissue/kernels", name, *takes)
    if found is not None:
        found.restype = whole
    return found


@functools.cache
def _library():
    """SciPy's own OpenBLAS, or None where it brings another."""
    root = Path(sys.modules["scipy"].__file__).parent
    for file in (*(root.parent / "scipy.libs").glob("*openblas*"), *(root / ".dylibs").glob("*openblas*")):
        with contextlib.suppress(OSError):
            library = ctypes.CDLL(str(file))
            if hasattr(library, "scipy_openblas_set_num_threads"):
                return library
    return None


@contextlib.contextmanager
def _undivided():
    """While the block runs, SciPy's BLAS works in the thread that calls it: the kernels share their work out
    themselves, and threads that each start more of them wait for one another."""
    library = _library()
    before = library.scipy_openblas_get_num_threads() if library else 1
    if before != 1:
        library.scipy_openblas_set_num_threads(1)
    try:
        yield
    finally:
        if before != 1:
            library.scipy_openblas_set_num_threads(before)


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
        self.widest = int(3 * max(beyond.max(initial=0), size.max(initial=0))) + 1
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
        """Which fronts are worked out by threads beside each other, whole branches of the tree, and which by all of
        them together after that, its trunk."""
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
        # the fronts of all branches and then those of the trunk, where each branch begins, and the place of each node
        # among those of the trunk, -1 for one of a branch
        self.branch, self.trunk = np.concatenate([*branches, trunk]).astype(np.int64), len(trunk)
        self.branches = np.concatenate([[0], np.cumsum([len(own) for own in branches])]).astype(np.int64)
        size = np.diff(self.first)[trunk]
        own = np.repeat(self.first[trunk] - np.cumsum(size) + size, size) + np.arange(size.sum())
        self.compact = np.full(self.first[-1], -1)
        self.compact[own] = np.arange(len(own))
        self.inside, self.total = 3 * len(own), float(self.work.sum())

    def clear(self):
        self.values[:] = 0

    def add_cells(self, corners, K, exact=None, share=1.0):
        """Adds the stiffness (c, 24, 24) of cubes with these corners: `share` of K and the rest of the `exact` one."""
        at = np.ascontiguousarray(self.place[corners])
        if self._gathered(K, exact, share, None, None, at, len(at)):
            K = K if share == 1 else exact + share * (K - exact)
            self._add(at, K.reshape(len(K), 8, 3, 8, 3))

    def add_pairs(self, pairs, H, nodes, shares, exact=None, share=1.0):
        """Adds the stiffness (p, 12, 12) of pairs of points, each carried by its `nodes` (n, 4) with its `shares`:
        `share` of H and the rest of the `exact` one."""
        if not len(pairs):
            return
        at = np.ascontiguousarray(self.place[nodes])
        if self._gathered(H, exact, share, pairs, shares, at, len(pairs)):
            H = H if share == 1 else exact + share * (H - exact)
            own, part = at[pairs].reshape(len(pairs), 16), shares[pairs].reshape(len(pairs), 16)
            wide = np.repeat(np.repeat(H.reshape(-1, 4, 3, 4, 3), 4, 1), 4, 3)
            self._add(own, part[:, :, None, None, None] * wide * part[:, None, None, :, None])

    def _gathered(self, K, exact, share, pairs, shares, at, count):
        """Whether that is still to be done, as there is no compiler."""
        if (kernel := _kernel("gather")) is None:
            return True
        given = [
            None if a is None else np.ascontiguousarray(a) for a in (K, exact if share != 1 else None, pairs, shares)
        ]
        K, exact, pairs, shares = (None if a is None else a.ctypes.data for a in given)
        self._found(
            kernel(parallel.cores(), K, exact, share, pairs, shares, at, count, self.start, self.rows, self.values)
        )
        return False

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
        blas = _address(cython_lapack, "dpotrf"), *(_address(cython_blas, name) for name in ("dtrsm", "dsyrk", "dgemm"))
        threads = parallel.cores() if self.total > ALONE else 1
        with _undivided():
            failed = kernel(threads, len(self.fronts), self.first, self.reach, self.bound, self.children, self.child,
                            self.panel, self.start, self.rows, self.values, self._lu, self.branch, self.branches,
                            len(self.branches) - 1, self.trunk, *blas)  # fmt: skip
        if failed < 0:
            raise MemoryError("no room for a front")
        if failed:
            raise NotPositive("the stiffness has a direction it does not resist")

    def solve(self, b):
        """x (n, 3) with K x = b on the free nodes, 0 on the others."""
        return self.solve_all(b[None])[0]

    def solve_all(self, b):
        """`solve` for each of b (m, n, 3) at once, which takes far less than one after the other."""
        if isinstance(self._lu, np.ndarray):
            return self._placed(self._substituted(self._ordered(b), 0))
        return self._placed(self._lu.solve(b[:, self.order].reshape(len(b), -1).T).T if len(b) else b[:, self.order])

    def _ordered(self, b):
        """Gather free nodes directly in the contiguous order the factor overwrites, without a transposed copy."""
        return np.take(np.asarray(b, dtype=np.float64), self.order, axis=1)

    def _placed(self, x):
        """What stands in the order of elimination (m, 3 count) at the nodes (m, n, 3), 0 at those that are held."""
        out = np.zeros((len(x), len(self.place) - 1, 3))
        out[:, self.order] = x.reshape(len(x), len(self.order), 3)
        return out

    def _substituted(self, x, way):
        """Each of x (m, count, 3), in the order of elimination, worked through the factor in place: down and up again,
        or with `way` 1 only down and with -1 only up. (m, 3 count)"""
        x = x.reshape(len(x), 3 * len(self.order))
        if len(x):
            blas = [_address(cython_blas, name) for name in ("dtrsm", "dgemm", "dtrsv", "dgemv")]
            threads = parallel.cores() if self.total * len(x) > ALONE else 1
            with _undivided():
                failed = _kernel("substitute")(
                    threads, len(self.fronts), self.first, self.reach, self.bound, self.panel, self.branch,
                    self.branches, self.compact, len(self.branches) - 1, self.trunk, self.widest, self.inside, self._lu,
                    x, len(x), way, *blas)  # fmt: skip
            if failed:
                raise MemoryError("no room to solve")
        return x

    def half(self, b):
        """What `across` asks of each of b (m, n, 3): half the way to its answer, for far less than all of it. Half ways
        add up as the forces do, and `back` goes the rest."""
        return self._substituted(self._ordered(b), 1) if isinstance(self._lu, np.ndarray) else b

    def half_at(self, nodes, forces):
        """`half` of forces that each act at a few nodes alone: (m, k, 3) at `nodes` (m, k), -1 for none. Written out
        for all nodes they would take longer than the way itself."""
        ours, on = isinstance(self._lu, np.ndarray), self.place[nodes] >= 0
        x = np.zeros((len(nodes), len(self.order) if ours else len(self.place) - 1, 3))
        np.add.at(x, (np.nonzero(on)[0], (self.place[nodes] if ours else nodes)[on]), forces[on])
        return self._substituted(x, 1) if ours else x

    def back(self, a):
        """The answer (m, n, 3) to the forces of which a (m, ...) are the `half`."""
        return (
            self._placed(self._substituted(np.array(a), -1)) if isinstance(self._lu, np.ndarray) else self.solve_all(a)
        )

    def across(self, a, b):
        """(m, k): how far each of the forces a (their `half`) goes along with what each of b asks for."""
        if isinstance(self._lu, np.ndarray):
            return a @ b.T
        return a.reshape(len(a), -1) @ self.solve_all(b).reshape(len(b), -1).T

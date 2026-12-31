import functools

import numpy as np

from . import native, parallel

ROOM = 1 << 20
TOGETHER = 4_000


def _index(a):
    return np.ascontiguousarray(a, np.int64)


class Rows:
    def __init__(self, first, to, value, columns):
        self.first, self.to, self.value = first, to, value
        self.shape = len(first) - 1, columns

    @classmethod
    def listed(cls, i, j, value, rows, columns=None):
        i, j = _index(i), _index(j)
        order = np.argsort(i, kind="stable")
        first = np.concatenate([[0], np.cumsum(np.bincount(i, minlength=rows))]).astype(np.int64)
        value = np.ascontiguousarray(np.broadcast_to(value, i.shape)[order], np.float64)
        return cls(first, j[order], value, rows if columns is None else columns)

    @classmethod
    def summed(cls, i, j, value, rows, columns=None):
        columns = rows if columns is None else columns
        key, at = np.unique(_index(i) * columns + _index(j), return_inverse=True)
        total = np.bincount(at.ravel(), np.broadcast_to(value, at.shape), len(key))
        return cls.listed(key // columns, key % columns, total, rows, columns)

    def row(self):
        return np.repeat(np.arange(self.shape[0]), np.diff(self.first))

    def __getitem__(self, rows):
        rows = np.arange(self.shape[0])[rows]
        many = np.diff(self.first)[rows]
        first = np.concatenate([[0], np.cumsum(many)])
        at = np.repeat(self.first[rows] - first[:-1], many) + np.arange(first[-1])
        return Rows(first, self.to[at], self.value[at], self.shape[1])

    @property
    def indices(self):
        return self.to

    @functools.cached_property
    def T(self):
        return Rows.listed(self.to, self.row(), self.value, self.shape[1], self.shape[0])

    def toarray(self):
        out = np.zeros(self.shape)
        np.add.at(out, (self.row(), self.to), self.value)
        return out

    def sum(self):
        return self.value.sum()

    def over_row_sums(self):
        sums = np.bincount(self.row(), self.value, self.shape[0])
        share = 1 / np.maximum(sums, 1)
        return Rows(self.first, self.to, share[self.row()] * self.value, self.shape[1])

    @functools.cached_property
    def _active(self):
        if not len(self.to):
            return slice(0, 0), self.first[:1]
        a = int(np.searchsorted(self.first, 0, side="right") - 1)
        b = int(np.searchsorted(self.first, self.first[-1]))
        return slice(a, b), self.first[a : b + 1]

    def __matmul__(self, x):
        x = np.ascontiguousarray(x, np.float64)
        if len(x) != self.shape[1]:
            raise ValueError(f"{len(x)} rows against {self.shape[1]} columns")
        wide = x[0].size if len(x) else 0
        y = np.zeros((self.shape[0], *x.shape[1:]))
        if wide and len(self.to):
            span, first = self._active
            native.compiled("graph", "rows")(first, self.to, self.value, x.ravel(), wide, y[span].reshape(-1))
        return y


def balls(rows, limit):
    count = rows.shape[0]
    counts = np.zeros(count, np.int64)
    search = native.compiled("graph", "balls")

    def from_some(part):
        room = max(ROOM, count)
        nodes, far = np.empty(room, np.int64), np.empty(room)
        found, begun = [], part.start
        while begun < part.stop:
            upto = search(rows.first, rows.to, rows.value, limit, begun, counts[: part.stop], nodes, far)
            many = counts[begun:upto].sum()
            found.append((nodes[:many].copy(), far[:many].copy()))
            begun = upto
        return found

    some = [found for part in parallel.tmap(from_some, parallel.runs(count, TOGETHER)) for found in part]
    nodes, far = (np.concatenate(side) for side in zip((np.empty(0, np.int64), np.empty(0)), *some))
    return np.repeat(np.arange(count), counts), nodes, far


def spread(rows, sources):
    far = np.empty(rows.shape[0])
    native.compiled("graph", "spread")(rows.first, rows.to, rows.value, _index(sources), far)
    return far


def parts(count, a, b):
    part = np.empty(count, np.int64)
    many = native.compiled("graph", "parts")(_index(a), _index(b), part)
    return many, part


def merged(beside, area, least, label):
    out = np.array(label, np.int64)
    native.compiled("graph", "merged")(beside.first, beside.to, np.ascontiguousarray(area, np.float64), least, out)
    return out

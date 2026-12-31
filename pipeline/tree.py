import numpy as np

from . import native

LEAF = 8


def _rows(points):
    points = np.ascontiguousarray(points, np.float64)
    if points.ndim == 2 and points.shape[1] == 2:
        points = np.ascontiguousarray(np.column_stack([points, np.zeros(len(points))]))
    if not np.isfinite(points).all():
        raise ValueError("points must be finite")
    return points


def _leaves(count):
    leaves = 1
    while (count + leaves - 1) // leaves > LEAF:
        leaves *= 2
    return leaves


class Tree:
    def __init__(self, points):
        points = _rows(points).reshape(-1, 3)
        self.n, leaves = len(points), _leaves(len(points))
        self.held = np.empty((2 * leaves, 2, 3)), np.empty((leaves, 3, LEAF)), np.empty((leaves, LEAF), np.int64)
        native.compiled("tree", "split")(points, *self.held)

    def order(self):
        ids = self.held[2]
        return ids[ids < self.n]

    def query(self, asked, k=1, reach=np.inf):
        rows = _rows(asked)
        shape = rows.shape[:-1] + ((k,) if k > 1 else ())
        rows = rows.reshape(-1, 3)
        found, squared = np.empty(len(rows) * k, np.int64), np.empty(len(rows) * k)
        native.compiled("tree", "nearest")(*self.held, self.n, rows, k, reach, found, squared)
        return np.sqrt(squared).reshape(shape), found.reshape(shape)

    def sampled(self, asked, reach=np.inf):
        rows = _rows(asked)
        values = rows.reshape(-1, 3)
        at, squared = np.empty_like(values), np.empty(len(values))
        native.compiled("tree", "sampled")(*self.held, self.n, values, reach, at, squared)
        return np.sqrt(squared).reshape(rows.shape[:-1]), at.reshape(rows.shape)

    def within(self, asked, reach, later=False):
        asked = _rows(asked).reshape(-1, 3)
        first, found = np.empty(len(asked) + 1, np.int64), np.empty(8 * len(asked), np.int64)
        within = native.compiled("tree", "within")
        while (many := within(*self.held, self.n, asked, reach, later, first, found)) > len(found):
            found = np.empty(many, np.int64)
        return first, found[:many]


class Surface:
    def __init__(self, V, F):
        self.V, self.F = _rows(V), np.ascontiguousarray(F, np.int64)
        leaves = _leaves(len(self.F))
        self.ids, self.boxes = np.empty((leaves, LEAF), np.int64), np.empty((2 * leaves, 2, 3))
        self.lanes = np.empty((leaves, 3, 3, LEAF))
        native.compiled("tree", "enclose")(self.V, self.F, self.ids, self.boxes, self.lanes)

    def nearest(self, asked):
        asked = _rows(asked).reshape(-1, 3)
        place, face = np.empty((len(asked), 3)), np.empty(len(asked), np.int64)
        distance, height = np.empty(len(asked)), np.empty(len(asked))
        closest = native.compiled("tree", "closest")
        closest(self.boxes, self.lanes, self.ids, len(self.F), asked, place, face, distance, height)
        return place, face, distance, height

    def struck(self, starts, ways, reach):
        starts, ways = _rows(starts), _rows(ways)
        along = np.empty(len(starts))
        native.compiled("tree", "struck")(self.boxes, self.lanes, starts, ways, reach, along)
        return along

    def normals(self, face):
        a, b, c = np.moveaxis(self.V[self.F[face]], -2, 0)
        return np.cross(b - a, c - a)

    def struck_which(self, starts, ways, reach):
        starts, ways = _rows(starts), _rows(ways)
        along, face = np.empty(len(starts)), np.empty(len(starts), np.int64)
        struck = native.compiled("tree", "struck_which")
        struck(self.boxes, self.lanes, self.ids, starts, ways, reach, along, face)
        return along, face


def pairs(points, reach):
    first, second = Tree(points).within(points, reach, later=True)
    return np.column_stack([np.repeat(np.arange(len(first) - 1), np.diff(first)), second])

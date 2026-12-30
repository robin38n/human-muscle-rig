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


class Tree:
    def __init__(self, points):
        points = _rows(points).reshape(-1, 3)
        self.n, leaves = len(points), 1
        while (self.n + leaves - 1) // leaves > LEAF:
            leaves *= 2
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

    def within(self, asked, reach, later=False):
        asked = _rows(asked).reshape(-1, 3)
        first, found = np.empty(len(asked) + 1, np.int64), np.empty(8 * len(asked), np.int64)
        within = native.compiled("tree", "within")
        while (many := within(*self.held, self.n, asked, reach, later, first, found)) > len(found):
            found = np.empty(many, np.int64)
        return first, found[:many]


class Surface:
    def __init__(self, V, F):
        corners = np.ascontiguousarray(np.asarray(V, np.float64)[F])
        _, _, ids = Tree(corners.mean(axis=1)).held
        self.boxes, self.lanes = np.empty((2 * len(ids), 2, 3)), np.empty((len(ids), 3, 3, LEAF))
        native.compiled("tree", "enclose")(ids, corners, self.boxes, self.lanes)

    def struck(self, starts, ways, reach):
        starts, ways = _rows(starts), _rows(ways)
        along = np.empty(len(starts))
        native.compiled("tree", "struck")(self.boxes, self.lanes, starts, ways, reach, along)
        return along


def pairs(points, reach):
    first, second = Tree(points).within(points, reach, later=True)
    return np.column_stack([np.repeat(np.arange(len(first) - 1), np.diff(first)), second])

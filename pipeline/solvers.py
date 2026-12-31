import numpy as np

from . import native, parallel

AT_ONCE = 2000


def _in_space(points):
    points = np.asarray(points, np.float64)
    out = np.zeros((len(points), 3))
    out[:, : points.shape[1]] = points
    return out


class Radial:
    def __init__(self, centres, values, thin=False, smoothing=0.0):
        centres, values = np.asarray(centres, np.float64), np.ascontiguousarray(values, np.float64)
        self.axes, self.thin, self.one = centres.shape[1], thin, values.ndim == 1
        self.centres, low, high = _in_space(centres), centres.min(axis=0), centres.max(axis=0)
        self.shift, self.scale = np.zeros(3), np.ones(3)
        self.shift[: self.axes] = (high + low) / 2
        self.scale[: self.axes] = np.where(high > low, (high - low) / 2, 1.0)
        values = values.reshape(len(centres), -1)
        self.weights = np.empty((values.shape[1], len(centres) + self.axes + 1))
        fit = native.compiled("radial", "fitted")
        if not fit(self.centres, self.axes, values, self.shift, self.scale, smoothing, thin, self.weights):
            raise np.linalg.LinAlgError("the centres do not settle a radial basis function")

    def __call__(self, points):
        points = _in_space(points)
        out = np.empty((len(points), len(self.weights)))
        evaluate = native.compiled("radial", "evaluated")

        def some(part):
            given = self.centres, self.axes, self.weights, self.shift, self.scale, self.thin
            evaluate(*given, points[part], out[part])

        parallel.tmap(some, parallel.runs(len(points), AT_ONCE))
        return out[:, 0] if self.one else out


class Factored:
    def __init__(self, matrix):
        n = matrix.shape[0]
        if n != matrix.shape[1]:
            raise ValueError("the matrix must be square")
        self.order, place, self.first = (np.empty(n, np.int64) for _ in range(3))
        rows = np.ascontiguousarray(matrix.row(), np.int64)
        native.compiled("envelope", "layout")(rows, matrix.to, self.order, place, self.first)
        self.begin = np.empty(n + 1, np.int64)
        self.packed = np.empty(n * (n + 1) // 2 - int(self.first.sum()))
        factor = native.compiled("envelope", "factor")
        if not factor(rows, matrix.to, matrix.value, place, self.first, self.begin, self.packed):
            raise np.linalg.LinAlgError("the matrix is not positive definite")

    def solve(self, right):
        right = np.ascontiguousarray(right, np.float64)
        if len(right) != len(self.order):
            raise ValueError("one right hand side per row is needed")
        out = np.empty_like(right)
        if right.size:
            native.compiled("envelope", "substitute")(
                self.order, self.first, self.begin, self.packed, right, right[0].size, out
            )
        return out


def sparse_solved(rows, columns, values, right):
    right = np.ascontiguousarray(right, np.float64)
    out = np.empty_like(right)
    if not out.size:
        return out
    rows, columns = (np.ascontiguousarray(a, np.int64).ravel() for a in (rows, columns))
    values = np.ascontiguousarray(values, np.float64).ravel()
    wide = right[0].size
    if not native.compiled("envelope", "solved")(rows, columns, values, right, wide, out):
        raise np.linalg.LinAlgError("the matrix is not positive definite")
    return out


def normal_solved(rows, weight, diagonal, right):
    right = np.ascontiguousarray(right, np.float64)
    out = np.empty_like(right)
    if not out.size:
        return out
    weight, diagonal = (np.ascontiguousarray(a, np.float64) for a in (weight, diagonal))
    first, to = (np.ascontiguousarray(a, np.int64) for a in (rows.first, rows.to))
    value = np.ascontiguousarray(rows.value, np.float64)
    if (len(diagonal), len(weight)) != (len(right), rows.shape[0]) or rows.shape[1] != len(right):
        raise ValueError(f"rows {rows.shape} do not go with {len(diagonal)} unknowns")
    solve = native.compiled("envelope", "normal")
    if not solve(first, to, value, weight, diagonal, right, right[0].size, out):
        raise np.linalg.LinAlgError("the matrix is not positive definite")
    return out


def principal_ways(points):
    points = np.asarray(points, np.float64)
    ways = np.empty((3, 3))
    native.compiled("fits", "principal")(np.ascontiguousarray((points - points.mean(axis=0)).T), ways)
    return ways


def symmetric_ways(matrices):
    matrices = np.ascontiguousarray(matrices, np.float64)
    values, ways = np.empty((len(matrices), 3)), np.empty((len(matrices), 3, 3))
    native.compiled("fits", "ways_of_symmetric")(matrices, values, ways)
    return values, ways


def least_squares(matrix, right):
    matrix = np.asarray(matrix, np.float64)
    out = np.empty(matrix.shape[1])
    cut = np.finfo(float).eps * max(matrix.shape)
    columns, right = np.ascontiguousarray(matrix.T), np.ascontiguousarray(right, np.float64)
    native.compiled("fits", "least")(columns, right, cut, out)
    return out


def circle_axis(points, section, count, first, scale):
    points, section = np.ascontiguousarray(points, np.float64), np.ascontiguousarray(section, np.int64)
    if points.shape != (section.size, 2) or not np.all((0 <= section) & (section < count)) or scale <= 0:
        raise ValueError("invalid sections for the joint axis")
    centre, radius = np.zeros(2), np.full(count, first, np.float64)
    fit = native.compiled("fits", "circle_axis")
    if not fit(points, section, scale, centre, radius):
        raise ValueError("could not fit the joint axis")
    return centre


def turn_between(from_by_to):
    out = np.empty((3, 3))
    native.compiled("fits", "turned")(np.ascontiguousarray(from_by_to, np.float64), out)
    return out


def columns_between(planes, x, y, upright):
    planes, x, y = (np.ascontiguousarray(a, np.float64) for a in (planes, x, y))
    low, high = np.empty((len(x), len(y))), np.empty((len(x), len(y)))
    native.compiled("hull", "columns_between")(planes, x, y, upright, low, high)
    return low, high


def hull_planes(points):
    points = np.ascontiguousarray(points, np.float64)
    out = np.empty((2 * len(points), 4))
    count = native.compiled("hull", "planes")(points, out) if len(points) > 3 else 0
    if not count:
        raise ValueError("the points do not span a volume")
    return out[:count].copy()

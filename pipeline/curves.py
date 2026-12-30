import numpy as np

from . import native, parallel

AT_ONCE = 100_000


class Curve:
    def __init__(self, knots, values, slopes, periodic=False):
        self.knots, self.values, self.slopes, self.periodic = knots, values, slopes, periodic

    def __call__(self, at):
        at = np.ascontiguousarray(at, np.float64)
        flat, wide = at.ravel(), self.values.shape[1:]
        out = np.empty((at.size, self.values[0].size))
        read = native.compiled("curves", "cubic")

        def some(part):
            read(self.knots, self.values, self.slopes, self.periodic, flat[part], out[part])

        parallel.tmap(some, parallel.runs(at.size, AT_ONCE))
        return out.reshape(*at.shape, *wide)


def _through(knots, values):
    knots, values = (np.ascontiguousarray(a, np.float64) for a in (knots, values))
    if len(knots) < 2 or len(values) != len(knots) or not (np.diff(knots) > 0).all():
        raise ValueError("a curve takes a value at each of two or more knots that rise")
    return knots, values


def monotone(knots, values):
    knots, values = _through(knots, values)
    slopes = np.empty_like(values)
    native.compiled("curves", "monotone")(knots, values, slopes)
    return Curve(knots, values, slopes)


def spline(knots, values, periodic=False):
    knots, values = _through(knots, values)
    if periodic and not np.array_equal(values[0], values[-1]):
        raise ValueError("a periodic curve ends on the value it begins with")
    slopes = np.empty_like(values)
    native.compiled("curves", "spline")(knots, values, values[0].size, periodic, slopes)
    return Curve(knots, values, slopes, periodic)

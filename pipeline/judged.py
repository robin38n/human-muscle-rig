import weakref
from functools import cache

import numpy as np

from . import native, parallel, rays

CARRIERS = 4
TOGETHER = 16


def _of(array, kind):
    return np.ascontiguousarray(array, kind)


def _four(array, kind):
    out = np.zeros((len(array), CARRIERS), kind)
    out[:, : array.shape[1]] = array
    return out


def _rest(surface):
    return _of(surface.V, np.float64), _four(surface.joints, np.int64), _four(surface.weights, np.float64)


@cache
def _looks(step):
    viewed = [tuple(d) for d in rays.DIRECTIONS[rays.VIEWED].tolist()]
    opposite = {d: tuple(-x for x in d) for d in viewed}
    once = [d for k, d in enumerate(viewed) if opposite[d] not in viewed[:k]]
    ways = np.array([(1.0, -1.0 if opposite[d] in viewed else 0.0) for d in once])
    return np.array([rays.across(d, step) for d in once]), ways


class _Held:
    def __init__(self, made, freed, *given):
        self._as_parameter_ = native.compiled("judged", made)(*given)
        weakref.finalize(self, native.compiled("judged", freed), self._as_parameter_)

    def _each(self, function, stack, out, *given, by_frame=()):
        judge, stack = native.compiled("judged", function), _of(stack, np.float64)

        def work(part):
            judge(*given, *(each[part] for each in by_frame), stack[part], out[part])

        parallel.tmap(work, parallel.runs(len(stack), max(-(-len(stack) // parallel.cores()), TOGETHER)))
        return out


class Figure(_Held):
    def __init__(self, surface):
        self.surface = surface
        faces = _of(surface.faces, np.int64)
        super().__init__("figure", "dismissed", *_rest(surface), _of(surface.cell, np.int64), faces)

    def seen_through(self, stack):
        (looks, ways), (fine, _) = _looks(rays.STEP), _looks(rays.FINE_STEP)
        return self._each("seen", stack, np.empty((len(stack), 2), np.int64), self, looks, fine, ways, rays.DOUBT)


class Folds(_Held):
    def __init__(self, figure, faces, counted, stretch):
        self.figure, self.faces, surface = figure, len(faces), figure.surface
        self.cells = int(surface.cell.max()) + 1
        given = *_rest(surface), _of(surface.cell, np.int64), _of(faces, np.int64), counted, stretch
        super().__init__("folds", "unfolded", figure, *given)

    def shares(self, stack):
        return self._each("folded", stack, np.empty((len(stack), 6)), self.figure, self)

    def flagged(self, matrices):
        distorted, flipped = np.zeros((2, self.faces), bool)
        volumes = np.empty(self.cells)
        native.compiled("judged", "flagged")(self.figure, self, _of(matrices, np.float64), distorted, flipped, volumes)
        return distorted, flipped, volumes


class Limbs(_Held):
    def __init__(self, figure, trunk, points, part, depth, low, corner, spacing, reach, turned):
        self.figure, self.points = figure, len(points)
        given = _of(trunk, np.int64), _of(points, np.int64), _of(part, np.uint8), _of(depth, np.float64), depth.shape
        super().__init__(
            "limbs", "unlimbed", figure, *_rest(figure.surface), *given, low, corner, spacing, reach, turned
        )

    def deepest(self, stack):
        return self._each("deepest", stack, np.empty((len(stack), 6)), self.figure, self)

    def depths(self, stack):
        return self._each("sunk", stack, np.zeros((len(stack), self.points)), self.figure, self)


class Sheets(_Held):
    def __init__(self, figure, trunk, position, through, step):
        self.figure, self.trunk, self.names = figure, trunk, []
        super().__init__("sheets", "unlaid", trunk, position, *_looks(step), through)

    def add(self, name, own, inner, home, away, under, faces, below):
        self.names.append(name)
        surface = self.figure.surface
        points = (_of(some, np.int64) for some in (own, inner, home))
        faces = (_of(some, np.int64).reshape(-1, 3) for some in (faces, below))
        given = (
            *_rest(surface),
            _of(surface.cell, np.int64),
            *points,
            _of(away, np.float64),
            _of(under, np.int64),
            *faces,
        )
        native.compiled("judged", "sheet")(self.figure, self, *given)

    def shares(self, stack, off):
        out = np.empty((len(stack), 2 * len(self.names)))
        self._each("lying", stack, out, self.figure, self, by_frame=(_of(off, np.float64),))
        return out.reshape(-1, len(self.names), 2)

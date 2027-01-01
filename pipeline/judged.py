import weakref
from functools import cache

import numpy as np

from . import forms, native, parallel, rays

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
def _looks(step, azimuths=()):
    if azimuths:
        views = [rays.looking({"azimuth": azimuth, "elevation": 0}) for azimuth in azimuths]
        return np.array([rays.across(view, step) for view in views]), np.array([(1.0, 0.0)] * len(views))
    viewed = [tuple(d) for d in rays.DIRECTIONS[rays.VIEWED].tolist()]
    opposite = {d: tuple(-x for x in d) for d in viewed}
    once = [d for k, d in enumerate(viewed) if opposite[d] not in viewed[:k]]
    ways = np.array([(1.0, -1.0 if opposite[d] in viewed else 0.0) for d in once])
    return np.array([rays.across(d, step) for d in once]), ways


def alike(poses, rotations, degrees):
    poses, rotations = _of(poses, np.float64).reshape(-1, *rotations.shape[1:]), _of(rotations, np.float64)
    out, least = np.empty(len(rotations), np.int64), np.cos(np.radians(degrees) / 2)
    native.compiled("judged", "alike")(poses, rotations, rotations.shape[1], least, out)
    return np.concatenate([poses, rotations])[out]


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
        super().__init__(
            "figure", "dismissed", *_rest(surface), _of(surface.cell, np.int64), faces, forms.driven(surface.shaped)
        )

    def positions(self, stack):
        points = np.empty((len(stack), len(self.surface.V), 3))
        if points.size:
            native.compiled("judged", "positions")(self, _of(stack, np.float64), points)
        return points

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


class Touching(_Held):
    def __init__(self, figure, pairs, limits):
        self.figure, self.pairs, faces = figure, len(pairs), _of(figure.surface.faces, np.int64)
        super().__init__("touching", "untouched", figure, *_rest(figure.surface), faces, _of(pairs, np.int64), limits)

    def shares(self, stack):
        return self._each("crossed", stack, np.empty(len(stack)), self.figure, self)

    def crossing(self, matrices):
        out = np.zeros(self.pairs, bool)
        native.compiled("judged", "crossing")(self.figure, self, _of(matrices, np.float64), out)
        return out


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
    def __init__(self, figure, trunk, position, through, step, azimuths=()):
        self.figure, self.trunk, self.names = figure, trunk, []
        super().__init__("sheets", "unlaid", trunk, position, *_looks(step, azimuths), through)

    def add(self, name, own, inner, home, away, under, faces, below, hides=()):
        self.names.append(name)
        surface = self.figure.surface
        points = (_of(some, np.int64) for some in (own, inner, home))
        faces = (_of(some, np.int64).reshape(-1, 3) for some in (faces, below, hides))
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
        out = np.empty((len(stack), 3 * len(self.names)))
        self._each("lying", stack, out, self.figure, self, by_frame=(_of(off, np.float64),))
        return out.reshape(len(stack), len(self.names), 3)


class Region(_Held):
    def __init__(self, figure, own):
        super().__init__("region", "unheld", figure, own)


class Regions:
    def __init__(self, m, figure):
        self.m, self.skeleton, self.figure, self.kept = m, m.skeleton, figure, {}

    def bound(self, joints, figure=None):
        figure = figure or self.figure
        return self.region((figure, joints), lambda: figure.surface.bound(joints), figure)

    def resting(self, anchor):
        layers = self.m.layers.values()
        return self.region(anchor, lambda: np.concatenate([anchor.skin(self.skeleton, layer) for layer in layers]))

    def region(self, key, own, figure=None):
        if key not in self.kept:
            own = own()
            self.kept[key] = Region(figure or self.figure, own), bool(own.any())
        return self.kept[key]


def handles(regions):
    return np.array([region._as_parameter_ for region in regions], np.int64)


def pressed(figure, regions, stack, table, shapes, soft, gaps, rests, ways):
    asked = (_of(rows, np.int64).reshape(-1, 2) for rows in (shapes, soft, gaps, rests))
    deep, away, low = np.empty((len(shapes), 2)), np.empty(len(gaps)), np.empty((len(rests), 3))
    given = figure, handles(regions), _of(table, np.float64), *asked, _of(ways, np.float64).reshape(-1, 3)
    native.compiled("judged", "pressed")(*given, _of(stack, np.float64), stack.shape[1], deep, away, low)
    return deep, away, low


def threaded(closed, stack, frames, lines, end):
    deep, stack = np.empty(len(lines)), _of(stack, np.float64)
    given = _of(frames, np.int64), _of(lines, np.float64).reshape(-1, 2, 3), end
    native.compiled("judged", "threaded")(closed, stack, stack.shape[1], *given, deep)
    return deep


def cored(closed, regions, stack, sets, cores, soft):
    lines = [(own, points, radius) for own, lines in enumerate(sets) for points, radius in lines]
    ends = np.cumsum([0, *(len(points) for _, points, _ in lines)])
    rows = np.array([(own, *at) for (own, _, _), at in zip(lines, zip(ends, ends[1:]))], np.int64).reshape(-1, 3)
    points = np.concatenate([np.zeros((0, 3)), *(points for _, points, _ in lines)])
    asked = (_of(rows, np.int64).reshape(-1, 2) for rows in (cores, soft))
    given = closed, handles(regions), points, rows, np.array([radius for *_, radius in lines], float), *asked
    deep = np.empty((len(cores), 4))
    native.compiled("judged", "cored")(*given, _of(stack, np.float64), stack.shape[1], deep)
    return deep[:, ::2], deep[:, 1::2].astype(np.int64)

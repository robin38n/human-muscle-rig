from dataclasses import replace

import numpy as np
import warp as wp

from . import device
from .contact import FACE, FORMS, Arms, four, leg, nearest
from .elements import ENERGY, Matrix, Nine, Vector, f, part, positive, slot

AT_REST = 1e-12
COMES = 0.001
Flat = wp.types.matrix((2, 2), f)


@wp.func
def handed(pairs: wp.array2d(dtype=wp.int32), t: int, i: int, force: Vector, pushed: wp.array(dtype=Vector)):
    wp.atomic_add(pushed, pairs[t, i], force)


@wp.func
def emptied(curve: wp.array2d(dtype=Matrix), t: int):
    for k in range(10):
        curve[t, k] = Matrix()


@wp.func
def bounded(m: Nine, scale: f, t: int, curve: wp.array2d(dtype=Matrix)):
    for i in range(3):
        for j in range(i + 1):
            curve[t, slot(i, j)] = scale * part(m, i, j)


@wp.func
def crossed(a: Vector, b: Vector, m: Matrix):
    out = Nine()
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for n in range(3):
                    out[3 * i + k, 3 * j + n] = a[i] * b[j] * m[k, n]
    return out


@wp.func
def planar(pairs: wp.array2d(dtype=wp.int32), x: wp.array(dtype=Vector), t: int, inverse: Flat, k: int):
    base = x[pairs[t, 0]]
    return (x[pairs[t, 1]] - base) * inverse[0, k] + (x[pairs[t, 2]] - base) * inverse[1, k]


@device.shared
def taut(
    begin: int,
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    inverse: wp.array(dtype=Flat),
    scale: wp.array(dtype=f),
    told: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
    curve: wp.array2d(dtype=Matrix),
):
    t, half, one, two = begin + wp.tid(), f(0.5), f(1.0), f(2.0)
    a, b = planar(pairs, x, t, inverse[t], 0), planar(pairs, x, t, inverse[t], 1)
    p, q, r = wp.length_sq(a) - one, wp.length_sq(b) - one, wp.dot(a, b)
    d = half * (p - q)
    size = wp.sqrt(d * d + r * r)
    top, bottom = half * (p + q) + size, wp.max(half * (p + q) - size, f(0.0))
    if curve.shape[0] > 0:
        emptied(curve, t)
    if top <= f(0.0):
        return
    u, w = one, f(0.0)
    if size != f(0.0):
        high = wp.sqrt(half + half * wp.abs(d) / size)
        low = r / (two * size * high)
        u, w = wp.where(d >= f(0.0), high, low), wp.where(d >= f(0.0), low, high)
    y, across = u * a + w * b, u * b - w * a
    g, h = u * inverse[t][0, 0] + w * inverse[t][0, 1], u * inverse[t][1, 0] + w * inverse[t][1, 1]
    z = Vector(-g - h, g, h)
    g, h = u * inverse[t][0, 1] - w * inverse[t][0, 0], u * inverse[t][1, 1] - w * inverse[t][1, 0]
    aside = Vector(-g - h, g, h)
    m = half * scale[t]
    if curve.shape[0] == 0:
        wp.atomic_add(told, ENERGY, m / f(4.0) * (top * top + bottom * bottom))
        for i in range(3):
            handed(pairs, t, i, m * (top * z[i] * y + bottom * aside[i] * across), pushed)
        return
    one_by, same = wp.identity(n=3, dtype=f), wp.outer(y, across)
    k = crossed(z, z, top * one_by + two * wp.outer(y, y))
    k += crossed(aside, aside, bottom * one_by)
    turn = one
    if bottom == f(0.0):
        turn = top / (two * size)
    else:
        k += two * crossed(aside, aside, wp.outer(across, across))
    k += turn * (crossed(z, z, wp.outer(across, across)) + crossed(aside, aside, wp.outer(y, y)))
    k += turn * (crossed(z, aside, wp.transpose(same)) + crossed(aside, z, same))
    bounded(k, m, t, curve)


@wp.func
def spanned(a: Arms, c: Matrix, t: int, curve: wp.array2d(dtype=Matrix)):
    for i in range(4):
        for j in range(i + 1):
            curve[t, slot(i, j)] = a[i] * a[j] * c


@device.shared
def folds(
    begin: int,
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    shares: wp.array(dtype=Arms),
    least: wp.array(dtype=f),
    firm: wp.array(dtype=f),
    told: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
    curve: wp.array2d(dtype=Matrix),
):
    t, none = begin + wp.tid(), f(0.0)
    at, a = four(pairs, x, t), shares[t]
    way = a[0] * at[0] + a[1] * at[1] + a[2] * at[2] + a[3] * at[3]
    long = wp.max(wp.length(way), f(1e-300))
    over = long - least[t]
    if curve.shape[0] > 0:
        emptied(curve, t)
    if over <= none:
        return
    way /= long
    if curve.shape[0] > 0:
        along = wp.outer(way, way)
        spanned(a, firm[t] * (over / long * (wp.identity(n=3, dtype=f) - along) + along), t, curve)
        return
    wp.atomic_add(told, ENERGY, f(0.5) * firm[t] * over * over)
    for i in range(4):
        handed(pairs, t, i, a[i] * firm[t] * over * way, pushed)


@device.shared
def opens(
    begin: int,
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    shares: wp.array(dtype=Arms),
    ways: wp.array(dtype=Vector),
    levels: wp.array(dtype=f),
    firm: wp.array(dtype=f),
    told: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
    curve: wp.array2d(dtype=Matrix),
):
    t = begin + wp.tid()
    at, a = four(pairs, x, t), shares[t]
    short = levels[t] - wp.dot(a[0] * at[0] + a[1] * at[1] + a[2] * at[2], ways[t])
    if curve.shape[0] > 0:
        emptied(curve, t)
    if short <= f(0.0):
        return
    if curve.shape[0] > 0:
        spanned(a, firm[t] * wp.outer(ways[t], ways[t]), t, curve)
        return
    wp.atomic_add(told, ENERGY, f(0.5) * firm[t] * short * short)
    for i in range(4):
        handed(pairs, t, i, -a[i] * firm[t] * short * ways[t], pushed)


@device.shared
def pulls(
    begin: int,
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    faces: wp.array2d(dtype=Vector),
    size: wp.array(dtype=f),
    least: wp.array(dtype=f),
    told: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
    curve: wp.array2d(dtype=Matrix),
):
    t, none, one, comes = begin + wp.tid(), f(0.0), f(1.0), f(COMES)
    at = wp.matrix_from_rows(x[pairs[t, 0]], faces[t, 0], faces[t, 1], faces[t, 2])
    near = nearest(FACE, at)
    d = wp.sqrt(near.square)
    off = d - least[t]
    if curve.shape[0] > 0:
        emptied(curve, t)
    if off <= f(AT_REST):
        return
    w, flat, trace, scale = leg(at, near.way, 2), Vector(), one, none
    if FORMS[near.way] == 1:
        flat = leg(at, near.way, 0)
        scale = -one / wp.length_sq(flat)
        w += scale * wp.dot(flat, w) * flat
    elif FORMS[near.way] == 2:
        flat = wp.cross(leg(at, near.way, 0), leg(at, near.way, 1))
        trace, scale = none, one / wp.length_sq(flat)
        w = scale * wp.dot(w, flat) * flat
    slope, rises = size[t] * wp.min(off / comes, one) / d, wp.where(off < comes, one / comes, none)
    if curve.shape[0] > 0:
        radial = (size[t] * rises - slope) / near.square
        block = radial * wp.outer(w, w) + slope * (trace * wp.identity(n=3, dtype=f) + scale * wp.outer(flat, flat))
        curve[t, 0] = block
        return
    wp.atomic_add(told, ENERGY, size[t] * wp.where(off < comes, off * off / (f(2.0) * comes), off - comes / f(2.0)))
    handed(pairs, t, 0, slope * w, pushed)


@device.shared
def bonds(
    begin: int,
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    firm: wp.array(dtype=f),
    told: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
    curve: wp.array2d(dtype=Matrix),
):
    t = begin + wp.tid()
    if curve.shape[0] > 0:
        emptied(curve, t)
        curve[t, slot(0, 0)] = firm[t] * wp.identity(n=3, dtype=f)
        curve[t, slot(1, 0)] = -firm[t] * wp.identity(n=3, dtype=f)
        curve[t, slot(1, 1)] = firm[t] * wp.identity(n=3, dtype=f)
        return
    off = x[pairs[t, 0]] - x[pairs[t, 1]]
    wp.atomic_add(told, ENERGY, f(0.5) * firm[t] * wp.length_sq(off))
    handed(pairs, t, 0, firm[t] * off, pushed)
    handed(pairs, t, 1, -firm[t] * off, pushed)


@device.shared
def stretch(
    begin: int,
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    inverse: wp.array(dtype=Flat),
    scale: wp.array(dtype=f),
    told: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
    sharp: wp.array2d(dtype=Matrix),
    soft: wp.array2d(dtype=Matrix),
):
    t, one, two = begin + wp.tid(), f(1.0), f(2.0)
    a, b = planar(pairs, x, t, inverse[t], 0), planar(pairs, x, t, inverse[t], 1)
    c00, c01, c11 = wp.length_sq(a), wp.dot(a, b), wp.length_sq(b)
    det = c00 * c11 - c01 * c01
    if sharp.shape[0] == 0 and not det > f(0.0):
        wp.atomic_add(told, ENERGY, f(wp.inf))
        return
    u, v = (c11 * a - c01 * b) / det, (c00 * b - c01 * a) / det
    grow = inverse[t]
    p, q = (
        Vector(-grow[0, 0] - grow[1, 0], grow[0, 0], grow[1, 0]),
        Vector(-grow[0, 1] - grow[1, 1], grow[0, 1], grow[1, 1]),
    )
    if sharp.shape[0] == 0:
        wp.atomic_add(told, ENERGY, f(0.5) * scale[t] * (c00 + c11 + one / det - f(3.0)))
        for i in range(3):
            handed(pairs, t, i, scale[t] * (p[i] * (a - u / det) + q[i] * (b - v / det)), pushed)
        return
    eye, plane = wp.identity(n=3, dtype=f), wp.outer(u, a) + wp.outer(v, b)
    tangent, corner = Nine(), Matrix(p[0], p[1], p[2], q[0], q[1], q[2], f(0.0), f(0.0), f(0.0))
    back = Matrix(c11 / det, -c01 / det, f(0.0), -c01 / det, c00 / det, f(0.0), f(0.0), f(0.0), f(0.0))
    sides = wp.matrix_from_rows(u, v, Vector())
    for j in range(2):
        for m in range(2):
            block = wp.where(j == m, one, f(0.0)) * eye - back[j, m] / det * (eye - plane)
            block += (wp.outer(sides[m], sides[j]) + two * wp.outer(sides[j], sides[m])) / det
            for i in range(3):
                for k in range(3):
                    tangent[3 * j + i, 3 * m + k] = block[i, k]
    emptied(sharp, t)
    emptied(soft, t)
    for turn in range(2):
        if turn == 1:
            tangent = positive(tangent)
        bent = Nine()
        for j in range(2):
            for m in range(2):
                bent += crossed(corner[j], corner[m], part(tangent, j, m))
        if turn == 0:
            bounded(bent, scale[t], t, sharp)
        else:
            bounded(bent, scale[t], t, soft)


@device.shared
def bend(
    begin: int,
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    rest: wp.array(dtype=f),
    firm: wp.array(dtype=f),
    told: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
    curve: wp.array2d(dtype=Matrix),
):
    t, whole, two = begin + wp.tid(), f(2.0 * wp.pi), f(2.0)
    at = four(pairs, x, t)
    e = at[1] - at[0]
    a, b, long = wp.cross(e, at[2] - at[0]), wp.cross(at[3] - at[0], e), wp.length(e)
    angle = wp.atan2(wp.dot(wp.cross(a, b), e) / long, wp.dot(a, b))
    a, b = a / wp.length_sq(a), b / wp.length_sq(b)
    slopes = -wp.matrix_from_rows(
        (wp.dot(at[2] - at[1], e) * a + wp.dot(at[3] - at[1], e) * b) / long,
        -(wp.dot(at[2] - at[0], e) * a + wp.dot(at[3] - at[0], e) * b) / long,
        long * a,
        long * b,
    )
    off = angle - rest[t]
    off -= whole * wp.floor((off + f(wp.pi)) / whole)
    if curve.shape[0] == 0:
        wp.atomic_add(told, ENERGY, firm[t] * off * off)
        for i in range(4):
            handed(pairs, t, i, two * firm[t] * off * slopes[i], pushed)
        return
    for i in range(4):
        for j in range(i + 1):
            curve[t, slot(i, j)] = two * firm[t] * wp.outer(slopes[i], slopes[j])


class Layer(device.Sent):
    kernel, kinds, curves = None, {}, 1

    @classmethod
    def joined(cls, parts):
        return cls(*(np.concatenate([getattr(one, name) for one in parts]) for name in ("pairs", *cls.kinds)))

    def _given(self, x):
        own = [self.sent(name, getattr(self, name), kind) for name, kind in self.kinds.items()]
        return self.kernel, len(self.pairs), self.sent("pairs", self.pairs, wp.int32), x, *own

    def press(self, x, told, pushed):
        device.run(*self._given(x), told, pushed, *[device.zeros((0, 0), Matrix)] * self.curves, whole=True)

    def bend(self, x):
        curves = [device.empty((len(self.pairs), 10), Matrix) for _ in range(self.curves)]
        device.run(*self._given(x), device.zeros(0, f), device.zeros(0, Vector), *curves)
        return self.sent("pairs", self.pairs, wp.int32), curves[0], curves[-1]

    def part(self, goes, number):
        own = goes[self.pairs].any(1)
        its = {name: getattr(self, name)[own] for name in self.kinds}
        return replace(self, pairs=np.ascontiguousarray(number[self.pairs[own]]), **its) if own.any() else None

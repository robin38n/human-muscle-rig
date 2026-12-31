import warp as wp

from . import device
from .contact import FACE, FORMS, Twelve, four, leg, nearest
from .elements import Matrix, Nine, Vector, f, positive

COMES = 0.001
Flat = wp.types.matrix((2, 2), f)
Points, Forces, Arms = wp.array2d(dtype=wp.int32), wp.array(dtype=Vector), wp.types.vector(4, f)


@wp.func
def handed(pairs: wp.array2d(dtype=wp.int32), t: int, i: int, force: Vector, pushed: wp.array(dtype=Vector)):
    wp.atomic_add(pushed, pairs[t, i], force)


@wp.func
def bounded(m: Nine):
    out = Twelve()
    for i in range(9):
        for j in range(9):
            out[i, j] = m[i, j]
    return out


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


@device.kernel
def taut(
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    inverse: wp.array(dtype=Flat),
    scale: wp.array(dtype=f),
    energy: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
    curve: wp.array(dtype=Twelve),
):
    t, half, one, two = wp.tid(), f(0.5), f(1.0), f(2.0)
    a, b = planar(pairs, x, t, inverse[t], 0), planar(pairs, x, t, inverse[t], 1)
    p, q, r = wp.length_sq(a) - one, wp.length_sq(b) - one, wp.dot(a, b)
    d = half * (p - q)
    size = wp.sqrt(d * d + r * r)
    top, bottom = half * (p + q) + size, wp.max(half * (p + q) - size, f(0.0))
    if curve.shape[0] > 0:
        curve[t] = Twelve()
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
        wp.atomic_add(energy, 0, m / f(4.0) * (top * top + bottom * bottom))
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
    curve[t] = m * bounded(k)


@wp.func
def spanned(a: Arms, u: Vector, c: Matrix, factor: f):
    out = Twelve()
    for i in range(4):
        for j in range(4):
            for k in range(3):
                for n in range(3):
                    out[3 * i + k, 3 * j + n] = factor * a[i] * a[j] * c[k, n]
    return out


@device.kernel
def folds(
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    shares: wp.array(dtype=Arms),
    least: wp.array(dtype=f),
    firm: wp.array(dtype=f),
    energy: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
    curve: wp.array(dtype=Twelve),
):
    t, none = wp.tid(), f(0.0)
    at, a = four(pairs, x, t), shares[t]
    way = a[0] * at[0] + a[1] * at[1] + a[2] * at[2] + a[3] * at[3]
    long = wp.max(wp.length(way), f(1e-300))
    over = long - least[t]
    if curve.shape[0] > 0:
        curve[t] = Twelve()
    if over <= none:
        return
    way /= long
    if curve.shape[0] > 0:
        along = wp.outer(way, way)
        curve[t] = spanned(a, way, over / long * (wp.identity(n=3, dtype=f) - along) + along, firm[t])
        return
    wp.atomic_add(energy, 0, f(0.5) * firm[t] * over * over)
    for i in range(4):
        handed(pairs, t, i, a[i] * firm[t] * over * way, pushed)


@device.kernel
def opens(
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    shares: wp.array(dtype=Arms),
    ways: wp.array(dtype=Vector),
    levels: wp.array(dtype=f),
    firm: wp.array(dtype=f),
    energy: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
    curve: wp.array(dtype=Twelve),
):
    t = wp.tid()
    at, a = four(pairs, x, t), shares[t]
    short = levels[t] - wp.dot(a[0] * at[0] + a[1] * at[1] + a[2] * at[2], ways[t])
    if curve.shape[0] > 0:
        curve[t] = Twelve()
    if short <= f(0.0):
        return
    if curve.shape[0] > 0:
        curve[t] = spanned(a, ways[t], wp.outer(ways[t], ways[t]), firm[t])
        return
    wp.atomic_add(energy, 0, f(0.5) * firm[t] * short * short)
    for i in range(4):
        handed(pairs, t, i, -a[i] * firm[t] * short * ways[t], pushed)


@device.kernel
def pulls(
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    faces: wp.array2d(dtype=Vector),
    size: wp.array(dtype=f),
    least: wp.array(dtype=f),
    energy: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
    curve: wp.array(dtype=Twelve),
):
    t, none, one, comes = wp.tid(), f(0.0), f(1.0), f(COMES)
    at = wp.matrix_from_rows(x[pairs[t, 0]], faces[t, 0], faces[t, 1], faces[t, 2])
    near = nearest(FACE, at)
    d = wp.sqrt(near.square)
    off = d - least[t]
    if curve.shape[0] > 0:
        curve[t] = Twelve()
    if off <= none:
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
        out = Twelve()
        for i in range(3):
            for j in range(3):
                out[i, j] = block[i, j]
        curve[t] = out
        return
    wp.atomic_add(energy, 0, size[t] * wp.where(off < comes, off * off / (f(2.0) * comes), off - comes / f(2.0)))
    handed(pairs, t, 0, slope * w, pushed)


@device.kernel
def bonds(
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    firm: wp.array(dtype=f),
    energy: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
):
    t = wp.tid()
    off = x[pairs[t, 0]] - x[pairs[t, 1]]
    wp.atomic_add(energy, 0, f(0.5) * firm[t] * wp.length_sq(off))
    handed(pairs, t, 0, firm[t] * off, pushed)
    handed(pairs, t, 1, -firm[t] * off, pushed)


@device.kernel
def stretch(
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    inverse: wp.array(dtype=Flat),
    scale: wp.array(dtype=f),
    energy: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
    sharp: wp.array(dtype=Twelve),
    soft: wp.array(dtype=Twelve),
):
    t, one, two = wp.tid(), f(1.0), f(2.0)
    a, b = planar(pairs, x, t, inverse[t], 0), planar(pairs, x, t, inverse[t], 1)
    c00, c01, c11 = wp.length_sq(a), wp.dot(a, b), wp.length_sq(b)
    det = c00 * c11 - c01 * c01
    if sharp.shape[0] == 0 and not det > f(0.0):
        wp.atomic_add(energy, 0, f(wp.inf))
        return
    u, v = (c11 * a - c01 * b) / det, (c00 * b - c01 * a) / det
    grow = inverse[t]
    p, q = (
        Vector(-grow[0, 0] - grow[1, 0], grow[0, 0], grow[1, 0]),
        Vector(-grow[0, 1] - grow[1, 1], grow[0, 1], grow[1, 1]),
    )
    if sharp.shape[0] == 0:
        wp.atomic_add(energy, 0, f(0.5) * scale[t] * (c00 + c11 + one / det - f(3.0)))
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
    for turn in range(2):
        if turn == 1:
            tangent = positive(tangent)
        bent = Nine()
        for j in range(2):
            for m in range(2):
                block = Matrix()
                for i in range(3):
                    for n in range(3):
                        block[i, n] = tangent[3 * j + i, 3 * m + n]
                bent += crossed(corner[j], corner[m], block)
        if turn == 0:
            sharp[t] = scale[t] * bounded(bent)
        else:
            soft[t] = scale[t] * bounded(bent)


@device.kernel
def bend(
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    rest: wp.array(dtype=f),
    firm: wp.array(dtype=f),
    energy: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
    curve: wp.array(dtype=Twelve),
):
    t, whole, two = wp.tid(), f(2.0 * wp.pi), f(2.0)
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
        wp.atomic_add(energy, 0, firm[t] * off * off)
        for i in range(4):
            handed(pairs, t, i, two * firm[t] * off * slopes[i], pushed)
        return
    out = Twelve()
    for i in range(12):
        for j in range(12):
            out[i, j] = two * firm[t] * slopes[i // 3, i % 3] * slopes[j // 3, j % 3]
    curve[t] = out

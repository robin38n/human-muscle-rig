import itertools

import numpy as np
import warp as wp

from . import device, law

f, Vector, Matrix = wp.float64, wp.vec3d, wp.mat33d
Nine = wp.types.matrix((9, 9), f)
Long, Corners = wp.types.vector(9, f), wp.types.matrix((8, 3), f)
Ways, Weights = wp.types.matrix((5, 9), f), wp.types.vector(5, f)
SPARE, TOE = 0.04, 0.08
FLAT = 0.25
KEPT = 0.2
TINY = 1.2e-16
SHARP, SOFT = 1, 2
ENERGY, SQUARE, COUNT = 0, 1, 2


def _kuhn():
    tets = []
    for order in itertools.permutations(range(3)):
        at, way = np.zeros(3, int), [0]
        for axis in order:
            at[axis] = 1
            way.append(int(at @ [4, 2, 1]))
        even = np.linalg.det(np.eye(3)[list(order)]) > 0
        tets.append(way if even else [way[0], way[2], way[1], way[3]])
    return np.array(tets)


KUHN = _kuhn()
TETS = wp.types.matrix((6, 4), wp.int32)(*KUHN.ravel().tolist())


@wp.struct
class Cubes:
    corners: wp.array2d(dtype=wp.int32)
    inverse: wp.array2d(dtype=Matrix)
    volume: wp.array2d(dtype=f)
    shape: wp.array2d(dtype=Matrix)
    fibres: wp.array3d(dtype=Vector)
    strength: wp.array3d(dtype=f)
    bulk: wp.array(dtype=f)
    loose: wp.array(dtype=f)
    firm: wp.array(dtype=f)
    padding: wp.array2d(dtype=f)
    lift: wp.array(dtype=f)
    lifts: wp.array2d(dtype=f)


@wp.struct
class Strained:
    energy: f
    stress: Matrix
    cofactor: Matrix
    along: Matrix
    spread: Matrix
    turning: Matrix
    ways: Ways
    weights: Weights


@wp.struct
class Squeezed:
    total: f
    mean: f
    flat: wp.int32


@wp.func
def pull(over: f, toe: f):
    if over < toe:
        return Vector(over * over * over / (f(6.0) * toe), over * over / (f(2.0) * toe), over / toe)
    return Vector(over * over / f(2.0) - toe * over / f(2.0) + toe * toe / f(6.0), over - toe / f(2.0), f(1.0))


@wp.func
def cofactor(F: Matrix):
    return wp.matrix_from_rows(wp.cross(F[1], F[2]), wp.cross(F[2], F[0]), wp.cross(F[0], F[1]))


@wp.func
def corner(corners: wp.array2d(dtype=wp.int32), x: wp.array(dtype=Vector), c: int, i: int):
    node = corners[c, i]
    if node < 0:
        return Vector()
    return x[node]


@wp.func
def edges(corners: wp.array2d(dtype=wp.int32), x: wp.array(dtype=Vector), c: int, t: int):
    base = corner(corners, x, c, TETS[t, 0])
    return wp.matrix_from_cols(
        corner(corners, x, c, TETS[t, 1]) - base,
        corner(corners, x, c, TETS[t, 2]) - base,
        corner(corners, x, c, TETS[t, 3]) - base,
    )


@wp.func
def gradient(cubes: Cubes, x: wp.array(dtype=Vector), c: int, t: int):
    return edges(cubes.corners, x, c, t) @ cubes.inverse[c, t]


@wp.func
def way(inverse: Matrix, n: int):
    if n == 0:
        return -(inverse[0] + inverse[1] + inverse[2])
    return inverse[n - 1]


@wp.func
def squeezed(cubes: Cubes, x: wp.array(dtype=Vector), c: int):
    out = Squeezed()
    for t in range(6):
        volume = cubes.volume[c, t]
        if volume > f(0.0):
            J = wp.determinant(gradient(cubes, x, c, t))
            if not J > f(0.0):
                out.flat = 1
            out.total += volume
            out.mean += volume * J
    out.mean /= out.total
    return out


@wp.func
def flattened(m: Matrix):
    out = Long()
    for i in range(3):
        for j in range(3):
            out[3 * i + j] = m[i, j]
    return out


@wp.func
def strained(cubes: Cubes, F: Matrix, c: int, t: int, push: f):
    q = Strained()
    one, third = f(1.0), f(1.0) / f(3.0)
    C = cofactor(F)
    J = wp.dot(F[0], C[0])
    root = one / wp.cbrt(J)
    scale = root * root
    shape = cubes.shape[c, t]
    q.energy = f(0.5) * scale * wp.ddot(F @ shape, F) - f(1.5) * wp.cbrt(wp.determinant(shape))
    norm = wp.ddot(F, F)
    over = scale * norm - f(3.0)
    if over > f(0.0):
        missing = cubes.padding[c, t]
        q.energy += f(0.25) * missing * over * over
        shape += missing * over * wp.identity(n=3, dtype=f)
        q.weights[0] = f(2.0) * missing
        q.ways[0] = flattened(scale * (F - norm * third / J * C))
    drawn = F @ shape
    trace = wp.ddot(drawn, F)

    own = cubes.lifts[c, t]
    each = cubes.loose[c] * (J - one) + push + own
    q.energy += (f(0.5) * cubes.loose[c] * (J - one) + own) * (J - one)
    stiffer = cubes.loose[c]
    past = wp.abs(J - one) - f(SPARE)
    if past > f(0.0):
        held = cubes.firm[c] * pull(past, f(TOE))
        q.energy += held[0]
        each += wp.sign(J - one) * held[1]
        stiffer += held[2]
    if J < f(FLAT):
        z = J / f(FLAT)
        left, ln = one - z, wp.log(z)
        over = left / z
        q.energy -= cubes.bulk[c] * left * left * ln
        each += cubes.bulk[c] * (f(2.0) * left * ln - left * over) / f(FLAT)
        stiffer += cubes.bulk[c] * (f(4.0) * over - f(2.0) * ln + over * over) / (f(FLAT) * f(FLAT))

    q.stress = scale * drawn + (each - scale * trace * third / J) * C
    bending = each - scale * trace * third / J
    q.cofactor = C
    q.along = -f(2.0) * third * scale / J * drawn
    q.along += f(0.5) * (f(5.0) * scale * trace * third * third / (J * J) + stiffer) * C
    q.spread = scale * shape
    for k in range(2):
        stiff = cubes.strength[c, t, k]
        axis = cubes.fibres[c, t, k]
        y = F @ axis
        length = wp.length(y)
        over = root * length - one
        if stiff > f(0.0) and over > f(0.0):
            drawn_by = stiff * pull(over, wp.where(k == 0, f(law.TOE), f(law.TAUT)))
            lifted = wp.outer(y, axis)
            part = length * third / J
            slope = root * (lifted / length - part * C)
            force = drawn_by[1] * root
            q.energy += drawn_by[0]
            q.stress += drawn_by[1] * slope
            bending -= force * part
            q.along += force * (f(2.0) * part * third / J * C - third / (J * length) * lifted)
            q.spread += force / length * wp.outer(axis, axis)
            q.weights[2 * k + 1] = drawn_by[2]
            q.ways[2 * k + 1] = flattened(slope)
            q.weights[2 * k + 2] = -force / (length * length * length)
            q.ways[2 * k + 2] = flattened(lifted)
    q.turning = bending * F
    return q


@wp.func
def across(q: Strained, a: Vector, b: Vector):
    out = wp.outer(q.cofactor @ a, q.along @ b) + wp.outer(q.along @ a, q.cofactor @ b)
    out += wp.dot(a, q.spread @ b) * wp.identity(n=3, dtype=f) - wp.skew(q.turning @ wp.cross(a, b))
    for r in range(5):
        if q.weights[r] != f(0.0):
            u, v = Vector(), Vector()
            for i in range(3):
                for j in range(3):
                    u[i] += q.ways[r, 3 * i + j] * a[j]
                    v[i] += q.ways[r, 3 * i + j] * b[j]
            out += q.weights[r] * wp.outer(u, v)
    return out


@wp.func
def nine(q: Strained):
    out = Nine()
    for k in range(3):
        for m in range(3):
            a, b = Vector(), Vector()
            a[k] = f(1.0)
            b[m] = f(1.0)
            block = across(q, a, b)
            for i in range(3):
                for j in range(3):
                    out[3 * i + k, 3 * j + m] = block[i, j]
    return out


@wp.func
def between(tangent: Nine, a: Vector, b: Vector):
    out = Matrix()
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for m in range(3):
                    out[i, j] += a[k] * tangent[3 * i + k, 3 * j + m] * b[m]
    return out


@wp.func
def definite(a: Nine):
    low = Nine()
    for j in range(9):
        left = a[j, j]
        for k in range(j):
            left -= low[j, k] * low[j, k]
        if not left > f(0.0):
            return False
        over = f(1.0) / wp.sqrt(left)
        for i in range(j + 1, 9):
            rest = a[i, j]
            for k in range(j):
                rest -= low[i, k] * low[j, k]
            low[i, j] = rest * over
    return True


@wp.func
def positive(whole: Nine):
    a, ways, none, one, two = Nine(whole), wp.identity(n=9, dtype=f), f(0.0), f(1.0), f(2.0)
    for k in range(7):
        v = Long(a[k])
        for i in range(k + 1):
            v[i] = none
        size = wp.length_sq(v)
        if size - v[k + 1] * v[k + 1] == none:
            continue
        v[k + 1] += wp.where(v[k + 1] < none, -one, one) * wp.sqrt(size)
        over = two / wp.length_sq(v)
        w = over * (a @ v)
        w -= over / two * wp.dot(w, v) * v
        a -= wp.outer(v, w) + wp.outer(w, v)
        ways -= wp.outer(over * v, v @ ways)
    d, e = Long(), Long()
    for i in range(9):
        d[i] = a[i, i]
        if i < 8:
            e[i] = a[i + 1, i]
    high = wp.int32(8)
    for _ in range(200):
        while high > 0 and wp.abs(e[high - 1]) <= f(TINY) * (wp.abs(d[high - 1]) + wp.abs(d[high])):
            high -= 1
        if high <= 0:
            break
        low = wp.int32(high - 1)
        while low > 0 and wp.abs(e[low - 1]) > f(TINY) * (wp.abs(d[low - 1]) + wp.abs(d[low])):
            low -= 1
        half, last = (d[high - 1] - d[high]) / two, f(e[high - 1])
        root = wp.sqrt(half * half + last * last)
        x, z = d[low] - d[high] + last * last / (half + wp.where(half < none, -root, root)), f(e[low])
        for k in range(low, high):
            r = wp.sqrt(x * x + z * z)
            if r == none:
                break
            c, s = x / r, z / r
            if k > low:
                e[k - 1] = r
            p, q, m = f(d[k]), f(d[k + 1]), f(e[k])
            d[k] = c * c * p + two * c * s * m + s * s * q
            d[k + 1] = s * s * p - two * c * s * m + c * c * q
            e[k] = c * s * (q - p) + (c * c - s * s) * m
            if k < high - 1:
                x = f(e[k])
                z = s * e[k + 1]
                e[k + 1] = c * e[k + 1]
            u, v = Long(ways[k]), Long(ways[k + 1])
            ways[k] = c * u + s * v
            ways[k + 1] = c * v - s * u
    out = Nine(whole)
    for k in range(9):
        if d[k] < none:
            out -= wp.outer(d[k] * ways[k], ways[k])
    return out


@wp.func
def pushed(cubes: Cubes, s: Squeezed, lift: wp.array(dtype=f), c: int):
    return (cubes.bulk[c] - cubes.loose[c]) * (s.mean - f(1.0)) + lift[c]


@wp.func
def slot(i: int, j: int):
    return i * (i + 1) // 2 + j


@wp.func
def sides(s: int):
    i, j = wp.int32(0), wp.int32(s)
    while j > i:
        j -= i + 1
        i += 1
    return i, j


@wp.func
def part(m: Nine, i: int, j: int):
    out = Matrix()
    for k in range(3):
        for n in range(3):
            out[k, n] = m[3 * i + k, 3 * j + n]
    return out


@device.shared
def forces(
    begin: int,
    cubes: Cubes,
    x: wp.array(dtype=Vector),
    lift: wp.array(dtype=f),
    energy: wp.array(dtype=f),
    force: wp.array2d(dtype=Vector),
):
    c = begin + wp.tid()
    for i in range(8):
        force[c, i] = Vector()
    s = squeezed(cubes, x, c)
    if s.flat != 0:
        energy[c] = f(wp.inf)
        return
    push, grown = pushed(cubes, s, lift, c), s.mean - f(1.0)
    total = f(0.5) * s.total * (push + lift[c]) * grown
    for t in range(6):
        volume = cubes.volume[c, t]
        if volume > f(0.0):
            q = strained(cubes, gradient(cubes, x, c, t), c, t, push)
            total += volume * q.energy
            for n in range(4):
                force[c, TETS[t, n]] += volume * (q.stress @ way(cubes.inverse[c, t], n))
    energy[c] = total


@device.listing
def stiffen(
    begin: int,
    cubes: Cubes,
    x: wp.array(dtype=Vector),
    lift: wp.array(dtype=f),
    asked: int,
    sharp: wp.array2d(dtype=Matrix),
    soft: wp.array2d(dtype=Matrix),
    count: wp.array(dtype=wp.int32),
    crooked: wp.array(dtype=wp.int32),
):
    c = begin + wp.tid()
    s = squeezed(cubes, x, c)
    push, share = pushed(cubes, s, lift, c), (cubes.bulk[c] - cubes.loose[c]) / s.total
    grows = Corners()
    for p in range(36):
        if asked & SHARP:
            sharp[c, p] = Matrix()
        if asked & SOFT:
            soft[c, p] = Matrix()
    for t in range(6):
        volume = cubes.volume[c, t]
        if not volume > f(0.0):
            continue
        q = strained(cubes, gradient(cubes, x, c, t), c, t, push)
        straight = (asked & SOFT) != 0 and definite(nine(q))
        if (asked & SOFT) != 0 and not straight:
            crooked[wp.atomic_add(count, 0, 1)] = 6 * c + t
        for n in range(4):
            i, a = TETS[t, n], way(cubes.inverse[c, t], n)
            grows[i] += volume * (q.cofactor @ a)
            for m in range(4):
                j = TETS[t, m]
                if i >= j and ((asked & SHARP) != 0 or straight):
                    block = volume * across(q, a, way(cubes.inverse[c, t], m))
                    if asked & SHARP:
                        sharp[c, slot(i, j)] += block
                    if straight:
                        soft[c, slot(i, j)] += block
    for i in range(8):
        for j in range(i + 1):
            block = share * wp.outer(grows[i], grows[j])
            if asked & SHARP:
                sharp[c, slot(i, j)] += block
            if asked & SOFT:
                soft[c, slot(i, j)] += block


@device.shared
def straighten(
    begin: int,
    cubes: Cubes,
    x: wp.array(dtype=Vector),
    lift: wp.array(dtype=f),
    crooked: wp.array(dtype=wp.int32),
    soft: wp.array2d(dtype=Matrix),
):
    which = crooked[begin + wp.tid()]
    c, t = which // 6, which % 6
    push = pushed(cubes, squeezed(cubes, x, c), lift, c)
    tangent = cubes.volume[c, t] * positive(nine(strained(cubes, gradient(cubes, x, c, t), c, t, push)))
    for n in range(4):
        for m in range(4):
            i, j = TETS[t, n], TETS[t, m]
            if i >= j:
                block = between(tangent, way(cubes.inverse[c, t], n), way(cubes.inverse[c, t], m))
                wp.atomic_add(soft, c, slot(i, j), block)


@device.kernel
def steadied(which: wp.array(dtype=wp.int32), more: wp.array2d(dtype=f), soft: wp.array2d(dtype=Matrix)):
    c, p = wp.tid()
    soft[which[c], p] += more[c, p] * wp.identity(n=3, dtype=f)


@device.kernel
def lifted(
    lift: wp.array(dtype=f),
    muscle: wp.array(dtype=wp.int32),
    pressure: wp.array(dtype=f),
    out: wp.array(dtype=f),
):
    c = wp.tid()
    out[c] = lift[c]
    if muscle[c] >= 0:
        out[c] += pressure[muscle[c]]


@device.kernel
def gathered(
    first: wp.array(dtype=wp.int32),
    corners: wp.array(dtype=wp.int32),
    force: wp.array2d(dtype=Vector),
    told: wp.array(dtype=f),
    out: wp.array(dtype=Vector),
):
    node = wp.tid()
    total = Vector()
    for e in range(first[node], first[node + 1]):
        total += force[corners[e] // 8, corners[e] % 8]
    out[node] = total
    wp.atomic_add(told, SQUARE, wp.length_sq(total))


@device.kernel
def contained(
    corners: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    share: wp.array2d(dtype=f),
    muscle: wp.array(dtype=wp.int32),
    volume: wp.array(dtype=f),
    slopes: wp.array2d(dtype=Vector),
):
    c = wp.tid()
    m = muscle[c]
    if m < 0:
        return
    for t in range(6):
        if share[c, t] != f(0.0):
            sides = wp.transpose(edges(corners, x, c, t))
            grows = share[c, t] * cofactor(sides)
            wp.atomic_add(volume, m, wp.dot(sides[0], grows[0]))
            if slopes.shape[0] > 0:
                for r in range(3):
                    wp.atomic_add(slopes, m, corners[c, TETS[t, r + 1]], grows[r])
                    wp.atomic_add(slopes, m, corners[c, TETS[t, 0]], -grows[r])


@device.listing
def keeps(begin: int, cubes: Cubes, x: wp.array(dtype=Vector), move: wp.array(dtype=Vector), least: wp.array(dtype=f)):
    c = begin + wp.tid()
    low, one, keep = f(1.0), f(1.0), f(1.0 - KEPT)
    for t in range(6):
        if not cubes.volume[c, t] > f(0.0):
            continue
        a, b = gradient(cubes, x, c, t), gradient(cubes, move, c, t)
        now, next = cofactor(a), cofactor(b)
        c0, c3 = wp.dot(a[0], now[0]), wp.dot(b[0], next[0])
        c1, c2 = wp.ddot(now, b), wp.ddot(next, a)
        slope = wp.abs(c1) + f(2.0) * wp.abs(c2) + f(3.0) * wp.abs(c3)
        if keep * c0 >= slope:
            continue
        at = f(0.0)
        for _ in range(60):
            left = c0 * keep + at * (c1 + at * (c2 + at * c3))
            ahead = wp.min(at + wp.max(left, f(0.0)) / slope, one)
            gain = ahead - at
            at = ahead
            if ahead >= one or gain <= f(1e-6) * ahead:
                break
        low = wp.min(low, at)
    if low < one:
        wp.atomic_min(least, 0, low)


@device.shared
def strays(begin: int, cubes: Cubes, x: wp.array(dtype=Vector), out: wp.array2d(dtype=f)):
    c = begin + wp.tid()
    for t in range(6):
        out[c, t] = f(0.0)
        if cubes.volume[c, t] > f(0.0):
            J = wp.determinant(gradient(cubes, x, c, t))
            past = wp.abs(J - f(1.0)) - f(SPARE)
            if past > f(0.0):
                out[c, t] += cubes.volume[c, t] * cubes.firm[c] * pull(past, f(TOE))[0]
            if J < f(FLAT):
                z = wp.max(J, f(1e-6)) / f(FLAT)
                out[c, t] -= cubes.volume[c, t] * cubes.bulk[c] * (f(1.0) - z) * (f(1.0) - z) * wp.log(z)


@device.shared
def stretches(
    begin: int, cubes: Cubes, x: wp.array(dtype=Vector), ways: wp.array2d(dtype=Vector), out: wp.array2d(dtype=Vector)
):
    c = begin + wp.tid()
    for t in range(6):
        F = wp.identity(n=3, dtype=f)
        if cubes.volume[c, t] > f(0.0):
            F = gradient(cubes, x, c, t)
        J = wp.determinant(F)
        out[c, t] = Vector(J, wp.length(F @ ways[c, t]) / wp.cbrt(J), f(0.0))

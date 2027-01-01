import warp as wp

from . import device
from .elements import COUNT, ENERGY, Matrix, Nine, Vector, f, part, positive, slot

FACE, EDGE = 0, 1
PARALLEL = 1e-3
SLACK = 0.2
Four = wp.types.matrix((4, 3), f)
Long, Arms = wp.types.vector(9, f), wp.types.vector(4, f)
FORMS = wp.types.vector(18, wp.int32)(0, 0, 0, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2)
LEGS = wp.types.matrix((18, 6), wp.int32)(
    *(0, 0, 0, 0, 0, 1), *(0, 0, 0, 0, 0, 2), *(0, 0, 0, 0, 0, 3), *(2, 1, 0, 0, 0, 1), *(3, 2, 0, 0, 0, 2),
    *(1, 3, 0, 0, 0, 3), *(2, 1, 3, 1, 0, 1), *(0, 0, 0, 0, 0, 0), *(0, 0, 0, 0, 0, 0),
    *(0, 0, 0, 0, 0, 2), *(0, 0, 0, 0, 0, 3), *(0, 0, 0, 0, 1, 2), *(0, 0, 0, 0, 1, 3), *(3, 2, 0, 0, 0, 2),
    *(3, 2, 0, 0, 1, 2), *(1, 0, 0, 0, 2, 0), *(1, 0, 0, 0, 3, 0), *(1, 0, 3, 2, 2, 0),
)  # fmt: skip


@wp.struct
class Surface:
    pairs: wp.array2d(dtype=wp.int32)
    sides: wp.array2d(dtype=wp.int32)
    faces: wp.int32
    reach: wp.array(dtype=f)
    area: wp.array(dtype=f)
    edge_area: wp.array(dtype=f)
    length: wp.array(dtype=f)
    rigid: wp.array(dtype=wp.int32)
    size: f


@wp.struct
class Nearest:
    square: f
    way: wp.int32


@wp.func
def four(pairs: wp.array2d(dtype=wp.int32), x: wp.array(dtype=Vector), t: int):
    return wp.matrix_from_rows(x[pairs[t, 0]], x[pairs[t, 1]], x[pairs[t, 2]], x[pairs[t, 3]])


@wp.func
def leg(x: Four, way: int, k: int):
    return x[LEGS[way, 2 * k]] - x[LEGS[way, 2 * k + 1]]


@wp.func
def end(v: f):
    if v <= f(0.0):
        return 0
    if v >= f(1.0):
        return 1
    return 2


@wp.func
def beside_face(x: Four):
    none = f(0.0)
    u, v = x[2] - x[1], x[3] - x[1]
    d1, d2 = wp.dot(u, x[0] - x[1]), wp.dot(v, x[0] - x[1])
    d3, d4 = wp.dot(u, x[0] - x[2]), wp.dot(v, x[0] - x[2])
    d5, d6 = wp.dot(u, x[0] - x[3]), wp.dot(v, x[0] - x[3])
    if d1 <= none and d2 <= none:
        return 0
    if d3 >= none and d4 <= d3:
        return 1
    if d6 >= none and d5 <= d6:
        return 2
    if d1 * d4 - d3 * d2 <= none and d1 >= none and d3 <= none:
        return 3
    if d3 * d6 - d5 * d4 <= none and d4 - d3 >= none and d5 - d6 >= none:
        return 4
    if d5 * d2 - d1 * d6 <= none and d2 >= none and d6 <= none:
        return 5
    return 6


@wp.func
def beside_edge(x: Four):
    none, one = f(0.0), f(1.0)
    u, v, w = x[1] - x[0], x[3] - x[2], x[0] - x[2]
    a, e, g, c, b = wp.dot(u, u), wp.dot(v, v), wp.dot(v, w), wp.dot(u, w), wp.dot(u, v)
    apart, s = a * e - b * b, f(0.0)
    if apart > f(1e-12) * a * e:
        s = wp.clamp((b * g - c * e) / apart, none, one)
    t = (b * s + g) / e
    if t < none:
        t = none
        s = wp.clamp(-c / a, none, one)
    elif t > one:
        t = one
        s = wp.clamp((b - c) / a, none, one)
    i, j = end(s), end(t)
    if i == 2 and j == 2:
        return 17
    if i == 2:
        return 15 + j
    if j == 2:
        return 13 + i
    return 9 + 2 * i + j


@wp.func
def nearest(kind: int, x: Four):
    out = Nearest()
    if kind == FACE:
        out.way = beside_face(x)
    else:
        out.way = beside_edge(x)
    form, w = FORMS[out.way], leg(x, out.way, 2)
    if form == 0:
        out.square = wp.dot(w, w)
        return out
    u = leg(x, out.way, 0)
    if form == 1:
        n = wp.cross(u, w)
        out.square = wp.dot(n, n) / wp.dot(u, u)
        return out
    n = wp.cross(u, leg(x, out.way, 1))
    s = wp.dot(w, n)
    out.square = s * s / wp.dot(n, n)
    return out


@wp.func
def reaches(kind: int, x: Four, far: f):
    low, high = wp.min(x[2], x[3]), wp.max(x[2], x[3])
    below, above = x[0], x[0]
    if kind == FACE:
        low, high = wp.min(low, x[1]), wp.max(high, x[1])
    else:
        below, above = wp.min(x[0], x[1]), wp.max(x[0], x[1])
    for i in range(3):
        if low[i] - above[i] >= far or below[i] - high[i] >= far:
            return False
    return True


@wp.func
def reach_of(s: Surface, t: int):
    a = wp.min(s.reach[s.pairs[t, 0]], s.reach[s.pairs[t, 1]])
    return wp.min(a, wp.min(s.reach[s.pairs[t, 2]], s.reach[s.pairs[t, 3]]))


@device.listing
def closing(
    begin: int,
    s: Surface,
    x: wp.array(dtype=Vector),
    which: wp.array(dtype=wp.int32),
    margin: f,
    count: wp.array(dtype=wp.int32),
    found: wp.array(dtype=wp.int32),
):
    t = begin + wp.tid()
    if which.shape[0] > 0:
        t = which[t]
    kind = wp.where(t < s.faces, FACE, EDGE)
    far, at = reach_of(s, t) + margin, four(s.pairs, x, t)
    if reaches(kind, at, far) and wp.sqrt(nearest(kind, at).square) < far:
        found[wp.atomic_add(count, 0, 1)] = t


@device.kernel
def rows(pairs: wp.array2d(dtype=wp.int32), which: wp.array(dtype=wp.int32), out: wp.array2d(dtype=wp.int32)):
    slot = wp.tid()
    for i in range(4):
        out[slot, i] = pairs[which[slot], i]


@wp.func
def joined(a: Vector, b: Vector, c: Vector):
    return Long(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2])


@wp.func
def with_block(m: Nine, r: int, c: int, block: Matrix):
    for i in range(3):
        for j in range(3):
            m[3 * r + i, 3 * c + j] += block[i, j]
            if r != c:
                m[3 * c + j, 3 * r + i] += block[i, j]
    return m


@wp.func
def width_slope(u: Vector, v: Vector):
    uu, vv, uv = wp.dot(u, u), wp.dot(v, v), wp.dot(u, v)
    return joined(f(2.0) * (vv * u - uv * v), f(2.0) * (uu * v - uv * u), Vector())


@wp.func
def width_bend(u: Vector, v: Vector):
    one, two = wp.identity(n=3, dtype=f), f(2.0)
    m = with_block(Nine(), 0, 0, two * (wp.dot(v, v) * one - wp.outer(v, v)))
    m = with_block(m, 1, 1, two * (wp.dot(u, u) * one - wp.outer(u, u)))
    return with_block(m, 0, 1, f(4.0) * wp.outer(u, v) - two * wp.outer(v, u) - two * wp.dot(u, v) * one)


@wp.func
def square_slope(form: int, u: Vector, v: Vector, w: Vector):
    two = f(2.0)
    if form == 0:
        return joined(Vector(), Vector(), two * w)
    if form == 1:
        p = wp.dot(u, w) / wp.dot(u, u)
        return joined(two * p * (p * u - w), Vector(), two * (w - p * u))
    n = wp.cross(u, v)
    p = wp.dot(w, n) / wp.dot(n, n)
    return two * p * joined(wp.cross(v, w), wp.cross(w, u), n) - p * p * width_slope(u, v)


@wp.func
def square_bend(form: int, u: Vector, v: Vector, w: Vector):
    one, two = wp.identity(n=3, dtype=f), f(2.0)
    if form == 0:
        return with_block(Nine(), 2, 2, two * one)
    if form == 1:
        m = wp.dot(u, u)
        p = wp.dot(u, w) / m
        off = w - two * p * u
        h = with_block(Nine(), 2, 2, two * one - two / m * wp.outer(u, u))
        h = with_block(h, 2, 0, -two * (wp.outer(u, off) / m + p * one))
        return with_block(h, 0, 0, two * p * p * one - two / m * wp.outer(off, off))
    n = wp.cross(u, v)
    m = wp.dot(n, n)
    p = wp.dot(w, n) / m
    aside = joined(wp.cross(v, w), wp.cross(w, u), n) - p * width_slope(u, v)
    h = two / m * wp.outer(aside, aside) - p * p * width_bend(u, v)
    h = with_block(h, 0, 1, -two * p * wp.skew(w))
    h = with_block(h, 1, 2, -two * p * wp.skew(u))
    return with_block(h, 2, 0, -two * p * wp.skew(v))


@wp.func
def signed(way: int, k: int):
    if LEGS[way, 2 * (k // 2)] == LEGS[way, 2 * (k // 2) + 1]:
        return f(0.0)
    return f(1 - 2 * (k % 2))


@wp.func
def slope_at_points(way: int, by: Long):
    out = Long()
    for a in range(6):
        i, sign = LEGS[way, a], signed(way, a)
        if i > 0 and sign != f(0.0):
            for k in range(3):
                out[3 * i - 3 + k] += sign * by[3 * (a // 2) + k]
    return out


@wp.func
def bend_at_points(way: int, by: Nine):
    out = Nine()
    for a in range(6):
        i = LEGS[way, a]
        for b in range(6):
            j, sign = LEGS[way, b], signed(way, a) * signed(way, b)
            if i > 0 and j > 0 and sign != f(0.0):
                for k in range(3):
                    for m in range(3):
                        out[3 * i - 3 + k, 3 * j - 3 + m] += sign * by[3 * (a // 2) + k, 3 * (b // 2) + m]
    return out


@wp.func
def led(k: Nine, t: int, out: wp.array2d(dtype=Matrix)):
    all = Matrix()
    for i in range(3):
        column = Matrix()
        for j in range(3):
            column += part(k, i, j)
            if j <= i:
                out[t, slot(i + 1, j + 1)] = part(k, i, j)
        out[t, slot(i + 1, 0)] = -column
        all += column
    out[t, 0] = all


def _pressing(bends):
    @device.kernel
    def press(
        s: Surface,
        x: wp.array(dtype=Vector),
        which: wp.array(dtype=wp.int32),
        told: wp.array(dtype=f),
        pushed: wp.array(dtype=Vector),
        count: wp.array(dtype=wp.int32),
        points: wp.array2d(dtype=wp.int32),
        sharp: wp.array2d(dtype=Matrix),
        soft: wp.array2d(dtype=Matrix),
    ):
        t, one, two = which[wp.tid()], f(1.0), f(2.0)
        kind = wp.where(t < s.faces, FACE, EDGE)
        at, reach = four(s.pairs, x, t), reach_of(s, t)
        if not reaches(kind, at, reach):
            return
        near = nearest(kind, at)
        if not wp.sqrt(near.square) < reach:
            return
        weight, parallel = s.size * s.area[s.pairs[t, 0]] / two * reach, f(0.0)
        if kind == EDGE:
            a, b = s.sides[t, 0], s.sides[t, 1]
            weight = s.size * (s.edge_area[a] + s.edge_area[b]) / f(4.0) * reach
            parallel = f(PARALLEL) * (s.length[a] * s.length[b]) * (s.length[a] * s.length[b])
        d = wp.sqrt(near.square)
        z = d / reach
        o, ln = one - z, wp.log(z)
        barrier = -o * o * ln * weight
        first = weight * (two * o * ln - o * o / z)
        second = weight * (f(4.0) * o / z - two * ln + o * o / (z * z))
        b1 = first / (two * reach * d)
        b2 = (second / reach - first / d) / (f(4.0) * reach * near.square)
        form, way = FORMS[near.way], near.way
        u, v, w = leg(at, way, 0), leg(at, way, 1), leg(at, way, 2)
        steep = slope_at_points(way, square_slope(form, u, v, w))
        whole, part1, part2, across = one, f(0.0), f(0.0), Long()
        if kind == EDGE:
            wide = wp.length_sq(wp.cross(at[1] - at[0], at[3] - at[2]))
            if wide < parallel:
                q = wide / parallel
                whole = q * (two - q)
                part1 = two * (one - q) / parallel
                part2 = -two / (parallel * parallel)
                across = slope_at_points(17, width_slope(at[1] - at[0], at[3] - at[2]))
        slope = whole * b1 * steep + part1 * barrier * across
        if not bends:
            wp.atomic_add(told, ENERGY, wp.where(near.square > f(0.0), whole * barrier, f(wp.inf)))
            wp.atomic_add(told, COUNT, one)
            total = Vector()
            for i in range(3):
                force = Vector(slope[3 * i], slope[3 * i + 1], slope[3 * i + 2])
                wp.atomic_add(pushed, s.pairs[t, i + 1], force)
                total -= force
            wp.atomic_add(pushed, s.pairs[t, 0], total)
            return
        at_ = wp.atomic_add(count, 0, 1)
        for i in range(4):
            points[at_, i] = s.pairs[t, i]
        bent = whole * (b2 * wp.outer(steep, steep) + b1 * bend_at_points(way, square_bend(form, u, v, w)))
        if kind == EDGE:
            mixed = wp.outer(across, steep)
            bent += part2 * barrier * wp.outer(across, across)
            apart = bend_at_points(17, width_bend(at[1] - at[0], at[3] - at[2]))
            bent += part1 * (barrier * apart + b1 * (mixed + wp.transpose(mixed)))
        led(bent, at_, sharp)
        if soft.shape[0] > 0:
            led(positive(bent), at_, soft)

    return press


press, bend = _pressing(False), _pressing(True)


@wp.func
def leeway(s: Surface, bow: wp.array(dtype=f), t: int, raw: Four, by: Four):
    if bow.shape[0] == 0 or (s.rigid[s.pairs[t, 0]] == 0 and s.rigid[s.pairs[t, 2]] == 0):
        return f(0.0)
    far, off, most = f(0.0), f(0.0), f(0.0)
    for i in range(4):
        far = wp.max(far, wp.length_sq(raw[i]))
        off = wp.max(off, wp.length_sq(by[i]))
        most = wp.max(most, bow[s.pairs[t, i]])
    if far == f(0.0):
        return far
    return most * wp.min(f(2.0) * wp.sqrt(off / far), f(1.0))


@device.listing
def advance(
    begin: int,
    s: Surface,
    x: wp.array(dtype=Vector),
    move: wp.array(dtype=Vector),
    bow: wp.array(dtype=f),
    which: wp.array(dtype=wp.int32),
    told: wp.array(dtype=f),
    found: wp.array(dtype=wp.int32),
    times: wp.array(dtype=f),
):
    t, one, slack = begin + wp.tid(), f(1.0), f(SLACK)
    if which.shape[0] > 0:
        t = which[t]
    kind = wp.where(t < s.faces, FACE, EDGE)
    at, raw = four(s.pairs, x, t), four(s.pairs, move, t)
    mean = (raw[0] + raw[1] + raw[2] + raw[3]) / f(4.0)
    by = wp.matrix_from_rows(raw[0] - mean, raw[1] - mean, raw[2] - mean, raw[3] - mean)
    gap = leeway(s, bow, t, raw, by)
    speed = wp.sqrt(f(2.0) * wp.ddot(by, by))
    u, v, w = at[2] - at[1], at[3] - at[1], at[0] - at[1]
    if kind == EDGE:
        u, v, w = at[1] - at[0], at[3] - at[2], at[0] - at[2]
    n = wp.cross(u, v)
    limit, along, square = gap + f(1e-10) + speed / (one - slack), wp.dot(w, n), wp.dot(n, n)
    if along * along > square * limit * limit and square > f(1e-12) * wp.dot(u, u) * wp.dot(v, v):
        return
    a, b, c, d = wp.length(by[0]), wp.length(by[1]), wp.length(by[2]), wp.length(by[3])
    fast = a + wp.max(b, wp.max(c, d))
    if kind == EDGE:
        fast = wp.max(a, b) + wp.max(c, d)
    left = wp.sqrt(nearest(kind, at).square) - gap
    keep, time = slack * left, f(0.0)
    if left > f(0.0):
        if fast <= (one - slack) * left:
            return
        step = (one - slack) * left / fast
        for _ in range(10002):
            left = wp.sqrt(nearest(kind, at + (time + step) * by).square) - gap
            if left < keep and time > f(0.0):
                break
            time += step
            if time >= one:
                time = one
                break
            step = f(0.9) * left / fast
            if step < f(1e-7):
                break
    slot = wp.int32(wp.atomic_add(told, 1, one))
    wp.atomic_min(told, 0, time)
    found[slot] = t
    times[slot] = time


@device.kernel
def outside(
    x: wp.array(dtype=Vector),
    move: wp.array(dtype=Vector),
    within: wp.array(dtype=f),
    low: wp.array(dtype=Vector),
    high: wp.array(dtype=Vector),
    before: wp.array(dtype=Vector),
    told: wp.array(dtype=f),
):
    p = wp.tid()
    there, wide = Vector(x[p]), within[p] / f(2.0)
    if move.shape[0] > 0:
        there += move[p]
    for k in range(3):
        if wp.min(x[p][k], there[k]) - wide < low[p][k] or wp.max(x[p][k], there[k]) + wide > high[p][k]:
            told[0] = f(1.0)
        if before.shape[0] > 0 and wp.abs(x[p][k] - before[p][k]) > told[1]:
            wp.atomic_max(told, 1, wp.abs(x[p][k] - before[p][k]))


@wp.func
def in_face(x: Four, way: int):
    u, v, w = leg(x, way, 0), leg(x, way, 1), leg(x, way, 2)
    out, p, q = Arms(), f(0.0), f(0.0)
    if FORMS[way] == 1:
        p = wp.dot(u, w) / wp.dot(u, u)
    if FORMS[way] == 2:
        uu, vv, uv, uw, vw = wp.dot(u, u), wp.dot(v, v), wp.dot(u, v), wp.dot(w, u), wp.dot(w, v)
        p, q = (vv * uw - uv * vw) / (uu * vv - uv * uv), (uu * vw - uv * uw) / (uu * vv - uv * uv)
    sizes = Vector(p, q, f(-1.0))
    for turn in range(3):
        k = (turn + 2) % 3
        out[LEGS[way, 2 * k]] -= sizes[k]
        out[LEGS[way, 2 * k + 1]] += sizes[k]
    return out


@wp.func
def in_edges(x: Four, way: int):
    u, v, w = x[1] - x[0], x[3] - x[2], x[0] - x[2]
    a, e, g, c, b = wp.dot(u, u), wp.dot(v, v), wp.dot(v, w), wp.dot(u, w), wp.dot(u, v)
    s, t = f(way // 2), f(way % 2)
    if way == 4 or way == 5:
        s = f(way - 4)
    if way == 6 or way == 7:
        t = f(way - 6)
        s = wp.dot(x[way - 4] - x[0], u) / a
    if way == 8:
        s = (b * g - c * e) / (a * e - b * b)
    if way == 4 or way == 5 or way == 8:
        t = (b * s + g) / e
    return Arms(f(1.0) - s, s, t - f(1.0), -t)


@device.kernel
def places(
    kind: int,
    pairs: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    far: wp.array(dtype=f),
    share: wp.array(dtype=Arms),
    way: wp.array(dtype=wp.int32),
):
    t = wp.tid()
    at = four(pairs, x, t)
    near = nearest(kind, at)
    far[t] = wp.sqrt(near.square)
    if share.shape[0] == 0:
        return
    if kind == FACE:
        way[t] = near.way
        share[t] = in_face(at, near.way)
    else:
        way[t] = near.way - 9
        share[t] = in_edges(at, near.way - 9)

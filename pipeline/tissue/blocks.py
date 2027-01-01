import warp as wp

from . import device
from .elements import Matrix, Vector, f, sides


@wp.struct
class Unknowns:
    first: wp.array(dtype=wp.int32)
    to: wp.array(dtype=wp.int32)
    much: wp.array(dtype=f)
    count: wp.int32


@wp.struct
class Blocks:
    place: wp.array(dtype=wp.int32)
    first: wp.array(dtype=wp.int32)
    rows: wp.array(dtype=wp.int32)
    values: wp.array(dtype=Matrix)
    lost: wp.array(dtype=wp.int32)


@wp.func
def laid(out: Blocks, row: int, column: int, block: Matrix):
    if row < column:
        row, column, block = column, row, wp.transpose(block)
    low, high, end = wp.int32(out.first[column]), wp.int32(out.first[column + 1]), out.first[column + 1]
    while low < high:
        middle = (low + high) // 2
        if out.rows[middle] < row:
            low = middle + 1
        else:
            high = middle
    if low < end and out.rows[low] == row:
        wp.atomic_add(out.values, low, block)
    else:
        wp.atomic_add(out.lost, 0, 1)


@device.kernel
def added(
    corners: wp.array2d(dtype=wp.int32),
    sharp: wp.array2d(dtype=Matrix),
    soft: wp.array2d(dtype=Matrix),
    share: f,
    of: Unknowns,
    out: Blocks,
):
    t, s = wp.tid()
    i, j = sides(s)
    a, b = corners[t, i], corners[t, j]
    if a < 0 or b < 0:
        return
    block = Matrix()
    if share < f(1.0):
        block += (f(1.0) - share) * sharp[t, s]
    if share > f(0.0):
        block += share * soft[t, s]
    if wp.ddot(block, block) == f(0.0):
        return
    for e in range(of.first[a], of.first[a + 1]):
        for d in range(of.first[b], of.first[b + 1]):
            row, column = out.place[of.to[e]], out.place[of.to[d]]
            if i == j and row < column:
                continue
            piece = of.much[e] * of.much[d] * block
            if i != j and row == column:
                piece += wp.transpose(piece)
            laid(out, row, column, piece)


@device.kernel
def times(
    corners: wp.array2d(dtype=wp.int32),
    K: wp.array2d(dtype=Matrix),
    x: wp.array(dtype=Vector),
    out: wp.array(dtype=Vector),
):
    t, s = wp.tid()
    i, j = sides(s)
    a, b = corners[t, i], corners[t, j]
    if a < 0 or b < 0:
        return
    wp.atomic_add(out, a, K[t, s] @ x[b])
    if i != j:
        wp.atomic_add(out, b, wp.transpose(K[t, s]) @ x[a])


@device.kernel
def wide_dots(slopes: wp.array2d(dtype=Vector), x: wp.array(dtype=Vector), out: wp.array(dtype=f)):
    k, v = wp.tid()
    wp.atomic_add(out, k, wp.dot(slopes[k, v], x[v]))


@device.kernel
def wide_spread(
    slopes: wp.array2d(dtype=Vector), firm: wp.array(dtype=f), dots: wp.array(dtype=f), out: wp.array(dtype=Vector)
):
    v = wp.tid()
    for k in range(slopes.shape[0]):
        out[v] += firm[k] * dots[k] * slopes[k, v]

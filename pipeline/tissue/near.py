import numpy as np
import warp as wp

from . import device
from .elements import Vector, f

PAD = 0.0005
HELD, GONE = 256, 512
Low = wp.array(dtype=wp.vec3)


@device.kernel
def spans(
    x: wp.array(dtype=Vector),
    move: wp.array(dtype=Vector),
    within: wp.array(dtype=f),
    low: wp.array(dtype=Vector),
    high: wp.array(dtype=Vector),
):
    p = wp.tid()
    there = x[p]
    if move.shape[0] > 0:
        there += move[p]
    wide = within[p] / f(2.0) + f(PAD)
    low[p] = wp.min(x[p], there) - Vector(wide, wide, wide)
    high[p] = wp.max(x[p], there) + Vector(wide, wide, wide)


@device.kernel
def boxes(
    items: wp.array2d(dtype=wp.int32),
    low: wp.array(dtype=Vector),
    high: wp.array(dtype=Vector),
    lowest: wp.array(dtype=Vector),
    highest: wp.array(dtype=Vector),
    under: wp.array(dtype=wp.vec3),
    over: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    a, b = Vector(low[items[i, 0]]), Vector(high[items[i, 0]])
    for k in range(1, items.shape[1]):
        a, b = wp.min(a, low[items[i, k]]), wp.max(b, high[items[i, k]])
    lowest[i] = a
    highest[i] = b
    for k in range(3):
        under[i][k] = wp.float32(a[k]) - wp.float32(1e-6)
        over[i][k] = wp.float32(b[k]) + wp.float32(1e-6)


@wp.func
def told(bits: wp.array2d(dtype=wp.uint64), i: int, body: int):
    return (bits[i, body // 64] >> wp.uint64(body % 64)) & wp.uint64(1) != wp.uint64(0)


@wp.func
def shares_a_point(a: wp.array2d(dtype=wp.int32), i: int, b: wp.array2d(dtype=wp.int32), j: int):
    for k in range(a.shape[1]):
        for m in range(b.shape[1]):
            if a[i, k] == b[j, m]:
                return True
    return False


@wp.struct
class Items:
    points: wp.array2d(dtype=wp.int32)
    lowest: wp.array(dtype=Vector)
    highest: wp.array(dtype=Vector)
    under: wp.array(dtype=wp.vec3)
    over: wp.array(dtype=wp.vec3)
    body: wp.array(dtype=wp.int32)
    apart: wp.array2d(dtype=wp.uint64)


@device.kernel
def meet(
    tree: wp.uint64,
    same: int,
    one: Items,
    other: Items,
    count: wp.array(dtype=wp.int32),
    keys: wp.array(dtype=wp.int64),
):
    i = wp.tid()
    held, body = (one.body[i] & HELD) != 0, one.body[i] & 255
    if (one.body[i] & GONE) != 0 or (same != 0 and held):
        return
    query, j = wp.bvh_query_aabb(tree, one.under[i], one.over[i]), wp.int32(0)
    while wp.bvh_query_next(query, j):
        fixed, beside = (other.body[j] & HELD) != 0, other.body[j] & 255
        if (other.body[j] & GONE) != 0 or (held and fixed) or (same != 0 and not fixed and j <= i):
            continue
        if told(one.apart, i, beside) or told(other.apart, j, body):
            continue
        if body == beside and shares_a_point(one.points, i, other.points, j):
            continue
        clear = wp.int32(0)
        for k in range(3):
            if one.lowest[i][k] > other.highest[j][k] or one.highest[i][k] < other.lowest[j][k]:
                clear = 1
        if clear != 0:
            continue
        slot = wp.atomic_add(count, 0, 1)
        if slot < keys.shape[0] // 2:
            first, second = i, j
            if same != 0:
                first, second = wp.min(i, j), wp.max(i, j)
            keys[slot] = (wp.int64(first) << wp.int64(32)) + wp.int64(second)


@device.kernel
def listed(
    keys: wp.array(dtype=wp.int64),
    one: wp.array2d(dtype=wp.int32),
    other: wp.array2d(dtype=wp.int32),
    start: int,
    pairs: wp.array2d(dtype=wp.int32),
    sides: wp.array2d(dtype=wp.int32),
):
    t = wp.tid()
    i, j = wp.int32(keys[t] >> wp.int64(32)), wp.int32(keys[t] & wp.int64(0xFFFFFFFF))
    for k in range(one.shape[1]):
        pairs[start + t, k] = one[i, k]
    for k in range(other.shape[1]):
        pairs[start + t, one.shape[1] + k] = other[j, k]
    if sides.shape[0] > 0:
        sides[t, 0] = i
        sides[t, 1] = j


class Search:
    def __init__(self, on):
        self.on, self.used = on, np.flatnonzero(on.area > 0)
        self.items, self.count = [], device.zeros(1, wp.int32)
        for points in (self.used[:, None], on.faces, on.edges):
            q, n = Items(), len(points)
            q.points = device.given(points, wp.int32)
            q.lowest, q.highest = device.zeros(n, Vector), device.zeros(n, Vector)
            q.under, q.over = device.zeros(n, wp.vec3), device.zeros(n, wp.vec3)
            self.items.append(q)
        self.low, self.high = (device.zeros(len(on.body), Vector) for _ in range(2))
        self.trees, self.rules = [None, None], None
        self.keys = [device.zeros(2 * (6 * n + 4096), wp.int64) for n in (len(self.used), len(on.edges))]
        self.pairs, self.sides = device.zeros((0, 4), wp.int32), device.zeros((0, 2), wp.int32)

    def _ruled(self):
        on, shared = self.on, self.on.covered()
        rules = on.tied.tobytes(), on.bare, on.inside
        if self.rules is not None and all(a is b or (a == b if isinstance(a, bytes) else False)
                                          for a, b in zip(self.rules, rules)):  # fmt: skip
            return
        self.rules, hidden = rules, on.gone[3] if on.inside else {}
        for kind, (q, points) in enumerate(zip(self.items, (self.used[:, None], on.faces, on.edges))):
            layer = (0, 2, 1)[kind]
            of = lambda mask, layer=layer: mask[layer][self.used] if layer == 0 else mask[layer]  # noqa: E731
            apart, first = np.zeros((len(points), 4), np.uint64), points[:, 0]
            ties = on.tied[points].reshape(len(points), -1)
            row, column = np.nonzero(ties >= 0)
            body = ties[row, column]
            np.bitwise_or.at(apart, (row, body // 64), np.uint64(1) << (body % 64).astype(np.uint64))
            for muscle, mask in hidden.items():
                apart[of(mask), muscle // 64] |= np.uint64(1) << np.uint64(muscle % 64)
            q.apart = device.given(apart, wp.uint64)
            q.body = device.given(
                on.body[first] + HELD * (on.rigid[first] > 0) + (GONE * of(shared) if shared else 0), wp.int32
            )

    def near(self, x, move, within):
        self._ruled()
        device.run(spans, len(self.on.body), x, move, within, self.low, self.high)
        for q in self.items:
            device.run(boxes, len(q.lowest), q.points, self.low, self.high, q.lowest, q.highest, q.under, q.over)
        found = []
        for kind, (one, other, same) in enumerate(((0, 1, 0), (2, 2, 1))):
            one, other = self.items[one], self.items[other]
            if not len(one.lowest) or not len(other.lowest):
                found.append(0)
                continue
            if self.trees[kind] is None:
                build = "lbvh" if device.here().is_cuda else "sah"
                self.trees[kind] = wp.Bvh(other.under, other.over, constructor=build)
            else:
                self.trees[kind].refit()
            while True:
                self.count.zero_()
                device.run(meet, len(one.lowest), self.trees[kind].id, same, one, other, self.count, self.keys[kind])
                many = int(self.count.numpy()[0])
                if 2 * many <= len(self.keys[kind]):
                    break
                self.keys[kind] = device.zeros(3 * many, wp.int64)
            if many > 1:
                wp.utils.radix_sort_pairs(self.keys[kind], device.zeros(2 * many, wp.int32), many)
            found.append(many)
        faces, edges = found
        if len(self.pairs) < faces + edges:
            self.pairs = device.zeros((5 * (faces + edges) // 4, 4), wp.int32)
        if len(self.sides) < edges:
            self.sides = device.zeros((5 * edges // 4, 2), wp.int32)
        points, sheet, line = (q.points for q in self.items)
        device.run(listed, faces, self.keys[0], points, sheet, 0, self.pairs, device.zeros((0, 2), wp.int32))
        device.run(listed, edges, self.keys[1], line, line, faces, self.pairs, self.sides)
        return faces, faces + edges

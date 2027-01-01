from dataclasses import dataclass

import numpy as np
import warp as wp

from . import device
from .elements import Vector, f

PAD = 0.0005
HELD, GONE, GIVES, TIGHT, BODY = 256, 512, 1024, 2048, 255
WORDS = 4
POINTS, EDGES, FACES = 0, 1, 2


@device.shared
def spans(
    begin: int,
    x: wp.array(dtype=Vector),
    move: wp.array(dtype=Vector),
    within: wp.array(dtype=f),
    pad: f,
    low: wp.array(dtype=Vector),
    high: wp.array(dtype=Vector),
):
    p = begin + wp.tid()
    there, wide = Vector(x[p]), pad
    if move.shape[0] > 0:
        there += move[p]
    if within.shape[0] > 0:
        wide += within[p] / f(2.0)
    low[p] = wp.min(x[p], there) - Vector(wide, wide, wide)
    high[p] = wp.max(x[p], there) + Vector(wide, wide, wide)


@wp.func
def wider(a: Vector, by: f):
    return wp.vec3(wp.float32(a[0] + by), wp.float32(a[1] + by), wp.float32(a[2] + by))


@wp.func
def apart(low: Vector, high: Vector, lowest: Vector, highest: Vector):
    for k in range(3):
        if low[k] > highest[k] or high[k] < lowest[k]:
            return True
    return False


@device.shared
def boxes(
    begin: int,
    items: wp.array2d(dtype=wp.int32),
    low: wp.array(dtype=Vector),
    high: wp.array(dtype=Vector),
    lowest: wp.array(dtype=Vector),
    highest: wp.array(dtype=Vector),
    under: wp.array(dtype=wp.vec3),
    over: wp.array(dtype=wp.vec3),
):
    i = begin + wp.tid()
    a, b = Vector(low[items[i, 0]]), Vector(high[items[i, 0]])
    for k in range(1, items.shape[1]):
        a, b = wp.min(a, low[items[i, k]]), wp.max(b, high[items[i, k]])
    lowest[i] = a
    highest[i] = b
    under[i] = wider(a, f(-1e-6))
    over[i] = wider(b, f(1e-6))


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


@device.listing
def meet(
    begin: int,
    tree: wp.uint64,
    same: int,
    one: Items,
    other: Items,
    count: wp.array(dtype=wp.int32),
    keys: wp.array(dtype=wp.int64),
):
    i = begin + wp.tid()
    held, body = (one.body[i] & HELD) != 0, one.body[i] & BODY
    gives, tight = (one.body[i] & GIVES) != 0, (one.body[i] & TIGHT) != 0
    if (one.body[i] & GONE) != 0 or (same != 0 and held):
        return
    query, j = wp.bvh_query_aabb(tree, one.under[i], one.over[i]), wp.int32(0)
    while wp.bvh_query_next(query, j):
        fixed, beside = (other.body[j] & HELD) != 0, other.body[j] & BODY
        if (other.body[j] & GONE) != 0 or (held and fixed) or (same != 0 and not fixed and j <= i):
            continue
        if told(one.apart, i, beside) or told(other.apart, j, body):
            continue
        if gives and (other.body[j] & TIGHT) != 0 or tight and (other.body[j] & GIVES) != 0:
            continue
        if body == beside and shares_a_point(one.points, i, other.points, j):
            continue
        if apart(one.lowest[i], one.highest[i], other.lowest[j], other.highest[j]):
            continue
        slot = wp.atomic_add(count, 0, 1)
        if slot < keys.shape[0] // 2:
            first, second = i, j
            if same != 0:
                first, second = wp.min(i, j), wp.max(i, j)
            keys[slot] = (wp.int64(first) << wp.int64(32)) + wp.int64(second)


@device.shared
def listed(
    begin: int,
    keys: wp.array(dtype=wp.int64),
    one: wp.array2d(dtype=wp.int32),
    other: wp.array2d(dtype=wp.int32),
    start: int,
    pairs: wp.array2d(dtype=wp.int32),
    sides: wp.array2d(dtype=wp.int32),
):
    t = begin + wp.tid()
    i, j = wp.int32(keys[t] >> wp.int64(32)), wp.int32(keys[t] & wp.int64(0xFFFFFFFF))
    for k in range(one.shape[1]):
        pairs[start + t, k] = one[i, k]
    for k in range(other.shape[1]):
        pairs[start + t, one.shape[1] + k] = other[j, k]
    sides[start + t, 0] = i
    sides[start + t, 1] = j


@device.shared
def beside(
    begin: int,
    tree: wp.uint64,
    lowest: wp.array(dtype=Vector),
    highest: wp.array(dtype=Vector),
    items: wp.array2d(dtype=wp.int32),
    x: wp.array(dtype=Vector),
    flag: wp.array(dtype=wp.bool),
):
    i = begin + wp.tid()
    low, high = Vector(x[items[i, 0]]), Vector(x[items[i, 0]])
    for k in range(1, items.shape[1]):
        low, high = wp.min(low, x[items[i, k]]), wp.max(high, x[items[i, k]])
    query, j = wp.bvh_query_aabb(tree, wider(low, f(-1e-6)), wider(high, f(1e-6))), wp.int32(0)
    while wp.bvh_query_next(query, j):
        if not apart(low, high, lowest[j], highest[j]):
            flag[i] = True
            return


def _tree(under, over):
    return wp.Bvh(under, over, constructor="lbvh" if under.device.is_cuda else "cubql")


def touching(x, items, low, high):
    flag = device.zeros(len(items), wp.bool)
    if len(low) and len(items):
        tree = _tree(device.given(low - 1e-6, wp.vec3), device.given(high + 1e-6, wp.vec3))
        given = device.given(low, Vector), device.given(high, Vector), items, x, flag
        device.run(beside, len(items), tree.id, *given)
    return flag.numpy()


@dataclass
class Near:
    low: wp.array
    high: wp.array
    pairs: wp.array
    sides: wp.array
    faces: int
    many: int
    ruled: tuple


class Search:
    def __init__(self, on):
        self.on, self.items, self.ruled = on, [], None
        self.used = np.flatnonzero(on.area > 0)
        for points in (self.used[:, None], on.edges, on.faces):
            q, n = Items(), len(points)
            q.points = device.given(points, wp.int32)
            q.lowest, q.highest = device.zeros(n, Vector), device.zeros(n, Vector)
            q.under, q.over = device.zeros(n, wp.vec3), device.zeros(n, wp.vec3)
            self.items.append(q)
        self.trees, self.count = [None] * 3, device.zeros(1, wp.int32)
        self.room = [6 * n + 4096 for n in (len(self.used), len(on.edges), len(on.edges))]

    def _rules(self):
        on, words = self.on, np.zeros((len(self.on.body), WORDS), np.uint64)
        self.ruled = shared, inside, tight = on.covered()
        for tied in on.tied.T:
            some = np.flatnonzero(tied >= 0)
            words[some, tied[some] // 64] |= np.uint64(1) << (tied[some] % 64).astype(np.uint64)
        for layer, (q, points) in enumerate(zip(self.items, (self.used[:, None], on.edges, on.faces))):
            of = lambda mask, layer=layer: mask[layer][self.used] if layer == POINTS else mask[layer]  # noqa: E731
            bits, first = np.bitwise_or.reduce(words[points], axis=1), points[:, 0]
            for muscle, mask in inside.items():
                bits[of(mask), muscle // 64] |= np.uint64(1) << np.uint64(muscle % 64)
            body = on.body[first] + HELD * (on.rigid[first] > 0) + GIVES * on.gives[points].any(1)
            body += sum(flag * of(mask) for flag, mask in ((GONE, shared), (TIGHT, tight)) if mask)
            q.apart, q.body = device.given(bits, wp.uint64), device.given(body, wp.int32)

    def _boxed(self, x, move, within, pad):
        if self.ruled is not self.on.covered():
            self._rules()
        low, high = (device.empty(len(x), Vector) for _ in range(2))
        device.run(spans, len(x), x, move, within, pad, low, high)
        for q in self.items:
            device.run(boxes, len(q.lowest), q.points, low, high, q.lowest, q.highest, q.under, q.over)
        return low, high

    def _met(self, kind, one, other):
        a, b = self.items[one], self.items[other]
        if not len(a.lowest) or not len(b.lowest):
            return device.zeros(0, wp.int64), 0
        if self.trees[other] is None:
            self.trees[other] = _tree(b.under, b.over)
        else:
            self.trees[other].refit()
        while True:
            keys = device.empty(2 * self.room[kind], wp.int64)
            self.count.zero_()
            given = self.trees[other].id, int(one == other), a, b
            device.listed(meet, len(a.lowest), *given, count=self.count, lists=[keys], spare=2)
            many = device.number(self.count)
            if many <= self.room[kind]:
                break
            self.room[kind] = 5 * many // 4
        if many > 1:
            wp.utils.radix_sort_pairs(keys, device.empty(2 * many, wp.int32), many)
        return keys, many

    def near(self, x, move, within, pad=PAD):
        low, high = self._boxed(x, move, within, pad)
        (first, faces), (second, edges) = self._met(0, POINTS, FACES), self._met(1, EDGES, EDGES)
        pairs, sides = device.empty((faces + edges, 4), wp.int32), device.empty((faces + edges, 2), wp.int32)
        points, line, sheet = (q.points for q in self.items)
        device.run(listed, faces, first, points, sheet, 0, pairs, sides)
        device.run(listed, edges, second, line, line, faces, pairs, sides)
        return Near(low, high, pairs, sides, faces, faces + edges, self.ruled)

    def crossing(self, x):
        self._boxed(x, device.zeros(0, Vector), device.zeros(0, f), 0.0)
        keys, many = self._met(2, EDGES, FACES)
        keys = keys.numpy()[:many]
        return np.stack([keys >> 32, keys & 0xFFFFFFFF], axis=1)

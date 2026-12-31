import warp as wp

from . import device
from .elements import Vector, f


@wp.struct
class Closed:
    faces: wp.array2d(dtype=wp.int32)
    which: wp.array(dtype=wp.int32)
    middle: wp.array(dtype=Vector)
    nodes: wp.array2d(dtype=wp.int32)
    share: wp.array2d(dtype=f)


@wp.func
def seen(s: Closed, x: wp.array(dtype=Vector), t: int, i: int):
    return x[s.faces[t, i % 3]] - s.middle[s.which[t]]


@device.kernel
def enclosed(s: Closed, x: wp.array(dtype=Vector), volume: wp.array(dtype=f)):
    t = wp.tid()
    wp.atomic_add(volume, s.which[t], wp.dot(seen(s, x, t, 0), wp.cross(seen(s, x, t, 1), seen(s, x, t, 2))) / f(6.0))


@device.kernel
def pressed(
    volume: wp.array(dtype=f), rest: wp.array(dtype=f), stiff: f, lent: wp.array(dtype=f), push: wp.array(dtype=f)
):
    k = wp.tid()
    push[k] = stiff * (volume[k] / rest[k] - f(1.0)) + lent[k]


@device.kernel
def filled(target: wp.array(dtype=f), firm: wp.array(dtype=f), total: wp.array(dtype=f), pressure: wp.array(dtype=f)):
    m = wp.tid()
    pressure[m] = firm[m] * (total[m] - target[m])


@device.kernel
def pushing(
    s: Closed,
    x: wp.array(dtype=Vector),
    push: wp.array(dtype=f),
    pushed: wp.array(dtype=Vector),
    slopes: wp.array2d(dtype=Vector),
):
    t = wp.tid()
    for i in range(3):
        slope = wp.cross(seen(s, x, t, i + 1), seen(s, x, t, i + 2)) / f(6.0)
        if slopes.shape[0] == 0:
            wp.atomic_add(pushed, s.faces[t, i], push[s.which[t]] * slope)
            continue
        for c in range(4):
            node = s.nodes[s.faces[t, i], c]
            if node >= 0:
                wp.atomic_add(slopes, s.which[t], node, s.share[s.faces[t, i], c] * slope)


@device.kernel
def turning(
    s: Closed,
    x: wp.array(dtype=Vector),
    push: wp.array(dtype=f),
    moved: wp.array(dtype=Vector),
    pushed: wp.array(dtype=Vector),
):
    t = wp.tid()
    for i in range(3):
        j = (i + 1) % 3
        z = push[s.which[t]] / f(6.0) * seen(s, x, t, i + 2)
        wp.atomic_add(pushed, s.faces[t, i], wp.cross(moved[s.faces[t, j]], z))
        wp.atomic_add(pushed, s.faces[t, j], -wp.cross(moved[s.faces[t, i]], z))


@device.kernel
def carried(
    nodes: wp.array2d(dtype=wp.int32),
    share: wp.array2d(dtype=f),
    x: wp.array(dtype=Vector),
    out: wp.array(dtype=Vector),
):
    p = wp.tid()
    total = Vector()
    for c in range(4):
        if nodes[p, c] >= 0:
            total += share[p, c] * x[nodes[p, c]]
    out[p] = total


@device.kernel
def handed_down(
    nodes: wp.array2d(dtype=wp.int32),
    share: wp.array2d(dtype=f),
    pushed: wp.array(dtype=Vector),
    out: wp.array(dtype=Vector),
):
    p = wp.tid()
    for c in range(4):
        if nodes[p, c] >= 0 and share[p, c] != f(0.0):
            wp.atomic_add(out, nodes[p, c], share[p, c] * pushed[p])

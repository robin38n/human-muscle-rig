from dataclasses import dataclass, replace

import numpy as np
import warp as wp

from . import device
from .elements import ENERGY, Vector, f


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
    volume: wp.array(dtype=f),
    rest: wp.array(dtype=f),
    stiff: f,
    lent: wp.array(dtype=f),
    told: wp.array(dtype=f),
    push: wp.array(dtype=f),
):
    k = wp.tid()
    off = volume[k] / rest[k] - f(1.0)
    push[k] = stiff * off + lent[k]
    wp.atomic_add(told, ENERGY, (f(0.5) * stiff * off + lent[k]) * rest[k] * off)


@device.kernel
def filled(
    volume: wp.array(dtype=f),
    base: wp.array(dtype=f),
    target: wp.array(dtype=f),
    firm: wp.array(dtype=f),
    told: wp.array(dtype=f),
    pressure: wp.array(dtype=f),
):
    m = wp.tid()
    change = volume[m] - target[m]
    pressure[m] = firm[m] * change
    wp.atomic_add(told, ENERGY, pressure[m] * (base[m] - target[m] - f(0.5) * change))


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


@dataclass
class Enclosures(device.Sent):
    faces: np.ndarray
    which: np.ndarray
    rest: np.ndarray
    middle: np.ndarray = None
    beyond: np.ndarray = None

    @classmethod
    def of(cls, X, surfaces):
        own = [F for F in surfaces if F is not None]
        faces, which = (
            np.concatenate([np.zeros((0, 3), np.int64), *own]),
            np.repeat(np.arange(len(own)), np.array([len(F) for F in own], int)),
        )
        out = cls(faces, which, np.ones(len(own)))
        out.rest = out.volumes(X)
        return out

    def __len__(self):
        return len(self.rest)

    def _middle(self, P):
        if self.middle is not None:
            return self.middle
        return P[self.faces[np.searchsorted(self.which, np.arange(len(self))), 0]]

    def closed(self, P):
        s = Closed()
        s.faces, s.which = self.sent("faces", self.faces, wp.int32), self.sent("which", self.which, wp.int32)
        s.middle = device.given(self._middle(P), Vector)
        return s

    def _measured(self, s, x):
        volume = device.zeros(len(self), f) if self.beyond is None else device.given(self.beyond, f)
        device.run(enclosed, len(self.faces), s, x, volume)
        return volume

    def volumes(self, P):
        return self._measured(self.closed(P), device.given(P, Vector)).numpy()

    def press(self, s, x, stiff, lent, told, pushed):
        push = device.empty(len(self), f)
        given = self.sent("rest", self.rest, f), stiff, device.given(lent, f), told, push
        device.run(pressed, len(self), self._measured(s, x), *given)
        device.run(pushing, len(self.faces), s, x, push, pushed, device.zeros((0, 0), Vector))
        return push

    def part(self, goes, number, P):
        some = goes[self.faces].any(1)
        kept, which = np.unique(self.which[some], return_inverse=True)
        out = Enclosures(self.faces[some], which, self.rest[kept], self._middle(P)[kept])
        beyond = self.volumes(P)[kept] - out.volumes(P)
        return replace(out, faces=number[out.faces], beyond=beyond), kept

import itertools
from dataclasses import dataclass

import numpy as np
import warp as wp

from . import device, elements
from .elements import FLAT as FLAT
from .elements import KUHN, SHARP, SOFT, Matrix, Vector, f
from .elements import SPARE as SPARE
from .elements import TOE as TOE
from .volumes import filled

CORNERS = np.array(list(itertools.product((0, 1), repeat=3)))
ODD = (1, 2, 5)
FIELDS = {
    "volume": ("volume", f), "shape": ("S", Matrix), "fibres": ("a", Vector), "strength": ("k", f), "bulk": ("bulk", f),
    "loose": ("loose", f), "firm": ("firm", f), "padding": ("padding", f), "lift": ("lift", f), "lifts": ("lifts", f),
    "corners": ("corners", wp.int32), "inverse": ("inverse", Matrix),
}  # fmt: skip


def locate(u):
    order = np.argsort(-u, axis=1, kind="stable")
    high, middle, low = np.take_along_axis(u, order, axis=1).T
    shares = np.stack([1 - high, high - middle, middle - low, low], axis=1)
    number = np.array([0, 1, 2, 3, 4, 5])[2 * order[:, 0] + (order[:, 1] > order[:, 2])]
    odd = np.isin(number, ODD)
    shares[odd] = shares[odd][:, [0, 2, 1, 3]]
    return number, shares


@dataclass
class Cells(device.Sent):
    X: np.ndarray
    corners: np.ndarray
    volume: np.ndarray
    S: np.ndarray
    a: np.ndarray
    k: np.ndarray
    bulk: np.ndarray
    loose: np.ndarray
    firm: np.ndarray = None
    lift: np.ndarray = None
    lifts: np.ndarray = None
    padding: np.ndarray = None

    def __post_init__(self):
        self.corners, many = np.ascontiguousarray(self.corners, np.int64), len(self.corners)
        for name, shape in (("firm", many), ("lift", many), ("lifts", (many, 6)), ("padding", (many, 6))):
            if getattr(self, name) is None:
                setattr(self, name, np.zeros(shape))
        on = self.volume > 0
        at = self.X[self.corners][:, KUHN]
        edges = np.where(on[..., None, None], at[:, :, 1:] - at[:, :, :1], np.eye(3))
        self.inverse = np.ascontiguousarray(np.swapaxes(np.linalg.inv(edges), -1, -2))
        self.whole = np.where(on, np.linalg.det(edges) / 6, 0.0)
        if (self.whole[on] <= 0).any():
            raise ValueError("a tetrahedron lies inside out at rest")

    def support(self, stress):
        extra = np.maximum(0, self.whole - self.volume)
        self.padding = stress * np.divide(extra, self.volume, out=np.zeros_like(extra), where=self.volume > 0)

    def part(self, cubes, corners):
        out = object.__new__(Cells)
        for name in ("whole", *(own for own, _ in FIELDS.values())):
            setattr(out, name, np.ascontiguousarray(getattr(self, name)[cubes]))
        out.corners = np.ascontiguousarray(corners)
        return out

    @property
    def cubes(self):
        out = elements.Cubes()
        for name, (own, kind) in FIELDS.items():
            setattr(out, name, self.sent(name, getattr(self, own), kind))
        return out

    def _gathering(self, nodes):
        if getattr(self, "_corner", None) is None:
            on = np.flatnonzero(self.corners.ravel() >= 0)
            node = self.corners.ravel()[on]
            first = np.concatenate([[0], np.cumsum(np.bincount(node, minlength=nodes))])
            self._corner = first, on[np.argsort(node, kind="stable")]
        return tuple(self.sent(name, own, wp.int32) for name, own in zip(("first", "corner"), self._corner))

    def press(self, x, lift, told, out):
        many = len(self.corners)
        each, force = device.empty(many, f), device.empty((many, 8), Vector)
        device.run(elements.forces, many, self.cubes, x, lift, each, force)
        device.run(elements.gathered, len(x), *self._gathering(len(x)), force, told, out)
        return each

    def bend(self, x, lift, sharp, soft):
        many, count = len(self.corners), device.zeros(1, wp.int32)
        K = [device.empty((many if asked else 0, 36), Matrix) for asked in (sharp, soft)]
        crooked, given = device.empty(6 * many if soft else 0, wp.int32), (self.cubes, x, lift)
        asked = SHARP * sharp + SOFT * soft
        device.listed(elements.stiffen, many, *given, asked, *K, count=count, lists=[crooked])
        if soft:
            bent = device.number(count)
            cube = lambda: crooked.numpy()[:bent] // 6  # noqa: E731
            device.run(elements.straighten, bent, *given, crooked, K[1], owner=cube)
        return K


def gradients(cells, x, some=slice(None)):
    at = x[cells.corners[some]][:, KUHN]
    F = np.einsum("ctai,ctaj->ctij", at[:, :, 1:] - at[:, :, :1], cells.inverse[some])
    return np.where((cells.volume[some] > 0)[..., None, None], F, np.eye(3))


def tet_gradients(cells, x, selected):
    cube, tet = np.divmod(selected, 6)
    points = x[cells.corners[cube[:, None], KUHN[tet]]]
    F = np.einsum("nai,naj->nij", points[:, 1:] - points[:, :1], cells.inverse[cube, tet])
    return np.where((cells.volume[cube, tet] > 0)[:, None, None], F, np.eye(3))


def stretches(cells, x, ways=None):
    out = device.empty((len(cells.corners), 6), Vector)
    along = device.zeros(out.shape, Vector) if ways is None else cells.sent("ways", ways, Vector)
    device.run(elements.stretches, len(out), cells.cubes, device.given(x, Vector), along, out)
    J, long, _ = np.moveaxis(out.numpy(), 2, 0)
    return J, long


def volumes(cells, x):
    J = stretches(cells, x)[0]
    return J, (cells.volume * J).sum(1) / cells.volume.sum(1)


def straying(cells, x):
    out = device.empty((len(cells.corners), 6), f)
    device.run(elements.strays, len(out), cells.cubes, device.given(x, Vector), out)
    return out.numpy()


@dataclass
class Content(device.Sent):
    index: np.ndarray
    share: np.ndarray
    rest: np.ndarray
    base: np.ndarray
    target: np.ndarray

    @classmethod
    def of(cls, cells, first, gives):
        body = np.repeat(np.arange(len(first) - 1), np.diff(first))
        on = np.zeros(len(first) - 1, bool)
        on[body[gives < 1]] = True
        if not on.any():
            return None
        index = np.where(on, on.cumsum() - 1, -1)[body].astype(np.int64)
        share = np.divide(cells.volume, 6 * cells.whole, out=np.zeros_like(cells.volume), where=cells.whole > 0)
        rest = np.bincount(body, cells.volume.sum(1), minlength=len(on))[on]
        return cls(index, share, rest, rest, rest)

    def measured(self, cells, x, slopes=None):
        volume = device.zeros(len(self.rest), f)
        slopes = device.zeros((0, 0), Vector) if slopes is None else slopes
        given = self.sent("share", self.share, f), self.sent("index", self.index, wp.int32), volume, slopes
        device.run(elements.contained, len(self.index), cells.cubes.corners, x, *given)
        return volume

    def press(self, cells, x, bulk, told):
        pressure, lift = device.empty(len(self.rest), f), device.empty(len(self.index), f)
        given = (self.sent(name, getattr(self, name), f) for name in ("base", "target"))
        firm = device.given(bulk / self.rest, f)
        device.run(filled, len(self.rest), self.measured(cells, x), *given, firm, told, pressure)
        device.run(
            elements.lifted, len(lift), cells.cubes.lift, self.sent("index", self.index, wp.int32), pressure, lift
        )
        return lift

    def part(self, cells, x, cubes, local, y):
        which = self.index[cubes]
        muscles = np.unique(which[which >= 0])
        if not len(muscles):
            return None
        to = np.full(len(self.rest) + 1, -1, np.int64)
        to[muscles] = np.arange(len(muscles))
        index = to[which]
        base = np.bincount(index[index >= 0], local.volume[index >= 0].sum(1), minlength=len(muscles))
        sub = Content(index, self.share[cubes], self.rest[muscles], base, self.target[muscles])
        now = (own.measured(c, device.given(at, Vector)).numpy() for own, c, at in ((sub, local, y), (self, cells, x)))
        sub.target = sub.target + next(now) - next(now)[muscles]
        return sub

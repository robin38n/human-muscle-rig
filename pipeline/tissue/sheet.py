from dataclasses import dataclass

import numpy as np

from .. import meshops
from . import layers
from .contact import Arms
from .elements import f


@dataclass
class Sheet:
    faces: np.ndarray
    inverse: np.ndarray
    volume: np.ndarray
    thick: float
    mu: float
    hinges: np.ndarray
    angle: np.ndarray
    stiff: np.ndarray

    @classmethod
    def of(cls, V, F, thick, mu):
        a, b, c = (V[F[:, k]] for k in range(3))
        u, v = b - a, c - a
        long = np.linalg.norm(u, axis=1)
        along = np.einsum("ij,ij->i", u, v) / long
        area = np.linalg.norm(np.cross(u, v), axis=1) / 2
        edges = np.zeros((len(F), 2, 2))
        edges[:, 0, 0], edges[:, 0, 1], edges[:, 1, 1] = long, along, 2 * area / long
        pairs, sides = meshops.adjacent(F)
        across = [F[sides[:, k]].sum(1) - pairs.sum(1) for k in (0, 1)]
        first = F[sides[:, 0]]
        forth = ((first == pairs[:, :1]) & (np.roll(first, -1, 1) == pairs[:, 1:])).any(1)
        pairs = np.where(forth[:, None], pairs, pairs[:, ::-1])
        hinges = np.stack([pairs[:, 0], pairs[:, 1], *across], axis=1).astype(np.int64)
        size = ((V[pairs[:, 1]] - V[pairs[:, 0]]) ** 2).sum(1)
        plate = mu * thick**3 / 3
        stiff = size / (area[sides[:, 0]] + area[sides[:, 1]]) * plate / 2
        faces = np.ascontiguousarray(F, np.int64)
        return cls(faces, np.linalg.inv(edges), area * thick, thick, mu, hinges, _angles(V[hinges]), stiff)


def _angles(x):
    e = x[:, 1] - x[:, 0]
    a, b = np.cross(e, x[:, 2] - x[:, 0]), np.cross(x[:, 3] - x[:, 0], e)
    dot = lambda p, q: np.einsum("ij,ij->i", p, q)  # noqa: E731
    return np.arctan2(dot(np.cross(a, b), e) / np.sqrt(dot(e, e)), dot(a, b))


@dataclass
class Membrane(layers.Layer):
    pairs: np.ndarray
    inverse: np.ndarray
    scale: np.ndarray
    kernel, kinds = layers.taut, {"inverse": layers.Flat, "scale": f}

    @classmethod
    def of(cls, sheet):
        return cls(np.ascontiguousarray(sheet.faces[:, [0, 1, 2, 2]]), sheet.inverse, sheet.volume * sheet.mu)


class Stretch(Membrane):
    kernel, curves = layers.stretch, 2


@dataclass
class Fold(layers.Layer):
    pairs: np.ndarray
    angle: np.ndarray
    stiff: np.ndarray
    kernel, kinds = layers.bend, {"angle": f, "stiff": f}

    @classmethod
    def of(cls, sheet):
        return cls(sheet.hinges, sheet.angle, sheet.stiff)


@dataclass
class Epimysium(layers.Layer):
    pairs: np.ndarray
    shares: np.ndarray
    least: np.ndarray
    firm: np.ndarray
    kernel, kinds = layers.folds, {"shares": Arms, "least": f, "firm": f}

    @classmethod
    def of(cls, V, F, own, thick, mu):
        whole = Sheet.of(V, F, thick, mu)
        some = own[whole.hinges].any(1)
        pairs = np.ascontiguousarray(whole.hinges[some])
        a, b, c, d = (V[pairs[:, k]] for k in range(4))

        def cot(u, v):
            return np.einsum("ij,ij->i", u, v) / np.linalg.norm(np.cross(u, v), axis=1)

        (ac, ad), (bc, bd) = (cot(b - a, q - a) for q in (c, d)), (cot(a - b, q - b) for q in (c, d))
        shares = np.stack([bc + bd, ac + ad, -ac - bc, -ad - bd], axis=1)
        least = np.linalg.norm(np.einsum("hk,hki->hi", shares, V[pairs]), axis=1)
        return cls(pairs, shares, least, 2 * whole.stiff[some] / ((b - a) ** 2).sum(1))


@dataclass
class Bonds(layers.Layer):
    pairs: np.ndarray
    firm: np.ndarray
    kernel, kinds = layers.bonds, {"firm": f}

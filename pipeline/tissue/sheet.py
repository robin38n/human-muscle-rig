from dataclasses import dataclass, replace

import numpy as np

from .. import meshops
from . import law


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
        out = cls(np.ascontiguousarray(F, np.int64), np.linalg.inv(edges), area * thick, thick, mu, hinges, None, stiff)
        out.angle = _angles(V[hinges])[0]
        return out

    def growth(self, P):
        F = self._gradient(P)
        return np.sqrt(np.linalg.det(np.swapaxes(F, 1, 2) @ F))

    def _gradient(self, P):
        at = P[self.faces]
        return np.stack([at[:, 1] - at[:, 0], at[:, 2] - at[:, 0]], axis=2) @ self.inverse


def stretch(sheet, P, stiffness=True, project=True):
    F = sheet._gradient(P)
    C = np.swapaxes(F, 1, 2) @ F
    D = np.linalg.det(C)
    if D.min(initial=1) <= 0:
        return np.inf, None, None
    back = np.linalg.inv(C)
    scale = sheet.mu * sheet.volume
    energy = float((0.5 * scale * (np.trace(C, axis1=1, axis2=2) + 1 / D - 3)).sum())
    S = F @ back / D[:, None, None]
    N = np.concatenate([-sheet.inverse.sum(1, keepdims=True), sheet.inverse], axis=1)
    gradient = np.einsum("f,fij,faj->fai", scale, F - S, N)
    if not stiffness:
        return energy, gradient, None
    n = len(F)
    FB = F @ back
    FBF = FB @ np.swapaxes(F, 1, 2)
    invD = (1 / D)[:, None, None, None, None]
    eye3, eye2 = np.eye(3)[None, :, None, :, None], np.eye(2)[None, None, :, None, :]
    B_ = back[:, None, :, None, :]
    A = (
        eye3 * (eye2 - B_ * invD)
        + (
            FBF[:, :, None, :, None] * B_
            + FB[:, :, None, None, :] * np.swapaxes(FB, 1, 2)[:, None, :, :, None]
            + 2 * FB[:, :, :, None, None] * FB[:, None, None, :, :]
        )
        * invD
    )
    A = A.reshape(n, 6, 6)
    Nt = np.swapaxes(N, 1, 2)

    def carried(A):
        T = (N[:, None] @ A.reshape(n, 3, 2, 6)).reshape(n, 27, 2)
        K = (T @ Nt).reshape(n, 3, 3, 3, 3).transpose(0, 2, 1, 4, 3).reshape(n, 9, 9)
        return scale[:, None, None] * K

    if project is None:
        return energy, gradient, (carried(law.positive(A)), carried(A))
    return energy, gradient, carried(law.positive(A) if project else A)


def _angles(x):
    e = x[:, 1] - x[:, 0]
    a, b = np.cross(e, x[:, 2] - x[:, 0]), np.cross(x[:, 3] - x[:, 0], e)
    dot = lambda p, q: np.einsum("ij,ij->i", p, q)  # noqa: E731
    long = np.sqrt(dot(e, e))
    angle = np.arctan2(dot(np.cross(a, b), e) / long, dot(a, b))
    a, b = a / dot(a, a)[:, None], b / dot(b, b)[:, None]
    along = lambda i, j: (dot(x[:, i] - x[:, j], e) / long)[:, None]  # noqa: E731
    g = np.stack([along(2, 1) * a + along(3, 1) * b, -along(2, 0) * a - along(3, 0) * b, long[:, None] * a,
                  long[:, None] * b], axis=1)  # fmt: skip
    return angle, -g


def bend(sheet, P, stiffness=True):
    angle, g = _angles(P[sheet.hinges])
    off = (angle - sheet.angle + np.pi) % (2 * np.pi) - np.pi
    energy, gradient = float((sheet.stiff * off**2).sum()), (2 * sheet.stiff * off)[:, None, None] * g
    if not stiffness:
        return energy, gradient, None
    flat = g.reshape(-1, 12)
    return energy, gradient, (2 * sheet.stiff)[:, None, None] * flat[:, :, None] * flat[:, None, :]


@dataclass
class Epimysium:
    pairs: np.ndarray
    shares: np.ndarray
    least: np.ndarray
    firm: np.ndarray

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

    def pressed(self, P, stiffness=True):
        way = np.einsum("hk,hki->hi", self.shares, P[self.pairs])
        long = np.maximum(np.linalg.norm(way, axis=1), 1e-300)
        over, way = np.maximum(long - self.least, 0.0), way / long[:, None]
        energy = 0.5 * float((self.firm * over**2).sum())
        g = self.shares[:, :, None] * ((self.firm * over)[:, None] * way)[:, None]
        if not stiffness:
            return energy, g, None
        along = way[:, :, None] * way[:, None]
        own = (over / long)[:, None, None] * (np.eye(3) - along) + (over > 0)[:, None, None] * along
        factor = (self.firm[:, None] * self.shares)[:, :, None] * self.shares[:, None, :]
        H = np.einsum("hab,hij->haibj", factor, own)
        return energy, g, H.reshape(-1, 12, 12)

    def part(self, goes, number):
        own = goes[self.pairs].any(1)
        its = {k: getattr(self, k)[own] for k in ("shares", "least", "firm")}
        return replace(self, pairs=np.ascontiguousarray(number[self.pairs[own]]), **its) if own.any() else None

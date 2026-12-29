"""Thin tissue as a shell with a thickness: fasciae and flat tendons (ADR 64, specification 2.1).

A mesh of triangles that resists being stretched in its plane and being bent. The stretch is that of a thin layer which
keeps its volume, W = mu/2 (tr C + 1/det C - 3) a rest volume, with C the metric of the triangle: where its surface
grows by J_A it is thinner by as much, t = t0 / J_A. The bend is that of a hinge at every edge between two triangles, by
how far its angle is off that at rest (Grinspun 2003). The points of the mesh are its nodes. Stretch has its exact
tangent, the bend the part of it that is never negative.
"""

from dataclasses import dataclass, replace

import numpy as np

from .. import meshops
from . import law


@dataclass
class Sheet:
    faces: np.ndarray  # (f, 3)
    inverse: np.ndarray  # (f, 2, 2) of the edges at rest, in the plane of each triangle
    volume: np.ndarray  # (f,) at rest
    thick: float  # metres at rest
    mu: float  # Pa
    hinges: np.ndarray  # (h, 4) an edge and the points across from it on either side
    angle: np.ndarray  # (h,) at rest
    stiff: np.ndarray  # (h,) J, energy of a hinge a squared radian

    @classmethod
    def of(cls, V, F, thick, mu):
        a, b, c = (V[F[:, k]] for k in range(3))
        u, v = b - a, c - a
        long = np.linalg.norm(u, axis=1)
        along = np.einsum("ij,ij->i", u, v) / long
        area = np.linalg.norm(np.cross(u, v), axis=1) / 2
        edges = np.zeros((len(F), 2, 2))  # columns the two edges
        edges[:, 0, 0], edges[:, 0, 1], edges[:, 1, 1] = long, along, 2 * area / long
        pairs, sides = meshops.adjacent(F)
        across = [F[sides[:, k]].sum(1) - pairs.sum(1) for k in (0, 1)]
        # the first triangle runs along the edge as it is written, the second against it
        first = F[sides[:, 0]]
        forth = ((first == pairs[:, :1]) & (np.roll(first, -1, 1) == pairs[:, 1:])).any(1)
        pairs = np.where(forth[:, None], pairs, pairs[:, ::-1])
        hinges = np.stack([pairs[:, 0], pairs[:, 1], *across], axis=1).astype(np.int64)
        size = ((V[pairs[:, 1]] - V[pairs[:, 0]]) ** 2).sum(1)
        # bending stiffness of a layer that keeps its volume: E t^3 / (12 (1 - nu^2)) with E = 3 mu and nu = 1/2; shared
        # out so that a plate rolled across rows of edges costs what it should
        plate = mu * thick**3 / 3
        stiff = size / (area[sides[:, 0]] + area[sides[:, 1]]) * plate / 2
        out = cls(np.ascontiguousarray(F, np.int64), np.linalg.inv(edges), area * thick, thick, mu, hinges, None, stiff)
        out.angle = _angles(V[hinges])[0]
        return out

    def growth(self, P):
        """How much larger (f,) each triangle is than at rest, J_A; it is as much thinner."""
        F = self._gradient(P)
        return np.sqrt(np.linalg.det(np.swapaxes(F, 1, 2) @ F))

    def _gradient(self, P):
        at = P[self.faces]
        return np.stack([at[:, 1] - at[:, 0], at[:, 2] - at[:, 0]], axis=2) @ self.inverse


def stretch(sheet, P, stiffness=True, project=True):
    """(energy, gradient (f, 3, 3), stiffness (f, 9, 9)) of the triangles for points P; the energy is infinite where one
    has no area left. With `project` None both stiffnesses, that without negative eigenvalues and the exact one."""
    F = sheet._gradient(P)
    C = np.swapaxes(F, 1, 2) @ F
    D = np.linalg.det(C)
    if D.min(initial=1) <= 0:
        return np.inf, None, None
    back = np.linalg.inv(C)
    scale = sheet.mu * sheet.volume
    energy = float((0.5 * scale * (np.trace(C, axis1=1, axis2=2) + 1 / D - 3)).sum())
    S = F @ back / D[:, None, None]
    N = np.concatenate([-sheet.inverse.sum(1, keepdims=True), sheet.inverse], axis=1)  # (f, 3, 2) of the corners
    gradient = np.einsum("f,fij,faj->fai", scale, F - S, N)
    if not stiffness:
        return energy, gradient, None
    n = len(F)
    FB = F @ back  # (n, 3, 2)
    FBF = FB @ np.swapaxes(F, 1, 2)  # (n, 3, 3)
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
    Nt = np.swapaxes(N, 1, 2)  # (n, 2, 3)

    def carried(A):
        T = (N[:, None] @ A.reshape(n, 3, 2, 6)).reshape(n, 27, 2)
        K = (T @ Nt).reshape(n, 3, 3, 3, 3).transpose(0, 2, 1, 4, 3).reshape(n, 9, 9)
        return scale[:, None, None] * K

    if project is None:
        return energy, gradient, (carried(law.positive(A)), carried(A))
    return energy, gradient, carried(law.positive(A) if project else A)


def _angles(x):
    """The angle (h,) at each hinge x (h, 4, 3) and its gradient (h, 4, 3)."""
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
    """(energy, gradient (h, 4, 3), stiffness (h, 12, 12)) of the hinges for points P."""
    angle, g = _angles(P[sheet.hinges])
    off = (angle - sheet.angle + np.pi) % (2 * np.pi) - np.pi
    energy, gradient = float((sheet.stiff * off**2).sum()), (2 * sheet.stiff * off)[:, None, None] * g
    if not stiffness:
        return energy, gradient, None
    flat = g.reshape(-1, 12)
    return energy, gradient, (2 * sheet.stiff)[:, None, None] * flat[:, :, None] * flat[:, None, :]


@dataclass
class Epimysium:
    """What the layer round a muscle has against being creased, without any share in how it is drawn out. At every edge
    between two triangles the four points round it are weighed so that they add up to nothing where the two are flat and
    to the more the further they are bent (Bergou 2006). What of that is beyond the most at rest costs as in a hinge. It
    is a length, so its stiffness is exact and hardly changes: a hinge's own angle turns fast where a triangle is thin,
    as they are in flesh that is squeezed out, and the way to rest took many times as long."""

    pairs: np.ndarray  # (h, 4) an edge and the points across from it on either side
    shares: np.ndarray  # (h, 4)
    least: np.ndarray  # (h,) metres, what they add up to at rest
    firm: np.ndarray  # (h,) N/m

    @classmethod
    def of(cls, V, F, own, thick, mu):
        """That of the edges of the surface (V, F) with one of its `own` points (p,) round them."""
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
        """(energy, forces (h, 4, 3), stiffness (h, 12, 12)) with the points at P."""
        way = np.einsum("hk,hki->hi", self.shares, P[self.pairs])
        long = np.maximum(np.linalg.norm(way, axis=1), 1e-300)
        over, way = np.maximum(long - self.least, 0.0), way / long[:, None]
        energy = 0.5 * float((self.firm * over**2).sum())
        g = self.shares[:, :, None] * ((self.firm * over)[:, None] * way)[:, None]
        if not stiffness:
            return energy, g, None
        along = way[:, :, None] * way[:, None]
        own = (over / long)[:, None, None] * (np.eye(3) - along) + (over > 0)[:, None, None] * along
        # Each pair of points shares one factor across all nine entries of its block.
        factor = (self.firm[:, None] * self.shares)[:, :, None] * self.shares[:, None, :]
        H = np.einsum("hab,hij->haibj", factor, own)
        return energy, g, H.reshape(-1, 12, 12)

    def part(self, goes, number):
        """That of the edges with a point that `goes` (p,), by the new `number` (p,) of each point."""
        own = goes[self.pairs].any(1)
        its = {k: getattr(self, k)[own] for k in ("shares", "least", "firm")}
        return replace(self, pairs=np.ascontiguousarray(number[self.pairs[own]]), **its) if own.any() else None

from dataclasses import dataclass

import numpy as np

from .. import native


@dataclass
class Membrane:
    pairs: np.ndarray
    inverse: np.ndarray
    scale: np.ndarray

    @classmethod
    def of(cls, on):
        return cls(np.ascontiguousarray(on.faces[:, [0, 1, 2, 2]]), on.inverse, on.volume * on.mu)

    def part(self, goes, number):
        hit = goes[self.pairs].any(1)
        if hit.any():
            return Membrane(np.ascontiguousarray(number[self.pairs[hit]]), self.inverse[hit], self.scale[hit])

    def pressed(self, P, stiffness=True):
        kernel = native.compiled("membrane", "taut")
        if kernel is None:
            return self._pressed(P, stiffness)
        g = np.zeros((len(self.pairs), 4, 3))
        H = np.zeros((len(g) if stiffness else 0, 12, 12))
        energy = kernel(np.ascontiguousarray(P, dtype=np.float64), self.pairs, self.inverse, self.scale, g, H)
        return energy, g, H if stiffness else None

    def _pressed(self, P, stiffness):
        a, b, c = np.moveaxis(P[self.pairs[:, :3]], 1, 0)
        F = np.einsum("fai,fij->faj", np.stack([b - a, c - a], axis=-1), self.inverse)
        change = np.einsum("fai,faj->fij", F, F) - np.eye(2)
        strain, axes = np.linalg.eigh(change)
        pull = np.maximum(0, strain)
        scale = self.scale / 2
        energy = np.einsum("f,fi,fi->", scale, pull, pull) / 4
        y = F @ axes
        z = np.concatenate([-self.inverse.sum(1, keepdims=True), self.inverse], axis=1) @ axes
        g = np.zeros((len(scale), 4, 3))
        g[:, :3] = np.einsum("f,fi,fai,fri->far", scale, pull, z, y)
        if not stiffness:
            return energy, g, None

        H = np.zeros((len(scale), 12, 12))
        K = np.einsum("f,fi,fai,fbi,rs->farbs", scale, pull, z, z, np.eye(3)).reshape(-1, 9, 9)
        gap = strain[:, 1] - strain[:, 0]
        ratio = np.divide(pull[:, 1] - pull[:, 0], gap, out=(pull[:, 1] > 0).astype(float), where=gap != 0)
        for i, j, weight in [(0, 0, 2 * (pull[:, 0] > 0)), (1, 1, 2 * (pull[:, 1] > 0)), (0, 1, ratio)]:
            row = z[:, :, i, None] * y[:, None, :, j]
            if i != j:
                row += z[:, :, j, None] * y[:, None, :, i]
            row = row.reshape(-1, 9)
            K += np.einsum("f,fi,fj->fij", scale * weight, row, row)
        H[:, :9, :9] = K
        return energy, g, H

import numpy as np
import warp as wp

from pipeline.tissue import cells, device, equilibrium, touch
from pipeline.tissue.elements import ENERGY, Matrix, Vector, f


def whole(blocks):
    many = int(np.sqrt(2 * blocks.shape[1]))
    out = np.zeros((len(blocks), 3 * many, 3 * many))
    for k, (i, j) in enumerate(zip(*np.tril_indices(many))):
        out[:, 3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = blocks[:, k]
        out[:, 3 * j : 3 * j + 3, 3 * i : 3 * i + 3] = np.swapaxes(blocks[:, k], 1, 2)
    return out


def split(H):
    i, j = np.tril_indices(H.shape[1] // 3)
    return np.stack([H[:, 3 * a : 3 * a + 3, 3 * b : 3 * b + 3] for a, b in zip(i, j)], axis=1)


def elements(body, x, stiffness=True, pressure=None):
    told, out, X = device.zeros(3, f), device.zeros(len(x), Vector), device.given(x, Vector)
    lift = device.given(body.lift + (0.0 if pressure is None else pressure), f)
    energy = float(body.press(X, lift, told, out).numpy().sum())
    if not np.isfinite(energy) or not stiffness:
        return energy, out.numpy(), None, None
    exact, soft = (whole(K.numpy()) for K in body.bend(X, lift, True, True))
    return energy, out.numpy(), soft, exact


def layer(one, P, stiffness=True):
    told, pushed, Q = device.zeros(3, f), device.zeros(len(P), Vector), device.given(P, Vector)
    one.press(Q, told, pushed)
    energy = float(told.numpy()[ENERGY])
    return energy, pushed.numpy(), whole(one.bend(Q)[2].numpy()) if stiffness else None


def contacts(on, P, size=1.0):
    told, pushed, Q = device.zeros(3, f), device.zeros(len(P), Vector), device.given(P, Vector)
    on.lists.press(Q, size, told, pushed)
    energy, _, many = told.numpy()
    points, exact, soft = on.lists.bend(Q, size, int(many), True)
    return points.numpy(), float(energy), pushed.numpy(), whole(soft.numpy()), whole(exact.numpy())


def step(on, P, move, bow=None):
    return on.lists.advance(P, move, bow)[0]


def kept(body, x, move):
    told = device.given(np.array([1.0, 0.0]), f)
    given = body.cubes, device.given(x, Vector), device.given(move, Vector)
    device.listed(cells.elements.keeps, len(body.corners), *given, count=told)
    return device.number(told)


def spread(pairs, H, x):
    out = np.zeros_like(x)
    np.add.at(out, pairs, np.einsum("pij,pj->pi", H, x[pairs].reshape(len(pairs), -1)).reshape(*pairs.shape, 3))
    return out


def gathered(matrix, corners, K, families=(), shares=(1.0, 1.0)):
    given = [(device.given(own, wp.int32), *(device.given(split(H), Matrix) for H in both)) for own, *both in families]
    matrix.gather(device.given(corners, wp.int32), [device.given(split(own), Matrix) for own in K], given, shares)
    return matrix


__all__ = [
    "contacts",
    "elements",
    "equilibrium",
    "gathered",
    "kept",
    "layer",
    "split",
    "spread",
    "step",
    "touch",
    "whole",
]

import numpy as np

from .. import meshops

ROUND = 26
ALONG = 0.010
OFF = 0.0012


def sleeve(points, start, stop):
    axis = (stop - start) / np.linalg.norm(stop - start)
    side = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    other = np.cross(axis, side)
    rows = max(int(np.ceil(np.linalg.norm(stop - start) / ALONG)), 2)
    at = np.stack([(points - start) @ e for e in (axis, side, other)], axis=1)
    level, angle = np.linspace(0, np.linalg.norm(stop - start), rows + 1), np.arange(ROUND) * 2 * np.pi / ROUND
    normal, out = np.stack([np.cos(angle), np.sin(angle)], 1), np.empty((rows + 1, ROUND))
    for k, h in enumerate(level):
        near = at[np.abs(at[:, 0] - h) < ALONG, 1:]
        if len(near) < 3:
            raise ValueError("a sleeve finds nothing to go round")
        out[k] = (near @ normal.T).max(0)
    for _ in range(2):
        out[1:-1] = np.maximum(out[1:-1], (out[:-2] + 2 * out[1:-1] + out[2:]) / 4)
    out += OFF
    before, turn = np.roll(out, 1, axis=1), np.sin(2 * np.pi / ROUND)
    last = np.roll(normal, 1, axis=0)
    flat = np.stack([before * normal[:, 1] - out * last[:, 1], out * last[:, 0] - before * normal[:, 0]], axis=2) / turn
    V = start + level[:, None, None] * axis + flat[..., :1] * side + flat[..., 1:] * other
    V = V.reshape(-1, 3)
    a = (np.arange(rows)[:, None] * ROUND + np.arange(ROUND)).ravel()
    b = (np.arange(rows)[:, None] * ROUND + (np.arange(ROUND) + 1) % ROUND).ravel()
    even = (np.arange(rows)[:, None] + np.arange(ROUND)).ravel() % 2 == 0
    one = np.where(even[:, None], np.stack([a, b, b + ROUND], 1), np.stack([a, b, a + ROUND], 1))
    two = np.where(even[:, None], np.stack([a, b + ROUND, a + ROUND], 1), np.stack([b, b + ROUND, a + ROUND], 1))
    F = np.concatenate([one, two])
    if (meshops.vertex_normals(V, F) * (V.mean(0) - V)).sum() < 0:
        F = F[:, [0, 2, 1]]
    rim = np.zeros(len(V), bool)
    rim[:ROUND] = rim[-ROUND:] = True
    return V, F, rim


def edge(far):
    rows = far.reshape(-1, ROUND)
    held = np.zeros(rows.shape, bool)
    held[np.arange(len(rows)), rows.argmin(1)] = True
    return held.ravel()

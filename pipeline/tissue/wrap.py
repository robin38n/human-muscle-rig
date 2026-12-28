"""The deep fascia of a limb as a sleeve round its muscles (ADR 46).

The figure has no fascia of arm and thigh, and without one a muscle that shortens lifts off the bone. This one is made
up from what is known of any: it lies taut round all muscles of a segment, so across the limb it is their convex hull.
It is held to the segment's bone at its rims, as by the septa between the muscle groups, or along the bone's edge under
the skin (`edge`). It is never shown or exported, and nothing but the form of what lies within asks for it.
"""

import numpy as np

from .. import meshops

ROUND = 26  # sides round the limb
ALONG = 0.010  # metres between its rows
OFF = 0.0012  # metres it lies off the muscles at rest


def sleeve(points, start, stop):
    """(V, F, rim) of a sleeve round `points` (n, 3) along the way from `start` to `stop`; its faces look inwards, where
    the muscles are. Across the limb it has ROUND sides in fixed directions, each as far out as the points ask, so that
    all of them lie within; its corners are where two sides meet."""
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
    for _ in range(2):  # evened out along the limb, never into the muscles
        out[1:-1] = np.maximum(out[1:-1], (out[:-2] + 2 * out[1:-1] + out[2:]) / 4)
    out += OFF
    # the corner between the sides k - 1 and k: n . x = out for both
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
    """Of a sleeve's points the nearest to its bone in every row, by their distances `far` from it."""
    rows = far.reshape(-1, ROUND)
    held = np.zeros(rows.shape, bool)
    held[np.arange(len(rows)), rows.argmin(1)] = True
    return held.ravel()

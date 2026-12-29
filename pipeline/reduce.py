import threading

import numpy as np

from . import native, trace

ROTATION_BOUND = 0.002  # degrees, per joint and frame
TRANSLATION_BOUND = 1e-5  # metres, of the root and frame
SHARE_BOUND = 3e-5  # of a shape, leaving room for the rounding of its moves and for other shapes on the same point


def _angle(a, b):
    """Degrees between the rotations of unit quaternions (rows of the same shape)."""
    dot = np.abs((a * b).sum(-1)).clip(0.0, 1.0)
    return np.degrees(2 * np.arccos(dot))


def slerp(a, b, t):
    dot = (a * b).sum(-1)
    b = np.where((dot < 0)[..., None], -b, b)
    theta = np.arccos(np.abs(dot).clip(0.0, 1.0))
    sine = np.sin(theta)
    flat = sine < 1e-9
    safe = np.where(flat, 1.0, sine)
    wa = np.where(flat, 1 - t, np.sin((1 - t) * theta) / safe)
    wb = np.where(flat, t, np.sin(t * theta) / safe)
    out = wa[..., None] * a + wb[..., None] * b
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def _keys(of, values, bound):
    if len(values) < 2 or (values == values[0]).all():
        return [0]
    values = np.ascontiguousarray(values, np.float64)
    kept = np.zeros(len(values), bool)
    native.compiled("keyed", of)(values, bound, kept)
    return np.flatnonzero(kept).tolist()


def rotation_keys(q, bound=ROTATION_BOUND):
    with _turn:
        return list(_rotation_keys(q.astype(float).tobytes(), bound))


_turn = threading.Lock()


@trace.once
def _rotation_keys(rotations, bound):
    return _keys("rotations", np.frombuffer(rotations).reshape(-1, 4), bound)


def translation_keys(v, bound=TRANSLATION_BOUND):
    return _keys("places", v, bound)


def value_keys(v, bound=SHARE_BOUND):
    """Frames of values v (F, k), each mixed linearly, that stay as keys, every one within `bound`."""
    if len(v) < 2 or (v == v[0]).all():
        return [0]
    return _keys(v, bound, lambda a, b, t: a + (b - a) * t[:, None], lambda e, x: np.abs(e - x).max(axis=-1))


def continuous(q):
    q = np.array(q, np.float64, order="C")
    native.compiled("keyed", "aligned")(q)
    return q


def sample_rotations(times, q, at):
    if len(times) == 1:
        return np.tile(q[0], (len(at), 1))
    i = np.clip(np.searchsorted(times, at, side="right") - 1, 0, len(times) - 2)
    t = np.clip((at - times[i]) / (times[i + 1] - times[i]), 0.0, 1.0)
    return slerp(q[i], q[i + 1], t)


def sample_translations(times, v, at):
    if len(times) == 1:
        return np.tile(v[0], (len(at), 1))
    i = np.clip(np.searchsorted(times, at, side="right") - 1, 0, len(times) - 2)
    t = np.clip((at - times[i]) / (times[i + 1] - times[i]), 0.0, 1.0)[:, None]
    return v[i] * (1 - t) + v[i + 1] * t

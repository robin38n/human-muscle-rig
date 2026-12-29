import threading

import numpy as np

from . import trace

ROTATION_BOUND = 0.002
TRANSLATION_BOUND = 1e-5


def _angle(a, b):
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


def _keys(values, bound, estimate, error):
    last = len(values) - 1
    keep, todo = {0, last}, [(0, last)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        t = (np.arange(a + 1, b) - a) / (b - a)
        worst = error(estimate(values[a], values[b], t), values[a + 1 : b])
        i = int(worst.argmax())
        if worst[i] > bound:
            keep.add(a + 1 + i)
            todo += [(a, a + 1 + i), (a + 1 + i, b)]
    return sorted(keep)


def rotation_keys(q, bound=ROTATION_BOUND):
    if len(q) < 2 or (q == q[0]).all():
        return [0]
    with _turn:
        return list(_rotation_keys(q.astype(float).tobytes(), bound))


_turn = threading.Lock()


@trace.once
def _rotation_keys(rotations, bound):
    return _keys(np.frombuffer(rotations).reshape(-1, 4), bound, slerp, _angle)


def translation_keys(v, bound=TRANSLATION_BOUND):
    if len(v) < 2 or (v == v[0]).all():
        return [0]
    return _keys(v, bound, lambda a, b, t: a + (b - a) * t[:, None], lambda e, x: np.linalg.norm(e - x, axis=-1))


def continuous(q):
    q = q.copy()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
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

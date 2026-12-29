import math

import numpy as np
from scipy.linalg import svd

TOLERANCE = 1e-15
EPS = 2.0**-52
STEP = EPS**0.5
IDENTITY = (0.0, 0.0, 0.0, 1.0)


def multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def turn(axis, angle):
    half = math.radians(angle) / 2
    s = math.sin(half)
    return axis[0] * s, axis[1] * s, axis[2] * s, math.cos(half)


def matrix(q):
    x, y, z, w = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def compose(axes, theta):
    q = IDENTITY
    for axis, angle in zip(axes, theta):
        q = multiply(q, turn(axis, angle))
    return q


def off(axes, q, theta):
    a, b, c, d = compose(axes, theta)
    x, y, z, w = q
    if a * x + b * y + c * z + d * w < 0:
        return [a + x, b + y, c + z, d + w]
    return [a - x, b - y, c - z, d - w]


def least(axes, q):
    first, second = ((*axis, 0.0) for axis in axes)
    (a, b), (c, d) = (
        [sum(x * y for x, y in zip(q, multiply(left, right))) for right in (IDENTITY, second)]
        for left in (IDENTITY, first)
    )
    return math.sqrt(max(0.0, 2 - math.hypot(a + d, b - c) - math.hypot(a - d, b + c)))


def _dot(a, b):
    return float(np.dot(a, b))


def norm(v):
    return math.sqrt(_dot(v, v))


def _slopes(axes, q, theta, f):
    rows = []
    for k, x in enumerate(theta):
        there = x + STEP * (1.0 if x >= 0 else -1.0) * max(1.0, abs(x))
        moved = off(axes, q, [*theta[:k], there, *theta[k + 1 :]])
        rows.append([(a - b) / (there - x) for a, b in zip(moved, f)])
    return np.array(rows).T


def _within(uf, s, V, radius, alpha):
    suf = s * uf
    full_rank = s[-1] > EPS * 4 * s[0]
    if full_rank:
        step = -V.dot(uf / s)
        if norm(step) <= radius:
            return step, 0.0

    def over(alpha):
        denominator = s**2 + alpha
        length = norm(suf / denominator)
        return length - radius, -np.sum(suf**2 / denominator**3) / length

    high, low = norm(suf) / radius, 0.0
    if full_rank:
        phi, slope = over(0.0)
        low = -phi / slope
    elif alpha == 0:
        alpha = max(0.001 * high, (low * high) ** 0.5)
    for _ in range(10):
        if alpha < low or alpha > high:
            alpha = max(0.001 * high, (low * high) ** 0.5)
        phi, slope = over(alpha)
        if phi < 0:
            high = alpha
        ratio = phi / slope
        low = max(low, alpha - ratio)
        alpha -= (phi + radius) * ratio / radius
        if abs(phi) < 0.01 * radius:
            break
    step = -V.dot(suf / (s**2 + alpha))
    return step * (radius / norm(step)), alpha


def angles(axes, q, seed):
    theta = [float(x) for x in seed]
    f = np.array(off(axes, q, theta))
    cost, radius, alpha = 0.5 * _dot(f, f), norm(theta) or 1.0, 0.0
    tried, most = 1, 100 * len(theta)
    while True:
        J = _slopes(axes, q, theta, f.tolist())
        g = J.T.dot(f)
        if np.abs(g).max() < TOLERANCE or tried == most:
            return theta
        U, s, Vt = svd(J, full_matrices=False, check_finite=False)
        uf, V, gain, done = U.T.dot(f), Vt.T, -1.0, False
        while gain <= 0 and tried < most:
            step, alpha = _within(uf, s, V, radius, alpha)
            Js = J.dot(step)
            expected = -(0.5 * _dot(Js, Js) + _dot(step, g))
            new = [x + d for x, d in zip(theta, step.tolist())]
            f_new = np.array(off(axes, q, new))
            tried += 1
            length = norm(step)
            cost_new = 0.5 * _dot(f_new, f_new)
            gain = cost - cost_new
            ratio = gain / expected if expected > 0 else float(expected == gain == 0)
            if (gain < TOLERANCE * cost and ratio > 0.25) or length < TOLERANCE * (TOLERANCE + norm(theta)):
                done = True
                break
            before = radius
            if ratio < 0.25:
                radius = 0.25 * length
            elif ratio > 0.75 and length > 0.95 * radius:
                radius *= 2.0
            alpha *= before / radius
        if gain > 0:
            theta, f, cost = new, f_new, cost_new
        if done:
            return theta

import functools
from typing import NamedTuple

import numpy as np

from . import fit, limits, masses, pose

REACH_STEPS = 30
REACH_STILL = 1e-10
REACH_LONGEST = 0.2
REACH_SLACK = 1e-3
REACH_HALVINGS = 12
REACH_CUT = 1e-6
REACH_MISS = 0.005
REACH_TURN = 3.0


def most():
    return REACH_MISS, REACH_TURN


def leg_joints(skeleton, thigh):
    shin = skeleton.child(thigh)
    return thigh, shin, skeleton.child(shin)


def across(skeleton, heel, ball):
    along = (skeleton.positions[ball.joint] + ball.offset) - (skeleton.positions[heel.joint] + heel.offset)
    out = np.cross([0.0, 1.0, 0.0], along * [1.0, 0.0, 1.0])
    return out / np.linalg.norm(out)


def reach(skeleton, layers, local_q, root, limbs, ranges):
    q, missed, _ = _bend(skeleton, layers, local_q, root, limbs, ranges)
    if problem := _problem(skeleton, missed, q, ranges):
        raise ValueError(problem)
    return q


def _bend(skeleton, layers, local_q, root, limbs, ranges):
    q, missed, angles = np.array(local_q, float), [], []
    for limb in limbs:
        q, off, theta = _reach(skeleton, layers, q, root, limb, ranges)
        missed.append((limb, off))
        angles.append(theta)
    return q, missed, angles


@functools.lru_cache(maxsize=8)
def _coupled(own, ranges):
    return limits.Together(own.it)


def _problem(skeleton, missed, q, ranges):
    for limb, (metres, anchor, degrees) in missed:
        name = skeleton.names[limb.joints[0]]
        if metres > REACH_MISS:
            return f"{name} cannot reach: {anchor} ends {metres * 1000:.1f} mm off its target within the limits"
        if degrees > REACH_TURN:
            part = "the hand" if limb.knee is None else "the sole"
            return f"{name} cannot reach: {part} ends {degrees:.1f} degrees off the turn its hold asks for"
    arms = [limb for limb, _ in missed if limb.knee is None]
    if arms:
        together = _coupled(pose.Own(skeleton), pose.Own(ranges))
        for limb in arms:
            shoulder, elbow = limb.joints[:2]
            name = skeleton.names[shoulder]
            carried = pose.IDENTITY
            for joint in limb.girdle:
                carried = pose.qmul(carried, q[joint])
            bend = pose.decompose(skeleton.axes[skeleton.names[elbow]], q[elbow])["flexion"]
            if rule := together.arm_reach(name, pose.qmul(carried, q[shoulder]), bend):
                return f"{name} cannot reach: the arm exceeds {rule}"
    return None


def settle(skeleton, layers, local_q, turn, root, held, limbs, ranges):
    q, missed, angles = _bend(skeleton, layers, pose.turned(local_q, turn), root, limbs, ranges)
    if max(off[0] for _, off in missed) > SETTLE:
        turn, root, q, missed = _whole(skeleton, layers, local_q, turn, root, held, limbs, ranges, angles)
    if problem := _problem(skeleton, missed, q, ranges):
        raise ValueError(problem)
    return turn, root, q


class Bending:
    def __init__(self, skeleton, q, limb, ranges):
        sk = self.sk = skeleton
        self.limb, self.first = limb, limb.joints[0]
        carried = pose.IDENTITY
        for joint in limb.girdle:
            carried = pose.qmul(carried, q[joint])
        self.back = tuple(pose.qconj(carried).tolist())
        names = self.names = [(j, name) for j in limb.joints for name in sk.axes[sk.names[j]]]
        self.about = np.array([j for j, _ in names])
        self.axes = np.array([sk.axes[sk.names[j]][name] for j, name in names], float)
        self.plain = [(j, self.axes[self.about == j].tolist()) for j in limb.joints]
        own = {j: q[j] for j in limb.joints} | {self.first: pose.qmul(carried, q[self.first])}
        limits = {
            j: {name: ranges.get(sk.names[j], {}).get(name, {}).get("limit", (-np.inf, np.inf)) for name in axes}
            for j, axes in ((j, sk.axes[sk.names[j]]) for j in limb.joints)
        }
        given = {j: pose.decompose(sk.axes[sk.names[j]], own[j], limits[j]) for j in limb.joints}
        self.authored = np.array([given[j].get(name, 0.0) for j, name in names])
        self.low, self.high = np.array([limits[j][name] for j, name in names], float).T
        self.bend = names.index((limb.joints[1], "flexion"))
        self.low[self.bend] = max(self.low[self.bend], min(0.0, self.authored[self.bend]))
        if limb.knee is not None:
            self.turn = names.index((limb.knee, "rotation"))

    def bounds(self, theta):
        if self.limb.knee is None:
            return self.low, self.high
        lo, hi = self.low.copy(), self.high.copy()
        share = min(1.0, max(0.0, theta[self.bend]) / KNEE_LOCK)
        lo[self.turn], hi[self.turn] = self.low[self.turn] * share, self.high[self.turn] * share
        return lo, hi

    def rotations(self, theta):
        theta, out = theta.tolist(), []
        for j, axes in self.plain:
            angles, theta = theta[: len(axes)], theta[len(axes) :]
            q = fit.IDENTITY
            for axis, angle in zip(axes, angles):
                if angle:
                    q = fit.multiply(q, fit.turn(axis, angle))
            out.append((j, fit.multiply(self.back, q) if j == self.first else q))
        return out

    def posed(self, q, theta):
        out = q.copy()
        for j, own in self.rotations(theta):
            out[j] = own
        return out

    def turns(self, world, theta):
        theta, done = theta.tolist(), []
        for _, axes in self.plain:
            q = fit.IDENTITY
            for axis in axes:
                done.append(fit.matrix(q))
                q = fit.multiply(q, fit.turn(axis, theta[len(done) - 1]))
        parents = world[np.array(self.sk.parents)[self.about], :3, :3]
        first = self.about == self.first
        parents[first] = parents[0] @ pose.qmat(self.back)
        return np.matvec(parents, np.matvec(np.array(done), self.axes)), world[self.about, :3, 3]

    def rows(self, layers, world, theta, extra=None):
        axes, origins = self.turns(world, theta)
        if extra is not None:
            axes, origins = np.concatenate([axes, extra[0]]), np.concatenate([origins, extra[1]])
        rows, derivatives = [], []
        for anchor, target in self.limb.held:
            p, fixes = anchor.at(self.sk, layers, world, target), target.fixes
            rows.append(fixes @ (p - target.point))
            derivatives.append(np.matvec(fixes, _cross(axes, p - origins)).T)
        end = world[self.limb.joints[-1], :3, :3]
        for local, normal in self.limb.level:
            now = end @ local
            rows.append([normal @ now])
            derivatives.append(np.vecdot(_cross(axes, now), normal)[None])
        for local, kept in self.limb.keep:
            now = end @ local
            rows.append(now - kept)
            derivatives.append(_cross(axes, now).T)
        return np.concatenate(rows), np.concatenate(derivatives)


def _steps(rows, theta, toward, bounds):
    residual, jacobian = rows(theta)
    for _ in range(REACH_STEPS):
        lo, hi = bounds(theta)
        before, share = max(np.linalg.norm(residual), REACH_SLACK), 1.0
        for _ in range(REACH_HALVINGS):
            step = _bounded_step(
                jacobian, share * residual, share * toward(theta), np.radians(lo - theta), np.radians(hi - theta)
            )
            if (longest := np.abs(step).max()) <= REACH_LONGEST:
                after = rows(theta + np.degrees(step))
                if np.linalg.norm(after[0]) <= before or longest < REACH_STILL:
                    break
            share /= 2
        else:
            break
        theta, (residual, jacobian) = theta + np.degrees(step), after
        if longest < REACH_STILL:
            break
    return theta, residual


def _reach(skeleton, layers, q, root, limb, ranges):
    bend, world = Bending(skeleton, q, limb, ranges), pose.world_matrices(skeleton, q, root)

    def rows(theta):
        return bend.rows(layers, pose.moved(skeleton, world, bend.posed(q, theta), bend.first), theta)

    def toward(theta):
        return np.radians(bend.authored - theta)

    theta, residual = _steps(rows, np.clip(bend.authored, *bend.bounds(bend.authored)), toward, bend.bounds)
    return pose.eased(skeleton, bend.posed(q, theta), limb.joints), _off(limb, residual), theta


def _off(limb, residual):
    places, flat = 3 * len(limb.held), len(limb.level)
    worst, anchor = max(
        (float(np.linalg.norm(residual[3 * k : 3 * k + 3])), a.name) for k, (a, _) in enumerate(limb.held)
    )
    turns = [np.arcsin(min(1.0, abs(r))) for r in residual[places : places + flat]]
    chords = residual[places + flat :].reshape(-1, 3)
    turns += [2 * np.arcsin(min(1.0, np.linalg.norm(c) / 2)) for c in chords]
    return worst, anchor, float(np.degrees(max(turns, default=0.0)))


def _whole(skeleton, layers, local_q, turn, root, held, limbs, ranges, bent):
    sk = skeleton
    bends = [Bending(sk, pose.turned(local_q, turn), limb, ranges) for limb in limbs]
    cuts = np.cumsum([0, 6, *(len(bend.authored) for bend in bends)])
    own = {anchor.name for limb in limbs for anchor, _ in limb.held}
    free = [(anchor, target) for anchor, target in held if anchor.name not in own]
    below = [[sk.below(j) for j, _ in bend.names] for bend in bends]
    eye = np.eye(3)
    world = pose.world_matrices(sk, pose.turned(local_q, turn), root)
    centre = _free_axis(sk, layers, world, limbs, free)
    arm = None if centre is None else world[0, :3, 3] - centre

    def angles(x):
        return [x[a:b] for a, b in zip(cuts[1:-1], cuts[2:])]

    def posed(x):
        rotation = np.radians(x[:3])
        size = np.linalg.norm(rotation)
        spin = pose.quat(rotation / size, np.degrees(size)) if size else pose.IDENTITY
        now = pose.qmul(spin, turn) if size else turn
        q = pose.turned(local_q, now)
        for bend, theta in zip(bends, angles(x)):
            q = bend.posed(q, theta)
        there = root + np.radians(x[3:6])
        if size and centre is not None:
            there = there + pose.qrotate(spin, arm) - arm
        return now, there, q

    def rows(x):
        _, there, q = posed(x)
        world = pose.world_matrices(sk, q, there)
        pivot = world[0, :3, 3] if centre is None else centre + np.radians(x[3:6])
        spins = eye, np.tile(pivot, (3, 1))
        out, columns = [], []
        for k, (bend, theta) in enumerate(zip(bends, angles(x))):
            r, J = bend.rows(layers, world, theta, spins)
            block = np.zeros((len(r), cuts[-1]))
            block[:, cuts[k + 1] : cuts[k + 2]], block[:, :3] = J[:, : len(theta)], J[:, len(theta) :]
            for i, (_, target) in enumerate(bend.limb.held):
                block[3 * i : 3 * i + 3, 3:6] = target.fixes
            out.append(r)
            columns.append(block)
        for anchor, target in free:
            p = anchor.at(sk, layers, world, target)
            block = np.zeros((3, cuts[-1]))
            block[:, :3] = np.stack([target.fixes @ np.cross(axis, p - pivot) for axis in eye], axis=1)
            block[:, 3:6] = target.fixes
            moving = (anchor.joint,) if anchor.joint is not None else anchor.region
            for k, (bend, theta) in enumerate(zip(bends, angles(x))):
                for i, (axis, origin) in enumerate(zip(*bend.turns(world, theta))):
                    if all(j in below[k][i] for j in moving):
                        block[:, cuts[k + 1] + i] = target.fixes @ np.cross(axis, p - origin)
            out.append(target.fixes @ (p - target.point))
            columns.append(block)
        return np.concatenate(out), np.concatenate(columns)

    def toward(x):
        rest = [bend.authored - theta for bend, theta in zip(bends, angles(x))]
        return np.radians(np.concatenate([-x[:6], *rest]))

    def bounds(x):
        parts = [bend.bounds(theta) for bend, theta in zip(bends, angles(x))]
        far = np.full(6, np.inf)
        return np.concatenate([-far, *(lo for lo, _ in parts)]), np.concatenate([far, *(hi for _, hi in parts)])

    x, residual = _steps(rows, np.concatenate([np.zeros(6), *bent]), toward, bounds)
    now, there, q = posed(x)
    missed, at = [], 0
    for limb in limbs:
        size = 3 * len(limb.held) + len(limb.level) + 3 * len(limb.keep)
        missed.append((limb, _off(limb, residual[at : at + size])))
        at += size
        q = pose.eased(sk, q, limb.joints)
    return now, there, q, missed


def _free_moves(skeleton, layers, world, limbs, free):
    pivot = world[0, :3, 3]
    blocks = []
    for anchor, target in [*(place for limb in limbs for place in limb.held), *free]:
        p = anchor.at(skeleton, layers, world, target)
        p = p - target.fixes @ (p - target.point)
        blocks.append(target.fixes @ np.hstack([-_skew(p - pivot), np.eye(3)]))
    for limb in limbs:
        end = world[limb.joints[-1], :3, :3]
        blocks += [np.append(np.cross(end @ local, normal), np.zeros(3))[None] for local, normal in limb.level]
        blocks += [np.hstack([-_skew(kept), np.zeros((3, 3))]) for _, kept in limb.keep]
    _, sizes, vt = np.linalg.svd(np.vstack(blocks))
    return vt[int(np.sum(sizes > 1e-9 * sizes[0])) :], pivot


def _free_axis(skeleton, layers, world, limbs, free):
    moves, pivot = _free_moves(skeleton, layers, world, limbs, free)
    if not len(moves) or np.linalg.matrix_rank(moves[:, :3], tol=1e-6) < len(moves):
        return None
    A = np.concatenate([_skew(move[:3]) for move in moves])
    return pivot + np.linalg.lstsq(A, -moves[:, 3:].reshape(-1), rcond=1e-9)[0]


UPRIGHT = 1.0


def plumb_axis(skeleton, layers, world, limbs, held):
    if not held:
        raise ValueError("plumb needs a hold: it turns the figure about the axis its holds leave free")
    own = {anchor.name for limb in limbs for anchor, _ in limb.held}
    free, pivot = _free_moves(skeleton, layers, world, limbs, [(a, t) for a, t in held if a.name not in own])
    _, turning, directions = np.linalg.svd(free[:, :3]) if len(free) else (None, np.zeros(0), None)
    if (rank := int(np.sum(turning > 1e-6))) != 1:
        raise ValueError(f"plumb: its holds leave {'more than one turn' if rank else 'no turn'} free")
    axis = directions[0] * np.sign(directions[0][np.argmax(np.abs(directions[0]))])
    if np.hypot(axis[0], axis[2]) < np.sin(np.radians(UPRIGHT)):
        raise ValueError("plumb: the turn its holds leave free is about an upright axis, which gravity does not turn")
    share = free[:, :3] @ axis
    turn = share @ free / (share @ share)
    for move, s in zip(free, share):
        slide = move[3:] - s * turn[3:]
        if np.linalg.norm(slide - (slide @ axis) * axis) > 1e-6:
            raise ValueError("plumb: its holds leave the figure free to slide across the axis of its turn")
    return pivot + np.cross(axis, turn[3:] - (turn[3:] @ axis) * axis), axis


def plumb(skeleton, layers, local_q, root, held, limbs, angle=None, mass=None):

    world = pose.world_matrices(skeleton, local_q, root)
    point, axis = plumb_axis(skeleton, layers, world, limbs, held)
    if angle is None:
        off = (mass or masses.segments(skeleton)).centre(world) - point
        off -= (off @ axis) * axis
        up = np.array([0.0, 1.0, 0.0]) - axis[1] * axis
        up *= (1.0 if off @ up > 0 else -1.0) / np.linalg.norm(up)
        angle = float(np.arctan2(axis @ np.cross(off, up), off @ up))
    spin = pose.quat(axis, np.degrees(angle))
    arm = world[0, :3, 3] - point
    return pose.turned(local_q, spin), root + pose.qrotate(spin, arm) - arm, angle


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


_NEXT, _LAST = [1, 2, 0], [2, 0, 1]


def _cross(a, b):
    return a[..., _NEXT] * b[..., _LAST] - a[..., _LAST] * b[..., _NEXT]


def _bounded_step(J, r, toward, low, high):
    free = np.ones(len(toward), bool)
    step = np.zeros(len(toward))
    while True:
        if free.any():
            rhs = -r - J[:, ~free] @ step[~free] - J[:, free] @ toward[free]
            step[free] = np.linalg.lstsq(J[:, free], rhs, rcond=REACH_CUT)[0] + toward[free]
        out = free & ((step < low - 1e-12) | (step > high + 1e-12))
        if not out.any():
            return step
        step[out] = np.clip(step[out], low[out], high[out])
        free &= ~out

"""Limbs that reach: legs and arms bent to the places their feet and hands are held at, alone or together with the
root, and a placed figure turned about the one axis its holds leave free."""

import functools
from typing import NamedTuple

import numpy as np

from . import fit, limits, masses, pose

REACH_STEPS = 30  # steps of a limb's solve at most; ends sooner on a step under REACH_STILL
REACH_STILL = 1e-10  # radians
REACH_LONGEST = 0.2  # radians: a step that turns an angle further is shortened to this
REACH_SLACK = 1e-3  # a step that leaves the targets further off than this and than before is halved
REACH_HALVINGS = 12  # halvings of a step at most: a share of 1/4096 that comes no closer ends the solve
# of the largest singular value of a step: under it a turn moves nothing that is held. The axes in the metadata are
# rounded, and by those a straight arm turned about itself has 6e-9: with a cut there its step went to every bound
REACH_CUT = 1e-6
REACH_MISS = 0.005  # metres: a limb whose held anchor ends further off its target cannot reach it (as the check)
REACH_TURN = 3.0  # degrees: nor one whose sole or hand ends further off the turn it keeps (as the stance's roll)
SETTLE = 1e-4  # metres: a limb further off its target than this has root and limbs solved together
KNEE_LOCK = 90.0  # degrees of knee flexion from which the shin turns its full range; a straight knee does not turn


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
    """Local rotations with every limb of `limbs` bent to its held places; the root stays where it is.

    A leg: thigh, shin and foot take the angles nearest to those the frame gives them (read back by `decompose`, all
    rotations alike in radians) at which the heel and the ball are on their targets and the sole lies flat: its
    across direction square to the normal of the plane the heel or ball is held on, or, held on points (pins), as
    it was when the hold began. Each angle stays within its limit, the shin's rotation within that share of its
    limit that the knee's flexion is of KNEE_LOCK (none at a straight knee), and the knee does not straighten
    past 0 or the frame's own flexion if that is less (near straight both ways would shorten the leg).
    An arm: upper arm, forearm, its twist and hand take the angles nearest to the frame's (the upper arm's read
    together with the shoulder blade's turn, which stays as the frame has it) at which the hand's anchor is on its
    target and the hand keeps the directions of `Limb.keep`, each angle within its limit and the elbow straightening
    as far as a knee. A final reach past a coupled limit of the shoulder or elbow is refused.
    Steps: the least-squares step that meets the targets to first order, plus the way towards the frame's own angles
    that leaves them met; an angle the step would take past its bound stays at the bound and the rest step again.
    Where that step turns an angle by more than REACH_LONGEST, or leaves the targets further off than before (and
    than REACH_SLACK), the step towards half the targets and half the way is taken instead, and so on, so that a
    target far off or out of reach is approached instead of jumped past. A limb that ends more than REACH_MISS off
    its target, or REACH_TURN off the turn it keeps, raises a ValueError that says so.
    """
    q, missed, _ = _bend(skeleton, layers, local_q, root, limbs, ranges)
    if problem := _problem(skeleton, missed, q, ranges):
        raise ValueError(problem)
    return q


def _bend(skeleton, layers, local_q, root, limbs, ranges):
    """Local rotations with the limbs bent (`reach`), per limb how far it ends off (metres, anchor, degrees), and
    the angles each ends at."""
    q, missed, angles = np.array(local_q, float), [], []
    for limb in limbs:
        q, off, theta = _reach(skeleton, layers, q, root, limb, ranges)
        missed.append((limb, off))
        angles.append(theta)
    return q, missed, angles


@functools.lru_cache(maxsize=8)
def _coupled(own, ranges):
    """Reuse the tables between frames. limits.load gives a new ranges object when the file changes."""
    return limits.Together(own.it)


def _problem(skeleton, missed, q, ranges):
    """What a limb cannot reach, including a hand reached only past the shoulder or elbow's coupled limits."""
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
    """Turn, root translation and local rotations of a frame placed by `held` (`placement` gave `turn` and `root`)
    with the limbs of `limbs` bent to their targets (`reach`).

    The placement takes the limbs as the frame gives them. Where a limb then ends more than SETTLE off its target (a
    straight leg that the root was left too far from its foot), the root and the limbs are solved together: the turn
    and translation of the root and the angles of the limbs nearest to the placement's and the frame's own at which
    every hold of `held` is met and every limb keeps what it keeps (`_whole`). A limb that still cannot reach raises
    a ValueError that says so.
    """
    q, missed, angles = _bend(skeleton, layers, pose.turned(local_q, turn), root, limbs, ranges)
    if max(off[0] for _, off in missed) > SETTLE:
        turn, root, q, missed = _whole(skeleton, layers, local_q, turn, root, held, limbs, ranges, angles)
    if problem := _problem(skeleton, missed, q, ranges):
        raise ValueError(problem)
    return turn, root, q


class Bending:
    """A limb of `reach` set up on the local rotations `q` of a frame: its angles, their bounds and the frame's own."""

    def __init__(self, skeleton, q, limb, ranges):
        sk = self.sk = skeleton
        self.limb, self.first = limb, limb.joints[0]
        carried = pose.IDENTITY  # the girdle's rotation, which the first joint's own takes back
        for joint in limb.girdle:
            carried = pose.qmul(carried, q[joint])
        self.back = tuple(pose.qconj(carried).tolist())
        names = self.names = [(j, name) for j in limb.joints for name in sk.axes[sk.names[j]]]
        self.about = np.array([j for j, _ in names])  # per angle its joint
        self.axes = np.array([sk.axes[sk.names[j]][name] for j, name in names], float)
        self.plain = [(j, self.axes[self.about == j].tolist()) for j in limb.joints]
        # an arm's own rotation with its blade's turn, as the pose writes it
        own = {j: q[j] for j in limb.joints} | {self.first: pose.qmul(carried, q[self.first])}
        limits = {
            j: {name: ranges.get(sk.names[j], {}).get(name, {}).get("limit", (-np.inf, np.inf)) for name in axes}
            for j, axes in ((j, sk.axes[sk.names[j]]) for j in limb.joints)
        }
        given = {j: pose.decompose(sk.axes[sk.names[j]], own[j], limits[j]) for j in limb.joints}
        self.authored = np.array([given[j].get(name, 0.0) for j, name in names])
        self.low, self.high = np.array([limits[j][name] for j, name in names], float).T
        # knee and elbow bend to the foot and the hand, not back past the frame's own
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
        """Per joint of the limb its local rotation at the angles `theta`."""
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
        """`q` with the limb's joints at the angles `theta`."""
        out = q.copy()
        for j, own in self.rotations(theta):
            out[j] = own
        return out

    def turns(self, world, theta):
        """Per angle its axis in the world and the place of the joint it turns about, (n, 3) each; the first joint
        composes its angles in its parent's frame turned back by `back`."""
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
        """Residuals of the held places, then of the directions of `level` and of `keep`, and their derivatives by the
        limb's angles in radians, then by the turns `extra` ((axes, origins), as `turns` gives them)."""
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
    """Steps from `theta` (degrees) towards the targets that `rows(theta)` gives (residuals, derivatives by radians),
    and the rest of the way `toward(theta)` (radians), within `bounds(theta)` (low, high in degrees): as `reach` takes
    them. The last `theta` and its residuals."""
    residual, jacobian = rows(theta)
    for _ in range(REACH_STEPS):
        lo, hi = bounds(theta)
        before, share = max(np.linalg.norm(residual), REACH_SLACK), 1.0
        for _ in range(REACH_HALVINGS):  # the whole step, else one towards a share of the targets and of the way
            step = _bounded_step(
                jacobian, share * residual, share * toward(theta), np.radians(lo - theta), np.radians(hi - theta)
            )
            if (longest := np.abs(step).max()) <= REACH_LONGEST:
                after = rows(theta + np.degrees(step))
                if np.linalg.norm(after[0]) <= before or longest < REACH_STILL:
                    break
            share /= 2
        else:
            break  # no step leaves the targets closer: they are as near as they come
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
    """(metres, anchor name, degrees): how far a limb's solve ends off its targets and off the turn it keeps, from the
    residuals of `Bending.rows`."""
    places, flat = 3 * len(limb.held), len(limb.level)
    worst, anchor = max(
        (float(np.linalg.norm(residual[3 * k : 3 * k + 3])), a.name) for k, (a, _) in enumerate(limb.held)
    )
    turns = [np.arcsin(min(1.0, abs(r))) for r in residual[places : places + flat]]  # out of the plane
    chords = residual[places + flat :].reshape(-1, 3)
    turns += [2 * np.arcsin(min(1.0, np.linalg.norm(c) / 2)) for c in chords]
    return worst, anchor, float(np.degrees(max(turns, default=0.0)))


def _whole(skeleton, layers, local_q, turn, root, held, limbs, ranges, bent):
    """Turn, root translation, local rotations and misses (as `_bend` gives them) of a frame whose root and limbs
    are solved together (`settle`). Unknowns: a turn of the figure on top of `turn` (a rotation vector, its
    derivatives taken as at none) and a translation from `root`, both towards none, and the limbs' angles, towards
    the frame's own; steps as `reach` takes them, from the angles `bent` where the limbs alone ended, a metre of the
    translation counting as a radian. Holds that no limb reaches are met as well.

    The turn is about the root joint, or where the holds leave the figure a turn free (`_free_axis`: two hands
    pinned on a bar roll about it) about a point on its axis. That turn then moves nothing that the translation
    counts, so the figure keeps the placement's turn about it, which is the frame before's; turned about the root
    joint, it turned on every frame of a hold towards where the placement put the root with the frame's own limbs."""
    sk = skeleton
    bends = [Bending(sk, pose.turned(local_q, turn), limb, ranges) for limb in limbs]
    cuts = np.cumsum([0, 6, *(len(bend.authored) for bend in bends)])
    own = {anchor.name for limb in limbs for anchor, _ in limb.held}
    free = [(anchor, target) for anchor, target in held if anchor.name not in own]  # held by no limb that reaches
    below = [[sk.below(j) for j, _ in bend.names] for bend in bends]
    eye = np.eye(3)
    world = pose.world_matrices(sk, pose.turned(local_q, turn), root)
    centre = _free_axis(sk, layers, world, limbs, free)
    arm = None if centre is None else world[0, :3, 3] - centre  # from the centre to the root joint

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
        if size and centre is not None:  # turned about the centre, not the root joint
            there = there + pose.qrotate(spin, arm) - arm
        return now, there, q

    def rows(x):
        _, there, q = posed(x)
        world = pose.world_matrices(sk, q, there)
        pivot = world[0, :3, 3] if centre is None else centre + np.radians(x[3:6])
        spins = eye, np.tile(pivot, (3, 1))  # the root's turn about the root joint, or the centre
        out, columns = [], []
        for k, (bend, theta) in enumerate(zip(bends, angles(x))):
            r, J = bend.rows(layers, world, theta, spins)
            block = np.zeros((len(r), cuts[-1]))
            block[:, cuts[k + 1] : cuts[k + 2]], block[:, :3] = J[:, : len(theta)], J[:, len(theta) :]
            for i, (_, target) in enumerate(bend.limb.held):  # held places move with the root's translation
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
    """The small moves of the whole figure, each a turn about the root joint and a translation (n, 6), that keep every
    place of the limbs `limbs` and of the holds `free` on its target and every direction a limb keeps, the limbs as
    they are in `world`; and the root joint."""
    pivot = world[0, :3, 3]
    blocks = []  # how a turn and a translation move each of them
    for anchor, target in [*(place for limb in limbs for place in limb.held), *free]:
        p = anchor.at(skeleton, layers, world, target)
        p = p - target.fixes @ (p - target.point)  # on the target
        blocks.append(target.fixes @ np.hstack([-_skew(p - pivot), np.eye(3)]))
    for limb in limbs:
        end = world[limb.joints[-1], :3, :3]
        blocks += [np.append(np.cross(end @ local, normal), np.zeros(3))[None] for local, normal in limb.level]
        blocks += [np.hstack([-_skew(kept), np.zeros((3, 3))]) for _, kept in limb.keep]
    _, sizes, vt = np.linalg.svd(np.vstack(blocks))
    return vt[int(np.sum(sizes > 1e-9 * sizes[0])) :], pivot


def _free_axis(skeleton, layers, world, limbs, free):
    """A point on the axis of a turn of the whole figure that keeps every place of the limbs `limbs` and of the holds
    `free` on its target, and every direction a limb keeps, the limbs as they are in `world` (the line through two
    hands pinned on a bar, about which they roll): where every move that the holds leave free turns the figure. None
    where none is free or a translation is free too (a figure held on lines or planes alone)."""
    moves, pivot = _free_moves(skeleton, layers, world, limbs, free)
    if not len(moves) or np.linalg.matrix_rank(moves[:, :3], tol=1e-6) < len(moves):
        return None
    # the point that no free move moves: w x (c - pivot) + v = 0 for each
    A = np.concatenate([_skew(move[:3]) for move in moves])
    return pivot + np.linalg.lstsq(A, -moves[:, 3:].reshape(-1), rcond=1e-9)[0]


UPRIGHT = 1.0  # degrees: an axis this near the plumb line is upright, and gravity turns a figure about it no way


def plumb_axis(skeleton, layers, world, limbs, held):
    """(point, unit direction) of the one axis about which the holds `held` ([(anchor, target)]) and the limbs `limbs`
    that reach leave the whole figure free to turn, the limbs as they are in `world`: the line through two hands on a
    bar, pinned on it or held on its line (along which they may slide as well), or on two rings. The direction has its
    largest component positive. A ValueError says where the holds leave no turn free, more than one, one about an
    upright axis, or the figure free to slide across the axis."""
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
    share = free[:, :3] @ axis  # each free move's turn about the axis
    turn = share @ free / (share @ share)  # the free move that turns once about the axis and slides as no other does
    for move, s in zip(free, share):
        slide = move[3:] - s * turn[3:]  # a translation the holds leave free
        if np.linalg.norm(slide - (slide @ axis) * axis) > 1e-6:
            raise ValueError("plumb: its holds leave the figure free to slide across the axis of its turn")
    # where w x (c - pivot) = -v for the turn w = axis and v its translation across it
    return pivot + np.cross(axis, turn[3:] - (turn[3:] @ axis) * axis), axis


def plumb(skeleton, layers, local_q, root, held, limbs, angle=None, mass=None):
    """Local rotations, root translation and angle (radians) of a placed frame (`local_q` with the root's turn, `root`)
    turned as a whole about the axis its holds and limbs leave free (`plumb_axis`): by `angle` about the axis as
    `plumb_axis` directs it, or where that is None by the angle that puts the centre of mass (`mass`, a masses.Mass)
    in the upright plane through the axis: below the axis where it lies below it as placed, or level with it, and
    above where above. The turn keeps every held place on its target and every direction a limb keeps, so the limbs
    that reach stay as they are."""

    world = pose.world_matrices(skeleton, local_q, root)
    point, axis = plumb_axis(skeleton, layers, world, limbs, held)
    if angle is None:
        off = (mass or masses.segments(skeleton)).centre(world) - point
        off -= (off @ axis) * axis
        up = np.array([0.0, 1.0, 0.0]) - axis[1] * axis
        up *= (1.0 if off @ up > 0 else -1.0) / np.linalg.norm(up)
        angle = float(np.arctan2(axis @ np.cross(off, up), off @ up))
    spin = pose.quat(axis, np.degrees(angle))
    arm = world[0, :3, 3] - point  # from the axis to the root joint
    return pose.turned(local_q, spin), root + pose.qrotate(spin, arm) - arm, angle


def _skew(v):
    """The matrix S with S w = v x w."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


_NEXT, _LAST = [1, 2, 0], [2, 0, 1]


def _cross(a, b):
    """Cross products of the rows of `a` with `b` (as np.cross, without its overhead for small arrays)."""
    return a[..., _NEXT] * b[..., _LAST] - a[..., _LAST] * b[..., _NEXT]


def _bounded_step(J, r, toward, low, high):
    """The step that meets J step = -r by least squares and goes the rest of the way `toward`, within low..high.

    An angle the step would take past a bound is set to it and the others step again.
    """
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

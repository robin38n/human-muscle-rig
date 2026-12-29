"""How hard each muscle works in a pose or at a moment of a movement, as a share of what it can do.

The weight of the body's parts, and what moving them takes, meets what the floor and the equipment push with. What is
left at each joint bone, ligament and the muscles hold: of all the ways the muscles could share it, the one with the
least sum of their cubed activations (Crowninshield and Brand 1981). What touches is found from the pose itself; only
which bar a hand or which box a place is on is given. Its numbers are in rig/work.yaml, the muscles' lines in
rig/muscles.yaml.
"""

import json
from collections import namedtuple
from functools import cached_property

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import anchors, balance, bodies, masses, placing, pose, props, tables
from .paths import RIG
from .pulls import MIRROR, SIDES, Pulls, moved, unit

GRAVITY = 9.81
UP = np.array([0, 1.0, 0])
RATE = 10  # samples a second of a clip
LOAD = 100.0  # newtons: what a contact or a support pushes with at 1
FALLS = 0.08  # metres: a body whose weight lies farther off what holds it falls (ADR 41 lets a bar have 0.075)
ENDLESS = 1e6
SMALL = 0.01  # of its work: below it a muscle costs its square, or many at rest take turns without end
# Ways all round: to the places of a cube's surface that split each edge into so many, and which of them a finger needs
WAYS = {n: np.array([p for p in np.ndindex(n + 1, n + 1, n + 1) if {0, n} & {*p}], float) - n / 2 for n in (2, 4)}
WAYS = {n: ways / np.linalg.norm(ways, axis=1)[:, None] for n, ways in WAYS.items()}
FINGERS = ("thumb", "index", "middle", "ring", "little")
BONES = "pelvis spine neck head scapula upper_arm forearm radius hand thigh shin foot toes".split()

# A way in which something may push the body: at a point that moves with a joint, along a direction; cost: what it costs
# at LOAD; grip: 0, or 1 or 2 where the right or left fingers carry it, -1 a moment about the direction instead, in
# newton metres; most: how much of LOAD, or how many newton metres, it takes.
Touch = namedtuple("Touch", "joint point direction cost grip most", defaults=(0, ENDLESS))

# work: each line's share of its greatest force; residual: what is left out of balance by turn; forces: newtons of each
# touch
Solution = namedtuple("Solution", "work residual forces")


def across(normal):
    """Two unit directions square to a surface's normal and to each other."""
    one = unit(np.cross(normal, [1.0, 0, 0] if abs(normal[0]) < 0.9 else [0, 1.0, 0]))
    return one, np.cross(normal, one)


def cone(normal, mu):
    """The four edges of a friction cone about a surface's normal."""
    one, other = across(normal)
    return [normal + mu * d for d in (one, -one, other, -other)]


def rim(points, normal, ways=6):
    """Which points of a patch stick out farthest along what it lies on, by ways to either side of the middle of a body:
    along it two points that mirror each other are level, and rounding would choose one."""
    one, other = across(normal)
    off = points - points.mean(0)
    turns = (np.arange(ways) + 0.5) * 2 * np.pi / ways
    return sorted({int(np.argmax(off @ (np.cos(a) * one + np.sin(a) * other))) for a in turns})


def twist(q, axis):
    """The degrees that a rotation turns about an axis."""
    axis = unit(np.asarray(axis, float))
    return float(np.degrees(2 * np.arctan2(q[:3] @ axis, q[3]) + np.pi) % 360 - 180)


def stopped(stop, angle):
    """How much of a stop's hold there is at this angle: none until `free`, all from `held` on."""
    return np.clip((stop["free"] - angle) / (stop["free"] - stop["held"]), 0, 1)


class Figure:
    """A built model with all that its loads and its muscles' strength are worked out from."""

    def __init__(self, model, path=RIG / "work.yaml"):
        body = self.body = Pulls(model)
        sk = self.skeleton = body.skeleton
        table = self.table = tables.read(path)
        own = table["bodies"][sk.body]
        self.turns, self.at = body.turns, body.at
        self.blade = {s: [i for i, t in enumerate(self.turns) if (t.part, t.side) == ("blade", s)] for s in SIDES}
        self.sigma = np.array([t.reserve for t in self.turns])
        self.newtons = body.strength * own["strength"]
        self.of = {(m, s): (body.strand_muscle == m) & (body.strand_side == s) for m in body.muscles for s in SIDES}
        mass = self.mass = masses.segments(sk)
        # each segment as two points, either side of its centre along its length
        self.mass_joint = np.concatenate([mass.joint, mass.joint])
        self.mass_offset = np.concatenate([mass.offset + mass.rod, mass.offset - mass.rod])
        self.mass_weight = np.concatenate([mass.mass, mass.mass]) / 2 * own["weight"]
        self.finger = np.zeros(len(sk.names), int)
        for s, v in (("r", 1), ("l", 2)):
            self.finger[body.fingers[s] | body.below[body.index[f"thumb_01_{s}"]]] = v
        self.hands = {s: body.index[f"hand_{s}"] for s in SIDES}
        self.skin_joint, self.skin_offset = skin(model)
        blade = bodies.his(sk, "scapula_r")  # from it on the right, on this body
        self.ribs = [bodies.place(sk, "scapula_r", np.array(place) - blade)[0] for place in table["ribs"]]
        self.on = {i: body.below[t.joint][self.mass_joint] for i, t in enumerate(self.turns) if t.kind != "fingers"}

    def by_muscle(self, work):
        """{(muscle, side): its share of what it can do} from that of each line; a muscle without a line of its own has
        that of those it goes with."""
        body = self.body
        shared = work * body.share
        out = {(m, s): float(shared[self.of[m, s]].sum()) for m in body.muscles for s in SIDES}
        for muscle, others in self.table["with"].items():
            for s in SIDES:
                out[muscle, s] = float(np.mean([out[other, s] for other in others]))
        return out

    def needs(self, work):
        """How many times as strong one has to be at least, however the muscles share the load, by how hard each line
        works: over 1 nobody this strong holds it."""
        counts = self.body.share * work * (work + SMALL)
        return float(counts @ work / max(counts.sum(), 1e-9))

    def falls(self, residual):
        """Whether what is left out of balance of the whole body is more than a person makes up for."""
        weight = GRAVITY * self.mass_weight.sum()
        return bool(np.linalg.norm(residual[3:6]) > FALLS * weight or np.linalg.norm(residual[:3]) > FALLS * weight)

    def masses(self, world):
        return moved(world, self.mass_joint, self.mass_offset)

    # ---- what touches

    def contacts(self, world, held, setup, stands=False):
        """The Touches of the floor and of what the figure is held on; `stands`: the floor is where its lowest point
        is."""
        P = moved(world, self.skin_joint, self.skin_offset)
        out = self._floor(P, held, P[:, 1].min() if stands else 0.0)
        for anchor, target, on in held:
            prop = setup.get(on) if on else None
            if prop is not None:
                out += self._box(P, world, anchor, target) if prop.kind == "box" else self._bar(world, anchor, prop)
        return out

    def _floor(self, P, held, floor):
        height = P[:, 1] - floor
        near = height < self.table["touch"]
        head = self.skin_joint == self.body.index["head"]
        out = []
        if not any(a.name.startswith(("crown", "forehead")) and on == props.FLOOR for a, _, on in held):
            if (near & head).any():
                k = np.flatnonzero(head)[np.argmin(P[head, 1])]
                cost = self.table["costs"]["straight"]
                out.append(Touch(int(self.skin_joint[k]), P[k], UP, cost, most=self.table["head"] / LOAD))
            near = near & ~head
        return out + self._patches(P, near, height, UP)

    def _box(self, P, world, anchor, target):
        own = np.isin(self.skin_joint, anchor.region or (anchor.joint,))
        normal = np.asarray(target.direction, float)
        off = (P - target.point) @ normal
        near = own & (np.abs(off) < self.table["touch"]) & target.over(P)
        if not near.any():
            joint = self.body.index["pelvis"] if anchor.joint is None else anchor.joint
            point = P[own][np.argmin(np.abs(off[own]))] if anchor.joint is None else anchor.point(world)
            return self._pushed(int(joint), point, normal)
        return self._patches(P, near, off, normal)

    def _patches(self, P, near, off, normal):
        """The Touches of the skin that is `near` what has this normal, `off` it by so much: a patch a bone, one for all
        the fingers of a hand."""
        out, limit = [], self.table["touch"]
        patch = np.where(self.finger[self.skin_joint] > 0, -self.finger[self.skin_joint], self.skin_joint)
        for key in np.unique(patch[near]):
            picked = np.flatnonzero(near & (patch == key))
            grip = int(-key) if key < 0 else 0
            joint = self.hands[SIDES[grip - 1]] if grip else int(key)
            for k in picked[rim(P[picked], normal)]:
                # past half the way what comes off the surface carries less and less
                out += self._pushed(joint, P[k], normal, grip, float(np.clip(2 - 2 * off[k] / limit, 0.1, 1)))
        return out

    def _pushed(self, joint, point, normal, grip=0, near=1.0):
        """The Touches of a point of the skin on a surface: straight, or leaning as far as friction lets it."""
        costs = self.table["costs"]
        straight, leaning = costs["straight"] / near**2, costs["leaning"] / near**2
        edges = [Touch(joint, point, g, leaning, grip) for g in cone(normal, self.table["friction"])]
        return [Touch(joint, point, normal, straight, grip), *edges]

    def _bar(self, world, anchor, prop):
        side, p, cost = anchor.name[-1], anchor.point(world), self.table["costs"]["bar"]
        if side not in SIDES or not self.body.below[self.hands[side]][anchor.joint]:
            return [Touch(anchor.joint, p, g, cost) for g in (*np.eye(3), *-np.eye(3))]  # held whichever way it pulls
        hand = self.hands[side]
        R, wrist = world[hand, :3, :3], world[hand, :3, 3]
        fingers = unit(world[self.body.knuckles[side], :3, 3].mean(0) - wrist)
        palm = unit(np.cross(R @ np.asarray(self.skeleton.axes[self.skeleton.names[hand]]["flexion"], float), fingers))
        back = palm if palm @ (wrist - p) > 0 else -palm  # from the bar into the palm
        carried = 1 + SIDES.index(side)
        if prop.kind == "ring":
            d = unit(np.asarray(prop.at, float) - p)
            by_fingers = (d @ fingers > 0 or d @ back < 0) and d @ back < 0.5
            return [Touch(hand, p, d, cost, carried if by_fingers else 0)]
        along, out = np.cross(fingers, back), []
        # the grip is as wide as the hand; the curled fingers carry what pulls the bar out of the palm
        for w in (-0.03, 0.03):
            for a in np.arange(8) * np.pi / 4:
                base = np.cos(a) * fingers + np.sin(a) * back
                pull = base @ (fingers - back) > 0.1
                for e in (along, -along):
                    lean = self.table["along"]["fingers" if pull else "palm"] * e
                    out.append(Touch(hand, p + w * along, base + lean, cost, carried if pull else 0))
        # and its friction holds a small turn about the bar
        turned = self.table["costs"]["turn"], -1, self.table["turn"]
        return out + [Touch(hand, p, e, *turned) for e in (along, -along)]

    def pushes(self, U, C, touches):
        """What each touch puts on each turn (turns, touches) with LOAD, or with a newton metre of a moment."""
        out = np.zeros((len(self.turns), len(touches)))
        if not touches:
            return out
        joint, grip = np.array([t.joint for t in touches]), np.array([t.grip for t in touches])
        point, direction = np.array([t.point for t in touches]), np.array([t.direction for t in touches])
        for i, turn in enumerate(self.turns):
            if turn.kind == "fingers":
                on = grip == 1 + SIDES.index(turn.side)
            else:
                on = self.body.below[turn.joint][joint]
            along = direction @ U[i]
            force = along if turn.kind == "slide" else np.cross(point - C[i], direction) @ U[i]
            moment = 0.0 if turn.kind in ("slide", "fingers") else along
            out[i] = on * np.where(grip == -1, moment, LOAD * force)
        return out

    def supports(self, q, world, U, C):
        """What bone and ligament hold with, as columns (turns, supports), what each costs and the most of it."""
        sk, body = self.skeleton, self.body
        columns, costs, most = [], [], []

        def add(column, cost=self.table["costs"]["bone"], limit=ENDLESS):
            columns.append(column)
            costs.append(cost)
            most.append(limit)

        for s in SIDES:
            mirror = MIRROR if s == "l" else 1.0
            blade = body.index[f"scapula_{s}"]
            R, origin = world[blade, :3, :3], world[blade, :3, 3]
            acromion = R @ (body.acromion[s] - sk.positions[blade]) + origin

            def push(p, g, *cost, side=s):
                column = np.zeros(len(self.turns))
                for i in self.blade[side]:
                    along = g if self.turns[i].kind == "slide" else np.cross(p - C[i], g)
                    column[i] = along @ U[i] * LOAD
                add(column, *cost)

            strut = unit(acromion - world[body.index[f"clavicle_{s}"], :3, 3])
            push(acromion, strut)
            push(acromion, -strut, self.table["costs"]["ligament"])
            trunk = world[body.index["spine_05"], :3, 1]
            raised = np.degrees(np.arcsin(trunk @ strut))
            rise = unit(trunk - (trunk @ strut) * strut)
            for stop, way in zip(self.table["collarbone"], (rise, -rise), strict=True):
                push(acromion, way * stopped(stop, raised))
            out = R @ (unit(np.asarray(sk.axes["scapula_r"]["upward"], float)) * mirror)
            for place in self.ribs:
                push(R @ (place * mirror) + origin, out)
            for stop in self.table["stops"]:
                joint = f"{stop['joint']}_{s}"
                angle = twist(q[body.index[joint]], sk.axes[joint]["flexion"])
                column = np.zeros(len(self.turns))
                column[self.at[stop["part"], s, "flexion"]] = stop["torque"] * stopped(stop, angle)
                add(column, limit=stop.get("most", ENDLESS) / stop["torque"])
        return np.array(columns).T, np.array(costs), np.array(most)


def skin(model):
    """(joints, offsets from them at rest) of the skin that touches things first: of every bone of the body the points
    that stick out farthest, each way, as they go with it."""
    sk = model.skeleton
    bone = np.arange(len(sk.names))
    for j, between in sk.eases.items():
        bone[list(between)] = j
    V = np.concatenate([layer.V for layer in model.layers.values()])
    main = np.concatenate(
        [layer.joints[np.arange(len(layer.V)), layer.weights.argmax(1)] for layer in model.layers.values()]
    )
    main, joints, offsets = bone[main], [], []
    for j in np.unique(main):
        if not (finger := sk.names[j].startswith(FINGERS)) and not sk.names[j].startswith(tuple(BONES)):
            continue
        own = V[main == j] - sk.positions[j]
        own = own[sorted({int(np.argmax(own @ way)) for way in WAYS[2 if finger else 4]})]
        if not sk.names[j].endswith(("_r", "_l")):  # of two points that mirror each other rounding would choose one
            own = np.unique(np.concatenate([own, own * [-1, 1, 1]]).round(6), axis=0)
        joints += [int(j)] * len(own)
        offsets.append(own)
    return np.array(joints), np.concatenate(offsets)


def share_load(A, b, w, up, sigma, power, x0=None, iters=60):
    """The x of least sum w x^p / p + sum (r / sigma)^2 / 2 with A x + r = b and 0 <= x <= up (p 3 or 2 by column, with
    SMALL x^2 / 2 beside a cube): Newton on the multipliers. (x, r, multipliers)."""
    lam = np.zeros(len(b)) if x0 is None else x0.copy()
    S2 = sigma**2
    cubic = np.broadcast_to(power, w.shape) == 3

    def x_of(multipliers):
        g = np.maximum(A.T @ multipliers, 0) / w
        x = np.where(cubic, (np.sqrt(SMALL**2 + 4 * g) - SMALL) / 2, g)
        hit = x >= up
        x = np.minimum(x, up)
        slope = 1 / (w * np.where(cubic, 2 * x + SMALL, 1))
        return x, np.where((g <= 0) | hit, 0, slope)

    def dual(multipliers, x):
        cost = w * x * x * np.where(cubic, x / 3 + SMALL / 2, 1 / 2)
        return b @ multipliers - (S2 * multipliers * multipliers).sum() / 2 - ((A.T @ multipliers) * x - cost).sum()

    x, d = x_of(lam)
    f = dual(lam, x)
    for _ in range(iters):
        g = b - A @ x - S2 * lam
        if np.abs(g / sigma).max() < 1e-4:
            break
        step = np.linalg.solve((A * d) @ A.T + np.diag(S2 + 1e-9), g)
        t = 1.0
        while True:
            lam2 = lam + t * step
            x2, d2 = x_of(lam2)
            f2 = dual(lam2, x2)
            if f2 >= f + 1e-4 * t * (g @ step) or t < 1e-6:
                break
            t *= 0.5
        lam, x, d, f = lam2, x2, d2, f2
    return x, S2 * lam, lam


class Moment:
    """One moment of a pose or a movement: all that the pose and what holds it give, whatever its movement. `stands`:
    whether the floor is wherever the lowest point is."""

    def __init__(self, figure, q, root=(0.0, 0.0, 0.0), held=(), setup=None, stands=False):
        self.figure, body = figure, figure.body
        self.q = np.asarray(q)
        world = self.world = np.asarray(pose.world_matrices(figure.skeleton, self.q, root))
        self.U, self.C = body.axes(world)
        self.touches = figure.contacts(world, held, setup or {}, stands)
        self.points = figure.masses(world)

    @cached_property
    def pull(self):
        """What each line puts on each turn at its greatest force (turns, lines)."""
        return self.figure.body.arms(self.world, self.U, self.C) * self.figure.newtons

    @cached_property
    def ground(self):
        return self.figure.pushes(self.U, self.C, self.touches)

    @cached_property
    def supports(self):
        return self.figure.supports(self.q, self.world, self.U, self.C)

    def solve(self, acceleration=None):
        """The Solution for the accelerations (points, 3) of the mass points (None: at rest)."""
        figure, turns, lines = self.figure, self.figure.turns, len(self.figure.newtons)
        falling = np.array([0, -GRAVITY, 0]) - (0 if acceleration is None else acceleration)
        F = figure.mass_weight[:, None] * falling
        asked = np.zeros(len(turns))
        for i, on in figure.on.items():
            U, C = self.U[i], self.C[i]
            along = F[on] if turns[i].kind == "slide" else np.cross(self.points[on] - C, F[on])
            asked[i] = -(along @ U).sum()
        columns, costs, most = self.supports
        w = np.concatenate([figure.body.share, [t.cost for t in self.touches], costs])
        up = np.concatenate([np.full(lines, ENDLESS), [t.most for t in self.touches], most])
        power = np.concatenate([np.full(lines, 3), np.full(len(w) - lines, 2)])
        Z = np.hstack([self.pull, self.ground, columns])
        x, _, lam = share_load(Z, asked, w, up, figure.sigma, power)
        # a little of what each joint carries, times the slack, is taken off its turns for nearly nothing
        pushes = np.zeros((len(self.touches), 3))
        for k, t in enumerate(self.touches):
            pushes[k] = 0 if t.grip == -1 else t.direction * LOAD * x[lines + k]
        at, loose = np.array([t.joint for t in self.touches], int), np.zeros(len(turns))
        for i, turn in enumerate(turns):
            if turn.kind not in ("slide", "fingers") and turn.part != "body":
                below = figure.body.below[turn.joint]
                carried = F[below[figure.mass_joint]].sum(0) + pushes[below[at]].sum(0)
                loose[i] = figure.table["slack"] * np.linalg.norm(carried) + 1e-6
        free = np.flatnonzero(loose)
        either = np.repeat(np.eye(len(turns))[:, free], 2, axis=1) * np.tile([1, -1], len(free))
        Z, up = np.hstack([Z, either]), np.concatenate([up, np.repeat(loose[free], 2)])
        power = np.concatenate([power, np.full(2 * len(free), 2)])
        # so little a cost is met from one of ten times as much: Newton bounces at a bend as sharp
        for cost in figure.table["costs"]["slack"] * np.array([10, 1]):
            costs = np.concatenate([w, np.full(2 * len(free), cost)])
            x, residual, lam = share_load(Z, asked, costs, up, figure.sigma, power, lam)
            lam = np.where(np.abs(lam) < cost * loose, lam / 10, lam)  # as much slack at a tenth of the cost
        size = np.array([1.0 if t.grip == -1 else LOAD for t in self.touches])
        return Solution(x[:lines], residual, x[lines : lines + len(self.touches)] * size)

    def work(self, acceleration=None):
        """({(muscle, side): share of its greatest force}, whether the body falls); all at rest in the air."""
        figure = self.figure
        if not self.touches:
            return figure.by_muscle(np.zeros(len(figure.newtons))), False
        found = self.solve(acceleration)
        return figure.by_muscle(found.work), figure.falls(found.residual)


def describe(figure):
    """The `work` of the metadata: with `masses` and `muscles` all that a runtime needs to work it out."""
    sk, table = figure.skeleton, figure.table
    touching = {}
    for joint, offset in zip(figure.skin_joint, figure.skin_offset, strict=True):
        touching.setdefault(sk.names[joint], []).append(pose.rounded(offset))
    return {
        **table["bodies"][sk.body],
        **{key: value for key, value in table.items() if key != "bodies"},
        "ribs": [pose.rounded(place) for place in figure.ribs],
        "skin": touching,
    }


def write_fixture(path, model, motion, clips):
    """What works in every public pose and at three moments of every clip, for the viewer's port."""
    figure = Figure(model)

    def worked(moment, speeding=None):
        found = moment.solve(speeding)
        by = {f"{muscle}_{side}": round(value, 5) for (muscle, side), value in figure.by_muscle(found.work).items()}
        return {"work": by, "falls": figure.falls(found.residual), "needs": round(figure.needs(found.work), 5)}

    placed = {name: placing.place_pose(model, motion, name) for name in motion.public}
    poses = {name: worked(of_pose(figure, motion, name, *at)) for name, at in placed.items()}
    moments = {}
    for clip in clips:
        last = len(clip["rotations"]) - 1
        found = of_clip(figure, motion, clip, [last // 4, last // 2, last * 3 // 4])
        moments[clip["name"]] = [{"time": t, **worked(m, speeding)} for t, m, speeding in found if m]
    path.write_text(json.dumps({"poses": poses, "clips": moments}) + "\n")


def acceleration(points, loop):
    """The accelerations of points (frames, n, 3) along a clip, smoothed over a tenth of a second: a millimetre of
    wobble at 5 Hz is 60 N, so only what lasts counts. A loop's, whose last frame is its first, round its seam."""
    rate = balance._rate(points, loop)
    sigma = 0.1 * pose.FPS
    if not (loop and len(rate) > 2):
        return gaussian_filter1d(rate, sigma, axis=0, mode="nearest")
    once = gaussian_filter1d(rate[:-1], sigma, axis=0, mode="wrap")
    return np.concatenate([once, once[:1]])


def of_pose(figure, motion, name, q, root):
    """The Moment of a pose of a motion file as it is placed; one that nothing holds stands on the floor."""
    setup, hold = anchors.pose_hold(motion, name)
    on = motion.setups.get(setup, {}) if setup else {}
    held = anchors.pose_frame(hold, motion.anchors, on).targets if hold else ()
    return Moment(figure, q, root, held, on, stands=not held)


def of_clip(figure, motion, clip, frames=None):
    """[(its time, Moment or None in a flight, acceleration)] of a sampled clip (build.sample_clips) at these frames,
    else RATE times a second."""
    sk, q, root = figure.skeleton, clip["rotations"], clip["root_translation"]
    on = motion.setups.get(clip["setup"], {}) if clip["setup"] else {}
    held = anchors.clip_frames(sk, q, root, clip["holds"], motion.anchors, on)
    points = np.array([figure.masses(world) for world in np.asarray(pose.world_matrices(sk, q, root))])
    speeding = acceleration(points, clip["loop"])
    if frames is None:
        count = max(2, int(round((len(q) - 1) / pose.FPS * RATE)) + 1)
        frames = np.unique(np.round(np.linspace(0, len(q) - 1, count)).astype(int))
    return [
        (f / pose.FPS, None if held[f].flying else Moment(figure, q[f], root[f], held[f].targets, on), speeding[f])
        for f in frames
    ]

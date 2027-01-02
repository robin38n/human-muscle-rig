import json
from collections import namedtuple
from functools import cached_property

import numpy as np

from . import anchors, balance, bodies, masses, placing, pose, props, tables, voxel
from .fibres import Fibres, paces
from .native import compiled
from .passive import Tissue, twist
from .paths import RIG
from .pulls import MIRROR, SIDES, Pulls, moved, unit

GRAVITY = 9.81
UP = np.array([0, 1.0, 0])
RATE = 10
LOAD = 100.0
FALLS = 0.08
ENDLESS = 1e6
HUNG = 0.1
SMALL = 0.01
EQUALLY_LOW = 1e-6
AROUND = np.arange(8)[:, None] * np.pi / 4
RADIAL = np.cos(AROUND), np.sin(AROUND)
WAYS = {n: np.array([p for p in np.ndindex(n + 1, n + 1, n + 1) if {0, n} & {*p}], float) - n / 2 for n in (2, 4)}
WAYS = {n: ways / np.linalg.norm(ways, axis=1)[:, None] for n, ways in WAYS.items()}
FINGERS = ("thumb", "index", "middle", "ring", "little")
BONES = "pelvis spine neck head scapula upper_arm forearm radius hand thigh shin kneecap foot toes".split()

Touch = namedtuple("Touch", "joint point direction cost grip most load", defaults=(0, ENDLESS, -1))

Load = namedtuple("Load", "at mass force", defaults=(0.0, (0.0, 0.0, 0.0)))

Support = namedtuple("Support", "by side column cost most")

Solution = namedtuple("Solution", "work residual forces held")


def cross(a, b):
    (x, y, z), (u, v, w) = a.tolist(), b.tolist()
    return np.array([y * w - z * v, z * u - x * w, x * v - y * u])


def across(normal):
    one = unit(cross(normal, np.array([1.0, 0, 0] if abs(normal[0]) < 0.9 else [0, 1.0, 0])))
    return one, cross(normal, one)


def cone(normal, mu):
    one, other = across(normal)
    return [normal + mu * d for d in (one, -one, other, -other)]


def rim(points, normal, ways=6):
    one, other = across(normal)
    off = points - points.mean(0)
    turns = (np.arange(ways) + 0.5) * 2 * np.pi / ways
    return sorted({int(np.argmax(off @ (np.cos(a) * one + np.sin(a) * other))) for a in turns})


def stopped(stop, angle):
    return np.clip((stop["free"] - angle) / (stop["free"] - stop["held"]), 0, 1)


def socket(table):
    given, costs = table["socket"], table["costs"]
    out, up, rim = np.array(given["out"]), np.array(given["up"]), given["rim"]
    front, found = np.cross(up, out), []
    for turn in np.arange(8) * np.pi / 4:
        rise, ahead = np.cos(turn), np.sin(turn)
        lean = rise * rim["up" if rise > 0 else "down"] * up + ahead * rim["front" if ahead > 0 else "back"] * front
        found.append(("socket", out + lean, costs["bone"], ENDLESS))
    most = given["capsule"] / LOAD
    return found + [("capsule", way, costs["ligament"], most) for way in (-out, up, -up, front, -front)]


class Figure:
    def __init__(self, model, path=RIG / "work.yaml", fibres=RIG / "fibres.yaml"):
        body = self.body = Pulls(model)
        sk = self.skeleton = body.skeleton
        table = self.table = tables.read(path)
        own = table["bodies"][sk.body]
        self.turns, self.at = body.turns, body.at
        self.blade = {s: [i for i, t in enumerate(self.turns) if (t.part, t.side) == ("blade", s)] for s in SIDES}
        self.slips = {s: [self.at["shoulder", s, f"slide {a}"] for a in "xyz"] for s in SIDES}
        self.socket = socket(table)
        self.sigma = np.array([t.reserve for t in self.turns])
        self.fibres = Fibres(body, own["strength"], fibres)
        self.newtons = self.fibres.newtons
        self.tissue = Tissue(body)
        self.volumes = self.fibres.volumes
        self.of = {(m, s): (body.strand_muscle == m) & (body.strand_side == s) for m in body.muscles for s in SIDES}
        mass = self.mass = masses.segments(sk)
        self.mass_joint = np.concatenate([mass.joint, mass.joint])
        self.mass_offset = np.concatenate([mass.offset + mass.rod, mass.offset - mass.rod])
        self.mass_weight = np.concatenate([mass.mass, mass.mass]) / 2 * own["weight"]
        self.finger = np.zeros(len(sk.names), int)
        for s, v in (("r", 1), ("l", 2)):
            self.finger[body.fingers[s] | body.below[body.index[f"thumb_01_{s}"]]] = v
        self.hands = {s: body.index[f"hand_{s}"] for s in SIDES}
        self.skin_joint, self.skin_offset = skin(model)
        blade = bodies.his(sk, "scapula_r")
        self.ribs = [bodies.place(sk, "scapula_r", np.array(place) - blade)[0] for place in table["ribs"]]
        self.on = {i: body.below[t.joint][self.mass_joint] for i, t in enumerate(self.turns) if t.kind != "fingers"}
        self.under = np.array([body.below[t.joint] for t in self.turns])
        self.loose = np.array([t.kind not in ("slide", "fingers") and t.part != "body" for t in self.turns])
        self.slides = np.array([t.kind == "slide" for t in self.turns])[:, None]
        self.fingered = np.array([t.kind == "fingers" for t in self.turns])
        self.grips_of = np.array([1 + SIDES.index(t.side) for t in self.turns if t.kind == "fingers"])

    def by_muscle(self, work):
        body = self.body
        shared = work * body.share
        out = {(m, s): float(shared[self.of[m, s]].sum()) for m in body.muscles for s in SIDES}
        for muscle, others in self.table["with"].items():
            for s in SIDES:
                out[muscle, s] = float(np.mean([out[other, s] for other in others]))
        return out

    def needs(self, work):
        counts = self.volumes * work * (work + SMALL)
        return float(counts @ work / max(counts.sum(), 1e-9))

    def falls(self, residual):
        weight = GRAVITY * self.mass_weight.sum()
        return bool(np.linalg.norm(residual[3:6]) > FALLS * weight or np.linalg.norm(residual[:3]) > FALLS * weight)

    def masses(self, world, loads=()):
        middles = [np.mean([place.point(world) for place in load.at], axis=0) for load in loads]
        return np.concatenate([moved(world, self.mass_joint, self.mass_offset), *(m[None] for m in middles)])

    def contacts(self, world, held, setup, stands=False):
        P = moved(world, self.skin_joint, self.skin_offset)
        out = self._floor(P, held, P[:, 1].min() if stands else 0.0)
        for anchor, target, on in held:
            prop = setup.get(on) if on else None
            if prop is not None:
                out += self._box(P, world, anchor, target) if prop.kind == "box" else self._bar(world, anchor, prop)
        return out

    def grips(self, world, loads):
        return [t._replace(load=k) for k, load in enumerate(loads) for at in load.at for t in self._bar(world, at)]

    def _floor(self, P, held, floor):
        height = P[:, 1] - floor
        near = height < self.table["touch"]
        head = self.skin_joint == self.body.index["head"]
        out = []
        if not any(a.name.startswith(("crown", "forehead")) and on == props.FLOOR for a, _, on in held):
            if (near & head).any():
                low = P[head & (height < height[head].min() + EQUALLY_LOW)].mean(axis=0)
                cost, most = self.table["costs"]["straight"], self.table["head"] / LOAD
                out.append(Touch(self.body.index["head"], low, UP, cost, most=most))
            near = near & ~head
        return out + self._patches(P, near, height, UP)

    def _box(self, P, world, anchor, target):
        own = np.isin(self.skin_joint, anchor.region or (anchor.joint,))
        normal = np.asarray(target.direction, float)
        off = (P - target.point) @ normal
        near = own & (np.abs(off) < self.table["touch"]) & target.over(P)
        if not near.any():
            if anchor.joint is None and not own.any():
                return []
            joint = self.body.index["pelvis"] if anchor.joint is None else anchor.joint
            point = P[own][np.argmin(np.abs(off[own]))] if anchor.joint is None else anchor.point(world)
            return self._pushed(int(joint), point, normal)
        return self._patches(P, near, off, normal)

    def _patches(self, P, near, off, normal):
        out, limit = [], self.table["touch"]
        patch = np.where(self.finger[self.skin_joint] > 0, -self.finger[self.skin_joint], self.skin_joint)
        for key in np.unique(patch[near]):
            picked = np.flatnonzero(near & (patch == key))
            grip = int(-key) if key < 0 else 0
            joint = self.hands[SIDES[grip - 1]] if grip else int(key)
            for k in picked[rim(P[picked], normal)]:
                out += self._pushed(joint, P[k], normal, grip, float(np.clip(2 - 2 * off[k] / limit, 0.1, 1)))
        return out

    def _pushed(self, joint, point, normal, grip=0, near=1.0):
        costs = self.table["costs"]
        straight, leaning = costs["straight"] / near**2, costs["leaning"] / near**2
        edges = [Touch(joint, point, g, leaning, grip) for g in cone(normal, self.table["friction"])]
        return [Touch(joint, point, normal, straight, grip), *edges]

    def _bar(self, world, anchor, prop=None):
        p, cost = anchor.point(world), self.table["costs"]["bar"]
        side = next((s for s in SIDES if self.body.below[self.hands[s]][anchor.joint]), None)
        if side is None and prop is None:
            return [Touch(anchor.joint, p, g, cost) for g in (*np.eye(3), *-np.eye(3))]
        if side is None:
            R, middle = world[anchor.joint, :3, :3], world[anchor.joint, :3, 3]
            away = middle - p if anchor.facing is None else R @ -np.array(anchor.facing)
            along = away @ prop.direction * prop.direction
            on_its_end = along @ along > away @ away / 2
            return self._pushed(anchor.joint, p, unit(along if on_its_end else away - along))
        hand = self.hands[side]
        R, wrist = world[hand, :3, :3], world[hand, :3, 3]
        middle = world[self.body.knuckles[side], :3, 3].mean(0)
        fingers = unit(middle - wrist)
        palm = unit(np.cross(R @ np.asarray(self.skeleton.axes[self.skeleton.names[hand]]["flexion"], float), fingers))
        back = palm if palm @ (wrist - p) > 0 else -palm
        carried = 1 + SIDES.index(side)
        if prop and prop.kind == "ring":
            d = unit(np.asarray(prop.at, float) - p)
            by_fingers = (d @ fingers > 0 or d @ back < 0) and d @ back < 0.5
            return [Touch(hand, p, d, cost, carried if by_fingers else 0)]
        axis = R @ np.asarray(self.skeleton.axes[f"middle_01_{side}"]["flexion"], float)
        opening = np.cross(p - middle, axis)
        width, out = np.cross(fingers, back), []
        line = prop.direction if prop else width
        along = line if line @ width >= 0 else -line
        fingers = unit(np.cross(back, along))
        back = np.cross(along, fingers)
        bases = RADIAL[0] * fingers + RADIAL[1] * back
        slide = self.table["along"]
        ways = []
        for base in bases:
            pull = base @ opening > 0
            lean = slide["fingers" if pull else "palm"] * along
            ways.append((base + lean, base - lean, carried if pull else 0))
        for w in (-0.03, 0.03):
            point = p + w * along
            for left, right, grip in ways:
                out.append(Touch(hand, point, left, cost, grip))
                out.append(Touch(hand, point, right, cost, grip))
        turned = self.table["costs"]["turn"], -1, self.table["turn"]
        return out + [Touch(hand, p, e, *turned) for e in (along, -along)]

    def pushes(self, U, C, touches, middles=()):
        out = np.zeros((len(self.turns) + 6 * len(middles), len(touches)))
        if not touches:
            return out
        joint, grip, load = (np.array(own) for own in zip(*((t.joint, t.grip, t.load) for t in touches)))
        point, direction = np.array([t.point for t in touches]), np.array([t.direction for t in touches])
        on = self.under[:, joint]
        on[self.fingered] = grip == self.grips_of[:, None]
        along = (direction * U[:, None]).sum(-1)
        force = np.where(self.slides, along, (np.cross(point - C[:, None], direction) * U[:, None]).sum(-1))
        moment = np.where(self.slides | self.fingered[:, None], 0.0, along)
        out[: len(self.turns)] = on * np.where(grip == -1, moment, LOAD * force)
        turned = (grip == -1)[:, None]
        for k, middle in enumerate(middles):
            force = np.where(turned, 0.0, LOAD * direction)
            moment = np.where(turned, direction, LOAD * np.cross(point - middle, direction))
            out[len(self.turns) + 6 * k :][:6] = np.hstack([force, moment]).T * (load == k)
        return out

    def supports(self, q, world, U, C):
        sk, body, out = self.skeleton, self.body, []
        costs = self.table["costs"]

        for s in SIDES:
            mirror = MIRROR if s == "l" else 1.0
            blade = body.index[f"scapula_{s}"]
            R, origin = world[blade, :3, :3], world[blade, :3, 3]
            acromion = R @ (body.acromion[s] - sk.positions[blade]) + origin

            def push(by, p, g, cost=costs["bone"], most=ENDLESS, side=s):
                column = np.zeros(len(self.turns))
                for i in self.blade[side]:
                    along = g if self.turns[i].kind == "slide" else cross(p - C[i], g)
                    column[i] = along @ U[i] * LOAD
                out.append(Support(by, side, column, cost, most))

            strut = unit(acromion - world[body.index[f"clavicle_{s}"], :3, 3])
            push("collarbone", acromion, strut)
            push("collarbone's joint", acromion, -strut, costs["ligament"])
            trunk = world[body.index["spine_05"], :3, 1]
            raised = np.degrees(np.arcsin(np.clip(trunk @ strut, -1, 1)))
            rise = unit(trunk - (trunk @ strut) * strut)
            for stop, way in zip(self.table["collarbone"], (rise, -rise), strict=True):
                push("collarbone's stop", acromion, way * stopped(stop, raised), most=stop["most"] / LOAD)
            off = R @ (unit(np.asarray(sk.axes["scapula_r"]["upward"], float)) * mirror)
            for place in self.ribs:
                push("ribs", R @ (place * mirror) + origin, off)
            for by, way, cost, most in self.socket:
                column = np.zeros(len(self.turns))
                column[self.slips[s]] = way * mirror * LOAD
                out.append(Support(by, s, column, cost, most))
            for stop in self.table["stops"]:
                joint = f"{stop['joint']}_{s}"
                angle = twist(q[body.index[joint]], sk.axes[joint]["flexion"])
                column = np.zeros(len(self.turns))
                column[self.at[stop["part"], s, "flexion"]] = stop["torque"] * stopped(stop, angle)
                most = stop.get("most", ENDLESS) / stop["torque"]
                out.append(Support(f"{stop['part']}'s stop", s, column, costs["bone"], most))
        return out


def skin(model):
    sk = model.skeleton
    bone = np.arange(len(sk.names))
    for j, between in sk.eases.items():
        bone[list(between)] = j
    V = np.concatenate([layer.V for layer in model.layers.values()])
    main = np.concatenate(
        [layer.joints[np.arange(len(layer.V)), layer.weights.argmax(1)] for layer in model.layers.values()]
    )
    main, joints, offsets = bone[main], [], []
    order = np.argsort(main, kind="stable")
    of_joint, starts = np.unique(main[order], return_index=True)
    for j, held in zip(of_joint, np.split(order, starts[1:])):
        if not (finger := sk.names[j].startswith(FINGERS)) and not sk.names[j].startswith(tuple(BONES)):
            continue
        own = V[held] - sk.positions[j]
        own = own[sorted({int(np.argmax(own @ way)) for way in WAYS[2 if finger else 4]})]
        if not sk.names[j].endswith(("_r", "_l")):
            own = np.unique(np.concatenate([own, own * [-1, 1, 1]]).round(6), axis=0)
        joints += [int(j)] * len(own)
        offsets.append(own)
    return np.array(joints), np.concatenate(offsets)


def share_load(A, b, w, up, sigma, power, x0=None, iters=60):
    lam = np.zeros(len(b)) if x0 is None else x0.astype(float)
    x, columns = np.empty(len(w)), np.ascontiguousarray(A.T, float)
    given = (np.ascontiguousarray(a, float) for a in (b, w, up, sigma))
    cubic = np.ascontiguousarray(np.broadcast_to(power, w.shape) == 3)
    if not compiled("shares", "shared")(columns, *given, cubic, SMALL, iters, x, lam):
        raise np.linalg.LinAlgError("the loads do not settle how to share them")
    return x, sigma**2 * lam, lam


class Moment:
    def __init__(self, figure, q, root=(0.0, 0.0, 0.0), held=(), setup=None, stands=False, loads=(), pace=None):
        self.figure, self.pace, body = figure, pace, figure.body
        self.q, self.loads = np.asarray(q), loads
        world = self.world = np.asarray(pose.world_matrices(figure.skeleton, self.q, root))
        self.U, self.C = body.axes(world)
        touches = figure.contacts(world, held, setup or {}, stands)
        self.touches = touches and touches + figure.grips(world, loads)
        self.points, self.middles = np.split(figure.masses(world, loads), [len(figure.mass_joint)])

    @cached_property
    def newtons(self):
        return self.figure.fibres.force(self.figure.body.lengths(self.world), self.pace)

    @cached_property
    def pull(self):
        return self.figure.body.arms(self.world, self.U, self.C) * self.newtons

    @cached_property
    def ground(self):
        return self.figure.pushes(self.U, self.C, self.touches, self.middles)

    @cached_property
    def supports(self):
        figure, cost = self.figure, self.figure.table["costs"]["bone"]
        carried = np.diag(figure.tissue.torques(self.q))
        tissue = [Support("tissue", "", column, cost, 1.0) for column in carried if column.any()]
        return figure.supports(self.q, self.world, self.U, self.C) + tissue

    def solve(self, acceleration=None):
        figure, turns, lines = self.figure, self.figure.turns, len(self.figure.newtons)
        falling = np.array([0, -GRAVITY, 0]) - (0 if acceleration is None else acceleration)
        weights = np.append(figure.mass_weight, [load.mass for load in self.loads])
        F, hung = np.split(weights[:, None] * falling, [len(figure.mass_weight)])
        asked = np.zeros(len(turns) + 6 * len(hung))
        for k, load in enumerate(self.loads):
            asked[len(turns) + 6 * k :][:3] = hung[k] + load.force
        sigma = np.append(figure.sigma, np.full(6 * len(hung), HUNG))
        turning = np.cross(self.points - self.C[:, None], F)
        along = (np.where(figure.slides[:, None], F, turning) * self.U[:, None]).sum(-1)
        asked[: len(turns)] = -(figure.under[:, figure.mass_joint] * along).sum(1) * ~figure.fingered
        pushed = [*self.touches, *self.supports]
        w = np.concatenate([figure.volumes, [p.cost for p in pushed]])
        up = np.concatenate([np.full(lines, ENDLESS), [p.most for p in pushed]])
        power = np.concatenate([np.full(lines, 3), np.full(len(w) - lines, 2)])
        columns = np.array([s.column for s in self.supports]).T
        apart = ((0, 6 * len(hung)), (0, 0))
        Z = np.hstack([np.pad(self.pull, apart), self.ground, np.pad(columns, apart)])
        x, _, lam = share_load(Z, asked, w, up, sigma, power)
        pushes = np.zeros((len(self.touches), 3))
        for k, t in enumerate(self.touches):
            pushes[k] = 0 if t.grip == -1 else t.direction * LOAD * x[lines + k]
        at, loose = np.array([t.joint for t in self.touches], int), np.zeros(len(asked))
        carried = figure.under[:, figure.mass_joint] @ F + figure.under[:, at] @ pushes
        loose[: len(turns)] = np.where(figure.loose, figure.table["slack"] * np.linalg.norm(carried, axis=1) + 1e-6, 0)
        free = np.flatnonzero(loose)
        either = np.repeat(np.eye(len(asked))[:, free], 2, axis=1) * np.tile([1, -1], len(free))
        Z, up = np.hstack([Z, either]), np.concatenate([up, np.repeat(loose[free], 2)])
        power = np.concatenate([power, np.full(2 * len(free), 2)])
        for cost in figure.table["costs"]["slack"] * np.array([10, 1]):
            costs = np.concatenate([w, np.full(2 * len(free), cost)])
            x, residual, lam = share_load(Z, asked, costs, up, sigma, power, lam)
            lam = np.where(np.abs(lam) < cost * loose, lam / 10, lam)
        size = np.array([1.0 if t.grip == -1 else LOAD for t in self.touches])
        touched = lines + len(self.touches)
        held = x[touched : lines + len(pushed)]
        return Solution(x[:lines], residual[: len(turns)], x[lines:touched] * size, held)

    def work(self, acceleration=None):
        figure = self.figure
        if not self.touches:
            return figure.by_muscle(np.zeros(len(figure.newtons))), False
        found = self.solve(acceleration)
        return figure.by_muscle(found.work), figure.falls(found.residual)


def describe(figure):
    sk, table = figure.skeleton, figure.table
    touching = {}
    for joint, offset in zip(figure.skin_joint, figure.skin_offset, strict=True):
        touching.setdefault(sk.names[joint], []).append(pose.rounded(offset))
    return {
        "weight": table["bodies"][sk.body]["weight"],
        "fibres": figure.fibres.describe(),
        "least": figure.fibres.least,
        "fastest": figure.fibres.fastest,
        "tissue": figure.tissue.moments,
        **{key: value for key, value in table.items() if key != "bodies"},
        "volumes": pose.rounded(figure.volumes[figure.body.strand_side == "r"]),
        "ribs": [pose.rounded(place) for place in figure.ribs],
        "skin": touching,
    }


def write_fixture(path, model, motion, clips):
    figure = Figure(model)
    right, left = (motion.anchors[f"palm_{s}"] for s in SIDES)
    back = anchors.Anchor("back", figure.body.index["spine_05"], (0.0, 0.06, -0.06))
    loaded = {
        "stand": [Load([right], 10)],
        "t_pose": [Load([right], force=(-30.0, 20.0, 10.0)), Load([left], 2)],
        "overhead_elbows_bent": [Load([right, left], 10)],
        "squat_bottom": [Load([back], 40)],
        "squat": [Load([right, left], 10)],
    }

    def worked(moment, speeding=None):
        found = moment.solve(speeding)
        by = {f"{muscle}_{side}": round(value, 5) for (muscle, side), value in figure.by_muscle(found.work).items()}
        return {"work": by, "falls": figure.falls(found.residual), "needs": round(figure.needs(found.work), 5)}

    def described(load):
        at = [{"joint": figure.skeleton.names[a.joint], "offset": pose.rounded(a.offset)} for a in load.at]
        return {"at": at, "mass": load.mass, "force": load.force}

    placed = {name: placing.place_pose(model, motion, name) for name in motion.public}
    clips = {clip["name"]: clip for clip in clips}
    cases = {name: (name, ()) for name in (*placed, *clips)}
    cases |= {f"{name}, loaded": (name, loads) for name, loads in loaded.items()}
    out = {"poses": {}, "clips": {}, "loads": {}}
    for case, (name, loads) in cases.items():
        out["loads"][case] = [described(load) for load in loads]
        if name in placed:
            out["poses"][case] = worked(of_pose(figure, motion, name, *placed[name], loads))
            continue
        last = len(clips[name]["rotations"]) - 1
        found = of_clip(figure, motion, clips[name], [last // 4, last // 2, last * 3 // 4], lambda *_, own=loads: own)
        out["clips"][case] = [{"time": t, **worked(m, speeding)} for t, m, speeding in found if m]
    path.write_text(json.dumps(out) + "\n")


def acceleration(points, loop):
    rate = balance._rate(points, loop)
    sigma = 0.1 * pose.FPS
    if not (loop and len(rate) > 2):
        return voxel.smoothed(rate, sigma, "nearest", axes=(0,))
    once = voxel.smoothed(rate[:-1], sigma, "wrap", axes=(0,))
    return np.concatenate([once, once[:1]])


def of_pose(figure, motion, name, q, root, loads=()):
    setup, hold = anchors.pose_hold(motion, name)
    on = motion.setups.get(setup, {}) if setup else {}
    held = anchors.pose_frame(hold, motion.anchors, on).targets if hold else ()
    return Moment(figure, q, root, held, on, stands=not held, loads=loads)


def of_clip(figure, motion, clip, frames=None, loads=lambda frame, world: ()):
    sk, q, root = figure.skeleton, clip["rotations"], clip["root_translation"]
    on = motion.setups.get(clip["setup"], {}) if clip["setup"] else {}
    held = anchors.clip_frames(sk, q, root, clip["holds"], motion.anchors, on)
    worlds = np.asarray(pose.world_matrices(sk, q, root))
    carried = [loads(frame, world) for frame, world in enumerate(worlds)]
    points = np.array([figure.masses(world, own) for world, own in zip(worlds, carried, strict=True)])
    speeding = acceleration(points, clip["loop"])
    pace = paces(figure.body.lengths(worlds), clip["loop"])
    if frames is None:
        count = max(2, int(round((len(q) - 1) / pose.FPS * RATE)) + 1)
        frames = np.unique(np.round(np.linspace(0, len(q) - 1, count)).astype(int))

    def moment(f):
        given = {"loads": carried[f], "pace": pace[f]}
        return None if held[f].flying else Moment(figure, q[f], root[f], held[f].targets, on, **given)

    return [(f / pose.FPS, moment(f), speeding[f]) for f in frames]

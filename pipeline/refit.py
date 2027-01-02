import copy
from dataclasses import dataclass, field

import numpy as np

from . import (
    anchors,
    balance,
    build,
    check_run,
    limbs,
    limits,
    masses,
    native,
    placing,
    pose,
    props,
    shapes,
    tiles,
)
from .checks.body import BETWEEN, SHAPES

TURN = 1.5
HELD = 0.5e-3
KEPT = np.radians(0.25)
SPARED = 0.5
STEADY = 0.014
RULED = 0.1
DEEPER = 0.5e-3
LOOSE = 3.0
WATCHED = 6
NOWHERE = -1
TURNED = 5.0
AXES = ("flexion", "side_bend", "rotation")
ARM = ("upper_arm", "forearm", "radius", "hand")
LIMB = {
    "scapula": ("protraction", "elevation"),
    "upper_arm": ("flexion", "abduction", "rotation"),
    "forearm": ("flexion",),
    "radius": ("supination",),
    "hand": ("flexion", "deviation"),
    "thigh": ("flexion", "abduction", "rotation"),
    "shin": ("flexion", "rotation"),
    "foot": ("dorsiflexion", "inversion"),
    "toes": ("extension",),
}


class Figure:
    def __init__(self, m, light, motion):
        self.m, self.light, self.sk, self.motion = m, light, m.skeleton, motion
        self.mass, self.rules, self.skin = masses.segments(m.skeleton), limits.Together(m.skeleton), pose.Surface(m)
        self.stands = pose.Surface(light)
        self.tiles = tuple(tiles.skin(own.V, own.joints, own.weights, own.shaped) for own in (self.skin, self.stands))
        self.contact, self._under = np.array([rule == limits.CONTACT for rule, _ in self.rules.terms]), {}
        self.between = SPARED * np.where(self.contact, SHAPES, BETWEEN)

    def playing(self, motion):
        out = copy.copy(self)
        out.motion = motion
        return out

    def played(self, name):
        try:
            return build.sample_clips(self.m, self.motion.only([], [name]))[0]
        except ValueError as problem:
            return problem

    def under(self, anchor):
        key = anchor.joint, tuple(anchor.offset), anchor.within, anchor.region
        if key not in self._under:
            off = self.skin.V - (self.sk.positions[anchor.joint] + anchor.offset)
            near = np.linalg.norm(off, axis=1) < anchor.within
            self._under[key] = np.flatnonzero(self.skin.bound(anchor.region) & near)
        return self._under[key]

    def solids(self, setup):
        props_ = self.motion.setups.get(setup, {}).items()
        return {props.FLOOR: None, **{name: p for name, p in props_ if p.kind not in ("ring", "band")}}

    def touched(self, world, solids):
        n, many = len(self.skin.V), np.empty((len(solids), 2), np.int64)
        near, off = np.empty(n * len(solids), np.int64), np.empty(n * len(solids))
        watched = np.empty(WATCHED * len(self.sk.names) * len(solids), np.int64)
        at = np.empty((len(watched), 3))
        native.compiled("fitted", "touched")(self.tiles[0], *self._laid(world, solids), near, off, watched, at, many)
        ends = np.cumsum(many, axis=0)
        near, off = (np.split(own[: ends[-1, 0]].copy(), ends[:-1, 0]) for own in (near, off))
        watched, at = (np.split(own[: ends[-1, 1]].copy(), ends[:-1, 1]) for own in (watched, at))
        return dict(zip(solids, zip(near, off))), dict(zip(solids, zip(watched, at)))

    def stood(self, world, solids):
        centre, out = self.mass.centre(world), np.empty(2)
        inside = native.compiled("fitted", "stood")(self.tiles[1], *self._laid(world, solids), centre, out)
        return None if np.isnan(inside) else (centre[[0, 2]], inside, out if out.any() else None)

    def borne(self, clip):
        setup, turns, root = self.motion.setups.get(clip["setup"], {}), clip["rotations"], clip["root_translation"]
        frames = anchors.clip_frames(self.sk, turns, root, clip["holds"], self.motion.anchors, setup)
        held, worlds = [None if f.flying else f.targets for f in frames], pose.world_matrices(self.sk, turns, root)
        run = [(0, len(held), clip["loop"], False)]
        inside, *way, on = check_run.support_of(self.light).of(worlds, held, [setup] * len(held), run).T
        return np.where(on == 1, inside, np.inf), np.stack(way, axis=1)

    def _laid(self, world, solids):
        bones = pose.skin_matrices(self.sk, world)[:, :3]
        return np.ascontiguousarray(bones), np.array([shapes.numbers(prop) for prop in solids.values()])


@dataclass
class Touch:
    pose: str
    still: bool
    free: bool
    turn: np.ndarray
    by: np.ndarray
    hip: np.ndarray
    adrift: np.ndarray
    setup: str | None
    over: np.ndarray
    stands: bool
    played: tuple = ()
    key: placing.Key | None = None
    held: list = field(default_factory=list)
    joined: list = field(default_factory=list)
    kept: list = field(default_factory=list)
    near: dict = field(default_factory=dict)
    watched: dict = field(default_factory=dict)
    round_it: dict = field(default_factory=dict)
    bent: dict = field(default_factory=dict)
    floor: tuple = ()
    soles: tuple = ()


def reached(keys, frames):
    stops, out = [k for k, key in enumerate(keys) if not key[2].get("pass")], []
    for k, (time, *_) in enumerate(keys):
        if k not in stops:
            first, last = keys[max(s for s in stops if s < k)][0], keys[min(s for s in stops if s > k)][0]
            eased = (time - first) / (last - first)
            time = first + (last - first) * (0.5 - np.sin(np.arcsin(1 - 2 * eased) / 3))
        out.append(min(int(round(time * pose.FPS)), frames - 1))
    return out


def _reaching_for(sk, reach, held):
    out = set()
    for limb in reach:
        if anchors._is_arm(sk, limb):
            below = sk.below(limb)
            out |= {anchor.name for anchor in held if anchor.joint in below}
        else:
            side = sk.names[limb][-2:]
            out |= {f"heel{side}", f"ball{side}"}
    return out


def touches(him, poses, clips, keyed):
    motion, sk, out = him.motion, him.sk, []

    def seen(name, still, q, root, setup, hold, **more):
        by = pose.qmul(q[0], pose.qconj(motion.local(name)[0][0]))
        world = pose.world_matrices(sk, q, root)
        solids, held = him.solids(setup), anchors.held(hold, motion.anchors)
        hung = any("tilt" in e or (solids.get(e.get("prop")) and solids[e["prop"]].kind == "cylinder")
                   for e in hold.values())  # fmt: skip
        stands = None if hung else him.stood(world, solids)
        stands = stands is not None and stands[1] > 0.9 * balance.MARGIN
        over = him.mass.centre(world)[[0, 2]]
        fixes = [np.eye(3) if t is anchors.PIN else t.fixes for t in held.values()] or [np.diag([0.0, 1.0, 0.0])]
        share, ways = np.linalg.eigh(sum(fixes))
        bound = share < 1e-9 if setup or name in keyed else []
        ways = ways[:, bound]
        hip = sk.offsets[0] + root
        placed = q[0], by, hip, ways @ ways.T, setup, over, stands
        touch = Touch(name, still, bool(held), *placed, **more)

        reach = anchors.pose_reach(motion, name) if still else touch.key.reach
        soft = _reaching_for(sk, reach, held)
        floor = [a for a in held if hold[a.name].get("prop") == props.FLOOR]
        if (len(floor) == 1 and floor[0].whole(sk)) or (len(floor) > 1 and any(a.joint is None for a in floor)):
            touch.floor = tuple(a.name for a in floor)
        elif len(floor) > 1:
            feet = (("heel_r", "ball_r"), ("heel_l", "ball_l"))
            on_floor = {a.name for a in floor}
            if on_floor <= {n for foot in feet for n in foot}:
                touch.soles = tuple(foot for foot in feet if set(foot) <= on_floor - soft)
        support = {a for a in held if a.name not in soft}
        fixed = touch.key and len(support) < len(held) and all(held[a] is anchors.PIN for a in support)
        pins = dict(touch.key.held) if fixed else {}
        for anchor, target in held.items():
            if anchor.joint is not None:
                fixes, rests = None if target is anchors.PIN else target.fixes, None
                if fixes is not None and target.kind == "plane" and anchor.within:
                    rests = target.direction, target.point @ target.direction
                point = pins[anchor].point if fixed and anchor in support else anchor.point(world)
                touch.held.append((anchor.name, point, fixes, rests))
            if balance.grip(anchor) and (on := hold[anchor.name].get("prop")):
                touch.round_it.setdefault(on, set()).update(sk.below(anchor.joint))
        touch.joined = [
            (a.name, b.name, a.point(world) - b.point(world)) for a, b in anchors.touches(hold, motion.anchors)
        ]
        touch.near, touch.watched = him.touched(world, solids)
        out.append(touch)

    def own(name):
        setup, hold = anchors.pose_hold(motion, name)
        q, root = placing.place_pose(him.m, motion, name)
        hold, reach = hold or {}, anchors.pose_reach(motion, name) if hold else ()
        held = [anchor for anchor, target in anchors.held(hold, motion.anchors).items() if target is not anchors.PIN]
        seen(name, True, q, root, setup, hold, bent=placing.bent(sk, q, reach, held))

    for name in poses:
        if anchors.pose_hold(motion, name)[1] or name not in keyed:
            own(name)
    for name in clips:
        keys, (times, *_), setup = motion.clips[name]["keys"], motion.sample(name), anchors.clip_holds(motion, name)[0]
        at = reached(keys, len(times))
        for (_, key, *_), f, found in zip(keys, at, placing.place_keys(him.m, motion, name, at)):
            if found:
                seen(key, False, found.q, found.root, setup, found.hold, played=(name, f), key=found)
    return out


def grips(sk, reach, held):
    out = {}
    for arm in reach:
        own = {anchor.joint: target for anchor, target in held if anchor.joint in sk.below(arm)}
        if anchors._is_arm(sk, arm) and len(own) == 1:
            for hand, target in own.items():
                if target.kind == "line" or target.tilt is None:
                    out[hand] = target.direction if target.kind in ("line", "plane") else None
    return out


def _within_a_turn(degrees):
    return 180.0 - (180.0 - degrees) % 360.0


def _turn(v):
    angle = float(np.linalg.norm(v))
    return pose.IDENTITY if angle < 1e-12 else pose.quat(np.asarray(v) / angle, np.degrees(angle))


class Fit:
    held, turning = HELD, LOOSE

    def __init__(self, her, seen, names, size, him_offset, back=-np.inf):
        self.her, self.size, self.names, self.back = her, size, names, back
        sk, self.seen = her.sk, [t for t in seen if t.pose in names]
        angles, q, hung = her.motion._given(her.motion.poses[names[0]], f"pose {names[0]}")
        ranges = limits.load(sk)
        for j in hung:
            name = sk.names[j]
            within = {r: own["limit"] for r, own in ranges.get(name, {}).items()}
            angles[name] = pose.decompose(dict([*sk.axes[name].items()][-3:]), q[j], within)
        bent = next((t.bent for t in self.seen if t.still), {})
        self.base = {**{j: dict(r) for j, r in angles.items()}, **bent}
        self.made_up = {
            (j, r): v - angles.get(j, {}).get(r, 0.0) for j in bent if j[:-2] in ARM for r, v in bent[j].items()
        }
        hung = {sk.names[j] for j in hung}
        chains = [(sk.joints("spine"), r) for r in AXES] + [(sk.joints("neck"), "flexion"), (["pelvis"], "flexion")]
        chains += [(["pelvis"], r) for r in AXES[1:]]
        single = [([j + side], r) for side in ("_r", "_l") for j, rotations in LIMB.items() for r in rotations]
        self.free = [(joints, r) for joints, r in chains + single if not hung & set(joints)]
        self.even = self._even()
        self.put = sk.offsets[0] - size * him_offset
        self.unit, self.x = np.full(len(self.free), TURN), np.zeros(len(self.free) + 6 * len(self.seen))

    def _even(self):
        sk, rest = self.her.sk, {}
        for j, name in enumerate(sk.names):
            mine, twin = self.base.get(name, rest), self.base.get(sk.names[sk.mirror[j]], rest)
            uneven = {r for r in {*mine, *twin} if abs(mine.get(r, 0.0) - twin.get(r, 0.0)) > 1e-6}
            aside = [mine.get(r, 0.0) for r in AXES[1:]] if sk.mirror[j] == j else [0.0, 0.0]
            if name == "root":
                aside[0] = (aside[0] + 90.0) % 180.0 - 90.0
            if uneven or max(map(abs, aside)) > 1e-6:
                return False
        return True

    def _composed(self, x):
        angles = {j: dict(r) for j, r in self.base.items()}
        for (joints, rotation), v in zip(self.free, x):
            for j in joints:
                entry = angles.setdefault(j, {})
                entry[rotation] = entry.get(rotation, 0.0) + float(v)
        compose = self.her.motion._compose
        return angles, np.array([compose(j, a) if (a := angles.get(j)) else pose.IDENTITY for j in self.her.sk.names])

    def local(self, x):
        angles, q = self._composed(x)
        return self.her.motion.driven(angles, q), angles

    def _part(self, name, share=1.0):
        anchor = self.her.motion.anchors[name]
        return anchor.joint, (*(share * (self.her.sk.positions[anchor.joint] + anchor.offset)), share)

    def linked(self, touch, *, align=False):
        held = [([self._part(name)], at) for name, at, fixes, _ in touch.held if fixes is None]
        joined = [([self._part(a), self._part(b, -1.0)], np.zeros(3) if align else gap) for a, b, gap in touch.joined]
        kept = [([(joint, (*own, 0.0))], way, KEPT) for joint, own, way in touch.kept]
        return [(parts, self.size * at, self.held) for parts, at in held + joined] + kept

    def _ends(self):
        ranges, out = limits.load(self.her.sk), []
        for joints, rotation in self.free:
            lo, hi = -np.inf, np.inf
            for j in joints:
                least, most = ranges.get(j, {}).get(rotation, {}).get("limit", (-np.inf, np.inf))
                now = self.base.get(j, {}).get(rotation, 0.0)
                lo, hi = max(lo, min(least - now, 0.0)), min(hi, max(most - now, 0.0))
            out.append((lo - 1e-9, hi + 1e-9))
        return out

    def _inside(self):
        spare, past = np.where(self.her.contact, 1e-3, limits.SLACK / 2), self.her.rules.excess([self.base])[0]
        return np.maximum(spare - np.maximum(np.where(np.isfinite(past), past, -np.inf) + spare, 0.0), self.back)

    def _task(self, *, align=False):
        her, sk, size, seen = self.her, self.her.sk, self.size, self.seen
        rules, column, anchor = her.rules, pose.columns(sk), her.motion.anchors
        linked = [self.linked(touch, align=align) for touch in seen]
        guided = [[held for held in touch.held if held[2] is not None] for touch in seen]
        parts = [own for links in linked for own, *_ in links]
        resting = list(dict.fromkeys(name for own in guided for name, *_, rests in own if rests))
        under = [her.under(anchor[name]) for name in resting]
        soles = [touch.soles if align else () for touch in seen]
        feet = [(anchor[heel], anchor[ball]) for pair in soles for heel, ball in pair]
        floor, excluded = [], []
        for touch in seen:
            floor.append([])
            if not align or not touch.floor:
                excluded.append(())
                continue
            supports = [anchor[name] for name in touch.floor]
            masked = [her.stands.bound(a.region) for a in supports if not a.whole(sk)]
            excluded.append(np.flatnonzero(np.logical_or.reduce(masked)) if masked else ())
            for a in supports:
                if a.joint is None:
                    vertices = np.flatnonzero(her.skin.bound(a.region))
                    if len(vertices):
                        floor[-1].append(len(under))
                        under.append(vertices)
        solids = [(touch, on) for touch in seen for on in touch.watched]
        shaped = [her.solids(touch.setup) for touch in seen]
        round_it = np.zeros((len(solids), len(sk.names)), bool)
        for own, (touch, on) in zip(round_it, solids):
            own[list(touch.round_it.get(on, ()))] = True

        def first(rows):
            return np.cumsum([0, *map(len, rows)])

        def joined(rows):
            return np.concatenate([*rows, ()])

        return native.struct(
            "fitting",
            "Task",
            held_within=self.held,
            steady=STEADY,
            base=pose.rows(sk, [self.base], 4 * len(rules.arms))[0],
            first_moved=first([joints for joints, _ in self.free]),
            moved=[column[j, rotation] for joints, rotation in self.free for j in joints],
            ends=self._ends(),
            unit=self.unit,
            inside=self._inside(),
            per=np.where(her.contact, DEEPER, RULED),
            put=self.put,
            turns=[touch.turn for touch in seen],
            hips=[size * touch.hip for touch in seen],
            adrift=[touch.adrift for touch in seen],
            over=[size * touch.over for touch in seen],
            loose=[self.turning if touch.free else TURN for touch in seen],
            stands=[touch.stands for touch in seen],
            first_linked=first(linked),
            linked_at=[at for own in linked for _, at, _ in own],
            linked_within=[within for own in linked for *_, within in own],
            first_part=first(parts),
            part_joint=[joint for own in parts for joint, _ in own],
            part_share=[share for own in parts for _, share in own],
            first_guided=first(guided),
            guided=[(anchor[name].joint, resting.index(name) if rests else NOWHERE)
                    for own in guided for name, *_, rests in own],
            guided_place=[self._part(name)[1][:3] for own in guided for name, *_ in own],
            guided_at=[size * at for own in guided for _, at, *_ in own],
            guided_fixes=[fixes for own in guided for _, _, fixes, _ in own],
            guided_rests=[(*rests[0], size * rests[1]) if rests else (0.0,) * 4 for own in guided for *_, rests in own],
            first_under=first(under),
            under=joined(under),
            first_floor=first(floor),
            floor=joined(floor),
            first_excluded=first(excluded),
            excluded=joined(excluded),
            first_sole=first(soles),
            sole=[heel.joint for heel, _ in feet],
            across=[limbs.across(sk, heel, ball) for heel, ball in feet],
            level=np.radians(TURN),
            first_solid=first([touch.watched for touch in seen]),
            shapes=[shapes.numbers(own[on]) for own, touch in zip(shaped, seen) for on in touch.watched],
            round_it=round_it,
            first_near=first([touch.near[on][0] for touch, on in solids]),
            near=joined(touch.near[on][0] for touch, on in solids),
            near_off=joined(touch.near[on][1] for touch, on in solids),
            first_watched=first([touch.watched[on][0] for touch, on in solids]),
            watched=joined(touch.watched[on][0] for touch, on in solids),
            watched_at=np.concatenate([np.zeros((0, 3)), *(size * touch.watched[on][1] for touch, on in solids)]),
        )  # fmt: skip

    def _solve(self, align):
        her = self.her
        figure, rules, mass = pose.figure(her.sk), her.rules.laid, her.mass.laid
        native.compiled("fitted")(figure, rules, mass, *her.tiles, self._task(align=align), self.x)

    def solve(self, *, align=False):
        sk = self.her.sk
        if self.seen:
            self._solve(align)
        n = len(self.free)
        if self.even:
            for i, twin in enumerate(self._twins()):
                if sk.mirror[sk.index(self.free[i][0][0])] == sk.index(self.free[i][0][0]):
                    self.x[i] *= self.free[i][1] == AXES[0]
                else:
                    self.x[i] = self.x[twin] = (self.x[i] + self.x[twin]) / 2
        _, angles = self.local(self.x[:n])
        if (turn := self._root()) is not None:
            angles["root"] = self._as_written(pose.decompose(sk.axes["root"], turn))
            if self.even:
                angles["root"] = self._upright(turn, angles["root"])
        ranges = limits.load(sk)
        for (j, r), degrees in self.made_up.items():
            least, most = ranges.get(j, {}).get(r, {}).get("limit", (-np.inf, np.inf))
            angles[j][r] = min(max(angles[j][r] - degrees, least), most)
        out = {j: {r: round(float(v), 3) + 0.0 for r, v in angles[j].items()} for j in sk.names if j in angles}
        out = {j: {r: v for r, v in own.items() if v or r in self.base.get(j, ())} for j, own in out.items()}
        out = {j: own for j, own in out.items() if own}
        if not self.free:
            return out, (0.0, "root", AXES[0])
        most = int(np.argmax(np.abs(self.x[:n])))
        return out, (float(self.x[most]), self.free[most][0][0], self.free[most][1])

    def _root(self):
        found = {}
        for k, touch in enumerate(self.seen):
            own = self.x[len(self.free) + 6 * k :][:3]
            turn = pose.qmul(_turn(own), touch.turn)
            if abs(touch.by[3]) > np.cos(np.radians(TURNED / 2)):
                turn = pose.qmul(pose.qconj(touch.by), turn)
            found.setdefault(touch.still, (turn, touch.free))
        if not found or (True in found and not found[True][1]):
            return found[True][0] if found else None
        turns = [found[still][0] for still in (False, True) if still in found]
        return turns[0] if abs(turns[0] @ turns[-1]) > np.cos(np.radians(TURNED / 2)) else turns[-1]

    def _twins(self):
        sk, index = self.her.sk, {(joints[0], r): i for i, (joints, r) in enumerate(self.free)}
        return np.array([
            index.get((sk.names[sk.mirror[sk.index(joint)]], r), i) for (joint, r), i in index.items()
        ], int)  # fmt: skip

    def _as_written(self, angles):
        written = self.base.get("root", {})

        def off(way):
            return sum(abs(_within_a_turn(degrees - written.get(r, 0.0))) for r, degrees in way.items())

        twin = {r: _within_a_turn(180.0 + (-v if r == AXES[1] else v)) for r, v in angles.items()}
        return twin if off(twin) < off(angles) - 1e-6 else angles

    def _upright(self, turn, given):
        for side_bend in (0.0, 180.0):
            upright = {"flexion": given["flexion"], "side_bend": side_bend, "rotation": 0.0}
            if abs(pose.qmul(pose.qconj(self.her.motion._compose("root", upright)), turn)[3]) > np.cos(
                np.radians(0.25)
            ):
                return upright
        return given

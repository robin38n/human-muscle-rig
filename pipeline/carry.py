import copy
import json
from dataclasses import dataclass, field, replace
from functools import cache, partial
from itertools import chain
from pathlib import Path

import numpy as np

from . import (
    anchors,
    balance,
    bodies,
    build,
    check_run,
    examples,
    kept,
    limbs,
    limits,
    lite,
    masses,
    model,
    motionfile,
    native,
    parallel,
    placing,
    pose,
    props,
    shapes,
    tiles,
    trace,
)
from .checks.body import BETWEEN, SHAPES
from .paths import BODIES, BODY, BUILD

HAND = 0.03
TURN = 1.5
HELD = 0.5e-3
KEPT = np.radians(0.25)
ROUNDS = 3
SPARED = 0.5
STEADY = 0.014
RULED = 0.1
DEEPER = 0.5e-3
LOOSE = 3.0
WATCHED = 6
NOWHERE = -1
TURNED = 5.0
STEPS = 4
JUMP = 0.02
EVERY_FRAME = (
    "range of motion",
    "anchors and props",
    "anchors and props, lite",
    "grip on a bar",
    "stance",
    "stance, lite",
    "balance",
)
SOME_FRAMES = ("limbs out of the trunk",)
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


def sized(data, factor):

    def scaled(entry, names):
        return {
            k: (np.round(np.multiply(v, factor), 6) + 0.0).tolist() if k in names and v is not None else v
            for k, v in entry.items()
        }

    def prop(entry):
        thick = entry.get("kind") == "box" or entry.get("kind") == "cylinder" and entry.get("radius", 0) > HAND
        wide = ("radius", "edge") if thick else ()
        return scaled(entry, ("at", "size", "length", "strap", "longest", "bend", *wide))

    def held(entry):
        hold = {a: scaled(t, ("at", "swing")) if isinstance(t, dict) else t for a, t in entry.get("hold", {}).items()}
        return {**entry, **({"hold": hold} if "hold" in entry else {})}

    def key(written):
        return [*written[:2], held(scaled(written[2], ("hop",)))]

    return {
        **data,
        "setups": {n: {**s, "props": [prop(p) for p in s["props"]]} for n, s in data["setups"].items()},
        "poses": {n: held(scaled(s, ("lift",))) for n, s in data["poses"].items()},
        "clips": {n: {**c, "keys": [key(k) for k in c["keys"]]} for n, c in data["clips"].items()},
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


def _reached(keys, frames):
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
        at = _reached(keys, len(times))
        for (_, key, *_), f, found in zip(keys, at, placing.place_keys(him.m, motion, name, at)):
            if found:
                seen(key, False, found.q, found.root, setup, found.hold, played=(name, f), key=found)
    return out


def _grips(sk, reach, held):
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


def _thinned(clip, spec):
    last, keys = len(clip["times"]) - 1, [key[0] * pose.FPS for key in spec["keys"]]
    frames = [a + (b - a) * s / STEPS for a, b in zip(keys, keys[1:]) for s in range(STEPS)] + [last]
    begins = [min(int(round(h["time"] * pose.FPS)), last) for h in clip["holds"]]
    frames = sorted({min(int(round(f)), last) for f in frames} | set(begins))
    return {
        **clip,
        "times": clip["times"][frames],
        "rotations": clip["rotations"][frames],
        "root_translation": clip["root_translation"][frames],
        "holds": [{**h, "time": frames.index(b) / pose.FPS} for h, b in zip(clip["holds"], begins)],
    }


def _jump(sk, clip):
    at = np.array([
        pose.world_matrices(sk, q, root)[:, :3, 3] for q, root in zip(clip["rotations"], clip["root_translation"])
    ])  # fmt: skip
    step = np.linalg.norm(np.diff(at, axis=0), axis=2)
    if len(step) < 3:
        return 0.0, 0, sk.names[0]
    over = step[1:-1] - 3 * np.maximum(step[:-2], step[2:])
    f, j = np.unravel_index(np.argmax(over), over.shape)
    return float(over[f, j]), int(f) + 2, sk.names[j]


def _past(figure, clip):
    past = figure.rules.excess_of(clip["rotations"])
    return np.where(np.isfinite(past), past, -np.inf)


def _pressed(her, name, clip, his):
    keys, past, out = her.motion.clips[name]["keys"], _past(her, clip), {}
    if (past <= her.between).all():
        return out
    past -= np.maximum(her.between, his().max(axis=0))
    at = _reached(keys, len(past))
    for before, (_, key, *_), after in zip([at[0], *at], keys, [*at[1:], at[-1]]):
        if (far := past[before : after + 1].max(axis=0)).max() > 0:
            out[key] = np.maximum(out.get(key, -np.inf), far)
    return out


def _tipping(her, name, clip, his):
    inside, way = her.borne(clip)
    if (inside >= 0.9 * STEADY).all():
        return {}
    lack, out = np.minimum(STEADY, his().min()) - inside, {}
    at = _reached(her.motion.clips[name]["keys"], len(lack))
    for pair in zip(at, at[1:]):
        worst = pair[0] + int(np.argmax(lack[pair[0] : pair[1] + 1]))
        if lack[worst] > 0:
            world = pose.world_matrices(her.sk, clip["rotations"][worst], clip["root_translation"][worst])
            falls = her.mass.centre(world)[1] / -masses.GRAVITY[1]
            moves = np.isin(at, pair)
            if clip["loop"]:
                moves[[0, -1]] = moves[0] or moves[-1]
            moved = np.interp(range(len(lack)), at, moves)
            gain = max(1.0, (moved - falls * balance._rate(moved, clip["loop"]))[worst])
            for f in pair:
                out[name, f] = max(out.get((name, f), way[:0]), lack[worst] * way[worst] / gain, key=np.linalg.norm)
    return out


def _held_back(her, name, far):
    own = her.rules.excess_of(her.motion.local(name)[0][None])[0]
    return np.where(far > 0, far - np.where(np.isfinite(own), own, np.inf), -np.inf)


def _as_played(sk, touch, hers):
    key, out = touch.key, []
    grips = _grips(sk, key.reach, key.held)
    turned = (key.q, key.shown[0], hers["rotations"][touch.played[1]]) if grips else ()
    turned = [pose.world_matrices(sk, q, np.zeros(3))[:, :3, :3] for q in turned]
    for hand, way in grips.items():
        posed, shown, wanted = (turns[hand] for turns in turned)
        turn = wanted @ shown.T @ posed
        out += [(hand, turn.T @ along, along) for along in (turn.T[:2] if way is None else [way])]
    return out


def _problems(her, poses, played):
    placed, out, clips = {}, [], []
    try:
        for name in poses:
            placed[name] = placing.place_pose(her.m, her.motion, name)
        for clip in played:
            if isinstance(clip, ValueError):
                raise clip
            far, frame, joint = _jump(her.sk, clip)
            if far > JUMP:
                out.append(f"steps: {clip['name']} frame {frame}: {joint} jumps by {far * 1000:.0f} mm")
            clips.append(clip)
    except ValueError as problem:
        return [f"placement: {problem}"]
    thinned = [_thinned(clip, her.motion.clips[clip["name"]]) for clip in clips]
    for checks, shown in ((EVERY_FRAME, clips), (SOME_FRAMES, thinned)):
        results, _ = check_run.run(check_run.Placed(her.m, her.light, her.motion, placed, shown), checks, _quiet)
        out += [f"{r['name']}: {r['detail'].split('; ')[0]}" for r in results if not r["ok"]]
    return out


def _fails(her, poses, played):
    if not _problems(her, poses, played.values()):
        return {}
    units = [(("pose", name), ([name], [])) for name in poses]
    units += [(("clip", name), ([], [clip])) for name, clip in played.items()]
    found = parallel.tmap(lambda unit: _problems(her, *unit[1]), units)
    return {unit: problems for (unit, _), problems in zip(units, found) if problems}


def _quiet(*_):
    pass


@trace.once
def _figure(body):
    m = model.build(_quiet, body)
    return Figure(m, lite.build(_quiet, body), None), pose.Body(m), anchors.load(m.skeleton)


def _playing(body, own, before):
    figure, solid, places = _figure(body)
    parts = [motionfile.examples(body), own] if before else [own]
    return figure.playing(pose.Motion(figure.sk, parts, solid, places))


def _alike(poses):
    out = {}
    for name, spec in poses.items():
        angles = {k: v for k, v in spec.items() if k not in motionfile.NOT_ANGLES or k == "hang"}
        out.setdefault(json.dumps(angles, sort_keys=True), []).append(name)
    return list(out.values())


def _reaching(motion, name):
    spec = motion.clips[name]
    found = [set(h["hold"]) for h in anchors.clip_holds(motion, name)[1]]
    if not found or any(one != found[0] for one in found) or anchors.clip_reach(motion, name):
        return None
    sk, held = motion.skeleton, [motion.anchors[a] for a in found[0]]
    arms = [f"upper_arm{s}" for s in ("_r", "_l")]
    arms = [a for a in arms if sum(h.joint in sk.below(sk.index(a)) for h in held if h.joint is not None) == 1]
    legs = [f"thigh{s}" for s in ("_r", "_l") if {f"heel{s}", f"ball{s}"} <= found[0]]
    if not arms + legs:
        return None
    time, key, options = spec["keys"][0]
    return {**spec, "keys": [[time, key, {**options, "reach": legs + arms}], *spec["keys"][1:]]}


def _groups(data):
    group = {name: name for name in data["poses"]}

    def find(name):
        while group[name] != name:
            name = group[name]
        return name

    keys = {clip: [key[1] for key in spec["keys"] if key[1] in group] for clip, spec in data["clips"].items()}
    for names in [*keys.values(), *_alike(data["poses"])]:
        for name in names[1:]:
            group[find(name)] = find(names[0])
    out = {}
    for name in group:
        out.setdefault(find(name), ([], []))[0].append(name)
    for clip, names in keys.items():
        if names:
            out[find(names[0])][1].append(clip)
    return sorted(out.values(), key=lambda g: -len(g[0]) - 3 * len(g[1]))


def _group(names, played, data, flat):
    setups = {flat[kind][name].get("setup") for kind, these in (("poses", names), ("clips", played)) for name in these}
    return (
        names,
        played,
        {
            "poses": {n: (data["poses"][n], flat["poses"][n]) for n in sorted(names)},
            "clips": {c: (data["clips"][c], flat["clips"][c]) for c in sorted(played)},
            "setups": {s: (data["setups"].get(s), flat["setups"].get(s)) for s in sorted(setups - {None})},
            "anchors": (data["anchors"], flat["anchors"]),
        },
    )


@dataclass
class _Try:
    her: Figure
    changes: dict
    played: dict
    clips: dict = field(default_factory=dict)
    fails: dict = field(default_factory=dict)

    def judged(self, names, clips):
        self.fails = _fails(self.her, names, {name: self.played[name] for name in clips})
        return self

    def reaching(self, written):
        out, found = {}, dict(self.fails)
        for name in [name for kind, name in self.fails if kind == "clip"]:
            if spec := _reaching(written, name):
                her = self.her.playing(self.her.motion.replaced(clips={name: spec}))
                left = _problems(her, [], [her.played(name)])
                if len(left) < len(found["clip", name]):
                    out[name], found["clip", name] = spec, left
        return replace(self, clips=out, fails={unit: left for unit, left in found.items() if left})

    def many(self):
        return sum(map(len, self.fails.values()))


class _Fits:
    def __init__(self, him, her, poses, clips, *, align=False):
        self.align = align
        self.him, self.written, self.her = him, her, her
        self.his = cache(him.played)
        self.his_past = lambda name: _past(him, self.his(name))
        self.his_support = lambda name: him.borne(self.his(name))[0]
        self.size, flat = bodies.load(BODY)["stature"], her.motion.poses
        self.poses = {name: flat[name] for name in poses}
        keyed = {key[1] for clip in her.motion.clips.values() for key in clip["keys"]}
        units = [([], [name]) for name in clips] + [([name], []) for name in poses]
        self.alike = _alike({name: spec for name, spec in self.poses.items() if not set(spec) <= {"public"}})
        self.own = {name: k for k, names in enumerate(self.alike) for name in names}
        self.seen, self.back, self.changes = [[] for _ in self.alike], [-np.inf] * len(self.alike), {}
        for touch in chain.from_iterable(parallel.tmap(lambda unit: touches(him, *unit, keyed), units)):
            if touch.pose in self.own:
                self.seen[self.own[touch.pose]].append(touch)
        self.played, self.first, open_, stale = {}, None, range(len(self.alike)), clips
        for left in reversed(range(ROUNDS)):
            self._fit(open_)
            self.played.update(zip(stale, parallel.tmap(self.her.played, stale)))
            if not left or not (open_ := self._press(stale)):
                break
            self.first = self.first or self.now()
            stale = [name for name in clips if any(self.own.get(k[1]) in open_ for k in her.motion.clips[name]["keys"])]

    def now(self):
        return _Try(self.her, dict(self.changes), dict(self.played))

    def _fit(self, those):
        def fitted(k):
            given = self.seen[k], self.alike[k], self.size, self.him.sk.offsets[0], self.back[k]
            return Fit(self.written, *given).solve(align=self.align)

        for k, (angles, change) in zip(those, parallel.tmap(fitted, those)):
            for name in self.alike[k]:
                spec, self.changes[name] = self.poses[name], change
                kept = {key: spec[key] for key in motionfile.NOT_ANGLES if key in spec and key != "hang"}
                self.poses[name] = kept | angles
        self.her = self.her.playing(self.her.motion.replaced(self.poses))

    def _press(self, names):
        played = {name: c for name, c in self.played.items() if not isinstance(c, ValueError)}
        pressed, tipping = set(), {}
        for name in (name for name in names if name in played):
            for key, far in _pressed(self.her, name, played[name], partial(self.his_past, name)).items():
                if (k := self.own.get(key)) is not None:
                    self.back[k] = np.maximum(self.back[k], _held_back(self.her, key, far))
                    pressed.add(k)
            tipping |= _tipping(self.her, name, played[name], partial(self.his_support, name))
        for k, touch in ((k, touch) for k, seen in enumerate(self.seen) for touch in seen):
            if touch.played in tipping:
                touch.over = touch.over - tipping[touch.played] / self.size
                pressed.add(k)
        for touch in chain.from_iterable(self.seen[k] for k in pressed):
            if touch.played and touch.played[0] in played:
                touch.kept = _as_played(self.her.sk, touch, played[touch.played[0]])
        return sorted(pressed)


def _arm_turns(original, motion, clip):
    if anchors.clip_reach(motion, clip):
        return {}
    rules = limits.Together(motion.skeleton)
    past = rules.excess_of(motion.sample(clip)[1]).max(axis=0)
    if not any(rule == "arm_turn" and d > limits.SLACK for (rule, _), d in zip(rules.terms, past)):
        return {}
    names = list(dict.fromkeys(key[1] for key in motion.clips[clip]["keys"]))
    before = limits.Together(original.skeleton)
    source = before.rows([original.angles(original.poses[n]) for n in names])
    target = rules.rows([motion.angles(motion.poses[n]) for n in names])
    changed = {n: {} for n in names}
    for joint in rules.arms:
        key = f"{joint}.turn"
        shift = source[:, before.column[key]] - target[:, rules.column[key]]
        for n, delta in zip(names, (shift + 180) % 360 - 180):
            if any(joint in original.skeleton.joints(group) for group in original.poses[n].get("hang", ())):
                continue
            arm = motion.angles(motion.poses[n]).get(joint, {})
            changed[n][joint] = round(arm.get("rotation", 0.0) + float(delta), 3)
    return changed


def _resting(written, todo):
    motion = written.motion

    def alone(hold):
        if not hold or len(hold) != 1:
            return False
        ((name, entry),) = hold.items()
        anchor = motion.anchors[name]
        return entry.get("prop") == props.FLOOR and anchor.joint is None and not anchor.whole(motion.skeleton)

    def test(group):
        names, clips, _ = group
        if not all(alone(anchors.pose_hold(motion, n)[1]) for n in names):
            return None
        if not all(alone(h["hold"]) for c in clips for h in anchors.clip_holds(motion, c)[1]):
            return None
        trial = _Try(written, {}, {name: written.played(name) for name in clips}).judged(names, clips)
        return None if trial.fails else trial

    return parallel.tmap(test, todo)


def _work(data, flat, before, todo):
    him, written = _playing(BODIES[0], data, before), _playing(BODY, flat, before)
    resting = _resting(written, todo)
    fit = [group for group, kept in zip(todo, resting) if kept is None]
    if fit:
        fits = _Fits(him, written, *([name for group in fit for name in group[own]] for own in (0, 1)))

    def tries(names, clips):
        eased = fits.now().judged(names, clips)
        contacts = [touch for name in names if name in fits.own for touch in fits.seen[fits.own[name]]]
        if any(t.joined or (eased.fails and (t.soles or t.floor)) for t in contacts):
            closer = _Fits(him, written, names, clips, align=True)
            yield (precise := closer.now().judged(names, clips))
            yield precise.reaching(written.motion)
        yield eased
        yield eased.reaching(written.motion)
        changed = {}
        for clip in clips:
            if ("clip", clip) not in eased.fails:
                continue
            for name, arms in _arm_turns(him.motion, eased.her.motion, clip).items():
                turned = changed.setdefault(name, copy.deepcopy(eased.her.motion.poses[name]))
                for arm, rotation in arms.items():
                    turned.setdefault(arm, {})["rotation"] = rotation
        if changed:
            her = eased.her.playing(eased.her.motion.replaced(changed))
            yield _Try(her, eased.changes, {name: her.played(name) for name in clips}).judged(names, clips)
        if fits.first and any(fits.first.her.motion.poses[name] != fits.poses[name] for name in names):
            yield fits.first.judged(names, clips)
        yield _Try(written, {}, {name: written.played(name) for name in clips}).judged(names, clips)

    def settled(item):
        (names, clips, _), kept = item
        best = first = None
        for one in (kept,) if kept else tries(names, clips):
            first = first or one
            best = one if best is None or one.many() < best.many() else best
            if not best.fails:
                break
        said = [f"{kind} {name}: {problem}" for (kind, name), found in first.fails.items() for problem in found]
        return {
            "poses": {name: best.her.motion.poses[name] for name in names},
            "clips": best.clips,
            "changes": {name: best.changes[name] for name in names if name in best.changes},
            "fails": [[kind, name, found] for (kind, name), found in best.fails.items()],
            "as_written": f"as written: {', '.join(names)} (fitted, {'; '.join(said)})"
            if best.her is written and kept is None
            else None,
        }

    return parallel.tmap(settled, list(zip(todo, resting)))


def _written(data, before):
    skeleton = _figure(BODY)[0].sk
    every = {**(motionfile.load(motionfile.examples(BODIES[0]))["poses"] if before else {}), **data["poses"]}
    flat = {name: motionfile.based(every, name) for name in data["poses"]}
    flat = {**sized({**data, "poses": flat}, bodies.load(BODY)["stature"]), "body": skeleton.body}
    return {**flat, "anchors": anchors.carried(skeleton, data["anchors"])}


def _pieces(data, flat):
    groups = _groups(flat)
    grouped = {clip for _, played in groups for clip in played}
    alone = [([], [clip]) for clip in flat["clips"] if clip not in grouped]
    return [_group(names, played, data, flat) for names, played in [*groups, *alone]]


def carried(data, before=True, log=print):
    size, flat = bodies.load(BODY)["stature"], _written(data, before)
    items = _pieces(data, flat)
    poses, changes, clips, fails = {}, {}, {}, {}
    store = "carry-groups" if before else "carry-examples"
    for found in kept.each(store, partial(_work, data, flat, before), items, size, before):
        poses.update(found["poses"])
        clips.update(found["clips"])
        changes.update(found["changes"])
        fails.update({(kind, name): problems for kind, name, problems in found["fails"]})
        if found["as_written"]:
            log(found["as_written"])
    for (kind, name), problems in fails.items():
        for problem in problems:
            log(f"{kind} {name}: {problem}")
    if changes:
        most = max(changes, key=lambda name: abs(changes[name][0]))
        middle, (degrees, joint, rotation) = np.median([abs(v) for v, *_ in changes.values()]), changes[most]
        reused = len(items) - kept.ran(store)
        log(
            f"{len(poses)} poses and {len(data['clips'])} clips on the {BODY} body; the most an angle changes "
            f"is {middle:.1f} degrees in the middle pose, {abs(degrees):.1f} in {most} ({joint}.{rotation})"
            + (f" ({reused} of {len(items)} groups kept)" if reused else "")
        )
    if clips:
        log(f"limbs that reach now: {', '.join(sorted(clips))}")
    return {**flat, "poses": {name: poses[name] for name in data["poses"]}, "clips": {**flat["clips"], **clips}}


def motion(path, log=print):
    data = motionfile.load(path, strict=True)
    if (on := data.get("body", BODIES[0])) == BODY:
        return data
    if on != BODIES[0]:
        raise ValueError(f"written on the {on} body: only a file of the {BODIES[0]} one can be carried to another")
    return carried(data, log=log)


def write(path, out=None, log=print):
    if BODY == BODIES[0]:
        raise SystemExit(f"carry takes --body: a motion file is written on the {BODIES[0]} one")
    path = Path(path).expanduser().resolve()
    out = Path(out).expanduser().resolve() if out else BUILD / "motion" / f"{path.stem}.json"
    try:
        data = motion(path, log)
    except (ValueError, KeyError, OSError) as problem:
        raise SystemExit(problem.args[0] if isinstance(problem, KeyError) else str(problem)) from None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(examples.dumps({**motionfile.public_form(data), "body": BODY}), encoding="utf-8")
    log(f"{path.name} on the {BODY} body: {out}")


def run(log=print):
    if BODY != BODIES[0]:
        kept.apart("examples", "carry._examples", [motionfile.examples()], log)


def _examples():
    data = carried(motionfile.load(motionfile.examples(BODIES[0])), before=False)
    motionfile.examples().write_text(examples.dumps(data), encoding="utf-8")

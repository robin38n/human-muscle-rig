import copy
import json
from dataclasses import dataclass, field, replace
from functools import partial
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
LOOSE = 20.0, 0.2
NEAR = 0.015
BEARING = balance.TOUCH
APART, WATCHED = 0.02, 6
SUNK = 0.0015
CLEARANCE = 1e-3
INSIDE = 0.014
ROUNDS = 4
FINE = 0.15
TURNED = 5.0
STEPS = 4
JUMP = 0.02
EVERY_FRAME = ("range of motion", "anchors and props", "grip on a bar", "stance", "balance")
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


def _watched(skin, sk, points):
    if skin.shaped:
        part = skin.subset(sk, points)
        if part.shaped:
            return part
    return skin.blend[points]


class _Support:
    def __init__(self, skin, sk, region):
        self.all = _watched(skin, sk, skin.bound(region))
        self.start = None
        if not isinstance(self.all, pose.Skinned):
            norm = np.add.reduceat(np.abs(self.all.data), self.all.indptr[:-1]).max()
            self.radius = NEAR / (2 * norm)

    def height(self, matrices, column):
        if isinstance(self.all, pose.Skinned):
            return self.all.along(matrices, [0, 1, 0]).min()
        if self.start is not None and np.max(np.abs(column - self.start)) < self.radius:
            return (self.near @ column).min()
        height = self.all @ column
        lowest = height.min()
        self.start = column.copy()
        self.near = self.all[height <= lowest + NEAR]
        return lowest


class Figure:
    def __init__(self, m, light, motion):
        self.m, self.light, self.sk, self.motion = m, light, m.skeleton, motion
        self.mass, self.rules, self.skin = masses.segments(m.skeleton), limits.Together(m.skeleton), pose.Surface(m)
        self.tiles = tuple(tiles.skin(own.V, own.joints, own.weights) for own in (self.skin, pose.Surface(light)))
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
        near = np.linalg.norm(self.V - (self.sk.positions[anchor.joint] + anchor.offset), axis=1) < anchor.within
        return _watched(self.skin, self.sk, self.skin.bound(anchor.region) & near)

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
    free_joints: dict = field(default_factory=dict)
    floor: tuple = ()
    soles: tuple = ()


def _few(him, P, d, near):
    keep = []
    for j in np.unique(him.lead[near]):
        mine, got = near[him.lead[near] == j], []
        for v in mine[np.argsort(d[mine], kind="stable")]:
            if len(got) == WATCHED:
                break
            if all(np.linalg.norm(P[v] - P[w]) > APART for w in got):
                got.append(int(v))
        keep += got
    return np.array(keep, np.int64)


def _stands(figure, world, solids, P=None):
    if P is None:
        P = figure.stands.posed(pose.skin_matrices(figure.sk, world))
    under = False
    for prop in solids.values():
        if prop is None or prop.kind == "box":
            top = 0.0 if prop is None else prop.at[1] + prop.half[1]
            under |= (np.abs(_off(prop, P, balance.TOUCH)) < balance.TOUCH) & (P[:, 1] > top - balance.TOUCH)
    at = figure.mass.centre(world)[[0, 2]]
    return (at, *balance.within(P[under][:, [0, 2]], at)) if np.any(under) else None


def _reached(keys, k, frames):
    stops = [i for i, key in enumerate(keys) if not key[2].get("pass")]
    time = keys[k][0]
    if k not in stops:
        first, last = (keys[i][0] for i in (max(s for s in stops if s < k), min(s for s in stops if s > k)))
        eased = (time - first) / (last - first)
        time = first + (last - first) * (0.5 - np.sin(np.arcsin(1 - 2 * eased) / 3))
    return min(int(round(time * pose.FPS)), frames - 1)


def touches(him, poses, clips, keyed):
    motion, sk, out = him.motion, him.sk, []

    def seen(name, still, q, root, setup, hold, bent=None, pins=None, soft=()):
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

        for start, joints in (("upper_arm", ("forearm", "hand")), ("thigh", ("shin", "foot"))):
            free = {j[-2:] for j in sk.joints(start) if not any(a.joint in sk.below(sk.index(j)) for a in held)}
            for part in joints:
                for joint in sk.joints(part):
                    if joint[-2:] in free:
                        touch.free_joints[joint] = world[sk.index(joint), :3, 3].copy()

        floor = [a for a in held if hold[a.name].get("prop") == props.FLOOR]
        if len(floor) > 1 and any(a.joint is None for a in floor):
            touch.floor = tuple(a.name for a in floor)
        elif len(floor) > 1:
            feet = (("heel_r", "ball_r"), ("heel_l", "ball_l"))
            on_floor = {a.name for a in floor}
            if on_floor <= {n for foot in feet for n in foot}:
                reached = placing.held_by(sk, anchors.pose_reach(motion, name), held) if still else soft
                touch.soles = tuple(foot for foot in feet if set(foot) <= on_floor - set(reached))
        support = {a for a in held if a.name not in soft}
        fixed = pins is not None and len(support) < len(held) and all(held[a] is anchors.PIN for a in support)
        for anchor, target in held.items():
            if anchor.joint is not None:
                fixes, rests = None if target is anchors.PIN else target.fixes, None
                if fixes is not None and target.kind == "plane" and anchor.within:
                    rests = target.direction, target.point @ target.direction
                point = pins[anchor].point if fixed and anchor in support else anchor.point(world)
                touch.held.append((anchor.name, point, fixes, rests))
            if balance.grip(anchor) and (on := hold[anchor.name].get("prop")):
                touch.round_it.setdefault(on, set()).update(sk.below(anchor.joint))
        touch.joined = [(a.name, b.name) for a, b in anchors.touches(hold, motion.anchors)]
        for on, prop in solids.items():
            d = _off(prop, P, NEAR)
            near = np.flatnonzero(d < NEAR)
            few = _few(him, P, d, near)
            touch.near[on] = dict(zip(near.tolist(), d[near].tolist()))
            touch.watched[on] = few, P[few]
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
        (_, sampled, lift), keys = motion.sample(name), motion.clips[name]["keys"]
        setup, holds = anchors.clip_holds(motion, name)
        placed, roots = placing.place_clip(him.m, motion, name, sampled, lift)
        frames = anchors.clip_frames(sk, placed, roots, holds, motion.anchors, motion.setups.get(setup, {}))
        reach = anchors.clip_reach(motion, name)
        for k, (_, key, *_) in enumerate(keys):
            f = _reached(keys, k, len(placed))
            if holds and frames[f].flying:
                continue
            q = motion.local(key)[0]
            if anchors.pose_reach(motion, key):
                q[1:] = own(key)[0][1:]
            held = [(anchor, target) for anchor, target, _ in frames[f].targets] if holds else []
            reaching = next((r["reach"] for r in reversed(reach) if int(round(r["time"] * pose.FPS)) <= f), [])
            turn = pose.qmul(placed[f][0], pose.qconj(sampled[f][0]))
            soft = placing.held_by(sk, reaching, dict(held))
            turn, root = placing.placement(sk, layers, q, lift[f], held, roots[f], turn, soft)
            seen(key, False, pose.turned(q, turn), root, setup, frames[f].hold, pins=dict(held), soft=soft)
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
    def __init__(self, her, seen, names, size, him_offset, turns=None):
        self.her, self.size = her, size
        sk, self.seen = her.sk, [t for t in seen if t.pose in names]
        angles, q, hung = her.motion._given(her.motion.poses[names[0]], f"pose {names[0]}")
        ranges = limits.load(sk)
        for j in hung:
            name = sk.names[j]
            within = {r: own["limit"] for r, own in ranges.get(name, {}).items()}
            angles[name] = pose.decompose(dict([*sk.axes[name].items()][-3:]), q[j], within)
        bent = next((t.bent for t in self.seen if t.still), {})
        self.base = {**{j: dict(r) for j, r in angles.items()}, **bent}
        self.tracks = (
            [([sk.index(j) for j in t.free_joints], size * np.array(list(t.free_joints.values()))) for t in self.seen]
            if turns
            else []
        )
        for joint, rotation in (turns or {}).items():
            self.base[joint] = {**self.base.get(joint, {}), "rotation": rotation}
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
        self.x = np.zeros(len(self.free) + 6 * len(self.seen))
        self.rules, self.ruled = limits.Together(sk), False
        self.over = [size * touch.over for touch in self.seen]
        resting = {name for touch in self.seen for name, *_, rests in touch.held if rests}
        named = her.motion.anchors
        self.across = {heel: limbs.across(sk, named[heel], named[ball]) for t in self.seen for heel, ball in t.soles}
        self.under = {name: her.under(her.motion.anchors[name]) for name in resting}
        self.clearance = {}
        self._watch()
        if self.seen and all(touch.floor for touch in self.seen):
            q = self.local(self.x[: len(self.free)])[0]
            for k, touch in enumerate(self.seen):
                (world,) = self.placed(touch, [q], [np.zeros(6)])
                height = her.stands.along(pose.skin_matrices(sk, world), [0.0, 1.0, 0.0])
                self._watch_floor(k, height, NEAR)

    def _watch_floor(self, k, height, threshold):
        skin = self.her.stands
        for name in self.seen[k].floor:
            height[skin.bound(self.her.motion.anchors[name].region)] = np.inf
        near = np.flatnonzero(height <= threshold)
        if not len(near):
            return False
        by_height = near[np.argsort(height[near], kind="stable")]
        joints = skin.joints[by_height, skin.weights[by_height].argmax(axis=1)]
        _, first = np.unique(joints, return_index=True)
        previous = self.clearance[k][0] if k in self.clearance else set()
        watch = previous.union(by_height[first])
        if watch == previous:
            return False
        supports = [
            _Support(self.her.skin, self.her.sk, a.region)
            for name in self.seen[k].floor
            if (a := self.her.motion.anchors[name]).joint is None
        ]
        self.clearance[k] = watch, _watched(skin, self.her.sk, sorted(watch)), supports
        return True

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

    def _watch(self):
        self.skins, lead = [], self.her.lead
        for touch in self.seen:
            solids, rows = self.her.solids(touch.setup), []
            for on, (few, points) in touch.watched.items():
                pick = ~np.isin(lead[few], list(touch.round_it.get(on, ())))
                few, points = few[pick], points[pick]
                if not len(few):
                    continue
                d = np.array([touch.near[on].get(int(v), NEAR) for v in few])
                bears = d < BEARING
                joints, group = np.unique(lead[few[bears]], return_inverse=True)
                blend = _watched(self.her.skin, self.her.sk, few)
                rows.append((solids[on], blend, d, bears, group, len(joints), self.size * points[bears]))
            self.skins.append(rows)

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

    def linked(self, touch):
        held = [([self._part(name)], at) for name, at, fixes, _ in touch.held if fixes is None]
        joined = [([self._part(a), self._part(b, -1.0)], way) for a, b, way in touch.joined]
        kept = [([(joint, (*own, 0.0))], way, KEPT) for joint, own, way in touch.kept]
        return [(parts, self.size * at, self.held) for parts, at in held + joined] + kept

        def at(name):
            return named[name].point(world)

        def placed(blend):
            return blend.posed(matrices) if isinstance(blend, pose.Skinned) else blend @ stacked

        matrices = pose.skin_matrices(self.her.sk, world)
        stacked = matrices[:, :3, :].transpose(0, 2, 1).reshape(-1, 3)
        out = []
        for name, point, fixes, rests in touch.held:
            miss = at(name) - self.size * point
            if fixes is None:
                out.append(miss / HELD)
                continue
            fixed = fixes @ miss
            out.append((miss - fixed) / ALONG)
            if rests:
                normal, height = rests
                fixed = (placed(self.under[name]) @ normal).min() - self.size * height
            out.append(fixed / HELD)
        for heel, _ in touch.soles:
            tilt = world[named[heel].joint, 1, :3] @ self.across[heel]
            out.append(np.degrees(np.arcsin(np.clip(tilt, -1.0, 1.0))) / TURN)
        out += [(at(a) - at(b)) / HELD for a, b in touch.joined]
        for prop, blend, d, bears, group, joints, points in self.skins[k]:
            P = placed(blend)
            off = _off(prop, P)
            out.append(np.where(bears, (off - d) / BEARS, np.minimum(0.0, off - np.minimum(d, CLEARANCE)) / DEEPER))
            if prop is None and joints:
                apart, count = (P[bears] - points)[:, [0, 2]], np.bincount(group, minlength=joints)[:, None]
                out.append(np.stack([np.bincount(group, apart[:, i], joints) for i in (0, 1)], 1) / count / SPREAD)
        if k in self.clearance:
            _, blend, supports = self.clearance[k]
            height = blend.along(matrices, [0, 1, 0]) if isinstance(blend, pose.Skinned) else blend @ stacked[:, 1]
            out.append(np.minimum(0.0, height - CLEARANCE) / DEEPER)
            out.extend(support.height(matrices, stacked[:, 1]) / HELD for support in supports)
        out.append((self.her.mass.centre(world)[[0, 2]] - self.over[k]) / CENTRE)
        turn = LOOSE[0] if touch.free else TURN
        out += [np.degrees(own[:3]) / turn, own[3:] / LOOSE[1], touch.adrift @ (own[3:] - self.put) / HELD]
        if self.tracks and touch.free_joints:
            ids, targets = self.tracks[k]
            out.append((world[ids, :3, 3] - targets) / SPREAD)
        return np.concatenate([np.ravel(o) for o in out])

    def _solve(self):
        sk, motion, n, count = self.her.sk, self.her.motion, len(self.free), len(self.seen)
        ranges, low, high = limits.load(sk), [], []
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

    def _task(self):
        her, sk, size, seen = self.her, self.her.sk, self.size, self.seen
        rules, column, anchor = her.rules, pose.columns(sk), her.motion.anchors
        linked = [self.linked(touch) for touch in seen]
        guided = [[held for held in touch.held if held[2] is not None] for touch in seen]
        parts = [own for links in linked for own, *_ in links]
        resting = list(dict.fromkeys(name for own in guided for name, *_, rests in own if rests))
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
            first_under=first([her.under(anchor[name]) for name in resting]),
            under=joined(her.under(anchor[name]) for name in resting),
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

        def parts(qs, x):
            worlds = [self.placed(t, qs, np.tile(own, (len(qs), 1))) for t, own in zip(self.seen, owns(x))]
            return [[self.rows(k, w[i], own) for k, (w, own) in enumerate(zip(worlds, owns(x)))]
                    for i in range(len(qs))]  # fmt: skip

        def residual(x):
            q, angles = self.local(x[:n])
            return np.concatenate([x[:n] / TURN, ruled([angles])[0], *parts([q], x)[0]])

        def slope(x):
            angles, q = self._composed(x[:n])
            driven = motion.driven(angles, q.copy())
            others, steps, qs = [angles], [], [driven]
            for i, (joints, rotation) in enumerate(self.free):
                step, changed, turned = 0.02 if x[i] + 0.02 < bounds[1][i] else -0.02, {**angles}, q.copy()
                for j in joints:
                    changed[j] = {**angles[j], rotation: angles[j][rotation] + step}
                    turned[sk.index(j)] = motion._compose(j, changed[j])
                qs.append(motion.driven(changed, turned))
                others.append(changed)
                steps.append(step)
            now, *moved = parts(qs, x)
            first = np.cumsum([n + len(unit), *map(len, now)])
            J = np.zeros((first[-1], len(x)))
            J[np.arange(n), np.arange(n)] = 1 / TURN
            for i, (there, step) in enumerate(zip(moved, steps)):
                J[first[0] :, i] = np.concatenate([a - b for a, b in zip(there, now)]) / step
            rules = ruled(others)
            J[n : first[0], :n] = ((rules[1:] - rules[0]) / np.array(steps)[:, None]).T
            for k, own in enumerate(owns(x)):
                nudged = own + 1e-4 * np.eye(6)
                for d, world in enumerate(self.placed(self.seen[k], [driven] * 6, nudged)):
                    J[first[k] : first[k + 1], n + 6 * k + d] = (self.rows(k, world, nudged[d]) - now[k]) / 1e-4
            return J

        self.x = _least(residual, self.x, slope, bounds)
        if not self.ruled and (past([self.local(self.x[:n])[1]])[0] + inside > had + RULED * (~contact)).any():
            self.ruled = True
            self.x = _least(residual, self.x, slope, bounds)

    def _wrong(self):
        q, found = self.local(self.x[: len(self.free)])[0], False
        for k, (touch, own) in enumerate(zip(self.seen, self.x[len(self.free) :].reshape(-1, 6))):
            (world,), solids = self.placed(touch, [q], [own]), self.her.solids(touch.setup)
            if touch.floor:
                matrices = pose.skin_matrices(self.her.sk, world)
                P, light = self.her.skin.posed(matrices), self.her.stands.posed(matrices)
            else:
                P, light = self.her.posed(world), None
            if touch.stands and (stands := _stands(self.her, world, solids, light)) and stands[1] < 0.9 * INSIDE:
                found, (_, inside, out) = True, stands
                self.over[k] = self.over[k] - (INSIDE - inside) * out
            if light is not None and self._watch_floor(k, light[:, 1], -SUNK):
                found = True
            for on, prop in solids.items():
                d, allowed, (few, points) = _off(prop, P, 0.0), np.zeros(len(P)), touch.watched[on]
                if near := touch.near[on]:
                    allowed[list(near)] = np.minimum(0.0, list(near.values()))
                allowed[np.isin(self.her.lead, list(touch.round_it.get(on, ())))] = -np.inf
                if not (d <= allowed - SUNK).any():
                    continue
                d, new = _off(prop, P), []
                for v in np.argsort(d - allowed)[:400]:
                    if d[v] > allowed[v] - SUNK or len(new) == 2 * WATCHED:
                        break
                    if v not in few and all(np.linalg.norm(P[v] - P[w]) > APART for w in new):
                        new.append(int(v))
                if new:
                    found, near = True, near.copy()
                    for v in new:
                        near.setdefault(v, NEAR)
                    watched = np.r_[few, new], np.concatenate([points, P[new] / self.size])
                    touch = replace(touch, near={**touch.near, on: near}, watched={**touch.watched, on: watched})
                    self.seen[k] = touch
        self._watch()
        return found

    def _settled(self):
        n = len(self.free)
        keep = np.abs(self.x[:n]) >= FINE
        if self.even:
            keep |= keep[self._twins()]
        self.free = [one for one, kept in zip(self.free, keep) if kept]
        self.x = np.r_[self.x[:n][keep], self.x[n:]]
        return not keep.all()

    def solve(self):
        sk = self.her.sk
        if self.seen:
            self._solve()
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


def quick_check(her, motion, poses, clips):
    m, light, placed, played, out = her.m, her.light, {}, [], []
    try:
        for name in poses:
            placed[name] = placing.place_pose(her.m, her.motion, name)
        for clip in played:
            if isinstance(clip, ValueError):
                raise clip
            far, frame, joint = _jump(her.sk, clip)
            if far > JUMP:
                out.append(f"steps: {name} frame {frame}: {joint} jumps by {far * 1000:.0f} mm")
            played.append(clip)
    except ValueError as problem:
        return [f"placement: {problem}"]
    every = ("range of motion", "anchors and props", "anchors and props, lite", "stance", "stance, lite")
    results, _ = check_run.run(check_run.Placed(m, light, motion, placed, played), every, _quiet)
    sampled = [_thinned(clip, motion.clips[clip["name"]]) for clip in played]
    checks = [name for name in QUICK if name not in every]
    rest, _ = check_run.run(check_run.Placed(m, light, motion, placed, sampled), checks, _quiet)
    results.extend(rest)
    return out + [f"{r['name']}: {r['detail'].split('; ')[0]}" for r in results if not r["ok"]]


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


def _touched(unit):
    kind, name = unit
    return touches(_shared["him"], *(([name], []) if kind == "pose" else ([], [name])), keyed=_shared["keyed"])


def _fitted(work):
    names, seen, turns = work
    return Fit(_shared["her"], seen, names, _shared["size"], _shared["him"].sk.offsets[0], turns).solve()


def _checked(work):
    (kind, name), poses, clips = work
    motion = _shared["her"].motion.replaced(poses, clips)
    return quick_check(_shared["her"], motion, *(([name], []) if kind == "pose" else ([], [name])))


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


def _fit_group(pool, flat, seen, alike, turns):
    jobs = [(names, [t for t in seen if t.pose in names], turns.get(names[0])) for names in alike]
    poses, changes = {}, {}
    for names, (angles, change) in zip(alike, pool.imap(_fitted, jobs)):
        for name in names:
            spec, changes[name] = flat["poses"][name], change
            poses[name] = {k: spec[k] for k in motionfile.NOT_ANGLES if k in spec and k != "hang"} | angles
    return poses, changes


def _resting(pool, flat, motion, todo):
    def alone(hold):
        if not hold or len(hold) != 1:
            return False
        ((name, entry),) = hold.items()
        anchor = motion.anchors[name]
        return entry.get("prop") == props.FLOOR and anchor.joint is None and not anchor.whole(motion.skeleton)

    groups = []
    for names, played, _ in todo:
        if not all(alone(anchors.pose_hold(motion, n)[1]) for n in names):
            continue
        if not all(alone(h["hold"]) for c in played for h in anchors.clip_holds(motion, c)[1]):
            continue
        groups.append([("pose", n) for n in names] + [("clip", c) for c in played])
    checked = _judged(pool, flat, [u for group in groups for u in group], {}, {})
    return {u: checked[u] for group in groups if not any(checked[v] for v in group) for u in group}


def _work(data, flat, before, skeleton, todo):
    poses, clips, notes = {}, {}, {}
    todo_poses = [n for names, _, _ in todo for n in names]
    todo_clips = [c for _, played, _ in todo for c in played]
    units = [("clip", c) for c in todo_clips] + [("pose", n) for n in todo_poses]
    written = pose.Motion(
        skeleton, [*([motionfile.examples()] if before else []), flat], anchors=anchors.load(skeleton)
    )
    with parallel.Pool(_share, (data, flat, before)) as pool:
        fails = _resting(pool, flat, written, todo)
        for n in todo_poses:
            if ("pose", n) in fails or set(flat["poses"][n]) <= {"public"}:
                poses[n] = flat["poses"][n]
        units = [u for u in units if u not in fails]
        alike = _alike({n: flat["poses"][n] for n in todo_poses if n not in poses})
        seen = [touch for found in pool.imap(_touched, units) for touch in found]
        fitted, changes = _fit_group(pool, flat, seen, alike, {})
        poses.update(fitted)

        fails |= _judged(pool, flat, units, poses, {})
        for names, played, _ in todo:
            for clip in played:
                if not any(problem.startswith("range of motion:") for problem in fails["clip", clip]):
                    continue
                his = _models(BODIES[0])[0].skeleton
                original = pose.Motion(his, [*([motionfile.examples(BODIES[0])] if before else []), data])
                targets = _arm_turns(original, written.replaced(poses), clip)
                if not targets or not targets.keys() <= set(names):
                    continue
                own = [same for same in alike if any(n in targets for n in same)]
                for same in own:
                    value = next(targets[n] for n in same if n in targets)
                    targets.update(dict.fromkeys(same, value))
                adjusted, moved = _fit_group(pool, flat, seen, own, targets)
                group = [("pose", n) for n in names] + [("clip", c) for c in played]
                checked = _judged(pool, flat, group, {**poses, **adjusted}, {})
                if any(checked.values()):
                    continue
                for name, spec in adjusted.items():
                    base = written.angles(flat["poses"][name])
                    for joint in targets[name]:
                        shift = spec.get(joint, {}).get("rotation", 0.0) - base.get(joint, {}).get("rotation", 0.0)
                        if abs(shift) > abs(moved[name][0]):
                            moved[name] = (shift, joint, "rotation")
                changes.update(moved)
                poses.update(adjusted)
                fails.update(checked)
        reaching = {name: _reaching(written, name) for kind, name in units if kind == "clip" and fails[kind, name]}
        reaching = {name: spec for name, spec in reaching.items() if spec}
        for unit, found in _judged(pool, flat, [("clip", name) for name in reaching], poses, reaching).items():
            if len(found) < len(fails[unit]):
                fails[unit], clips[unit[1]] = found, reaching[unit[1]]
        failing_groups = []
        fallback_units = []
        for names, played, _ in todo:
            mine = [("pose", name) for name in names] + [("clip", name) for name in played]
            found = [f"{kind} {name}: {p}" for kind, name in mine for p in fails[kind, name]]
            if found:
                failing_groups.append((names, played, mine, found))
                fallback_units.extend(mine)
        fallback_results = _judged(pool, flat, fallback_units, {}, {})
        for names, played, mine, found in failing_groups:
            as_written = {u: fallback_results[u] for u in mine}
            if sum(map(len, as_written.values())) < len(found):
                notes[tuple(names), tuple(played)] = f"as written: {', '.join(names)} (fitted, {'; '.join(found)})"
                fails |= as_written
                for name in names:
                    poses[name] = flat["poses"][name]
                    changes.pop(name, None)
                for name in played:
                    clips.pop(name, None)
    return [
        {
            "poses": {n: poses[n] for n in names},
            "clips": {c: clips[c] for c in played if c in clips},
            "changes": {n: changes[n] for n in names if n in changes},
            "fails": [[kind, name, fails[kind, name]] for kind, name in [*(("pose", n) for n in names),
                                                                            *(("clip", c) for c in played)]],
            "as_written": notes.get((tuple(names), tuple(played))),
        }

    return parallel.tmap(settled, todo)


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

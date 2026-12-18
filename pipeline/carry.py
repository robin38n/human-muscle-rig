"""Motion carried to another body (DESIGN §43).

A motion file is written on one body: its lengths are that body's, and its angles were fitted to it, so that the hands
lie on the bar, the soles on the floor and the weight over the feet. Under the same angles a body of other proportions
misses all of these by millimetres to centimetres. `motion` makes the file of another body from the male one's, once:
its equipment at the body's size (`sized`), its own places where the shape has them (`anchors.carried`), and in each
pose the angles nearest to the written ones at which the body touches what holds it where the male figure does (`Fit`).
What comes out is a motion file like any other, marked with its body; nothing reads it another way.
"""

import copy
import functools
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import anchors, balance, build, cache, examples, limits, lite, model, parallel, pose, props, shape, trace, verify
from .checks import holds
from .paths import BODIES, BODY, BUILD, RIG, build_of

HAND = 0.03  # metres: what is no thicker in radius is made for a hand to close on, as thick for every body
# what counts as one unit in the least squares of a fit (`Fit.rows`)
TURN = 1.5  # degrees an angle changes by
HELD, ALONG = 0.5e-3, 2e-3  # metres a held place lies off what holds it, and along it off where his lies
BEARS, SPREAD = 2e-3, 10e-3  # metres bearing skin lies nearer or further than his, and a joint's of it off its place
CENTRE = 3e-3  # metres the centre of mass lies off its place over what carries it
DEEPER = 0.5e-3  # metres other skin lies deeper in something than it may
LOOSE = 20.0, 0.2  # degrees and metres the figure as a whole turns and moves by where its holds leave it free
NEAR = 0.015  # metres: skin this near the floor or a prop is watched ...
BEARING = balance.TOUCH  # ... and bears on it when no further off than this
APART, WATCHED = 0.02, 6  # metres between the watched points of a joint's skin, and how many of them at most
SUNK = 0.0015  # metres skin that was not watched may lie deeper than the male's before it is watched as well
INSIDE = 0.014  # metres the centre of mass keeps inside what carries it, where the male's lies inside it
ROUNDS = 4  # solves at most, each after what the last left wrong
FINE = 0.15  # degrees: an angle that would change by less stays as written, so that a limb at rest in a clip rests
TURNED = 5.0  # degrees: a placement that turns the figure further starts from where it ended (`Fit._root`)
STEPS = 4  # parts of the way from key to key at which a clip is judged
JUMP = 0.02  # metres a joint may move further in one frame than in those before and after, where it hardly moves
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
    """A motion file in the short form with its lengths for a body `factor` times as tall: the equipment stands and is
    built at the body's size, and the figure jumps and floats as high for its size. What a hand closes on (a bar, a
    ring, a band) keeps its thickness, as a ring keeps its width."""

    def scaled(entry, names):
        return {
            k: (np.round(np.multiply(v, factor), 6) + 0.0).tolist() if k in names and v is not None else v
            for k, v in entry.items()
        }

    def prop(entry):
        thick = entry.get("kind") == "cylinder" and entry.get("radius", 0) > HAND
        return scaled(entry, ("at", "size", "length", "strap", "longest", *(("radius",) if thick else ())))

    def held(entry):
        hold = {a: scaled(t, ("at", "swing")) if isinstance(t, dict) else t for a, t in entry.get("hold", {}).items()}
        return {**entry, **({"hold": hold} if "hold" in entry else {})}

    def key(written):
        return [*written[:2], held(scaled(written[2], ("hop",)))] if len(written) > 2 else written

    return {
        **data,
        "setups": {n: {**s, "props": [prop(p) for p in s["props"]]} for n, s in data["setups"].items()},
        "poses": {n: held(scaled(s, ("lift",))) for n, s in data["poses"].items()},
        "clips": {n: {**c, "keys": [key(k) for k in c["keys"]]} for n, c in data["clips"].items()},
    }


class Figure:
    """A body with motion on it, its skin, and that of its lighter model, whose points carry its weight."""

    def __init__(self, m, light, motion):
        self.m, self.light, self.sk, self.motion = m, light, m.skeleton, motion
        self.skin, self.stands, self.mass = holds.Surface(m), holds.Surface(light), balance.Mass(m.skeleton)
        self.lead = self.skin.joints[np.arange(len(self.skin.joints)), np.argmax(self.skin.weights, axis=1)]
        self.V = np.concatenate([layer.V for layer in m.layers.values()])

    def posed(self, world):
        return self.skin.posed(pose.skin_matrices(self.sk, world))

    def under(self, anchor):
        """The skin that an anchor rests on a plane by (`anchors.Anchor.at`), as rows of `skin.blend`."""
        near = np.linalg.norm(self.V - (self.sk.positions[anchor.joint] + anchor.offset), axis=1) < anchor.within
        return self.skin.blend[self.skin.bound(anchor.region) & near]

    def solids(self, setup):
        """What skin can lie on: {name: Prop, None for the floor}. Rings and bands follow the hands and feet."""
        props_ = self.motion.setups.get(setup, {}).items()
        return {props.FLOOR: None, **{name: p for name, p in props_ if p.kind not in ("ring", "band")}}


def _off(prop, P):
    """Metres from points to a prop, or to the floor (None); negative inside."""
    return P[:, 1] if prop is None else prop.distance(P)


@dataclass
class Touch:
    """The male figure in a pose, placed by itself or as a key of a clip: where what holds it touches it."""

    pose: str
    still: bool  # the pose by itself
    free: bool  # whether its holds turn it; without any it stands as the pose turns it
    turn: np.ndarray  # the root's rotation
    by: np.ndarray  # of it, what the placement turned the figure by on top of the root as written
    hip: np.ndarray  # the root joint
    adrift: np.ndarray  # projector onto the directions no hold fixes, in which the figure stays where it is put
    setup: str | None
    over: np.ndarray  # (x, z) of the centre of mass
    stands: bool  # whether that lies inside what carries him from below, and nothing else holds him
    # [(anchor, its point, projector on what is held or None for a pin, (normal, height) of a plane it rests on)]
    held: list = field(default_factory=list)
    joined: list = field(default_factory=list)  # [(anchor, anchor it is held on, the way from that one)]
    near: dict = field(default_factory=dict)  # {solid: {vertex: metres off it}}
    watched: dict = field(default_factory=dict)  # {solid: (vertices, their points)}
    round_it: dict = field(default_factory=dict)  # {solid: joints of the hands closed round it}: the grip says where
    bent: dict = field(default_factory=dict)  # {joint: {rotation: degrees}} of limbs that reach in the pose by itself


def _few(him, P, d, near):
    """Of the skin `near` a solid, d off it: per joint the nearest vertices that lie APART."""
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


def _stands(figure, world, solids):
    """Where the centre of mass lies over what carries a figure from below, the floor and the tops of boxes: its place
    (x, z), how far inside, and the way out (`balance.within`); None where nothing does."""
    P, under = figure.stands.posed(pose.skin_matrices(figure.sk, world)), False
    for prop in solids.values():
        if prop is None or prop.kind == "box":
            top = 0.0 if prop is None else prop.at[1] + prop.half[1]
            under |= (np.abs(_off(prop, P)) < balance.TOUCH) & (P[:, 1] > top - balance.TOUCH)
    at = figure.mass.centre(world)[[0, 2]]
    return (at, *balance.within(P[under][:, [0, 2]], at)) if np.any(under) else None


def _reached(keys, k, frames):
    """The frame in which a clip is in the pose of its key `k`: the key's own, or, of a key it passes, where the clock
    that its stops share (`pose.Motion.sample`) shows the key's time."""
    stops = [i for i, key in enumerate(keys) if len(key) < 3 or not key[2].get("pass")]
    time = keys[k][0]
    if k not in stops:
        first, last = (keys[i][0] for i in (max(s for s in stops if s < k), min(s for s in stops if s > k)))
        eased = (time - first) / (last - first)
        time = first + (last - first) * (0.5 - np.sin(np.arcsin(1 - 2 * eased) / 3))
    return min(int(round(time * pose.FPS)), frames - 1)


def touches(him, poses, clips, keyed=None):
    """[Touch] of these poses by themselves and of the keys of these clips, on the male figure: each key's pose placed
    by what holds the clip there, as it is before the limbs that reach bend. A key of a clip that has no hold of its own
    is placed by its clips alone. `keyed`: the poses the clips being carried key (default: those of every clip)."""
    motion, sk, layers, out = him.motion, him.sk, him.m.layers, []
    if keyed is None:
        keyed = {key[1] for name in motion.clips for key in motion.clips[name]["keys"]}

    def seen(name, still, q, root, setup, hold, bent=None):
        by = pose.qmul(q[0], pose.qconj(motion.local(name)[0][0]))
        world = pose.world_matrices(sk, q, root)
        P, solids, held = him.posed(world), him.solids(setup), anchors.held(hold, motion.anchors)
        hung = any("tilt" in e or (solids.get(e.get("prop")) and solids[e["prop"]].kind == "cylinder")
                   for e in hold.values())  # fmt: skip
        stands = None if hung else _stands(him, world, solids)
        stands = stands is not None and stands[1] > 0.9 * balance.MARGIN
        over = him.mass.centre(world)[[0, 2]]
        fixes = [np.eye(3) if t is anchors.PIN else t.fixes for t in held.values()] or [np.diag([0.0, 1.0, 0.0])]
        share, ways = np.linalg.eigh(sum(fixes))
        bound = share < 1e-9 if setup or name in keyed else []  # alone on the bare floor it may stand anywhere
        ways = ways[:, bound]
        hip = sk.offsets[0] + root
        touch = Touch(name, still, bool(held), q[0], by, hip, ways @ ways.T, setup, over, stands, bent=bent or {})

        def at(anchor):
            return world[anchor.joint, :3, :3] @ np.asarray(anchor.offset, float) + world[anchor.joint, :3, 3]

        for anchor, target in held.items():
            if anchor.joint is not None:
                fixes, rests = None if target is anchors.PIN else target.fixes, None
                if fixes is not None and target.kind == "plane" and anchor.within:
                    rests = target.direction, target.point @ target.direction
                touch.held.append((anchor.name, at(anchor), fixes, rests))
            if balance.grip(anchor) and (on := hold[anchor.name].get("prop")):
                touch.round_it.setdefault(on, set()).update(anchors._below(sk, anchor.joint))
        touch.joined = [(a.name, b.name, at(a) - at(b)) for a, b in anchors.touches(hold, motion.anchors)]
        for on, prop in solids.items():
            d = _off(prop, P)
            near = np.flatnonzero(d < NEAR)
            few = _few(him, P, d, near)
            touch.near[on] = dict(zip(near.tolist(), d[near].tolist()))
            touch.watched[on] = few, P[few]
        out.append(touch)

    def own(name):
        """A pose by itself: (rotations with the limbs that reach bent, root, setup, hold, the angles of those)."""
        setup, hold = anchors.pose_hold(motion, name)
        q, root = anchors.place_pose(him.m, motion, name)
        return q, root, setup, hold or {}, _bent(him, name, q, root, hold) if hold else {}

    for name in poses:
        if anchors.pose_hold(motion, name)[1] or name not in keyed:
            seen(name, True, *own(name))
    for name in clips:
        (_, sampled, lift), keys = motion.sample(name), motion.clips[name]["keys"]
        setup, holds = anchors.clip_holds(motion, name)
        placed, roots = anchors.place_clip(him.m, motion, name, sampled, lift)
        frames = anchors.held_frames(sk, layers, placed, roots, holds, motion.anchors, motion.setups.get(setup))
        reach, air = anchors.clip_reach(motion, name), anchors.flying(holds, len(placed))
        for k, (_, key, *_) in enumerate(keys):
            f = _reached(keys, k, len(placed))
            if holds and air[f]:
                continue
            q = motion.local(key)[0]
            if anchors.pose_reach(motion, key):  # as the pose by itself bends them
                q[1:] = own(key)[0][1:]
            held = [(anchor, target) for anchor, target, _ in frames[f]] if holds else []
            limbs = next((r["reach"] for r in reversed(reach) if int(round(r["time"] * pose.FPS)) <= f), [])
            turn = pose.qmul(placed[f][0], pose.qconj(sampled[f][0]))
            soft = anchors._held_by(sk, limbs, dict(held))
            turn, root = pose.placement(sk, layers, q, lift[f], held, roots[f], turn, soft)
            seen(key, False, pose.turned(q, turn), root, setup, anchors.hold_in(holds, f))
    return out


def _bent(him, name, q, root, hold):
    """The angles at which the limbs of `reach` met their places in the pose by itself: what it looks like."""
    sk, out, held = him.sk, {}, anchors.held(hold, him.motion.anchors)
    fixed = [(anchor, target) for anchor, target in held.items() if target is not anchors.PIN]
    reach = anchors.pose_reach(him.motion, name)
    for limb in anchors.legs(sk, reach, fixed, pose.world_matrices(sk, q, root), held) if reach else ():
        bent = pose._Limb(sk, q, limb, {})
        for (j, rotation), angle in zip(bent.names, bent.authored):
            out.setdefault(sk.names[j], {})[rotation] = float(angle)
    return out


def _turn(v):
    """Rotation by a vector (its axis, as long as its angle in radians)."""
    angle = float(np.linalg.norm(v))
    return pose.IDENTITY if angle < 1e-12 else pose.quat(np.asarray(v) / angle, np.degrees(angle))


class Fit:
    """The angles nearest to those of a pose at which a body touches what holds it where the male figure does, all his
    places taken at the body's size (least squares over every `Touch` of the pose; the root is each one's own).

    Held places lie where they are held, and as far apart along it as his; skin that bears on the floor or a prop bears
    on it, no other skin lies deeper in it than his; the centre of mass lies where his does over what carries it.
    `names`: the poses that have these angles, fitted as one, so that a clip still ends on the pose it began from."""

    def __init__(self, her, seen, names, size, him_offset):
        self.her, self.size = her, size
        sk, self.seen = her.sk, [t for t in seen if t.pose in names]
        angles, q, hung = her.motion._given(her.motion.poses[names[0]], f"pose {names[0]}")
        for j in hung:
            angles[sk.names[j]] = pose.decompose(sk.axes[sk.names[j]], q[j])
        bent = next((t.bent for t in self.seen if t.still), {})
        self.base = {**{j: dict(r) for j, r in angles.items()}, **bent}
        self.made_up = {  # by the reach of his arms, on top of the written angles
            (j, r): v - angles.get(j, {}).get(r, 0.0) for j in bent if j[:-2] in ARM for r, v in bent[j].items()
        }
        hung = {sk.names[j] for j in hung}
        chains = [(sk.joints("spine"), r) for r in AXES] + [(sk.joints("neck"), "flexion"), (["pelvis"], "flexion")]
        chains += [(["pelvis"], r) for r in AXES[1:]]
        limbs = [([j + side], r) for side in ("_r", "_l") for j, rotations in LIMB.items() for r in rotations]
        self.free = [(joints, r) for joints, r in chains + limbs if not hung & set(joints)]
        self.even = self._even()
        self.put = sk.offsets[0] - size * him_offset  # from his root joint at her size to hers, as both are put down
        self.x = np.zeros(len(self.free) + 6 * len(self.seen))
        self.over = [size * touch.over for touch in self.seen]  # where the centre of mass is to lie
        resting = {name for touch in self.seen for name, *_, rests in touch.held if rests}
        self.under = {name: her.under(her.motion.anchors[name]) for name in resting}
        self._watch()

    def _even(self):
        """Whether the pose stands the same on both sides, so that it has to stay so."""
        sk, rest = self.her.sk, {}
        for j, name in enumerate(sk.names):
            mine, twin = self.base.get(name, rest), self.base.get(sk.names[sk.mirror[j]], rest)
            uneven = {r for r in {*mine, *twin} if abs(mine.get(r, 0.0) - twin.get(r, 0.0)) > 1e-6}
            aside = [mine.get(r, 0.0) for r in AXES[1:]] if sk.mirror[j] == j else [0.0, 0.0]
            if name == "root":  # upside down is upright
                aside[0] %= 180.0
            if uneven or any(aside):
                return False
        return True

    def _watch(self):
        """The skin each touch watches, with how far off its solid it lay on the male figure."""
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
                rows.append(
                    (solids[on], self.her.skin.blend[few], d, bears, group, len(joints), self.size * points[bears])
                )
            self.skins.append(rows)

    def _composed(self, x):
        """The named angles with the free ones changed by `x` (degrees), and the rotations they give."""
        angles = {j: dict(r) for j, r in self.base.items()}
        for (joints, rotation), v in zip(self.free, x):
            for j in joints:
                entry = angles.setdefault(j, {})
                entry[rotation] = entry.get(rotation, 0.0) + float(v)
        compose = self.her.motion._compose
        return angles, np.array([compose(j, a) if (a := angles.get(j)) else pose.IDENTITY for j in self.her.sk.names])

    def _driven(self, angles, q):
        """`q` with what the sampler adds."""
        self.her.motion._shoulder_rhythm(angles, q)
        self.her.motion._follow(q)
        return self.her.motion._ease(q)

    def local(self, x):
        """Local rotations and the named angles with the free ones changed by `x`."""
        angles, q = self._composed(x)
        return self._driven(angles, q), angles

    def placed(self, touch, q, own):
        """Joint world matrices where a touch has the figure, its root turned and moved by `own` from the male's."""
        q = q.copy()
        q[0] = pose.qmul(_turn(own[:3]), touch.turn)
        return pose.world_matrices(self.her.sk, q, self.size * touch.hip + own[3:] - self.her.sk.offsets[0])

    def rows(self, k, q, own):
        """The residuals of one touch."""
        touch, named = self.seen[k], self.her.motion.anchors
        world = self.placed(touch, q, own)

        def at(name):
            anchor = named[name]
            return world[anchor.joint, :3, :3] @ np.asarray(anchor.offset, float) + world[anchor.joint, :3, 3]

        stacked = pose.skin_matrices(self.her.sk, world)[:, :3, :].transpose(0, 2, 1).reshape(-1, 3)
        out = []
        for name, point, fixes, rests in touch.held:
            miss = at(name) - self.size * point
            if fixes is None:
                out.append(miss / HELD)
                continue
            fixed = fixes @ miss
            out.append((miss - fixed) / ALONG)
            if rests:  # as the placement sets it down: by the lowest of its skin
                normal, height = rests
                fixed = (self.under[name] @ stacked @ normal).min() - self.size * height
            out.append(fixed / HELD)
        out += [(at(a) - at(b) - self.size * way) / HELD for a, b, way in touch.joined]
        for prop, blend, d, bears, group, joints, points in self.skins[k]:
            P = blend @ stacked
            off = _off(prop, P)
            out.append(np.where(bears, (off - d) / BEARS, np.minimum(0.0, off - np.minimum(d, 1e-3)) / DEEPER))
            if prop is None and joints:  # on the floor each joint's skin also stays where it bears
                apart, count = (P[bears] - points)[:, [0, 2]], np.bincount(group, minlength=joints)[:, None]
                out.append(np.stack([np.bincount(group, apart[:, i], joints) for i in (0, 1)], 1) / count / SPREAD)
        out.append((self.her.mass.centre(world)[[0, 2]] - self.over[k]) / CENTRE)
        # the floor rule leaves the root's turn to the pose; else it is free, held a little where nothing else does
        turn = LOOSE[0] if touch.free else TURN
        out += [np.degrees(own[:3]) / turn, own[3:] / LOOSE[1], touch.adrift @ (own[3:] - self.put) / HELD]
        return np.concatenate([np.ravel(o) for o in out])

    def _solve(self):
        sk, n, count = self.her.sk, len(self.free), len(self.seen)
        ranges, low, high = limits.load(sk), [], []
        for joints, rotation in self.free:
            lo, hi = -np.inf, np.inf
            for j in joints:
                least, most = ranges.get(j, {}).get(rotation, {}).get("limit", (-np.inf, np.inf))
                now = self.base.get(j, {}).get(rotation, 0.0)
                lo, hi = max(lo, min(least - now, 0.0)), min(hi, max(most - now, 0.0))
            low.append(lo - 1e-9)
            high.append(hi + 1e-9)
        bounds = np.r_[low, np.full(6 * count, -np.inf)], np.r_[high, np.full(6 * count, np.inf)]

        def owns(x):
            return x[n:].reshape(count, 6)

        def parts(q, x):
            return [self.rows(k, q, own) for k, own in enumerate(owns(x))]

        def residual(x):
            return np.concatenate([x[:n] / TURN, *parts(self.local(x[:n])[0], x)])

        def slope(x):
            angles, q = self._composed(x[:n])
            driven = self._driven(angles, q.copy())
            owns_x = owns(x)
            now = [self.rows(k, driven, own) for k, own in enumerate(owns_x)]
            first = np.cumsum([n, *map(len, now)])
            J = np.zeros((first[-1], len(x)))
            J[np.arange(n), np.arange(n)] = 1 / TURN
            for i, (joints, rotation) in enumerate(self.free):
                step, changed, turned = 0.02 if x[i] + 0.02 < bounds[1][i] else -0.02, {**angles}, q.copy()
                for j in joints:
                    changed[j] = {**angles[j], rotation: angles[j][rotation] + step}
                    turned[sk.index(j)] = self.her.motion._compose(j, changed[j])
                J[n:, i] = np.concatenate([a - b for a, b in zip(parts(self._driven(changed, turned), x), now)]) / step
            for i in range(n, len(x)):
                k, d = divmod(i - n, 6)
                own = owns_x[k].copy()
                own[d] += 1e-4
                J[first[k] : first[k + 1], i] = (self.rows(k, driven, own) - now[k]) / 1e-4
            return J

        found = least_squares(residual, self.x, slope, bounds, x_scale="jac", max_nfev=12, ftol=1e-4, xtol=1e-5)
        self.x = found.x

    def _wrong(self):
        """What a solve left wrong, put right for the next: the skin that came to lie deeper than it may is watched, and
        the centre of mass that lies too near the edge of what carries it goes further in. Whether there was any."""
        q, found = self.local(self.x[: len(self.free)])[0], False
        for k, (touch, own) in enumerate(zip(self.seen, self.x[len(self.free) :].reshape(-1, 6))):
            world, solids = self.placed(touch, q, own), self.her.solids(touch.setup)
            if touch.stands and (stands := _stands(self.her, world, solids)) and stands[1] < 0.9 * INSIDE:
                found, (_, inside, out) = True, stands
                self.over[k] = self.over[k] - (INSIDE - inside) * out
            P = self.her.posed(world)
            for on, prop in solids.items():
                d, allowed, (few, points) = _off(prop, P), np.zeros(len(P)), touch.watched[on]
                if near := touch.near[on]:
                    allowed[list(near)] = np.minimum(0.0, list(near.values()))
                allowed[np.isin(self.her.lead, list(touch.round_it.get(on, ())))] = -np.inf
                new = []
                for v in np.argsort(d - allowed)[:400]:
                    if d[v] > allowed[v] - SUNK or len(new) == 2 * WATCHED:
                        break
                    if v not in few and all(np.linalg.norm(P[v] - P[w]) > APART for w in new):
                        new.append(int(v))
                if new:
                    found = True
                    for v in new:  # no deeper than the surface, whatever it was on the male figure
                        near.setdefault(v, NEAR)
                    touch.watched[on] = np.r_[few, new], np.concatenate([points, P[new] / self.size])
        self._watch()
        return found

    def _settled(self):
        """Leaves the angles that would hardly change as written, for the others to make up for; whether any were."""
        n = len(self.free)
        keep = np.abs(self.x[:n]) >= FINE
        if self.even:
            keep |= keep[self._twins()]
        self.free = [one for one, kept in zip(self.free, keep) if kept]
        self.x = np.r_[self.x[:n][keep], self.x[n:]]
        return not keep.all()

    def solve(self):
        """Every angle of the pose, by joint and rotation, and the largest change of one: (degrees, joint, rotation)."""
        sk = self.her.sk
        if self.seen:
            self._solve()
            for _ in range(ROUNDS - 1):
                if not self._wrong():
                    break
                self._solve()
            for _ in range(ROUNDS - 1):
                if not self._settled() or not self.free:
                    break
                self._solve()
        n = len(self.free)
        if self.even:
            for i, twin in enumerate(self._twins()):
                if sk.mirror[sk.index(self.free[i][0][0])] == sk.index(self.free[i][0][0]):
                    self.x[i] *= self.free[i][1] == AXES[0]  # on the midline nothing to a side
                else:
                    self.x[i] = self.x[twin] = (self.x[i] + self.x[twin]) / 2
        _, angles = self.local(self.x[:n])
        if (turn := self._root()) is not None:
            angles["root"] = pose.decompose(sk.axes["root"], turn)
            if self.even:
                angles["root"] = self._upright(turn, angles["root"])
        # an arm that reaches is written as his is, without what its reach makes up: a clip is placed by that
        ranges = limits.load(sk)
        for (j, r), degrees in self.made_up.items():
            least, most = ranges.get(j, {}).get(r, {}).get("limit", (-np.inf, np.inf))
            angles[j][r] = min(max(angles[j][r] - degrees, least), most)
        out = {j: {r: round(float(v), 3) + 0.0 for r, v in angles[j].items()} for j in sk.names if j in angles}
        if not self.free:
            return out, (0.0, "root", AXES[0])
        most = int(np.argmax(np.abs(self.x[:n])))
        return out, (float(self.x[most]), self.free[most][0][0], self.free[most][1])

    def _root(self):
        """The root's rotation the pose is written with: the male's with the turn its touch found, of a clip that has it
        as a key, as a clip's keys have to follow each other, else of the pose by itself. What the placement adds to it
        is left to the placement, as in his, unless that is much (TURNED): a figure whose holds turn it far starts from
        where it ends, or it could end on its other side. None: as written."""
        found = {}
        for k, touch in enumerate(self.seen):
            own = self.x[len(self.free) + 6 * k :][:3]
            turn = pose.qmul(_turn(own), touch.turn)
            if abs(touch.by[3]) > np.cos(np.radians(TURNED / 2)):
                turn = pose.qmul(pose.qconj(touch.by), turn)
            found.setdefault(touch.still, (turn, np.degrees(np.linalg.norm(own)), touch.free))
        if not found or (True in found and not found[True][2]):  # by itself nothing holds it: it stands as written
            return found[True][0] if found and found[True][1] >= FINE else None
        turns = [found[still][0] for still in (False, True) if still in found]
        return turns[0] if abs(turns[0] @ turns[-1]) > np.cos(np.radians(TURNED / 2)) else turns[-1]

    def _twins(self):
        """Of each free angle the index of the same one on the other side, or its own."""
        sk, index = self.her.sk, {(joints[0], r): i for i, (joints, r) in enumerate(self.free)}
        return np.array([
            index.get((sk.names[sk.mirror[sk.index(joint)]], r), i) for (joint, r), i in index.items()
        ], int)  # fmt: skip

    def _upright(self, turn, given):
        """The root's angles of a pose that stands the same on both sides: without the turn's last hair to a side."""
        for side_bend in (0.0, 180.0):
            upright = {"flexion": given["flexion"], "side_bend": side_bend, "rotation": 0.0}
            if abs(pose.qmul(pose.qconj(self.her.motion._compose("root", upright)), turn)[3]) > np.cos(
                np.radians(0.25)
            ):
                return upright
        return given


def _thinned(clip, spec):
    """A sampled clip of fewer frames: those of its keys and STEPS - 1 between each two."""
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
    """The largest jump of a joint in a sampled clip, as (metres, frame, joint): what it moves in one frame beyond three
    times as much as in the frame before or after. So a placement that flips from one solution to another shows, which
    no check of the pipeline sees."""
    at = np.array([
        pose.world_matrices(sk, q, root)[:, :3, 3] for q, root in zip(clip["rotations"], clip["root_translation"])
    ])  # fmt: skip
    step = np.linalg.norm(np.diff(at, axis=0), axis=2)
    if len(step) < 3:
        return 0.0, 0, sk.names[0]
    over = step[1:-1] - 3 * np.maximum(step[:-2], step[2:])
    f, j = np.unravel_index(np.argmax(over), over.shape)
    return float(over[f, j]), int(f) + 2, sk.names[j]


def failing(her, motion, poses, clips):
    """What these poses and clips (`_thinned`) fail of the quick checks of `pipeline motion`: ["check: what"]."""
    from . import bake  # it needs this module

    m, light, placed, sampled, out = her.m, her.light, {}, [], []
    try:
        for name in poses:
            placed[name] = anchors.place_pose(m, motion, name)
        for name in clips:
            clip = build.sample_clips(m, motion.only([], [name]))[0]
            far, frame, joint = _jump(m.skeleton, clip)
            if far > JUMP:
                out.append(f"steps: {name} frame {frame}: {joint} jumps by {far * 1000:.0f} mm")
            sampled.append(_thinned(clip, motion.clips[name]))
    except ValueError as problem:
        return [f"placement: {problem}"]
    held = (
        [(f"pose {n}", q, root, *anchors.pose_hold(motion, n)) for n, (q, root) in placed.items()],
        [(c["name"], c["rotations"], c["root_translation"], c["holds"], c["setup"], c["loop"]) for c in sampled],
    )
    some, keys = motion.only(poses, clips), balance.keyed(motion, motion.clips)
    checks = {
        "range of motion": lambda: bake.check_range(some),
        "limbs out of the trunk": lambda: verify.check_limbs(m, sampled, some),
        "anchors and props": lambda: verify.check_anchors(m, motion.anchors, motion.setups, *held, closed=light),
        "grip on a bar": lambda: verify.check_grip(m, motion.anchors, motion.setups, *held),
        "stance": lambda: bake.check_stance(m, motion, placed, sampled),
        "balance": lambda: balance.check(m, motion.anchors, motion.setups, *held, light, keys),
    }
    for name, check in checks.items():
        ok, detail = check()
        if not ok:
            out.append(f"{name}: {detail.split('; ')[0]}")
    return out


def _quiet(*_):
    pass


@functools.cache
def _models(body):
    return model.build(_quiet, body), lite.build(_quiet, body)


_shared = {}


def _share(data, flat, before):
    """In a worker: the male figure with `data` on it, this body with `flat`, what it is to carry."""

    def figure(body, own):
        m, light = _models(body)
        parts = [pose.examples(body), own] if before else [own]
        return Figure(m, light, pose.Motion(m.skeleton, parts, pose.Body(m), anchors.load(m.skeleton)))

    _shared.update(him=figure(BODIES[0], data), her=figure(BODY, flat), size=shape.load()["stature"])
    _shared["keyed"] = {key[1] for clip in flat["clips"].values() for key in clip["keys"]}  # not the examples' clips


def _alike(poses):
    """Poses (flat: no `base`) that have the same angles, together: [[name]]."""
    out = {}
    for name, spec in poses.items():
        angles = {k: v for k, v in spec.items() if k not in pose.NOT_ANGLES or k == "hang"}
        out.setdefault(json.dumps(angles, sort_keys=True), []).append(name)
    return list(out.values())


def _reaching(motion, name):
    """A clip whose limbs do not reach yet, with those reaching that it holds from its first key to its last by a hand,
    or by heel and ball: `reach` keeps them in place between the keys. None where there is none."""
    spec = motion.clips[name]
    found = [set(h["hold"]) for h in anchors.clip_holds(motion, name)[1]]
    if not found or any(one != found[0] for one in found) or anchors.clip_reach(motion, name):
        return None
    sk, held = motion.skeleton, [motion.anchors[a] for a in found[0]]
    arms = [f"upper_arm{s}" for s in ("_r", "_l")]
    arms = [
        a for a in arms if sum(h.joint in anchors._below(sk, sk.index(a)) for h in held if h.joint is not None) == 1
    ]
    legs = [f"thigh{s}" for s in ("_r", "_l") if {f"heel{s}", f"ball{s}"} <= found[0]]
    if not arms + legs:
        return None
    time, key, *options = spec["keys"][0]
    return {**spec, "keys": [[time, key, {**(options[0] if options else {}), "reach": legs + arms}], *spec["keys"][1:]]}


def _touched(unit):
    kind, name = unit
    return touches(_shared["him"], *(([name], []) if kind == "pose" else ([], [name])), keyed=_shared["keyed"])


def _fitted(work):
    names, seen = work
    return Fit(_shared["her"], seen, names, _shared["size"], _shared["him"].sk.offsets[0]).solve()


def _judged(work):
    """What a pose or a clip fails with these entries for poses and clips in place of those as written."""
    (kind, name), poses, clips = work
    motion = copy.copy(_shared["her"].motion)
    motion.poses, motion.clips, motion._solved = {**motion.poses, **poses}, {**motion.clips, **clips}, {}
    return failing(_shared["her"], motion, *(([name], []) if kind == "pose" else ([], [name])))


def _groups(data):
    """[(poses, clips)] of a motion file (its poses flat), the largest first: together are the poses that a clip joins
    by its keys, and those with the same angles."""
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


def _carry_base_key(size, before):
    """Content key shared by all per-group carry caches for this body pair and base examples (the code that works the
    groups out keeps them by its record, `_kept`)."""
    with trace.aside():
        parts = [size, before]
        for b in (BODIES[0], BODY):
            for fname in ("model.pkl", "lite.pkl"):
                p = build_of(b) / fname
                parts.append(p if p.exists() else (b, fname, "missing"))
        # the body's own file too: her models do not hold her segment masses, which the fit and its judge weigh
        for fname in ("anchors.yaml", "limits.yaml", "balance.yaml", f"bodies/{BODY}.yaml"):
            p = RIG / fname
            parts.append(p if p.exists() else fname)
        if before:
            for b in (BODIES[0], BODY):
                ex = pose.examples(b)
                if ex.is_dir():
                    parts.append([(p.name, p) for p in sorted(ex.glob("*")) if p.is_file()])
                elif ex.exists():
                    parts.append(ex)
        return cache.key(*parts)


def _group_key(base_key, names, played, data, flat):
    """Exact content key for one independent (poses, clips) carry group."""
    used_setups = set()
    for name in names:
        if s := flat["poses"][name].get("setup"):
            used_setups.add(s)
    for c in played:
        if s := flat["clips"][c].get("setup"):
            used_setups.add(s)
    return cache.key(
        base_key,
        sorted(names),
        sorted(played),
        {n: data["poses"][n] for n in sorted(names)},
        {n: flat["poses"][n] for n in sorted(names)},
        {c: data["clips"][c] for c in sorted(played)},
        {c: flat["clips"][c] for c in sorted(played)},
        {s: data["setups"][s] for s in sorted(used_setups) if s in data["setups"]},
        {s: flat["setups"][s] for s in sorted(used_setups) if s in flat["setups"]},
        data["anchors"],
        flat["anchors"],
    )


def _kept(store):
    """The record of the code that worked out the groups in `store` (trace.code_of), while none of it has changed;
    else None, and the store emptied."""
    with trace.aside():
        try:
            made = json.loads((store / "code.json").read_text(encoding="utf-8"))
            if cache.enabled and not trace.changed(made):
                return made
        except (OSError, ValueError, KeyError):
            pass
        shutil.rmtree(store, ignore_errors=True)
    return None


def carried(data, before=True, log=print):
    """The motion file `data` (short form) of the male body on the body at work, in the short form. `before`: it may
    use the examples' poses and setups, which each body has its own of (`pose.examples`)."""
    _models(BODIES[0])  # both here first: the workers find them made
    skeleton, size = _models(BODY)[0].skeleton, shape.load()["stature"]
    limits.load(skeleton)  # record limits.yaml in any outer trace
    every = {**(pose.load(pose.examples(BODIES[0]))["poses"] if before else {}), **data["poses"]}
    flat = {name: pose.based(every, name) for name in data["poses"]}  # on the male's examples, as it was written
    flat = {**sized({**data, "poses": flat}, size), "body": skeleton.body}
    flat["anchors"] = anchors.carried(skeleton, data["anchors"])

    groups = _groups(flat)
    grouped_clips = {c for _, played in groups for c in played}
    all_groups = [*groups, *[([], [c]) for c in flat["clips"] if c not in grouped_clips]]

    store = BUILD / "carry-groups"
    made = _kept(store)
    base_key = _carry_base_key(size, before)
    poses, changes, clips, fails = {}, {}, {}, {}
    as_written_notes = []
    todo_groups = []
    reused_groups = 0
    for names, played in all_groups:
        g_key = _group_key(base_key, names, played, data, flat)
        entry_path = store / f"{g_key[:24]}.json"
        cached = None
        if made is not None:
            with trace.aside():
                if entry_path.exists():
                    try:
                        loaded = json.loads(entry_path.read_text(encoding="utf-8"))
                        if loaded.get("key") == g_key:
                            cached = loaded
                    except (OSError, ValueError):
                        cached = None
        if cached is not None:
            reused_groups += 1
            poses.update(cached["poses"])
            clips.update(cached["clips"])
            changes.update({n: tuple(v) for n, v in cached["changes"].items()})
            for kind, name, probs in cached["fails"]:
                fails[kind, name] = probs
            if cached.get("as_written"):
                as_written_notes.append(cached["as_written"])
        else:
            todo_groups.append((names, played, g_key, entry_path))

    if reused_groups:
        trace.ran(made["code"])
        reads = [RIG / "anchors.yaml", RIG / "balance.yaml"]
        if before:
            ex = pose.examples()
            reads.extend(
                sorted(p for p in ex.glob("*") if p.is_file()) if ex.is_dir() else ([ex] if ex.exists() else [])
            )
        trace.read(*reads)

    if todo_groups:
        todo_poses = [n for names, _, _, _ in todo_groups for n in names]
        todo_clips = [c for _, played, _, _ in todo_groups for c in played]
        units = [("clip", c) for c in todo_clips] + [("pose", n) for n in todo_poses]
        alike = _alike({n: flat["poses"][n] for n in todo_poses})
        # the groups are kept by the record of the code that works them out; one pool of workers for every phase
        with trace.recording() as work, parallel.Pool(_share, (data, flat, before)) as pool:
            seen = [touch for found in pool.imap(_touched, units) for touch in found]
            for names, (angles, change) in zip(
                alike, pool.imap(_fitted, [(n, [t for t in seen if t.pose in n]) for n in alike])
            ):
                for name in names:
                    spec, changes[name] = flat["poses"][name], change
                    poses[name] = {k: spec[k] for k in pose.NOT_ANGLES if k in spec and k != "hang"} | angles

            def judged(batch_units, batch_poses, batch_clips):
                if not batch_units:
                    return {}
                keys = {("clip", c): [key[1] for key in spec["keys"]] for c, spec in flat["clips"].items()}
                mine = [
                    {n: batch_poses[n] for n in keys.get(unit, [unit[1]]) if n in batch_poses} for unit in batch_units
                ]
                return dict(
                    zip(
                        batch_units,
                        pool.imap(_judged, [(unit, own, batch_clips) for unit, own in zip(batch_units, mine)]),
                    )
                )

            fails |= judged(units, poses, {})
            # a clip that still slips between its keys: its limbs reach what they hold
            written = pose.Motion(
                skeleton, [*([pose.examples()] if before else []), flat], anchors=anchors.load(skeleton)
            )
            reaching = {name: _reaching(written, name) for kind, name in units if kind == "clip" and fails[kind, name]}
            reaching = {name: spec for name, spec in reaching.items() if spec}
            for unit, found in judged([("clip", name) for name in reaching], poses, reaching).items():
                if len(found) < len(fails[unit]):
                    fails[unit], clips[unit[1]] = found, reaching[unit[1]]
            # poses that fail more than as they were written, with the clips they are the keys of: as written
            failing_groups = []
            fallback_units = []
            for names, played, _g_key, _entry_path in todo_groups:
                mine = [("pose", name) for name in names] + [("clip", name) for name in played]
                found = [f"{kind} {name}: {p}" for kind, name in mine for p in fails[kind, name]]
                if found:
                    failing_groups.append((names, played, mine, found))
                    fallback_units.extend(mine)
            fallback_results = judged(fallback_units, {}, {})
            fallback_notes = {}
            for names, played, mine, found in failing_groups:
                as_written = {u: fallback_results[u] for u in mine}
                if sum(map(len, as_written.values())) < len(found):
                    note = f"as written: {', '.join(names)} (fitted, {'; '.join(found)})"
                    fallback_notes[tuple(names), tuple(played)] = note
                    as_written_notes.append(note)
                    fails |= as_written
                    for name in names:
                        poses[name] = flat["poses"][name]
                        changes.pop(name, None)
                    for name in played:
                        clips.pop(name, None)

        worked = trace.code_of(work)
        for file, pieces in (made or {"code": {}})["code"].items():  # the groups kept before: the same code
            worked["code"][file] = {**pieces, **worked["code"].get(file, {})}
        with trace.aside():
            store.mkdir(parents=True, exist_ok=True)
            (store / "code.json").write_text(json.dumps(worked), encoding="utf-8")  # first: it may only name more
            for names, played, g_key, entry_path in todo_groups:
                mine = [("pose", name) for name in names] + [("clip", name) for name in played]
                payload = {
                    "key": g_key,
                    "poses": {n: poses[n] for n in names},
                    "clips": {c: clips[c] for c in played if c in clips},
                    "changes": {n: list(changes[n]) for n in names if n in changes},
                    "fails": [[kind, name, fails[kind, name]] for kind, name in mine],
                    "as_written": fallback_notes.get((tuple(names), tuple(played))),
                }
                tmp = entry_path.with_name(f".tmp.{os.getpid()}.{entry_path.name}")
                tmp.write_text(json.dumps(payload), encoding="utf-8")
                os.replace(tmp, entry_path)

    for note in as_written_notes:
        log(note)
    for (kind, name), problems in fails.items():
        for problem in problems:
            log(f"{kind} {name}: {problem}")
    if changes:
        most = max(changes, key=lambda name: abs(changes[name][0]))
        middle, (degrees, joint, rotation) = np.median([abs(v) for v, *_ in changes.values()]), changes[most]
        log(
            f"{len(poses)} poses and {len(data['clips'])} clips on the {skeleton.body} body; the most an angle changes "
            f"is {middle:.1f} degrees in the middle pose, {abs(degrees):.1f} in {most} ({joint}.{rotation})"
            + (f" ({reused_groups} of {len(all_groups)} groups cached)" if reused_groups else "")
        )
    if clips:
        log(f"limbs that reach now: {', '.join(sorted(clips))}")
    return {**flat, "poses": {name: poses[name] for name in data["poses"]}, "clips": {**flat["clips"], **clips}}


def motion(path, log=print):
    """A motion file or folder on the body at work, in the short form: as it is where it is written on it, else carried
    from the male body."""
    data = pose.load(path, strict=True)
    if (on := data.get("body", BODIES[0])) == BODY:
        return data
    if on != BODIES[0]:
        raise ValueError(f"written on the {on} body: only a file of the {BODIES[0]} one can be carried to another")
    return carried(data, log=log)


def write(path, out=None, log=print):
    """A motion file or folder carried to the body at work, as the motion file `out` (default:
    build/<body>/motion/<its name>.json), in the public form."""
    if BODY == BODIES[0]:
        raise SystemExit(f"carry takes --body: a motion file is written on the {BODIES[0]} one")
    path = Path(path).expanduser().resolve()
    out = Path(out).expanduser().resolve() if out else BUILD / "motion" / f"{path.stem}.json"
    try:
        data = motion(path, log)
    except (ValueError, KeyError, OSError) as problem:  # a file that cannot be meant: say why, without a traceback
        raise SystemExit(problem.args[0] if isinstance(problem, KeyError) else str(problem)) from None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(examples.dumps({**pose.public_form(data), "body": BODY}), encoding="utf-8")
    log(f"{path.name} on the {BODY} body: {out}")


def run(log=print):
    """The examples on another body than the male one, which has them as rig/motion/ writes them; anew when something
    they were made from has changed (cache.kept)."""
    if BODY != BODIES[0]:
        cache.kept(BUILD / "motion.key", "carry._examples", [pose.examples()], log)


def _examples():
    data = carried(pose.load(pose.examples(BODIES[0])), before=False)
    pose.examples().write_text(examples.dumps(data), encoding="utf-8")

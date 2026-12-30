import json
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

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
    parallel,
    placing,
    pose,
    props,
    trace,
)
from .paths import BODIES, BODY, BUILD

HAND = 0.03
TURN = 1.5
HELD, ALONG = 0.5e-3, 2e-3
BEARS, SPREAD = 2e-3, 10e-3
CENTRE = 3e-3
RULED = 0.1
DEEPER = 0.5e-3
LOOSE = 20.0, 0.2
NEAR = 0.015
BEARING = balance.TOUCH
APART, WATCHED = 0.02, 6
SUNK = 0.0015
INSIDE = 0.014
ROUNDS = 4
FINE = 0.15
TURNED = 5.0
STEPS = 4
JUMP = 0.02
QUICK = ("range of motion", "limbs out of the trunk", "anchors and props", "grip on a bar", "stance", "balance")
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
        self.skin, self.stands, self.mass = pose.Surface(m), pose.Surface(light), masses.segments(m.skeleton)
        self.lead = self.skin.joints[np.arange(len(self.skin.joints)), np.argmax(self.skin.weights, axis=1)]
        self.V = np.concatenate([layer.V for layer in m.layers.values()])

    def posed(self, world):
        return self.skin.posed(pose.skin_matrices(self.sk, world))

    def under(self, anchor):
        near = np.linalg.norm(self.V - (self.sk.positions[anchor.joint] + anchor.offset), axis=1) < anchor.within
        return self.skin.blend[self.skin.bound(anchor.region) & near]

    def solids(self, setup):
        props_ = self.motion.setups.get(setup, {}).items()
        return {props.FLOOR: None, **{name: p for name, p in props_ if p.kind not in ("ring", "band")}}


def _off(prop, P, near=None):
    if prop is None:
        return P[:, 1]
    if near is None:
        return prop.distance(P)
    (low, high), more = prop.bounds(), near + prop.radius
    close = np.flatnonzero(((P > low - more) & (P < high + more)).all(axis=1))
    out = np.full(len(P), np.inf)
    out[close] = prop.distance(P[close])
    return out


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
    held: list = field(default_factory=list)
    joined: list = field(default_factory=list)
    near: dict = field(default_factory=dict)
    watched: dict = field(default_factory=dict)
    round_it: dict = field(default_factory=dict)
    bent: dict = field(default_factory=dict)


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


def _stands(figure, world, solids):
    P, under = figure.stands.posed(pose.skin_matrices(figure.sk, world)), False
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
    motion, sk, layers, out = him.motion, him.sk, him.m.layers, []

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
        bound = share < 1e-9 if setup or name in keyed else []
        ways = ways[:, bound]
        hip = sk.offsets[0] + root
        touch = Touch(name, still, bool(held), q[0], by, hip, ways @ ways.T, setup, over, stands, bent=bent or {})

        for anchor, target in held.items():
            if anchor.joint is not None:
                fixes, rests = None if target is anchors.PIN else target.fixes, None
                if fixes is not None and target.kind == "plane" and anchor.within:
                    rests = target.direction, target.point @ target.direction
                touch.held.append((anchor.name, anchor.point(world), fixes, rests))
            if balance.grip(anchor) and (on := hold[anchor.name].get("prop")):
                touch.round_it.setdefault(on, set()).update(sk.below(anchor.joint))
        touch.joined = [
            (a.name, b.name, a.point(world) - b.point(world)) for a, b in anchors.touches(hold, motion.anchors)
        ]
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
        return q, root, setup, hold or {}, _bent(him, name, q, root, hold) if hold else {}

    for name in poses:
        if anchors.pose_hold(motion, name)[1] or name not in keyed:
            seen(name, True, *own(name))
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
            seen(key, False, pose.turned(q, turn), root, setup, frames[f].hold)
    return out


def _bent(him, name, q, root, hold):
    sk, out, held = him.sk, {}, anchors.held(hold, him.motion.anchors)
    fixed = [(anchor, target) for anchor, target in held.items() if target is not anchors.PIN]
    reach = anchors.pose_reach(him.motion, name)
    for limb in placing.legs(sk, reach, fixed, pose.world_matrices(sk, q, root), held) if reach else ():
        bent = limbs.Bending(sk, q, limb, {})
        for (j, rotation), angle in zip(bent.names, bent.authored):
            out.setdefault(sk.names[j], {})[rotation] = float(angle)
    return out


def _least(residual, start, slope, bounds):
    for nudge in (0, 1e-9, 1e-7):
        try:
            x = np.clip(start + nudge, *bounds)
            return least_squares(residual, x, slope, bounds, x_scale="jac", max_nfev=12, ftol=1e-4, xtol=1e-5).x
        except np.linalg.LinAlgError as problem:
            failed = problem
    raise failed


def _turn(v):
    angle = float(np.linalg.norm(v))
    return pose.IDENTITY if angle < 1e-12 else pose.quat(np.asarray(v) / angle, np.degrees(angle))


class Fit:
    def __init__(self, her, seen, names, size, him_offset):
        self.her, self.size = her, size
        sk, self.seen = her.sk, [t for t in seen if t.pose in names]
        angles, q, hung = her.motion._given(her.motion.poses[names[0]], f"pose {names[0]}")
        for j in hung:
            angles[sk.names[j]] = pose.decompose(sk.axes[sk.names[j]], q[j])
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
        self.x = np.zeros(len(self.free) + 6 * len(self.seen))
        self.rules, self.ruled = limits.Together(sk), False
        self.over = [size * touch.over for touch in self.seen]
        resting = {name for touch in self.seen for name, *_, rests in touch.held if rests}
        self.under = {name: her.under(her.motion.anchors[name]) for name in resting}
        self._watch()

    def _even(self):
        sk, rest = self.her.sk, {}
        for j, name in enumerate(sk.names):
            mine, twin = self.base.get(name, rest), self.base.get(sk.names[sk.mirror[j]], rest)
            uneven = {r for r in {*mine, *twin} if abs(mine.get(r, 0.0) - twin.get(r, 0.0)) > 1e-6}
            aside = [mine.get(r, 0.0) for r in AXES[1:]] if sk.mirror[j] == j else [0.0, 0.0]
            if name == "root":
                aside[0] %= 180.0
            if uneven or any(aside):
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
                rows.append(
                    (solids[on], self.her.skin.blend[few], d, bears, group, len(joints), self.size * points[bears])
                )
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

    def placed(self, touch, qs, owns):
        qs, roots = np.array(qs), self.size * touch.hip + np.array(owns)[:, 3:] - self.her.sk.offsets[0]
        qs[:, 0] = [pose.qmul(_turn(own[:3]), touch.turn) for own in owns]
        return pose.world_matrices(self.her.sk, qs, roots)

    def rows(self, k, worlds, owns):
        touch, named, poses = self.seen[k], self.her.motion.anchors, len(worlds)
        stacked = pose.skin_matrices(self.her.sk, worlds)[:, :, :3].transpose(1, 3, 0, 2).reshape(-1, 3 * poses)

        def at(name):
            return named[name].point(worlds)

        def posed(blend):
            return (blend @ stacked).reshape(blend.shape[0], poses, 3)

        out = []
        for name, point, fixes, rests in touch.held:
            miss = at(name) - self.size * point
            if fixes is None:
                out.append(miss / HELD)
                continue
            fixed = miss @ fixes.T
            out.append((miss - fixed) / ALONG)
            if rests:
                normal, height = rests
                fixed = (posed(self.under[name]) @ normal).min(axis=0)[:, None] - self.size * height
            out.append(fixed / HELD)
        out += [(at(a) - at(b) - self.size * way) / HELD for a, b, way in touch.joined]
        for prop, blend, d, bears, group, joints, points in self.skins[k]:
            P = posed(blend)
            off = _off(prop, P.reshape(-1, 3)).reshape(-1, poses).T
            out.append(np.where(bears, (off - d) / BEARS, np.minimum(0.0, off - np.minimum(d, 1e-3)) / DEEPER))
            if prop is None and joints:
                apart, count = P[bears] - points[:, None], np.bincount(group, minlength=joints)[:, None]
                sums = [[np.bincount(group, one, joints) for one in apart[:, :, i].T] for i in (0, 2)]
                out.append(np.stack(sums, 2) / count / SPREAD)
        out.append((self.her.mass.centre(worlds)[:, [0, 2]] - self.over[k]) / CENTRE)
        turn, away = LOOSE[0] if touch.free else TURN, (owns[:, 3:] - self.put) @ touch.adrift.T
        out += [np.degrees(owns[:, :3]) / turn, owns[:, 3:] / LOOSE[1], away / HELD]
        return np.concatenate([np.broadcast_to(o.reshape(len(o), -1), (poses, o[0].size)) for o in out], axis=1)

    def _solve(self):
        sk, motion, n, count = self.her.sk, self.her.motion, len(self.free), len(self.seen)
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

        contact = np.array([rule == limits.CONTACT for rule, _ in self.rules.terms])
        unit, inside = np.where(contact, DEEPER, RULED), np.where(contact, 1e-3, limits.SLACK / 2)

        def past(poses):
            found = self.rules.excess(poses)
            return np.where(np.isfinite(found), found, -np.inf)

        had = np.maximum(past([self.base])[0] + inside, 0.0)

        def ruled(poses):
            if not self.ruled:
                return np.zeros((len(poses), len(unit)))
            return np.maximum(past(poses) + inside - had, 0.0) / unit

        def owns(x):
            return x[n:].reshape(count, 6)

        def parts(qs, x):
            return [self.rows(k, self.placed(t, qs, own[None]), own[None])
                    for k, (t, own) in enumerate(zip(self.seen, owns(x)))]  # fmt: skip

        def residual(x):
            q, angles = self.local(x[:n])
            return np.concatenate([x[:n] / TURN, ruled([angles])[0], *(rows[0] for rows in parts([q], x))])

        def slope(x):
            angles, q = self._composed(x[:n])
            others, steps, given = [angles], [], [(angles, q)]
            for i, (joints, rotation) in enumerate(self.free):
                step, changed, turned = 0.02 if x[i] + 0.02 < bounds[1][i] else -0.02, {**angles}, q.copy()
                for j in joints:
                    changed[j] = {**angles[j], rotation: angles[j][rotation] + step}
                    turned[sk.index(j)] = motion._compose(j, changed[j])
                given.append((changed, turned))
                others.append(changed)
                steps.append(step)
            qs, steps = motion.all_driven(given), np.array(steps)[:, None]
            there = parts(qs, x)
            first = np.cumsum([n + len(unit), *(rows.shape[1] for rows in there)])
            J = np.zeros((first[-1], len(x)))
            J[np.arange(n), np.arange(n)] = 1 / TURN
            rules = ruled(others)
            J[n : first[0], :n] = ((rules[1:] - rules[0]) / steps).T
            for k, (own, rows) in enumerate(zip(owns(x), there)):
                mine, nudged = slice(first[k], first[k + 1]), own + 1e-4 * np.eye(6)
                J[mine, :n] = ((rows[1:] - rows[0]) / steps).T
                turned = self.rows(k, self.placed(self.seen[k], [qs[0]] * 6, nudged), nudged)
                J[mine, n + 6 * k : n + 6 * k + 6] = ((turned - rows[0]) / 1e-4).T
            return J

        self.x = _least(residual, self.x, slope, bounds)
        if not self.ruled and (past([self.local(self.x[:n])[1]])[0] + inside > had + RULED * (~contact)).any():
            self.ruled = True
            self.x = _least(residual, self.x, slope, bounds)

    def _wrong(self):
        q, found = self.local(self.x[: len(self.free)])[0], False
        for k, (touch, own) in enumerate(zip(self.seen, self.x[len(self.free) :].reshape(-1, 6))):
            (world,), solids = self.placed(touch, [q], [own]), self.her.solids(touch.setup)
            if touch.stands and (stands := _stands(self.her, world, solids)) and stands[1] < 0.9 * INSIDE:
                found, (_, inside, out) = True, stands
                self.over[k] = self.over[k] - (INSIDE - inside) * out
            P = self.her.posed(world)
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
                    found = True
                    for v in new:
                        near.setdefault(v, NEAR)
                    touch.watched[on] = np.r_[few, new], np.concatenate([points, P[new] / self.size])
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
                    self.x[i] *= self.free[i][1] == AXES[0]
                else:
                    self.x[i] = self.x[twin] = (self.x[i] + self.x[twin]) / 2
        _, angles = self.local(self.x[:n])
        if (turn := self._root()) is not None:
            angles["root"] = pose.decompose(sk.axes["root"], turn)
            if self.even:
                angles["root"] = self._upright(turn, angles["root"])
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
        found = {}
        for k, touch in enumerate(self.seen):
            own = self.x[len(self.free) + 6 * k :][:3]
            turn = pose.qmul(_turn(own), touch.turn)
            if abs(touch.by[3]) > np.cos(np.radians(TURNED / 2)):
                turn = pose.qmul(pose.qconj(touch.by), turn)
            found.setdefault(touch.still, (turn, np.degrees(np.linalg.norm(own)), touch.free))
        if not found or (True in found and not found[True][2]):
            return found[True][0] if found and found[True][1] >= FINE else None
        turns = [found[still][0] for still in (False, True) if still in found]
        return turns[0] if abs(turns[0] @ turns[-1]) > np.cos(np.radians(TURNED / 2)) else turns[-1]

    def _twins(self):
        sk, index = self.her.sk, {(joints[0], r): i for i, (joints, r) in enumerate(self.free)}
        return np.array([
            index.get((sk.names[sk.mirror[sk.index(joint)]], r), i) for (joint, r), i in index.items()
        ], int)  # fmt: skip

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
    m, light, placed, sampled, out = her.m, her.light, {}, [], []
    try:
        for name in poses:
            placed[name] = placing.place_pose(m, motion, name)
        for name in clips:
            clip = build.sample_clips(m, motion.only([], [name]))[0]
            far, frame, joint = _jump(m.skeleton, clip)
            if far > JUMP:
                out.append(f"steps: {name} frame {frame}: {joint} jumps by {far * 1000:.0f} mm")
            sampled.append(_thinned(clip, motion.clips[name]))
    except ValueError as problem:
        return [f"placement: {problem}"]
    results, _ = check_run.run(check_run.Placed(m, light, motion, placed, sampled), QUICK, _quiet)
    return out + [f"{r['name']}: {r['detail'].split('; ')[0]}" for r in results if not r["ok"]]


def _quiet(*_):
    pass


@trace.once
def _models(body):
    return model.build(_quiet, body), lite.build(_quiet, body)


_shared = {}


def _share(data, flat, before):

    def figure(body, own):
        m, light = _models(body)
        parts = [motionfile.examples(body), own] if before else [own]
        return Figure(m, light, pose.Motion(m.skeleton, parts, pose.Body(m), anchors.load(m.skeleton)))

    _shared.update(him=figure(BODIES[0], data), her=figure(BODY, flat), size=bodies.load()["stature"])
    _shared["keyed"] = {key[1] for clip in flat["clips"].values() for key in clip["keys"]}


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
    names, seen = work
    return Fit(_shared["her"], seen, names, _shared["size"], _shared["him"].sk.offsets[0]).solve()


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


def _judged(pool, flat, units, poses, clips):
    if not units:
        return {}
    keys = {("clip", c): [key[1] for key in spec["keys"]] for c, spec in flat["clips"].items()}
    mine = [{n: poses[n] for n in keys.get(unit, [unit[1]]) if n in poses} for unit in units]
    return dict(zip(units, pool.imap(_checked, [(unit, own, clips) for unit, own in zip(units, mine)])))


def _work(data, flat, before, skeleton, todo):
    poses, changes, clips, fails, notes = {}, {}, {}, {}, {}
    todo_poses = [n for names, _, _ in todo for n in names]
    todo_clips = [c for _, played, _ in todo for c in played]
    units = [("clip", c) for c in todo_clips] + [("pose", n) for n in todo_poses]
    rest = [n for n in todo_poses if set(flat["poses"][n]) <= {"public"}]
    poses.update({n: flat["poses"][n] for n in rest})
    alike = _alike({n: flat["poses"][n] for n in todo_poses if n not in rest})
    with parallel.Pool(_share, (data, flat, before)) as pool:
        seen = [touch for found in pool.imap(_touched, units) for touch in found]
        for names, (angles, change) in zip(
            alike, pool.imap(_fitted, [(n, [t for t in seen if t.pose in n]) for n in alike])
        ):
            for name in names:
                spec, changes[name] = flat["poses"][name], change
                poses[name] = {k: spec[k] for k in motionfile.NOT_ANGLES if k in spec and k != "hang"} | angles

        fails |= _judged(pool, flat, units, poses, {})
        written = pose.Motion(
            skeleton, [*([motionfile.examples()] if before else []), flat], anchors=anchors.load(skeleton)
        )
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
        for names, played, _ in todo
    ]  # fmt: skip


def carried(data, before=True, log=print):
    _models(BODIES[0])
    skeleton, size = _models(BODY)[0].skeleton, bodies.load()["stature"]
    every = {**(motionfile.load(motionfile.examples(BODIES[0]))["poses"] if before else {}), **data["poses"]}
    flat = {name: motionfile.based(every, name) for name in data["poses"]}
    flat = {**sized({**data, "poses": flat}, size), "body": skeleton.body}
    flat["anchors"] = anchors.carried(skeleton, data["anchors"])

    groups = _groups(flat)
    grouped_clips = {c for _, played in groups for c in played}
    all_groups = [*groups, *[([], [c]) for c in flat["clips"] if c not in grouped_clips]]
    items = [_group(names, played, data, flat) for names, played in all_groups]
    poses, changes, clips, fails = {}, {}, {}, {}
    store = "carry-groups" if before else "carry-examples"
    for found in kept.each(store, partial(_work, data, flat, before, skeleton), items, size, before):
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
        reused = len(all_groups) - kept.ran(store)
        log(
            f"{len(poses)} poses and {len(data['clips'])} clips on the {skeleton.body} body; the most an angle changes "
            f"is {middle:.1f} degrees in the middle pose, {abs(degrees):.1f} in {most} ({joint}.{rotation})"
            + (f" ({reused} of {len(all_groups)} groups kept)" if reused else "")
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

import functools
from typing import NamedTuple

import numpy as np

from . import anchors, limbs, limits, masses, native, pose, tiles, trace

FLOOR_STEP = 3
NONE = -1
KINDS = {"point": 0, "line": 1, "plane": 2}


@trace.once
def _skin(layers):
    own = list(layers.it.values())
    parts = zip(*((la.V, la.joints, la.weights) for la in own))
    return tiles.skin(*map(np.concatenate, parts), pose.shapes(own))


def _region(layers, own):
    skin = _skin(layers).arrays
    points = np.flatnonzero(own[skin["vertex"]])
    found, firsts = points, []
    for bounds in (skin["first_point"], skin["first_tile"]):
        found, first = np.unique(np.searchsorted(bounds, found, side="right") - 1, return_index=True)
        firsts += [found, first]
    in_tiles, first_point, blocks, first_tile = firsts
    return blocks, first_tile, in_tiles, first_point, points


@trace.once
def _floor(layers, step):
    return _region(layers, np.concatenate([np.arange(len(la.V)) % step == 0 for la in layers.it.values()]))


@trace.once
def _touching(anchor, skeleton, layers):
    return _region(layers, np.concatenate([anchor.skin(skeleton.it, la) for la in layers.it.values()]))


def _regions(found):
    many = np.cumsum([[0, 0, 0], *([len(part) for part in own[::2]] for own in found)], axis=0)
    first_tile, first_point = (
        np.concatenate([*(own[2 * k - 1] + many[n, k] for n, own in enumerate(found)), many[-1:, k]]) for k in (1, 2)
    )
    blocks, in_tiles, points = (np.concatenate([own[k] for own in found]) for k in (0, 2, 4))
    given = {"first_block": many[:, 0], "first_tile": first_tile, "first_point": first_point}
    return native.struct("regions", "Regions", blocks=blocks, tiles=in_tiles, points=points, **given)


NOWHERE = (np.zeros(0, np.int64),) * 5


def _knee_turns(skeleton, ranges):
    for rule in limits.rules(skeleton) if ranges else ():
        if rule["name"] == "knee_rotation":
            (least,), (most,) = (rule["parts"][0][end] for end in limits.ENDS)
            return most["at"][0], list(zip(least["limit"], most["limit"]))
    return [0.0, 1.0], [(-np.inf, np.inf)] * 2


@functools.lru_cache(maxsize=4)
def _reaching(skeleton, ranges, spread=()):
    sk, ranges, column = skeleton.it, ranges.it or {}, pose.columns(skeleton.it)
    ends = [ranges.get(joint, {}).get(name, {}).get("limit", (-np.inf, np.inf)) for joint, name in column]
    for arm in spread:
        horizontal = column.get((arm, "horizontal"))
        if horizontal is not None:
            low, high = ends[horizontal]
            if not low <= 0.0 <= high:
                return None
            ends[horizontal] = 0.0, 0.0
    turns = ([column.get((joint, name), NONE) for joint in sk.names] for name in ("flexion", "rotation"))
    flexion, rotation = turns
    knee_bends, knee_turns = _knee_turns(sk, ranges)
    return native.struct(
        "reaching",
        "Reaching",
        ends=ends,
        flexion=flexion,
        rotation=rotation,
        knee_bends=knee_bends,
        knee_turns=knee_turns,
        most=limbs.most(),
        align=bool(spread),
    )


def _first(rows):
    return np.cumsum([0, *map(len, rows)])


def _flat(rows):
    return [x for row in rows for x in row]


def _anchors(skeleton, used):
    carriers = [anchor.region if anchor.joint is None else () for anchor in used]
    return native.struct(
        "holding",
        "Anchors",
        joints=[NONE if anchor.joint is None else anchor.joint for anchor in used],
        offsets=[anchor.offset for anchor in used],
        rests=[anchor.rests("plane") for anchor in used],
        whole=[anchor.whole(skeleton) for anchor in used],
        first_carrier=_first(carriers),
        carriers=_flat(carriers),
    )


def _targets(targets):
    nowhere, everywhere = (0.0, 0.0, 0.0), (np.inf, np.inf, np.inf)
    return native.struct(
        "placing",
        "Targets",
        kinds=[KINDS[target.kind] for target in targets],
        points=[target.point for target in targets],
        directions=[nowhere if target.direction is None else target.direction for target in targets],
        tilted=[target.tilt is not None for target in targets],
        halves=[everywhere if target.half is None else target.half for target in targets],
    )


def _limbs(skeleton, joints, used):
    rule = skeleton.config.get("drivers", {}).get("shoulder_rhythm") if joints else None
    arms = [anchors._is_arm(skeleton, joint) for joint in joints]
    named = {anchor.name: (k, anchor) for k, anchor in enumerate(used)}
    chains, feet, soles, girdles = [], [], [], []
    for joint, arm in zip(joints, arms):
        side = skeleton.names[joint][-2:]
        found = [named.get(name + side, (NONE, None)) for name in ("heel", "ball")]
        stands = not arm and all(anchor for _, anchor in found)
        chains.append((joint, 0, 0) if arm else limbs.leg_joints(skeleton, joint))
        feet.append([k for k, _ in found])
        soles.append(limbs.across(skeleton, *(anchor for _, anchor in found)) if stands else (0.0, 0.0, 0.0))
        girdles.append(pose.girdle(skeleton, rule, side) if arm and rule else ())
    return native.struct(
        "placing",
        "Limbs",
        joints=chains,
        arms=arms,
        feet=feet,
        soles=soles,
        first_girdle=_first(girdles),
        girdle=_flat(girdles),
    )


@functools.lru_cache(maxsize=4)
def _coupled(own):
    return limits.Together(own.it)


def _past_reach(skeleton, timeline, q, sliding):
    coupled = _coupled(pose.Own(skeleton))
    past = coupled.excess_of(q)
    for k, (frame, arms) in enumerate(timeline):
        end = timeline[k + 1][0] if k + 1 < len(timeline) else len(q)
        if not arms or end <= frame:
            continue
        for offset, row in enumerate(past[frame:end]):
            for term in np.flatnonzero(row > limits.SLACK):
                name, keys = coupled.terms[term]
                if name in ("arm_lift", "arm_turn", "triceps") or sliding and name == "wrist":
                    for arm in arms:
                        if keys[0].startswith((arm + ".", "forearm" + arm[-2:] + ".", "hand" + arm[-2:] + ".")):
                            return Unplaced(frame + offset, f"{arm} cannot reach: the arm exceeds {name}")
    return None


class _Scene:
    def __init__(self, skeleton, layers, timeline, ranges, keys=(), plumb=(), moves=None):
        self.skeleton, self.used, targets = skeleton, {}, []

        def told(anchor, target):
            flat = target is not anchors.PIN and target.kind == "plane"
            if anchor.joint is None and not flat:
                raise ValueError(f"anchor {anchor.name} is a region: it can only rest on a plane")
            self.used[anchor] = self.used.get(anchor, False) or flat
            at = list(self.used).index(anchor)
            if target is anchors.PIN:
                return at, NONE
            targets.append(target)
            return at, len(targets) - 1

        held = [[told(*pair) for pair in hold] for _, hold, _ in timeline]
        moved = [(f, *told(*pair)) for f, now in (moves or {}).items() for pair in now.items()]
        joints = list(dict.fromkeys(joint for *_, reach in timeline for joint in reach))
        arms = {j: skeleton.names[j] for j in joints if anchors._is_arm(skeleton, j)}
        self.check = [(f, [arms[j] for j in reach if j in arms]) for f, _, reach in timeline] if arms else []
        times = native.struct(
            "placing",
            "Timeline",
            rate=pose.FPS,
            gravity=masses.GRAVITY,
            frames=[f for f, *_ in timeline],
            first_held=_first(held),
            held=_flat(held),
            first_reach=_first([reach for *_, reach in timeline]),
            reach=[joints.index(joint) for *_, reach in timeline for joint in reach],
            moved=moved,
            keys=keys,
            plumb_at=[entry["time"] for entry in plumb],
            plumb=[entry["plumb"] for entry in plumb],
        )
        weighed = any(anchor.whole(skeleton) for anchor in self.used) or any(entry["plumb"] for entry in plumb)
        weighed = weighed or len(timeline) > 1 and not all(hold for _, hold, _ in timeline)
        own = pose.Own(skeleton), pose.Own(layers)
        rests = [_touching(anchor, *own) if flat and anchor.rests("plane") else NOWHERE
                 for anchor, flat in self.used.items()]  # fmt: skip
        self.spread = tuple(arms.values()) if arms and any(t.kind == "line" for t in targets) else ()
        self.braced = bool(self.spread) and any(t.kind == "plane" for t in targets)
        self.reach = pose.Own(skeleton), pose.Own(ranges)
        self.body = (
            pose.figure(skeleton),
            masses.segments(skeleton).laid if weighed else masses.weightless(),
            _skin(own[1]),
            _regions([*rests, _floor(own[1], FLOOR_STEP)]),
            _anchors(skeleton, self.used),
        )
        self.targets = (
            _limbs(skeleton, joints, self.used),
            _targets(targets),
            times,
        )

    @property
    def given(self):
        return *self.body, _reaching(*self.reach), *self.targets

    def place(self, function, *given, frames=1):
        q, root, said = np.empty((frames, len(self.skeleton.names), 4)), np.empty((frames, 3)), np.empty(4)
        solve = native.compiled("placing", function)
        out = q, root, said
        if self.braced and self._aligned(solve, given, out):
            return q, root
        if code := solve(*self.given, *given, *out):
            frame, limb, about, much = said
            raise Unplaced(int(frame), self._problem(code, int(limb), int(about), much))
        if self.check and (past := _past_reach(self.skeleton, self.check, q, bool(self.spread))):
            if self.braced or not self.spread or not self._aligned(solve, given, out):
                raise past
        return q, root

    def _aligned(self, solve, given, out):
        aligned = _reaching(*self.reach, self.spread)
        if aligned is None or solve(*self.body, aligned, *self.targets, *given, *out):
            return False
        return not _past_reach(self.skeleton, self.check, out[0], True)

    def _problem(self, code, limb, about, much):
        if code == 1:
            at = f"{list(self.used)[about].name} ends {much * 1000:.1f} mm off its target within the limits"
        elif code == 2:
            at = f"{'the sole' if about else 'the hand'} ends {much:.1f} degrees off the turn its hold asks for"
        else:
            return PLUMB[code]
        return f"{self.skeleton.names[limb]} cannot reach: {at}"


PLUMB = {
    3: "plumb needs a hold: it turns the figure about the axis its holds leave free",
    4: "plumb: its holds leave no turn free",
    5: "plumb: its holds leave more than one turn free",
    6: "plumb: the turn its holds leave free is about an upright axis, which gravity does not turn",
    7: "plumb: its holds leave the figure free to slide across the axis of its turn",
}


class Unplaced(ValueError):
    def __init__(self, frame, problem):
        super().__init__(problem)
        self.frame = frame


def on_the_floor(skeleton, layers, rotations, lift, step=FLOOR_STEP):
    out, layers = np.empty((len(rotations), 3)), pose.Own(layers)
    given = pose.figure(skeleton), _skin(layers), _regions([_floor(layers, step)])
    native.compiled("placing", "floor")(*given, np.array(lift, float), np.ascontiguousarray(rotations, float), out)
    return out


def placement(skeleton, layers, local_q, lift=0.0, held=(), near=(0.0, 0.0, 0.0), turn=pose.IDENTITY, reach=()):
    (found,) = _placements(skeleton, layers, [(held, reach, local_q, lift, near, turn)])
    return found


def _placements(skeleton, layers, asked):
    held, reach, *given = zip(*asked)
    scene = _Scene(skeleton, layers, [(k, *own) for k, own in enumerate(zip(held, reach))], None)
    turns, roots = np.empty((len(asked), 4)), np.empty((len(asked), 3))
    native.compiled("placing", "placements")(*scene.given, *(np.array(own, float) for own in given), turns, roots)
    return list(zip(turns, roots))


def place_pose(m, motion, name):
    q, lift = motion.local(name)
    setup, hold = anchors.pose_hold(motion, name)
    held = anchors.held(hold or {}, motion.anchors, motion.setups.get(setup))
    reach = anchors.pose_reach(motion, name)
    timeline, ranges = [(0, held.items(), reach)], limits.load(m.skeleton) if reach else None
    plumb = [{"time": 0.0, "plumb": bool(motion.poses[name].get("plumb"))}]
    try:
        scene = _Scene(m.skeleton, m.layers, timeline, ranges, plumb=plumb)
        q, root = scene.place("pose", lift, q)
    except ValueError as problem:
        raise ValueError(f"pose {name}: {problem}") from None
    return q[0], root[0]


def place_clip(m, motion, name, rotations, lift):
    setup, written = anchors.clip_holds(motion, name)
    setup = motion.setups.get(setup, {})
    holds = [(h["time"], anchors.held(h["hold"], motion.anchors, setup)) for h in written]
    swinging = anchors.swinging(written, len(rotations))
    moves = {f: anchors.held(anchors.ring_targets(written, setup, f), motion.anchors) for f in swinging}
    reach = [(r["time"], r["reach"]) for r in anchors.clip_reach(motion, name)]
    timeline = []
    for time in sorted({t for t, _ in holds} | {t for t, _ in reach}):
        legs_now = next((r for t, r in reversed(reach) if t <= time), [])
        for hold in [h for t, h in holds if t == time] or [next(h for t, h in reversed(holds) if t <= time)]:
            timeline.append((int(round(time * pose.FPS)), hold, legs_now))
    ranges = limits.load(m.skeleton) if reach else None
    plumbed = anchors.clip_plumb(motion, name)
    if plumbed and not holds:
        raise ValueError(f"clip {name}: plumb needs a hold: it turns the figure about the axis its holds leave free")
    try:
        keys = [key[0] for key in motion.clips[name]["keys"]]
        return roots(m.skeleton, m.layers, rotations, lift, timeline, ranges, keys, plumbed, moves)
    except ValueError as problem:
        raise ValueError(f"clip {name} {problem}") from None


class Key(NamedTuple):
    q: np.ndarray
    root: np.ndarray
    held: list
    hold: dict
    reach: tuple
    shown: tuple


def place_keys(m, motion, name, at):
    keys, (_, sampled, lift) = motion.clips[name]["keys"], motion.sample(name)
    setup, holds = anchors.clip_holds(motion, name)
    placed, root = place_clip(m, motion, name, sampled, lift)
    frames = anchors.clip_frames(m.skeleton, placed, root, holds, motion.anchors, motion.setups.get(setup, {}))
    reach, asked = anchors.clip_reach(motion, name), {}
    for k, ((_, key, *_), f) in enumerate(zip(keys, at)):
        if frames[f].flying:
            continue
        q = motion.local(key)[0]
        if anchors.pose_reach(motion, key):
            q[1:] = place_pose(m, motion, key)[0][1:]
        held = [(anchor, target) for anchor, target, _ in frames[f].targets]
        limbs_now = next((r["reach"] for r in reversed(reach) if int(round(r["time"] * pose.FPS)) <= f), ())
        asked[k] = held, limbs_now, q, lift[f], root[f], pose.qmul(placed[f][0], pose.qconj(sampled[f][0]))
    out = [None] * len(keys)
    for k, (turn, at_rest) in zip(asked, _placements(m.skeleton, m.layers, [*asked.values()]) if asked else ()):
        (held, limbs_now, q, *_), f = asked[k], at[k]
        out[k] = Key(pose.turned(q, turn), at_rest, held, frames[f].hold, limbs_now, (placed[f], root[f]))
    return out


def bent(skeleton, q, reach, held):
    out, rule = {}, skeleton.config.get("drivers", {}).get("shoulder_rhythm")
    for limb in reach:
        carried, side = pose.IDENTITY, skeleton.names[limb][-2:]
        if anchors._is_arm(skeleton, limb):
            ends = [anchor.joint for anchor in held if anchor.joint in skeleton.below(limb)]
            joints = [joint for joint in skeleton.below(limb) if len(ends) == 1 and ends[0] in skeleton.below(joint)]
            for joint in pose.girdle(skeleton, rule, side) if rule else ():
                carried = pose.qmul(carried, q[joint])
        else:
            stands = {f"heel{side}", f"ball{side}"} <= {anchor.name for anchor in held}
            joints = limbs.leg_joints(skeleton, limb) if stands else ()
        for joint in joints:
            axes = skeleton.axes[skeleton.names[joint]]
            read = pose.decompose(axes, pose.qmul(carried, q[joint]) if joint == limb else q[joint])
            out[skeleton.names[joint]] = {name: read.get(name, 0.0) for name in axes}
    return out


def roots(skeleton, layers, rotations, lift, timeline=(), ranges=None, keys=(), plumb=(), moves=None):
    if not timeline:
        return rotations, on_the_floor(skeleton, layers, rotations, lift)
    timeline = [(f, hold.items(), *(reach or [()])) for f, hold, *reach in timeline]
    scene = _Scene(skeleton, layers, timeline, ranges, keys, plumb, moves)
    try:
        return scene.place("clip", np.ascontiguousarray(rotations, float), frames=len(rotations))
    except Unplaced as problem:
        at = f"at {problem.frame / pose.FPS:.2f} s (frame {problem.frame})"
        raise ValueError(f"{at}: {problem}") from None

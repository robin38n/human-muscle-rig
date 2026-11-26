"""Anchors: places on the body that equipment or the floor holds, and the root placement that keeps them there.

A pose or a key of a clip may carry a `hold`, {anchor: target}; the root translation of every frame is
then solved from it instead of setting the figure on the floor, and where a translation alone cannot meet
the hold, the root's rotation with it (`pose.placement`). Only the root moves: a hold that the pose does
not meet by turning and moving the whole figure is left over, and the check "anchors and props" reports it.
"""

from dataclasses import dataclass

import numpy as np
import yaml

from . import limits, pose, props
from .paths import RIG
from .rig import MIRROR_POINT

PIN = "pin"  # in place of a target: the anchor stays where it was when its hold began
BODY = "body"  # the kind of a hold on another place of the same body: it holds nothing of the root (DESIGN §28)
ENTRIES = ("joint", "at", "facing", "region", "within")  # of an anchor, in rig/anchors.yaml and in a motion file


@dataclass(frozen=True)
class Anchor:
    """A place on the body: a point that moves with a joint, a region of the surface, or both.

    A point is held on a point, a line or a plane. A region alone rests on a plane with whatever part of it
    reaches furthest. Around a point the region is the tissue that lies against the prop; with `within`, the
    part of it that close to the point rests on a plane instead of the point itself (the heel on the floor
    with its underside, against a wall with its back).
    """

    name: str
    joint: int | None = None  # the joint a point moves with
    offset: tuple = (0.0, 0.0, 0.0)  # metres from that joint in the rest pose
    region: tuple = ()  # joints: the region is what is bound mostly to them
    within: float = 0.0  # metres from the point, in the rest pose: the part of the region that rests on a plane
    facing: tuple | None = None  # unit direction out of the body at the point, in the rest pose

    def surface(self, skeleton, layers, world):
        """Posed positions (n, 3) of every vertex of the region, or of its part `within` of the point.

        Every vertex, not a sample: the vertices of a left structure are the mirror images of those of its right
        twin, but not at the same places in the layer, so a sample of one twin would not mirror the other's.
        """
        matrices = pose.skin_matrices(skeleton, world)
        parts = []
        for layer in layers.values():
            own = bound_to(layer, self.region)
            if self.within:
                point = skeleton.positions[self.joint] + np.asarray(self.offset, float)
                own &= np.linalg.norm(layer.V - point, axis=1) < self.within
            parts.append(pose.skin(layer.V[own].astype(np.float64), layer.joints[own], layer.weights[own], matrices))
        return np.concatenate(parts)

    def at(self, skeleton, layers, world, target=None):
        """Where the anchor is for joint world matrices: its point, or the part of its region lowest on a plane."""
        on_plane = target is not None and target.kind == "plane"
        if self.joint is not None and not (self.within and on_plane):
            return world[self.joint, :3, :3] @ np.asarray(self.offset, float) + world[self.joint, :3, 3]
        if not on_plane:
            raise ValueError(f"anchor {self.name} is a region: it can only rest on a plane")
        P = self.surface(skeleton, layers, world)
        return P[np.argmin(P @ target.direction)]


def bound_to(layer, joints):
    """Which vertices of a layer follow the given joints with more than half their weight."""
    return (layer.weights * np.isin(layer.joints, joints)).sum(axis=1) > 0.5


def _region(skeleton, names, side):
    """Joint indices of a region: a chain, a joint, the twin on the anchor's side or both; with in-between joints."""
    joints = []
    for name in names:
        found = skeleton.joints(name)
        if side and found == [f"{name}_r", f"{name}_l"]:
            found = [name + side]
        joints += [skeleton.index(joint) for joint in found]
    return tuple(sorted({j for joint in joints for j in (joint, *skeleton.eases.get(joint, ()))}))


def load(skeleton, path=RIG / "anchors.yaml"):
    """{name: Anchor} of rig/anchors.yaml, and `body` for the whole surface."""
    out = {"body": Anchor("body", region=tuple(range(len(skeleton.names))))}
    out.update(parse(skeleton, yaml.safe_load(open(path, encoding="utf-8"))["anchors"]))
    return out


def parse(skeleton, specs, where="anchor"):
    """{name: Anchor} of anchors as rig/anchors.yaml and the `anchors` of a motion file write them.

    An anchor on a paired joint exists twice, `<name>_r` as written and `<name>_l` mirrored. So does one whose point
    lies off the body's middle on another joint (the sit bones on the pelvis), and a region of paired joints only.
    """
    out = {}
    for name, spec in specs.items():
        if unknown := set(spec) - set(ENTRIES):
            raise ValueError(f"{where} {name}: unknown entries {sorted(unknown)}")
        if "joint" not in spec and not spec.get("region"):
            raise ValueError(f"{where} {name} needs a joint or a region")
        if "within" in spec and not ("joint" in spec and spec.get("region") and spec["within"] > 0):
            raise ValueError(f"{where} {name}: `within` takes a point, a region and a distance")
        facing = None if spec.get("facing") is None else np.array(spec["facing"], float)
        if facing is not None and ("joint" not in spec or facing.shape != (3,) or not np.linalg.norm(facing)):
            raise ValueError(f"{where} {name}: `facing` takes a point and a direction")
        on = [spec["joint"]] if "joint" in spec else spec["region"]
        middle = "joint" in spec and spec["joint"] in skeleton.names and not spec["joint"].endswith(("_r", "_l"))
        off_middle = middle and spec.get("at", (0.0,))[0] != 0
        paired = all(f"{joint}_r" in skeleton.names for joint in on) or off_middle
        for side in ("_r", "_l") if paired else ("",):
            flip = MIRROR_POINT if side == "_l" else 1.0
            joint = None
            if "joint" in spec:
                joint_name = spec["joint"] if off_middle else spec["joint"] + side
                if joint_name not in skeleton.names:
                    raise ValueError(f"{where} {name}: no joint {spec['joint']!r}")
                joint = skeleton.index(joint_name)
            offset = np.array(spec.get("at", (0.0, 0.0, 0.0)), float) * flip
            try:
                region = _region(skeleton, spec.get("region", ()), side)
            except (KeyError, ValueError):
                raise ValueError(f"{where} {name}: its region names a joint the skeleton lacks") from None
            within = float(spec.get("within", 0.0))
            turned = None if facing is None else tuple(_round(facing / np.linalg.norm(facing) * flip))
            out[name + side] = Anchor(name + side, joint, tuple(float(v) for v in offset), region, within, turned)
    return out


def _round(values):
    return [round(float(v), 6) + 0.0 for v in values]


def describe(skeleton, anchors):
    """The anchors as the metadata lists them."""
    out = {}
    for name, anchor in anchors.items():
        point = {} if anchor.joint is None else {"joint": skeleton.names[anchor.joint], "offset": _round(anchor.offset)}
        within = {"within": anchor.within} if anchor.within else {}
        facing = {"facing": list(anchor.facing)} if anchor.facing else {}
        out[name] = {**point, "region": [skeleton.names[j] for j in anchor.region], **within, **facing}
    return out


def listed(skeleton, description):
    """{name: Anchor} from the anchors of the metadata."""
    return {
        name: Anchor(
            name,
            skeleton.index(entry["joint"]) if "joint" in entry else None,
            tuple(entry.get("offset", (0.0, 0.0, 0.0))),
            tuple(skeleton.index(joint) for joint in entry["region"]),
            entry.get("within", 0.0),
            tuple(entry["facing"]) if "facing" in entry else None,
        )
        for name, entry in description.items()
    }


def _target(anchor, written, setup, where):
    """One entry of a hold in the form of the metadata."""
    options = {"prop": written} if isinstance(written, str) else dict(written)
    on = options.pop("prop", None)
    if on == PIN:
        if anchor.joint is None or options:
            raise ValueError(f"{where}: a pin takes a point anchor and nothing else")
        return {"kind": PIN}
    if on != props.FLOOR and on not in setup:
        raise ValueError(f"{where}: no prop {on!r} in the setup")
    if unknown := set(options) - ({"at", "face"} if on != props.FLOOR else set()):
        raise ValueError(f"{where}: unknown entries {sorted(unknown)}")
    try:
        target = props.floor() if on == props.FLOOR else setup[on].target(**options)
    except ValueError as problem:
        raise ValueError(f"{where}: {problem}") from None
    if anchor.joint is None and target.kind != "plane":
        raise ValueError(f"{where} is a region: it can only rest on a plane")
    direction = {"line": "axis", "plane": "normal"}.get(target.kind)
    return {
        "kind": target.kind,
        "prop": on,
        "point": _round(target.point),
        **({direction: _round(target.direction)} if direction else {}),
    }


def _on(anchors, name, written, where):
    """A hold of one place on another of the same body, in the form of the metadata: {kind: body, anchor}. A target
    named without its side is the twin on the held anchor's side."""
    if set(written) != {"anchor"} or not isinstance(written["anchor"], str):
        raise ValueError(f"{where}: a hold on the body takes `anchor` alone")
    side = name[-2:] if name.endswith(("_r", "_l")) else ""
    target = written["anchor"] if written["anchor"] in anchors else written["anchor"] + side
    if target not in anchors:
        raise ValueError(f"{where}: no anchor {written['anchor']!r} to hold it on")
    if target == name or anchors[name].joint is None or anchors[target].joint is None:
        raise ValueError(f"{where}: a hold on the body holds a point on the point of another anchor")
    return {"kind": BODY, "anchor": target}


def described(hold, anchors, setup, where):
    """A hold as rig/motion/ writes it, in the form of the metadata: {anchor name: {kind, prop, point, ...}}.

    hold: {anchor: target}. A target is the id of a prop of the setup, `floor`, `pin`, {prop: id} with
    `at` (metres from the middle of a cylinder: a point of its axis instead of the whole line) or `face` (of
    a box, instead of its top), or {anchor: name}: another place of the same body. An anchor named without its side
    stands for both twins.
    """
    out = {}
    for name, written in hold.items():
        names = [name] if name in anchors else [f"{name}_r", f"{name}_l"]
        for anchor in names:
            if anchor not in anchors:
                raise ValueError(f"{where}: no anchor {name!r}")
            if anchor in out:
                raise ValueError(f"{where}: {anchor} is held twice")
            if isinstance(written, dict) and "anchor" in written:
                out[anchor] = _on(anchors, anchor, written, f"{where}: {anchor}")
            else:
                out[anchor] = _target(anchors[anchor], written, setup, f"{where}: {anchor}")
    return out


def touches(description, anchors):
    """[(Anchor, Anchor it is held on)] of a hold in the form of the metadata: the places held on the same body. They
    hold nothing of the root: the pose meets them by its angles, and the check "anchors and props" judges it."""
    return [(anchors[name], anchors[e["anchor"]]) for name, e in description.items() if e["kind"] == BODY]


def touch_frames(holds, anchors, frames):
    """Per frame of a baked clip of `frames` frames, the touches of the hold it is in: [(Anchor, Anchor)]."""
    out = [[] for _ in range(frames)]
    first = [int(round(entry["time"] * pose.FPS)) for entry in holds] + [frames]
    for k, entry in enumerate(holds):
        for f in range(first[k], first[k + 1]):
            out[f] = touches(entry["hold"], anchors)
    return out


def held(description, anchors):
    """{Anchor: Target or PIN} for a hold in the form of the metadata; places held on the body are left out."""
    out = {}
    for name, entry in description.items():
        if entry["kind"] == BODY:
            continue
        direction = entry.get("axis", entry.get("normal"))
        out[anchors[name]] = (
            PIN
            if entry["kind"] == PIN
            else props.Target(
                entry["kind"],
                np.array(entry["point"], float),
                None if direction is None else np.array(direction, float),
            )
        )
    return out


def _setup(motion, spec, where):
    name = spec.get("setup")
    if name is not None and name not in motion.setups:
        raise ValueError(f"{where}: no setup {name!r}")
    return name, motion.setups.get(name, {})


def pose_hold(motion, name):
    """(setup name, hold in the form of the metadata) of a pose; None for what it does not have."""
    spec = motion.poses[name]
    setup, props_ = _setup(motion, spec, f"pose {name}")
    if "hold" not in spec:
        return setup, None
    if spec.get("lift"):
        raise ValueError(f"pose {name}: `lift` belongs to the floor rule; with a hold it means nothing")
    return setup, described(spec["hold"], motion.anchors, props_, f"pose {name}")


def clip_holds(motion, name):
    """(setup name, [{"time": seconds, "hold": {...}}]) of a clip: every hold with the time of the key that begins it.

    A key takes the hold written with it ([time, pose, {hold: ...}]), else its pose's, else the one before.
    A clip has holds from its first key on or none at all, and then no `hop` or `lift`.
    """
    spec = motion.clips[name]
    setup, props_ = _setup(motion, spec, f"clip {name}")
    timeline = []
    for time, pose_name, *more in spec["keys"]:
        key_pose = motion.poses[pose_name]
        if key_pose.get("setup") not in (None, setup):
            raise ValueError(f"clip {name}: pose {pose_name} belongs to the setup {key_pose['setup']!r}")
        written = (more[0] if more else {}).get("hold", key_pose.get("hold"))
        if written is None:
            continue
        hold = described(written, motion.anchors, props_, f"clip {name} at {time} s")
        if not timeline or hold != timeline[-1]["hold"]:
            timeline.append({"time": float(time), "hold": hold})
    if timeline:
        if timeline[0]["time"] != spec["keys"][0][0]:
            raise ValueError(f"clip {name}: a clip with holds needs one from its first key on")
        if any((more and more[0].get("hop")) or motion.poses[key].get("lift") for _, key, *more in spec["keys"]):
            raise ValueError(f"clip {name}: `hop` and `lift` belong to the floor rule; with holds they mean nothing")
    return setup, timeline


def _below(skeleton, joint):
    """A joint and every joint that hangs on it."""
    out = {joint}
    for j, parent in enumerate(skeleton.parents):  # parents come before their children
        if parent in out:
            out.add(j)
    return out


def _reaching(motion, written, hold, where):
    """Joint indices of the legs that `reach` names; with a hold, each needs its heel and ball in it."""
    sk = motion.skeleton
    held_names = {a for name in hold or {} for a in ([name] if name in motion.anchors else [f"{name}_r", f"{name}_l"])}
    out = []
    for name in written or ():
        try:
            joints = sk.joints(name)
        except KeyError:
            raise ValueError(f"{where}: reach names no joint {name!r}") from None
        for joint in joints:
            side = joint[-2:]
            feet = [motion.anchors.get(f"{part}{side}") for part in ("heel", "ball")]
            if None in feet or not all(a.joint in _below(sk, sk.index(joint)) for a in feet):
                raise ValueError(f"{where}: reach takes legs, and {joint} has no heel and ball below it")
            if hold is not None and not {f"heel{side}", f"ball{side}"} <= held_names:
                raise ValueError(f"{where}: {joint} reaches, so heel{side} and ball{side} need a hold")
            out.append(sk.index(joint))
    return out


def pose_reach(motion, name):
    """Joint indices of the legs a pose bends to its held feet (`reach`). Without a hold, as a key of clips that
    hold its feet, it bends none by itself."""
    spec = motion.poses[name]
    return _reaching(motion, spec.get("reach"), spec.get("hold"), f"pose {name}")


def clip_reach(motion, name):
    """[{"time": seconds, "reach": [joint indices]}] of a clip, or [] where no key reaches: a key takes the `reach`
    written with it, else its pose's, else the one before; each applies from its key on."""
    timeline, now, hold = [], [], None
    for time, pose_name, *more in motion.clips[name]["keys"]:
        options, key_pose = (more[0] if more else {}), motion.poses[pose_name]
        hold = options.get("hold", key_pose.get("hold", hold))
        written = options.get("reach", key_pose.get("reach"))
        if written is not None:
            now = _reaching(motion, written, hold or {}, f"clip {name} at {time} s")
        if not timeline or now != timeline[-1]["reach"]:
            timeline.append({"time": float(time), "reach": now})
    return timeline if any(entry["reach"] for entry in timeline) else []


def legs(skeleton, reach, fixed, world):
    """pose.Leg of each leg of `reach` (joint indices) for the targets `fixed` ([(Anchor, Target)]), `world` placing
    the joints as they are where the hold begins. A leg whose heel or ball holds nothing (a pin in a pose shown by
    itself) is left as it is."""
    by_name = {anchor.name: (anchor, target) for anchor, target in fixed}
    out = []
    for thigh in reach:
        side = skeleton.names[thigh][-2:]
        heel, ball = by_name.get(f"heel{side}"), by_name.get(f"ball{side}")
        if heel is None or ball is None:
            continue
        joints = pose.leg_joints(skeleton, thigh)
        sole = pose.across(skeleton, heel[0], ball[0])
        on_points = all(target.kind != "plane" for _, target in (heel, ball))
        out.append(pose.Leg(joints, (heel, ball), sole, world[joints[2], :3, :3] @ sole if on_points else None))
    return out


def place_pose(m, motion, name):
    """Local rotations (J, 4) and root translation (3,) of a pose shown by itself: where its holds put it, else
    on the floor. The root's rotation is turned only where a translation alone does not meet the holds, and the legs
    that reach are bent to their held feet.

    A pin holds nothing here: there is no key before the pose that could have left the anchor anywhere.
    """
    q, lift = motion.local(name)
    hold = pose_hold(motion, name)[1] or {}
    fixed = [(anchor, target) for anchor, target in held(hold, motion.anchors).items() if target is not PIN]
    turn, root = pose.placement(m.skeleton, m.layers, q, lift, fixed)
    q = pose.turned(q, turn)
    if reach := pose_reach(motion, name):
        bent = legs(m.skeleton, reach, fixed, pose.world_matrices(m.skeleton, q, root))
        q = pose.reach(m.skeleton, m.layers, q, root, bent, limits.load(m.skeleton))
    return q, root


def place_clip(m, motion, name, rotations, lift):
    """Local rotations (F, J, 4) and root translation (F, 3) of the frames of a sampled clip, placed by its holds and
    with the legs that reach bent to their held feet."""
    holds = [(h["time"], held(h["hold"], motion.anchors)) for h in clip_holds(motion, name)[1]]
    reach = [(r["time"], r["reach"]) for r in clip_reach(motion, name)]
    timeline = []
    for time in sorted({t for t, _ in holds} | {t for t, _ in reach}):
        hold = next(h for t, h in reversed(holds) if t <= time)
        legs_now = next((r for t, r in reversed(reach) if t <= time), [])
        timeline.append((int(round(time * pose.FPS)), hold, legs_now))
    ranges = limits.load(m.skeleton) if reach else None
    return roots(m.skeleton, m.layers, rotations, lift, timeline, ranges)


def roots(skeleton, layers, rotations, lift, timeline=(), ranges=None):
    """Local rotations (F, J, 4), the root's turned where the holds need it, and root translation (F, 3) of
    every frame of a clip.

    timeline: [(first frame, {Anchor: Target or PIN}, legs)], the holds of the clip in order of time, each with
    the joint indices of the legs that reach (optional); each lasts until the next begins. A pin keeps its anchor
    where it was at that first frame: where the hold before had put it or, in the first hold, where the other
    targets put it (the floor, if there are none). In directions that the holds leave free, each frame keeps the
    turn and translation of the frame before. The legs that reach are bent to their held feet in every frame
    (`pose.reach`, within `ranges`), a sole held on points keeping its turn of the hold's first frame; their heel
    and ball, held on a plane or a line, are pinned on it where they are in that frame, so that they do not slide
    and the root follows them. Without a timeline every frame is set on the floor by itself, `lift[f]` metres
    above it.
    """
    if not timeline:
        return rotations, np.array([pose.placement(skeleton, layers, q, h)[1] for q, h in zip(rotations, lift)])
    begins = {entry[0]: (entry[1], entry[2] if len(entry) > 2 else []) for entry in timeline}
    out_q, out = rotations.copy(), np.empty((len(rotations), 3))
    fixed, pins, near, turn, bent = [], {}, np.zeros(3), pose.IDENTITY, []
    for f, q in enumerate(rotations):
        if f in begins:
            hold, reach = begins[f]
            before = fixed if f else [(anchor, target) for anchor, target in hold.items() if target is not PIN]
            was, root = pose.placement(skeleton, layers, q, held=before, near=near, turn=turn)
            placed = pose.turned(q, was)
            if not f:  # the first hold: its feet come down as the legs that reach put them on its targets
                bent = legs(skeleton, reach, before, pose.world_matrices(skeleton, placed, root))
            if bent:  # the legs reach as in the hold before, so that its feet are where the pins take them
                placed = pose.reach(skeleton, layers, placed, root, bent, ranges)
            world = pose.world_matrices(skeleton, placed, root)
            names = {f"{part}{skeleton.names[j][-2:]}" for j in reach for part in ("heel", "ball")}
            feet = {a for a, t in hold.items() if a.name in names and (t is PIN or t.kind != "point")}
            pins = {
                anchor: pins.get(anchor) or props.Target("point", anchor.at(skeleton, layers, world))
                for anchor, target in hold.items()
                if target is PIN or anchor in feet
            }
            fixed = [(anchor, pins.get(anchor, target)) for anchor, target in hold.items()]
            bent = legs(skeleton, reach, fixed, world)
        turn, out[f] = pose.placement(skeleton, layers, q, held=fixed, near=near, turn=turn)
        out_q[f], near = pose.turned(q, turn), out[f]
        if bent:
            out_q[f] = pose.reach(skeleton, layers, out_q[f], out[f], bent, ranges)
    return out_q, out


def held_frames(skeleton, layers, rotations, root, holds, anchors):
    """What every frame of a baked clip has to meet: per frame [(Anchor, Target, prop id)].

    holds: the clip's `holds` as the metadata lists them. A pin becomes the point at which the baked clip
    has its anchor in the frame that begins the hold (a pin that goes on keeps its point; it has no prop).
    In that frame the hold before still counts as well: the figure must not jump from one to the next.
    """
    out = [[] for _ in rotations]
    first = [int(round(entry["time"] * pose.FPS)) for entry in holds] + [len(rotations)]
    pins, before = {}, []
    for k, entry in enumerate(holds):
        world = pose.world_matrices(skeleton, rotations[first[k]], root[first[k]])
        targets = held(entry["hold"], anchors)
        pins = {
            anchor: pins.get(anchor) or props.Target("point", anchor.at(skeleton, layers, world))
            for anchor, target in targets.items()
            if target is PIN
        }
        now = [
            (anchor, pins.get(anchor, target), entry["hold"][anchor.name].get("prop"))
            for anchor, target in targets.items()
        ]
        out[first[k]] += before
        for f in range(first[k], first[k + 1]):
            out[f] += now
        before = now
    return out

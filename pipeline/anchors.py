"""Anchors: places on the body that equipment or the floor holds, and the root placement that keeps them there.

A pose or a key of a clip may carry a `hold`, {anchor: target}; the root translation of every frame is
then solved from it instead of setting the figure on the floor, and where a translation alone cannot meet
the hold, the root's rotation with it (`pose.placement`). Only the root moves: a hold that the pose does
not meet by turning and moving the whole figure is left over, and the check "anchors and props" reports it.
"""

from dataclasses import dataclass

import numpy as np
import yaml

from . import pose, props
from .paths import RIG
from .rig import MIRROR_POINT

PIN = "pin"  # in place of a target: the anchor stays where it was when its hold began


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
    """{name: Anchor} of rig/anchors.yaml, and `body` for the whole surface.

    An anchor on a paired joint exists twice, `<name>_r` as written and `<name>_l` mirrored. So does a
    region of paired joints only.
    """
    out = {"body": Anchor("body", region=tuple(range(len(skeleton.names))))}
    for name, spec in yaml.safe_load(open(path, encoding="utf-8"))["anchors"].items():
        if unknown := set(spec) - {"joint", "at", "region", "within"}:
            raise ValueError(f"anchor {name}: unknown entries {sorted(unknown)}")
        if "joint" not in spec and not spec.get("region"):
            raise ValueError(f"anchor {name} needs a joint or a region")
        if "within" in spec and not ("joint" in spec and spec.get("region") and spec["within"] > 0):
            raise ValueError(f"anchor {name}: `within` takes a point, a region and a distance")
        on = [spec["joint"]] if "joint" in spec else spec["region"]
        paired = all(f"{joint}_r" in skeleton.names for joint in on)
        for side in ("_r", "_l") if paired else ("",):
            joint = skeleton.index(spec["joint"] + side) if "joint" in spec else None
            offset = np.array(spec.get("at", (0.0, 0.0, 0.0)), float) * (MIRROR_POINT if side == "_l" else 1.0)
            region = _region(skeleton, spec.get("region", ()), side)
            within = float(spec.get("within", 0.0))
            out[name + side] = Anchor(name + side, joint, tuple(float(v) for v in offset), region, within)
    return out


def _round(values):
    return [round(float(v), 6) + 0.0 for v in values]


def describe(skeleton, anchors):
    """The anchors as the metadata lists them."""
    out = {}
    for name, anchor in anchors.items():
        point = {} if anchor.joint is None else {"joint": skeleton.names[anchor.joint], "offset": _round(anchor.offset)}
        within = {"within": anchor.within} if anchor.within else {}
        out[name] = {**point, "region": [skeleton.names[j] for j in anchor.region], **within}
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


def described(hold, anchors, setup, where):
    """A hold as rig/motion/ writes it, in the form of the metadata: {anchor name: {kind, prop, point, ...}}.

    hold: {anchor: target}. A target is the id of a prop of the setup, `floor`, `pin`, or {prop: id} with
    `at` (metres from the middle of a cylinder: a point of its axis instead of the whole line) or `face` (of
    a box, instead of its top). An anchor named without its side stands for both twins.
    """
    out = {}
    for name, written in hold.items():
        names = [name] if name in anchors else [f"{name}_r", f"{name}_l"]
        for anchor in names:
            if anchor not in anchors:
                raise ValueError(f"{where}: no anchor {name!r}")
            if anchor in out:
                raise ValueError(f"{where}: {anchor} is held twice")
            out[anchor] = _target(anchors[anchor], written, setup, f"{where}: {anchor}")
    return out


def held(description, anchors):
    """{Anchor: Target or PIN} for a hold in the form of the metadata."""
    out = {}
    for name, entry in description.items():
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


def place_pose(m, motion, name):
    """Local rotations (J, 4) and root translation (3,) of a pose shown by itself: where its holds put it, else
    on the floor. The root's rotation is turned only where a translation alone does not meet the holds.

    A pin holds nothing here: there is no key before the pose that could have left the anchor anywhere.
    """
    q, lift = motion.local(name)
    hold = pose_hold(motion, name)[1] or {}
    fixed = [(anchor, target) for anchor, target in held(hold, motion.anchors).items() if target is not PIN]
    turn, root = pose.placement(m.skeleton, m.layers, q, lift, fixed)
    return pose.turned(q, turn), root


def place_clip(m, motion, name, rotations, lift):
    """Local rotations (F, J, 4) and root translation (F, 3) of the frames of a sampled clip, placed by its holds."""
    timeline = [
        (int(round(h["time"] * pose.FPS)), held(h["hold"], motion.anchors)) for h in clip_holds(motion, name)[1]
    ]
    return roots(m.skeleton, m.layers, rotations, lift, timeline)


def roots(skeleton, layers, rotations, lift, timeline=()):
    """Local rotations (F, J, 4), the root's turned where the holds need it, and root translation (F, 3) of
    every frame of a clip.

    timeline: [(first frame, {Anchor: Target or PIN})], the holds of the clip in order of time; each lasts
    until the next begins. A pin keeps its anchor where it was at that first frame: where the hold before
    had put it or, in the first hold, where the other targets put it (the floor, if there are none).
    In directions that the holds leave free, each frame keeps the turn and translation of the frame before.
    Without a timeline every frame is set on the floor by itself, `lift[f]` metres above it.
    """
    if not timeline:
        return rotations, np.array([pose.placement(skeleton, layers, q, h)[1] for q, h in zip(rotations, lift)])
    begins = dict(timeline)
    out_q, out = rotations.copy(), np.empty((len(rotations), 3))
    fixed, pins, near, turn = [], {}, np.zeros(3), pose.IDENTITY
    for f, q in enumerate(rotations):
        if f in begins:
            hold = begins[f]
            before = fixed if f else [(anchor, target) for anchor, target in hold.items() if target is not PIN]
            was, root = pose.placement(skeleton, layers, q, held=before, near=near, turn=turn)
            world = pose.world_matrices(skeleton, pose.turned(q, was), root)
            pins = {
                anchor: pins.get(anchor) or props.Target("point", anchor.at(skeleton, layers, world))
                for anchor, target in hold.items()
                if target is PIN
            }
            fixed = [(anchor, pins.get(anchor, target)) for anchor, target in hold.items()]
        turn, out[f] = pose.placement(skeleton, layers, q, held=fixed, near=near, turn=turn)
        out_q[f], near = pose.turned(q, turn), out[f]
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

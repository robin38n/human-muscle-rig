"""Anchors: places on the body that equipment or the floor holds, and the root placement that keeps them there.

A pose or a key of a clip may carry a `hold`, {anchor: target}; the root translation of every frame is
then solved from it instead of setting the figure on the floor, and where a translation alone cannot meet
the hold, the root's rotation with it (`pose.placement`). Only the root moves: a hold that the pose does
not meet by turning and moving the whole figure is left over, and the check "anchors and props" reports it.
"""

import functools
from dataclasses import dataclass, field, replace

import numpy as np
import yaml

from . import limbs, limits, pose, props
from .paths import BODIES, RIG
from .rig import MIRROR_POINT

PIN = "pin"  # in place of a target: the anchor stays where it was when its hold began
BODY = "body"  # the kind of a hold on another place of the same body: it holds nothing of the root (ADR 28)
ENTRIES = ("joint", "at", "facing", "region", "within")  # of an anchor, in rig/anchors.yaml and in a motion file
BAR = 0.014  # metres: the radius of the bar that the grips of rig/anchors.yaml are fitted to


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
    along: tuple | None = None  # a hand's on a bar or ring: the line of the hand its tube lies along, in the rest pose
    back: tuple | None = None  # and the direction out of the back of the hand (ADR 40)

    def surface(self, skeleton, layers, world):
        """Posed positions (n, 3) of every vertex of the region, or of its part `within` of the point.

        Every vertex, not a sample: the vertices of a left structure are the mirror images of those of its right
        twin, but not at the same places in the layer, so a sample of one twin would not mirror the other's.
        """
        held = self._held(skeleton, layers)
        return pose.skin(held.V, held.joints, held.weights, pose.skin_matrices(skeleton, world))

    def _held(self, skeleton, layers):
        return _held(self, pose.Own(skeleton), tuple(pose.Own(layer) for layer in layers.values()))

    def point(self, world):
        """Where the point of the anchor is for joint world matrices."""
        return world[self.joint, :3, :3] @ np.asarray(self.offset, float) + world[self.joint, :3, 3]

    def at(self, skeleton, layers, world, target=None):
        """Where the anchor is for joint world matrices: its point, or the part of its region lowest on a plane."""
        on_plane = target is not None and target.kind == "plane"
        if self.joint is not None and not (self.within and on_plane):
            return self.point(world)
        if not on_plane:
            raise ValueError(f"anchor {self.name} is a region: it can only rest on a plane")
        return self._held(skeleton, layers).lowest(pose.skin_matrices(skeleton, world), target.direction)


@functools.lru_cache(maxsize=256)
def _held(anchor, skeleton, layers):
    """The vertices of an anchor's surface (pose.Skinned)."""
    parts = []
    for layer in (own.it for own in layers):
        own = bound_to(layer, anchor.region)
        if anchor.within:
            point = skeleton.it.positions[anchor.joint] + np.asarray(anchor.offset, float)
            own &= np.linalg.norm(layer.V - point, axis=1) < anchor.within
        parts.append((layer.V[own], layer.joints[own], layer.weights[own]))
    return pose.Skinned(skeleton.it, *(np.concatenate(part) for part in zip(*parts)))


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
    """{name: Anchor} of rig/anchors.yaml on the skeleton's body (`carried`), and `body` for the whole surface."""
    out = {"body": Anchor("body", region=tuple(range(len(skeleton.names))))}
    out.update(parse(skeleton, carried(skeleton, yaml.safe_load(open(path, encoding="utf-8"))["anchors"])))
    for name in list(out):
        if hand := ring_hand(skeleton, out, name):
            out[name] = replace(out[name], along=tuple(pose.rounded(hand[0])), back=tuple(pose.rounded(hand[1])))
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
            turned = None if facing is None else tuple(pose.rounded(facing / np.linalg.norm(facing) * flip))
            out[name + side] = Anchor(name + side, joint, tuple(float(v) for v in offset), region, within, turned)
    return out


def carried(skeleton, specs):
    """Anchors written on the male body, as rig/anchors.yaml writes them, with their places where the shape of the
    skeleton's body has them (shape.place). A grip is the middle of a bar that lies against the palm: there the palm is
    carried, and the bar is as thick for every hand."""
    if skeleton.body == BODIES[0]:
        return specs
    from . import shape

    out = {}
    for name, spec in specs.items():
        joint = spec.get("joint")
        joint = joint if joint in skeleton.names else f"{joint}_r"
        if joint not in skeleton.names:  # a region alone, or a joint that `parse` names as missing
            out[name] = spec
            continue
        at, facing = np.array(spec.get("at", (0.0, 0.0, 0.0)), float), spec.get("facing")
        facing = None if facing is None else np.array(facing, float) / np.linalg.norm(facing)
        if name in props.RING_GRIPS:
            palm = -np.array(specs["hand_back"]["facing"], float)
            at, out_of = shape.place(skeleton, joint, at, palm / np.linalg.norm(palm), BAR)
            facing = None if facing is None else out_of
        else:
            at, facing = shape.place(skeleton, joint, at, facing)
        out[name] = {
            **spec,
            "at": at.tolist(),
            **({} if facing is None else {"facing": facing.tolist()}),
            **({"within": round(spec["within"] * shape.load(skeleton.body)["stature"], 4)} if "within" in spec else {}),
        }
    return out


def describe(skeleton, anchors):
    """The anchors as the metadata lists them."""
    out = {}
    for name, anchor in anchors.items():
        point = (
            {}
            if anchor.joint is None
            else {"joint": skeleton.names[anchor.joint], "offset": pose.rounded(anchor.offset)}
        )
        within = {"within": anchor.within} if anchor.within else {}
        facing = {"facing": list(anchor.facing)} if anchor.facing else {}
        hand = {"along": list(anchor.along), "back": list(anchor.back)} if anchor.along else {}
        out[name] = {**point, "region": [skeleton.names[j] for j in anchor.region], **within, **facing, **hand}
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
            tuple(entry["along"]) if "along" in entry else None,
            tuple(entry["back"]) if "back" in entry else None,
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
    if unknown := set(options) - ({"at", "face", "swing", "tilt"} if on != props.FLOOR else set()):
        raise ValueError(f"{where}: unknown entries {sorted(unknown)}")
    ring = on != props.FLOOR and setup[on].kind == "ring"
    if ring and anchor.along is None:
        raise ValueError(f"{where}: a ring is held by a hand, by {', '.join(props.RING_GRIPS)}")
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
        "point": pose.rounded(target.point),
        **({direction: pose.rounded(target.direction)} if direction else {}),
        **({"tilt": float(options.get("tilt", 0.0)) + 0.0} if ring else {}),
    }


def grip_line(skeleton, anchor):
    """The line of the hand that a bar or a ring's tube lies along when `anchor` (of props.RING_GRIPS) holds it, a unit
    vector in the rest pose: along the knuckles, from the index finger's first joint to the little finger's (as in a
    fist), for `palm`; across the wrist, the hand joint's own x axis (the crease the false grip lies in), else, mirrored
    on the left."""
    side = skeleton.names[anchor.joint][len("hand") :]
    if anchor.name.startswith(("false_grip", "palm_heel")):
        return np.array([-1.0 if side == "_l" else 1.0, 0.0, 0.0])
    at = skeleton.positions
    across = at[skeleton.index("little_01" + side)] - at[skeleton.index("index_01" + side)]
    return across / np.linalg.norm(across)


def ring_hand(skeleton, anchors, name):
    """(along, back) of the hand that holds a ring by the anchor `name`, or None where it is not one of
    props.RING_GRIPS on a hand: the line of the hand the ring's tube lies along (`grip_line`) and the direction out of
    the back of the hand (`hand_back`'s facing), unit vectors in the rest pose."""
    base, side = (name[:-2], name[-2:]) if name.endswith(("_r", "_l")) else (name, "")
    anchor, back = anchors.get(name), anchors.get("hand_back" + side)
    if base not in props.RING_GRIPS or anchor is None or anchor.joint is None or back is None or back.facing is None:
        return None
    if skeleton.names[anchor.joint] != "hand" + side:
        return None
    return grip_line(skeleton, anchor), np.array(back.facing, float)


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
    `at` (metres from the middle of a cylinder: a point of its axis instead of the whole line), `face` (of
    a box, instead of its top) or `swing` and `tilt` (of a ring, ADR 40), or {anchor: name}: another place of the
    same body. An anchor named without its side stands for both twins. A ring holds one hand.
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
    on_rings = {}
    for anchor, entry in out.items():
        if "tilt" in entry:
            on_rings.setdefault(entry["prop"], []).append(anchor)
    if twice := next((names for names in on_rings.values() if len(names) > 1), None):
        raise ValueError(f"{where}: a ring holds one hand, not {' and '.join(twice)}")
    return out


def touches(description, anchors):
    """[(Anchor, Anchor it is held on)] of a hold in the form of the metadata: the places held on the same body. They
    hold nothing of the root: the pose meets them by its angles, and the check "anchors and props" judges it."""
    return [(anchors[name], anchors[e["anchor"]]) for name, e in description.items() if e["kind"] == BODY]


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
                entry.get("tilt"),
            )
        )
    return out


def rings(setup, held, world):
    """{id: props.RingPose} of every ring of a setup in one posed frame: held by the hand of `held` ([(Anchor, Target,
    prop id)]) that holds it, else hanging (ADR 40)."""
    out = {name: prop.hanging() for name, prop in setup.items() if prop.kind == "ring"}
    for anchor, target, on in held:
        if on in out and target is not PIN and target.tilt is not None:
            turn = world[anchor.joint, :3, :3]
            out[on] = setup[on].held(
                anchor.point(world), turn @ np.array(anchor.along), turn @ np.array(anchor.back), target.tilt
            )
    return out


def bands(setup, anchors, world):
    """{id: props.BandPose} of every band of a setup in one posed frame: from its `at` to its anchor's point."""
    out = {}
    for name, prop in setup.items():
        if prop.kind == "band":
            out[name] = prop.stretched(anchors[prop.anchor].point(world))
    return out


def ring_targets(holds, setup, frame):
    """{anchor name: entry in the form of the metadata} of the rings that move in a frame of a clip (ADR 40).

    A ring's entry with `from` (seconds) moves the ring from where the hold before it held it, from that time to the
    hold's own: its swing (where its point lies from straight below `at`) and its tilt go from the one to the other as
    the keys ease (u = s² (3 - 2s), s the share of the time gone), and the point is where the strap holds the ring taut
    (`props.Prop.grip`). The frame a hold begins in has its rings there, as the hold before still counts in it.
    """
    t, out = frame / pose.FPS, {}
    for k, entry in enumerate(holds[1:], start=1):
        for name, e in entry["hold"].items():
            if "from" not in e or not e["from"] - 1e-9 <= t <= entry["time"] + 1e-9:
                continue
            ring, was = setup[e["prop"]], holds[k - 1]["hold"][name]
            s = min(1.0, max(0.0, (t - e["from"]) / (entry["time"] - e["from"])))
            u = pose.ease(s)
            swing = [(1 - u) * (a - c) + u * (b - c) for a, b, c in zip(was["point"], e["point"], ring.at)]
            tilt = (1 - u) * was["tilt"] + u * e["tilt"]
            point = ring.grip((swing[0], swing[2]), tilt)
            out[name] = {"kind": "point", "prop": e["prop"], "point": [float(v) for v in point], "tilt": float(tilt)}
    return out


def _settled(hold):
    """A hold in the form of the metadata without its rings' `from`: where it holds them once they have moved."""
    return {a: {k: v for k, v in e.items() if k != "from"} for a, e in hold.items()}


def _setup(motion, spec, where):
    name = spec.get("setup")
    if name is not None and name not in motion.setups:
        raise ValueError(f"{where}: no setup {name!r}")
    for band in (p for p in motion.setups.get(name, {}).values() if p.kind == "band"):
        anchor = motion.anchors.get(band.anchor)
        if anchor is None or anchor.joint is None:
            raise ValueError(f"setup {name}: band {band.id} ends at a point anchor with its side, not {band.anchor!r}")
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

    A key takes the hold written with it ([time, pose, {hold: ...}]), else its pose's, else the one before; where it
    takes its pose's, the anchors that the hold before pins stay pinned. `let_go` (anchors named as in a hold) lets
    go of anchors held at the key from the key's own frame on, the rest held on: a hold without them begins there,
    after the key's own where the key begins one, so that two can share a time. A key that lets go of all it holds
    lets the figure fly (a hold that holds nothing, {}) until a later key takes a hold: one that begins as a clip's
    first does. A key's own hold that pins and begins holding (the first key's, or the first after a flight) begins
    after its pose's hold at the same time, so that the pose's hold places the frame and the pins lie where it puts
    them; one that comes down on pins alone has nothing to place it and is refused.
    A ring that a key holds by the same anchor at another place or tilt than the key before moves there from that key
    (`from` on its entry, `ring_targets`).
    A clip has holds from its first key on or none at all, and then no `hop` or `lift`.
    """
    spec = motion.clips[name]
    setup, props_ = _setup(motion, spec, f"clip {name}")
    timeline = []
    for k, (time, pose_name, *more) in enumerate(spec["keys"]):
        key_pose, options = motion.poses[pose_name], (more[0] if more else {})
        if key_pose.get("setup") not in (None, setup):
            raise ValueError(f"clip {name}: pose {pose_name} belongs to the setup {key_pose['setup']!r}")
        where = f"clip {name} at {time} s"
        written = options.get("hold", key_pose.get("hold"))
        if written is not None:
            hold = described(written, motion.anchors, props_, where)
            if "hold" not in options and timeline:
                before = timeline[-1]["hold"]
                pinned = {a for a, e in hold.items() if e["kind"] != BODY and before.get(a, {}).get("kind") == PIN}
                hold = {a: before[a] if a in pinned else e for a, e in hold.items()}
            landing = not timeline or not holding(timeline[-1]["hold"])
            flown = landing and bool(timeline)
            if landing and "hold" in options and key_pose.get("hold") is not None:
                own = described(key_pose["hold"], motion.anchors, props_, f"pose {pose_name}")
                if own != hold and any(e["kind"] == PIN for e in hold.values()):
                    timeline.append({"time": float(time), "hold": own})
            if not timeline or hold != _settled(timeline[-1]["hold"]):
                since = spec["keys"][k - 1][0] if k else time
                timeline.append(
                    {"time": float(time), "hold": _moved(hold, timeline[-1]["hold"] if timeline else {}, since)}
                )
            placing = [e for h in timeline if h["time"] == time for e in h["hold"].values()]
            if flown and holding(hold) and all(e["kind"] in (PIN, BODY) for e in placing):
                raise ValueError(f"{where}: comes down on pins alone, which nothing places; hold on a target")
        if "let_go" in options:
            timeline.append(_let_go(motion, spec["keys"], k, timeline, where))
    if timeline and not holding(timeline[-1]["hold"]):
        raise ValueError(f"clip {name}: flies to its end; a later key has to take a hold")
    on_rings = [{a: e["prop"] for a, e in entry["hold"].items() if "tilt" in e} for entry in timeline]
    if changed := next((k for k, held in enumerate(on_rings) if held != on_rings[0]), None):
        raise ValueError(
            f"clip {name} at {timeline[changed]['time']} s: a ring is held from the first key to the last, by one "
            "hand; letting it go or taking it would leave it to swing"
        )
    if timeline:
        if timeline[0]["time"] != spec["keys"][0][0]:
            raise ValueError(f"clip {name}: a clip with holds needs one from its first key on")
        if any((more and more[0].get("hop")) or motion.poses[key].get("lift") for _, key, *more in spec["keys"]):
            raise ValueError(f"clip {name}: `hop` and `lift` belong to the floor rule; with holds they mean nothing")
    return setup, timeline


def _let_go(motion, keys, k, timeline, where):
    """The entry of a clip's holds that begins at key `k`: the hold at the key without the anchors its `let_go` names.
    The frame of the key is placed by it and judged by the hold before as well (`clip_frames`); where it holds
    nothing, the frame is placed by the hold before and the figure flies from there (`roots`)."""
    names = [a for n in keys[k][2]["let_go"] for a in ([n] if n in motion.anchors else [f"{n}_r", f"{n}_l"])]
    hold = timeline[-1]["hold"] if timeline else {}
    if missing := [a for a in names if a not in hold]:
        raise ValueError(f"{where}: lets go of {missing[0]}, which it does not hold")
    if k == len(keys) - 1:
        raise ValueError(f"{where}: lets go at the last key; a later key has to follow")
    return {"time": float(keys[k][0]), "hold": {a: e for a, e in _settled(hold).items() if a not in names}}


def _moved(hold, before, since):
    """`hold` with `from` (seconds: `since`, the key before) on the entries of the rings that the same anchor holds in
    the hold `before` at another place or tilt: the ring moves from there to here between the keys (`ring_targets`)."""
    out = {}
    for anchor, entry in hold.items():
        was = before.get(anchor, {})
        moves = "tilt" in entry and "tilt" in was and was["prop"] == entry["prop"]
        moves = moves and (was["point"], was["tilt"]) != (entry["point"], entry["tilt"])
        out[anchor] = {**entry, "from": float(since)} if moves else entry
    return out


def holding(hold):
    """Whether a hold in the form of the metadata holds the figure: an anchor on a target or a pin, not only places of
    the body on each other. A clip's hold that does not lets it fly."""
    return any(e["kind"] != BODY for e in hold.values())


def _arm(skeleton):
    """Name of the upper arm, the joint the shoulder rhythm drives: `reach` takes arms by it; None without a rhythm."""
    return skeleton.config.get("drivers", {}).get("shoulder_rhythm", {}).get("arm")


def _is_arm(skeleton, joint):
    return skeleton.names[joint][:-2] == _arm(skeleton)


def _reaching(motion, written, hold, where):
    """Joint indices of the legs and arms that `reach` names. With a hold, each leg needs its heel and ball in it, and
    each arm one point anchor of its own (on the hand)."""
    sk = motion.skeleton
    held_names = {a for name in hold or {} for a in ([name] if name in motion.anchors else [f"{name}_r", f"{name}_l"])}
    out = []
    for name in written or ():
        try:
            joints = sk.joints(name)
        except KeyError:
            raise ValueError(f"{where}: reach names no joint {name!r}") from None
        for joint in joints:
            index, side = sk.index(joint), joint[-2:]
            below = sk.below(index)
            if _is_arm(sk, index):
                own = sorted(a for a in held_names if motion.anchors[a].joint in below)
                if hold is not None and len(own) != 1:
                    raise ValueError(f"{where}: {joint} reaches, so one anchor of its hand needs a hold, not {own}")
            else:
                feet = [motion.anchors.get(f"{part}{side}") for part in ("heel", "ball")]
                if None in feet or not all(a.joint in below for a in feet):
                    arm = _arm(sk) or "none"
                    raise ValueError(
                        f"{where}: reach takes legs and arms ({arm}), and {joint} has no heel and ball below it"
                    )
                if hold is not None and not {f"heel{side}", f"ball{side}"} <= held_names:
                    raise ValueError(f"{where}: {joint} reaches, so heel{side} and ball{side} need a hold")
            out.append(index)
    return out


def pose_reach(motion, name):
    """Joint indices of the legs and arms a pose bends to its held feet and hands (`reach`). Without a hold, as a key
    of clips that hold them, it bends none by itself."""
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


def clip_plumb(motion, name):
    """[{"time": seconds, "plumb": bool}] of the keys of a clip that stop, each with whether gravity places it
    (`plumb`): as written with the key, else as its pose has it; [] where none is. A key passed is not at rest:
    gravity places none, and `plumb` written with `pass` is refused."""
    out = []
    for time, pose_name, *more in motion.clips[name]["keys"]:
        options = more[0] if more else {}
        if options.get("pass"):
            if options.get("plumb"):
                raise ValueError(f"clip {name} at {time} s: a key passed is not at rest, and plumb places one that is")
            continue
        out.append({"time": float(time), "plumb": bool(options.get("plumb", motion.poses[pose_name].get("plumb")))})
    return out if any(entry["plumb"] for entry in out) else []


def legs(skeleton, reach, fixed, world, written=None):
    """limbs.Limb of each leg or arm of `reach` (joint indices) for the targets `fixed` ([(Anchor, Target)]),
    `world` placing the joints as they are where the hold begins. A leg whose heel or ball holds nothing (a pin in a
    pose shown by itself), or an arm whose hand holds nothing, is left as it is.

    written: {Anchor: Target or PIN}, the hold as written, where `fixed` pins what it holds on a plane or a line (in a
    clip). An arm's hand keeps, of its turn in `world`: on a line, its angle to the line, free to roll about it; on a
    plane it is not pinned to, its tilt to the plane, free to turn about its normal; else all of it.
    """
    by_name = {anchor.name: (anchor, target) for anchor, target in fixed}
    out = []
    for joint in reach:
        if _is_arm(skeleton, joint):
            if hand := _hand(skeleton, joint, fixed, written or {}, world):
                out.append(hand)
            continue
        side = skeleton.names[joint][-2:]
        heel, ball = by_name.get(f"heel{side}"), by_name.get(f"ball{side}")
        if heel is None or ball is None:
            continue
        joints = limbs.leg_joints(skeleton, joint)
        sole = limbs.across(skeleton, heel[0], ball[0])
        level = tuple((sole, target.direction) for _, target in (heel, ball) if target.kind == "plane")[:1]
        keep = () if level else ((sole, world[joints[2], :3, :3] @ sole),)
        out.append(limbs.Limb(joints, (heel, ball), keep, level, knee=joints[1]))
    return out


def _hand(skeleton, limb, fixed, written, world):
    """limbs.Limb of an upper arm `limb` whose hand holds one of `fixed`, else None."""
    below = skeleton.below(limb)
    held = [(anchor, target) for anchor, target in fixed if anchor.joint in below]
    if len(held) != 1:
        return None
    anchor, target = held[0]
    joints = [anchor.joint]
    while joints[-1] != limb:
        joints.append(skeleton.parents[joints[-1]])
    joints = tuple(reversed(joints))
    turn = world[anchor.joint, :3, :3]
    source = written.get(anchor, target)
    kind = "pin" if source is PIN else source.kind
    if kind == "line":
        keep = ((turn.T @ source.direction, source.direction),)
    elif source is not PIN and source.tilt is not None:  # on a ring, which turns with the hand: none (ADR 40)
        keep = ()
    elif kind == "plane" and target.kind == "plane":
        keep = ((turn.T @ target.direction, target.direction),)
    else:
        keep = ((np.array([1.0, 0.0, 0.0]), turn[:, 0].copy()), (np.array([0.0, 1.0, 0.0]), turn[:, 1].copy()))
    rule = skeleton.config.get("drivers", {}).get("shoulder_rhythm", {})
    side = skeleton.names[limb][-2:]
    girdle = tuple(sorted(skeleton.index(target.split(".")[0] + side) for target in rule.get("split", {})))
    return limbs.Limb(joints, ((anchor, target),), keep, girdle=girdle)


def place_pose(m, motion, name):
    """Local rotations (J, 4) and root translation (3,) of a pose shown by itself: where its holds put it, else
    on the floor. The root's rotation is turned only where a translation alone does not meet the holds, and the legs
    and arms that reach are bent to their held feet and hands. A pose placed by gravity (`plumb`) is then turned about
    the axis its holds leave free until its centre of mass lies in the upright plane through it (`limbs.plumb`).

    A pin holds nothing here: there is no key before the pose that could have left the anchor anywhere.
    """
    q, lift = motion.local(name)
    hold = pose_hold(motion, name)[1] or {}
    fixed = [(anchor, target) for anchor, target in held(hold, motion.anchors).items() if target is not PIN]
    reach = pose_reach(motion, name)
    turn, root = pose.placement(m.skeleton, m.layers, q, lift, fixed, soft=held_by(m.skeleton, reach, dict(fixed)))
    bent = legs(m.skeleton, reach, fixed, pose.world_matrices(m.skeleton, pose.turned(q, turn), root), dict(fixed))
    try:
        if bent:
            _, root, q = limbs.settle(m.skeleton, m.layers, q, turn, root, fixed, bent, limits.load(m.skeleton))
        else:
            q = pose.turned(q, turn)
        if motion.poses[name].get("plumb"):
            q, root, _ = limbs.plumb(m.skeleton, m.layers, q, root, fixed, bent)
    except ValueError as problem:
        raise ValueError(f"pose {name}: {problem}") from None
    return q, root


def place_clip(m, motion, name, rotations, lift):
    """Local rotations (F, J, 4) and root translation (F, 3) of the frames of a sampled clip, placed by its holds and
    with the legs and arms that reach bent to their held feet and hands, the hands on rings that move where the rings
    are in each frame (`ring_targets`), and turned where gravity places its keys (`clip_plumb`)."""
    setup, written = clip_holds(motion, name)
    holds = [(h["time"], held(h["hold"], motion.anchors)) for h in written]
    setup = motion.setups.get(setup, {})
    moves = [held(ring_targets(written, setup, f), motion.anchors) for f in range(len(rotations))]
    reach = [(r["time"], r["reach"]) for r in clip_reach(motion, name)]
    timeline = []
    for time in sorted({t for t, _ in holds} | {t for t, _ in reach}):
        legs_now = next((r for t, r in reversed(reach) if t <= time), [])
        for hold in [h for t, h in holds if t == time] or [next(h for t, h in reversed(holds) if t <= time)]:
            timeline.append((int(round(time * pose.FPS)), hold, legs_now))
    ranges = limits.load(m.skeleton) if reach else None
    plumbed = clip_plumb(motion, name)
    if plumbed and not holds:
        raise ValueError(f"clip {name}: plumb needs a hold: it turns the figure about the axis its holds leave free")
    try:
        keys = [key[0] for key in motion.clips[name]["keys"]]
        return roots(m.skeleton, m.layers, rotations, lift, timeline, ranges, keys, plumbed, moves)
    except ValueError as problem:
        raise ValueError(f"clip {name} {problem}") from None


GRAVITY = np.array([0.0, -9.81, 0.0])  # metres per second squared: what carries a body that nothing holds


def roots(skeleton, layers, rotations, lift, timeline=(), ranges=None, keys=(), plumb=(), moves=None):
    """Local rotations (F, J, 4), the root's turned where the holds need it, and root translation (F, 3) of
    every frame of a clip.

    timeline: [(first frame, {Anchor: Target or PIN}, limbs)], the holds of the clip in order of time, each with
    the joint indices of the legs and arms that reach (optional); each lasts until the next begins, and holds that
    begin in the same frame begin there in turn. A pin keeps its anchor where it was at that first frame: where the
    hold before had put it or, in the first hold, where the other targets put it (the floor, if there are none). In
    directions that the holds leave free, each frame keeps the turn and translation of the frame before. The limbs
    that reach are bent to their held feet and hands in every frame (`limbs.reach`, within `ranges`), a sole held on
    points keeping its turn of the hold's first frame, a hand what `legs` says; heel and ball of a leg and the anchor
    of an arm, held on a plane or a line, are pinned on it where they are in that frame, so that they do not slide and
    the root follows them. Without a timeline every frame is set on the floor by itself, `lift[f]` metres above it. A
    limb that cannot reach raises a ValueError that names the frame.

    keys: the times of the clip's keys (seconds). A limb whose hand or foot a hold lets go of, or whose reach a key
    ends, reaches in that frame as in the hold before; after it, it keeps the turn it had there on top of the frame's
    own, let go by the ease of the keys up to the next key (`_fade`). A hand or foot that a later hold takes again, of
    a limb that reaches, is bent onto its target in that frame and pinned there. A hold that holds nothing ({}) lets go
    of everything: its frame is the last on the ground, placed by the hold before, and the next hold begins as the
    first of a clip, from where the figure took off, its root moved in the directions its targets leave free so that
    the centre of mass lies where it was at the takeoff (`_landing`); in the frames between, the figure flies
    (`_flight`).

    plumb: the keys that stop, [{"time": seconds, "plumb": bool}] (`clip_plumb`), where some are placed by gravity:
    the frames are then turned about the axis their holds leave free (`_plumbed`).
    moves: per frame, {Anchor: Target} of the anchors on rings that move between keys (`ring_targets`), held there in
    that frame in place of their hold's target, by the placement and the limbs that reach.
    """
    if not timeline:
        return rotations, np.array([pose.placement(skeleton, layers, q, h)[1] for q, h in zip(rotations, lift)])
    begins = {}
    for entry in timeline:
        begins.setdefault(entry[0], []).append((entry[1], entry[2] if len(entry) > 2 else []))
    out_q, out = rotations.copy(), np.empty((len(rotations), 3))
    fixed, pins, near, turn, bent, soft, started = [], {}, np.zeros(3), pose.IDENTITY, [], set(), False
    fading, shifts, takeoff = [], [], None  # takeoff: (frame, turn) of the last frame on the ground
    placed_by = [([], [])] * len(rotations)  # per frame its targets and the limbs that reach them; none in the air
    for f, q in enumerate(rotations):
        try:
            if takeoff is not None and f not in begins:  # in the air: placed once the landing is
                _fade(skeleton, out_q, f, fading)
                continue
            if takeoff is not None:  # the landing begins as a clip's first hold, where the figure took off
                near, turn, pins, started = out[takeoff[0]], takeoff[1], {}, False
            reached, now, flies = {leg.joints[0]: leg for leg in bent}, None, False  # the limbs reaching in the frame
            start, start_soft, made = fixed, soft, set()  # made: the pins this frame sets
            for hold, reach in begins.get(f, ()):
                if not hold:
                    flies = True
                    continue
                first, started, now = not started, True, reach
                before = [(anchor, target) for anchor, target in hold.items() if target is not PIN] if first else fixed
                if first:
                    soft = held_by(skeleton, reach, hold)
                was_turn, root = pose.placement(skeleton, layers, q, held=before, near=near, turn=turn, soft=soft)
                placed = pose.turned(q, was_turn)
                if first:  # the first hold: feet and hands come down as the limbs that reach put them on its targets
                    bent = legs(skeleton, reach, before, pose.world_matrices(skeleton, placed, root), hold)
                if bent:  # the limbs reach as in the hold before, so that feet and hands are where the pins take them
                    was_turn, root, placed = limbs.settle(skeleton, layers, q, was_turn, root, before, bent, ranges)
                if first and takeoff is not None:  # the centre of mass lands above where it took off, where it is free
                    root = root + _landing(skeleton, placed, root, out_q[takeoff[0]], out[takeoff[0]], before, soft)
                world = pose.world_matrices(skeleton, placed, root)
                names = held_by(skeleton, reach, hold)
                if not first:  # a hand or foot taken again by a limb that reaches comes down on its target
                    was = dict(before)
                    taken = {a: t for a, t in hold.items() if a.name in names and a not in was and t is not PIN}
                    coming = [
                        leg
                        for leg in legs(skeleton, reach, before + list(taken.items()), world, hold)
                        if any(anchor in taken for anchor, _ in leg.held)
                    ]
                    if coming:
                        placed = limbs.reach(skeleton, layers, placed, root, coming, ranges)
                        world = pose.world_matrices(skeleton, placed, root)
                feet = {a for a, t in hold.items() if a.name in names and (t is PIN or t.kind != "point")}
                made |= {
                    anchor
                    for anchor, target in hold.items()
                    if (target is PIN or anchor in feet) and anchor not in pins
                }
                pins = {
                    anchor: pins.get(anchor) or props.Target("point", anchor.at(skeleton, layers, world))
                    for anchor, target in hold.items()
                    if target is PIN or anchor in feet
                }
                fixed = [(anchor, pins.get(anchor, target)) for anchor, target in hold.items()]
                bent = legs(skeleton, reach, fixed, world, hold)
                soft = {anchor.name for leg in bent for anchor, _ in leg.held}
                reached.update({leg.joints[0]: leg for leg in bent})
            if moves and moves[f]:  # the hands on rings that move between keys, where the rings are now
                fixed = [(anchor, moves[f].get(anchor, target)) for anchor, target in fixed]
                bent = [leg._replace(held=tuple((a, moves[f].get(a, t)) for a, t in leg.held)) for leg in bent]
            reaching = {leg.joints[0] for leg in bent}
            gone = [leg for j, leg in reached.items() if now is not None and j not in reaching]
            before = near, turn
            turn, out[f] = pose.placement(skeleton, layers, q, held=fixed, near=near, turn=turn, soft=soft)
            # where the hold before had put the root, eased out where anchors are let go or taken on pins
            if not flies and takeoff is None and _eased(start, fixed, made):
                _, kept = pose.placement(
                    skeleton, layers, q, held=start, near=before[0], turn=before[1], soft=start_soft
                )
                shifts.append((f, _next_key(keys, f), _fixed_by(fixed, soft) @ (kept - out[f])))
            out[f] = out[f] + sum((_keep(f, s, end) * shift for s, end, shift in shifts), np.zeros(3))
            shifts[:] = [s for s in shifts if f / pose.FPS < s[1]]
            out_q[f] = pose.turned(q, turn)
            if bent or gone:
                turn, out[f], out_q[f] = limbs.settle(skeleton, layers, q, turn, out[f], fixed, bent + gone, ranges)
            near = out[f]
            placed_by[f] = (fixed, bent)
            ending = gone + (bent if flies else [])
            fading[:] = [e for e in fading if e[0].joints[0] not in reaching | {leg.joints[0] for leg in ending}]
            fading += [_fading(leg, f, keys, out_q[f], q) for leg in ending]
            _fade(skeleton, out_q, f, fading)
            if takeoff is not None:
                _flight(skeleton, out_q, out, rotations, takeoff, f, turn)
                takeoff = None
            if flies:
                takeoff, bent, soft = (f, turn), [], set()
                shifts.clear()
        except ValueError as problem:
            raise ValueError(f"at {f / pose.FPS:.2f} s (frame {f}): {problem}") from None
    if any(entry["plumb"] for entry in plumb):
        return _plumbed(skeleton, layers, out_q, out, placed_by, plumb)
    return out_q, out


def _plumbed(skeleton, layers, q, root, placed_by, plumb):
    """The frames of a placed clip (local rotations `q`, root translation `root`) turned about the axis their holds
    leave free (`limbs.plumb`, each frame by its targets and limbs of `placed_by`): the frame of a key that stops and
    is placed by gravity (`plumb`, as `roots` takes it) by the angle that puts its centre of mass in the upright plane
    through the axis, one that is not by none, and the frames between two such keys by (1 - u) times the one's angle
    and u times the other's, u = s² (3 - 2s), s the share of the frames from the one to the other, as the keys ease. A
    frame turned whose holds leave no such axis raises a ValueError that names it."""
    from . import balance  # it imports this module

    mass, out_q, out = balance.segments(skeleton), q.copy(), root.copy()
    at = [int(round(entry["time"] * pose.FPS)) for entry in plumb]
    angles = []
    for f, entry in zip(at, plumb):
        try:
            angle = limbs.plumb(skeleton, layers, q[f], root[f], *placed_by[f], mass=mass)[2] if entry["plumb"] else 0.0
        except ValueError as problem:
            raise ValueError(f"at {f / pose.FPS:.2f} s (frame {f}): {problem}") from None
        angles.append(angle)
    for f in range(len(q)):
        k = int(np.clip(np.searchsorted(at, f, side="right") - 1, 0, len(at) - 2))
        span = at[k + 1] - at[k]
        s = min(1.0, max(0.0, (f - at[k]) / span)) if span else 1.0
        u = pose.ease(s)
        if not ((u < 1 and plumb[k]["plumb"]) or (u > 0 and plumb[k + 1]["plumb"])):
            continue
        try:
            out_q[f], out[f], _ = limbs.plumb(
                skeleton, layers, q[f], root[f], *placed_by[f], (1 - u) * angles[k] + u * angles[k + 1]
            )
        except ValueError as problem:
            raise ValueError(f"at {f / pose.FPS:.2f} s (frame {f}): {problem}") from None
    return out_q, out


def _next_key(keys, f):
    """The time of the first key after frame `f` (seconds), or of the frame itself where none follows."""
    return next((t for t in keys if int(round(t * pose.FPS)) > f), f / pose.FPS)


def _keep(f, start, end):
    """What frame `f` keeps of something let go in frame `start`, eased out as the keys ease (u = s² (3 - 2s), s the
    share of the time from `start` to `end`, the next key's time, gone)."""
    span = end - start / pose.FPS
    s = min(1.0, (f - start) / pose.FPS / span) if span > 0 else float(f > start)
    return 1 - pose.ease(s)


def _eased(before, now, made):
    """Whether the targets `now` of a frame differ from `before` only by anchors let go and by anchors taken again on
    pins this frame set where they came down (`made`): every anchor held in both is held the same."""
    was, held = dict(before), dict(now)

    def same(a, b):
        return a is b or (
            a.kind == b.kind and np.array_equal(a.point, b.point) and np.array_equal(a.direction, b.direction)
        )

    taken = [anchor for anchor in held if anchor not in was]
    changed = bool(taken) or len(was) > len(held) - len(taken)
    return (
        bool(was) and changed and all(a in made for a in taken) and all(same(was[a], held[a]) for a in held if a in was)
    )


def _fixed_by(held, soft):
    """(3, 3) projector onto the directions of the root's translation that the targets `held` fix, weighed as
    `pose.placement` weighs them."""
    weights = [pose.SOFT if anchor.name in soft else 1.0 for anchor, _ in held]
    if min(weights, default=1.0) == pose.SOFT == max(weights):
        weights = [1.0] * len(held)
    A = sum((w * w * target.fixes for w, (_, target) in zip(weights, held)), np.zeros((3, 3)))
    return np.linalg.pinv(A, rcond=1e-9, hermitian=True) @ A


def _fading(leg, f, keys, placed, own):
    """(limb, frame, time of the next key, {joint: turn}): a limb let go in frame `f`, and the turn on top of the
    frame's `own` local rotations that bends each of its joints as in `placed`."""
    return leg, f, _next_key(keys, f), {j: pose.qmul(placed[j], pose.qconj(own[j])) for j in leg.joints}


def _fade(skeleton, q, f, fading):
    """Frame `f` of the local rotations `q` with each limb of `fading` let go before it turned on top of its own
    rotations by its turn, eased out as the keys ease (u = s² (3 - 2s), s the share of the time to the next key gone);
    the in-between joints take their shares. Fades that have ended are dropped."""
    for _, start, end, turns in fading:
        if start >= f:
            continue
        keep = _keep(f, start, end)
        for j, d in turns.items():
            q[f, j] = pose.qmul(pose.slerp(pose.IDENTITY, d, keep), q[f, j])
        pose.eased(skeleton, q[f], turns)
    fading[:] = [e for e in fading if f / pose.FPS < e[2]]


def _landing(skeleton, q, root, took, there, held, soft):
    """The shift of the root translation `root` of a placed landing frame (rotations `q`) that puts its centre of mass
    where it was in the takeoff frame (rotations `took`, root translation `there`), in the directions the landing's
    targets `held` leave free: a body that nothing pushes sideways in the air comes down above where it left, whatever
    the landing pose."""
    from . import balance  # it imports this module

    mass = balance.segments(skeleton)
    off = mass.centre(pose.world_matrices(skeleton, took, there)) - mass.centre(pose.world_matrices(skeleton, q, root))
    return (np.eye(3) - _fixed_by(held, soft)) @ off


def _flight(skeleton, q, root, rotations, takeoff, landing, turn):
    """The frames between `takeoff` (frame, turn) and `landing` (a frame, turned by `turn`), both placed, in the air:
    the centre of mass on the throw that leaves where it was at the takeoff and comes to where it is at the landing in
    the time between under gravity alone, and the turn on the root going from the one to the other at a steady rate.
    The rotations (`q`, F x J x 4) of those frames are their own, the root's turned; the root translation follows from
    the centre of mass."""
    from . import balance  # it imports this module

    mass, start = balance.segments(skeleton), takeoff[0]
    a = mass.centre(pose.world_matrices(skeleton, q[start], root[start]))
    b = mass.centre(pose.world_matrices(skeleton, q[landing], root[landing]))
    span = (landing - start) / pose.FPS
    for f in range(start + 1, landing):
        t = (f - start) / pose.FPS
        q[f, 0] = pose.qmul(pose.slerp(takeoff[1], turn, t / span), rotations[f, 0])
        centre = a + (b - a) * t / span + 0.5 * GRAVITY * t * (t - span)
        root[f] = centre - mass.centre(pose.world_matrices(skeleton, q[f]))


def held_by(skeleton, reach, hold):
    """Names of the anchors of `hold` that the limbs of `reach` hold: heel and ball of a leg, the hand's of an arm."""
    out = set()
    for joint in reach:
        if _is_arm(skeleton, joint):
            below = skeleton.below(joint)
            out |= {anchor.name for anchor in hold if anchor.joint in below}
        else:
            side = skeleton.names[joint][-2:]
            out |= {f"heel{side}", f"ball{side}"}
    return out


@dataclass(frozen=True)
class HeldFrame:
    """A held frame: one frame of a placed pose or a baked clip with what holds the figure there.

    hold: the hold in force, in the metadata's form ({} for none); in a clip the last that began by the frame.
    targets: ((Anchor, Target, id of the prop or `floor` it is held on, None for a pin), ...): what it has to meet.
    touches: ((Anchor, Anchor it is held on), ...): places held on the same body, which hold nothing of the root.
    flying: whether the frame is in a clip's flight, where nothing holds the figure, not even the floor.
    """

    hold: dict = field(default_factory=dict)
    targets: tuple = ()
    touches: tuple = ()
    flying: bool = False


def pose_frame(hold, anchors):
    """The held frame of a pose shown by itself, its hold in the metadata's form or None. A pin holds nothing there: no
    key before the pose could have left the anchor anywhere."""
    hold = hold or {}
    targets = held({name: entry for name, entry in hold.items() if entry["kind"] != PIN}, anchors)
    return HeldFrame(
        hold, tuple((a, t, hold[a.name]["prop"]) for a, t in targets.items()), tuple(touches(hold, anchors))
    )


def clip_frames(skeleton, rotations, root, holds, anchors, setup):
    """The held frame of every frame of a baked clip (local rotations (F, J, 4), root translation (F, 3)).

    holds: the clip's `holds` as the metadata lists them; setup: {id: Prop} of the clip's setup, {} for none. A frame
    has the targets of the hold it is in. A pin is the point at which the baked clip has its anchor in the frame that
    begins the hold (a pin that goes on keeps its point; it has no prop). In that frame the hold before still counts as
    well: the figure must not jump from one to the next. A hand on a ring that moves between keys is held where the ring
    is in each frame (`ring_targets`). The frames after the one that begins a hold that holds nothing, up to the next
    hold, fly.
    """
    frames = len(rotations)
    first = [int(round(entry["time"] * pose.FPS)) for entry in holds] + [frames]
    targets, by, air = [[] for _ in range(frames)], [None] * frames, [False] * frames
    pins, before = {}, []
    for k, entry in enumerate(holds):
        world = pose.world_matrices(skeleton, rotations[first[k]], root[first[k]])
        found = held(entry["hold"], anchors)
        pins = {
            anchor: pins.get(anchor) or props.Target("point", anchor.point(world))
            for anchor, target in found.items()
            if target is PIN
        }
        now = [
            (anchor, pins.get(anchor, target), entry["hold"][anchor.name].get("prop"))
            for anchor, target in found.items()
        ]
        targets[first[k]] += before
        for f in range(first[k], first[k + 1]):
            targets[f] += now
            by[f] = k
        if not holding(entry["hold"]):
            air[first[k] + 1 : first[k + 1]] = [True] * max(0, first[k + 1] - first[k] - 1)
        before = now
    for f in range(frames) if setup else ():
        if moved := held(ring_targets(holds, setup, f), anchors):
            targets[f] = [(anchor, moved.get(anchor, target), on) for anchor, target, on in targets[f]]
    touching = [tuple(touches(entry["hold"], anchors)) for entry in holds]
    return [
        HeldFrame({} if k is None else holds[k]["hold"], tuple(targets[f]), () if k is None else touching[k], air[f])
        for f, k in enumerate(by)
    ]

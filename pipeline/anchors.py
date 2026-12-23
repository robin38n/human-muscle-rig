"""Anchors: places on the body that equipment or the floor holds, and the root placement that keeps them there.

A pose or a key of a clip may carry a `hold`, {anchor: target}; the root translation of every frame is
then solved from it instead of setting the figure on the floor, and where a translation alone cannot meet
the hold, the root's rotation with it (`placing.placement`). Only the root moves: a hold that the pose does
not meet by turning and moving the whole figure is left over, and the check "anchors and props" reports it.
"""

import functools
from dataclasses import dataclass, field, replace

import numpy as np

from . import bodies, pose, props, tables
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

    def skin(self, skeleton, layer):
        """Which vertices of a layer the anchor rests on a plane with: its region's, or those `within` of the point."""
        own = bound_to(layer, self.region)
        if self.within:
            point = skeleton.positions[self.joint] + np.asarray(self.offset, float)
            own &= np.linalg.norm(layer.V - point, axis=1) < self.within
        return own

    def rests(self, kind):
        """Whether a hold of that kind takes the anchor by its skin, not by its point."""
        return self.joint is None or bool(self.within and kind == "plane")

    def _held(self, skeleton, layers):
        return _held(self, pose.Own(skeleton), tuple(pose.Own(layer) for layer in layers.values()))

    def point(self, world):
        """Where the point of the anchor is for joint world matrices."""
        return world[self.joint, :3, :3] @ np.asarray(self.offset, float) + world[self.joint, :3, 3]

    def at(self, skeleton, layers, world, target=None):
        """Where the anchor is for joint world matrices: its point, or the part of its region lowest on a plane."""
        kind = target.kind if target else None
        if not self.rests(kind):
            return self.point(world)
        if kind != "plane":
            raise ValueError(f"anchor {self.name} is a region: it can only rest on a plane")
        return self._held(skeleton, layers).lowest(pose.skin_matrices(skeleton, world), target.direction)


@functools.lru_cache(maxsize=256)
def _held(anchor, skeleton, layers):
    """The vertices of an anchor's surface (pose.Skinned)."""
    parts = []
    for layer in (own.it for own in layers):
        own = anchor.skin(skeleton.it, layer)
        parts.append((layer.V[own], layer.joints[own], layer.weights[own]))
    return pose.Skinned(skeleton.it, *(np.concatenate(part) for part in zip(*parts)))


def resting(hold, anchors):
    """The names of a hold (the metadata's form) that rest on it with their skin."""
    return {name for name, entry in hold.items() if anchors[name].rests(entry["kind"])}


def bound_to(layer, joints):
    """Which vertices of a layer follow the given joints with more than half their weight."""
    return (layer.weights * np.isin(layer.joints, joints)).sum(axis=1) > 0.5


def _region(skeleton, names, side):
    """Joint indices of a region: a chain, a joint, the twin on the anchor's side or both; with their helpers."""
    joints = []
    for name in names:
        found = skeleton.joints(name)
        if side and found == [f"{name}_r", f"{name}_l"]:
            found = [name + side]
        joints += [skeleton.index(joint) for joint in found]
    return tuple(sorted({j for joint in joints for j in (joint, *skeleton.helpers(joint))}))


def load(skeleton, path=RIG / "anchors.yaml"):
    """{name: Anchor} of rig/anchors.yaml on the skeleton's body (`carried`), and `body` for the whole surface."""
    out = {"body": Anchor("body", region=tuple(range(len(skeleton.names))))}
    out.update(parse(skeleton, carried(skeleton, tables.read(path)["anchors"])))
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
    skeleton's body has them (bodies.place). A grip is the middle of a bar that lies against the palm: there the palm is
    carried, and the bar is as thick for every hand."""
    if skeleton.body == BODIES[0]:
        return specs
    out, stature = {}, bodies.load(skeleton.body)["stature"]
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
            at, out_of = bodies.place(skeleton, joint, at, palm / np.linalg.norm(palm), BAR)
            facing = None if facing is None else out_of
        else:
            at, facing = bodies.place(skeleton, joint, at, facing)
        out[name] = {
            **spec,
            "at": at.tolist(),
            **({} if facing is None else {"facing": facing.tolist()}),
            **({"within": round(spec["within"] * stature, 4)} if "within" in spec else {}),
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
    for k, (time, pose_name, options) in enumerate(spec["keys"]):
        key_pose = motion.poses[pose_name]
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
        if any(options.get("hop") or motion.poses[key].get("lift") for _, key, options in spec["keys"]):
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
    for time, pose_name, options in motion.clips[name]["keys"]:
        key_pose = motion.poses[pose_name]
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
    for time, pose_name, options in motion.clips[name]["keys"]:
        if options.get("pass"):
            if options.get("plumb"):
                raise ValueError(f"clip {name} at {time} s: a key passed is not at rest, and plumb places one that is")
            continue
        out.append({"time": float(time), "plumb": bool(options.get("plumb", motion.poses[pose_name].get("plumb")))})
    return out if any(entry["plumb"] for entry in out) else []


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

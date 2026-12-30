import functools
from dataclasses import dataclass, field, replace

import numpy as np

from . import bodies, pose, props, tables
from .paths import BODIES, RIG
from .rig import MIRROR_POINT

PIN = "pin"
BODY = "body"
ENTRIES = ("joint", "at", "facing", "region", "within")
BAR = 0.014


@dataclass(frozen=True)
class Anchor:
    name: str
    joint: int | None = None
    offset: tuple = (0.0, 0.0, 0.0)
    region: tuple = ()
    within: float = 0.0
    facing: tuple | None = None
    along: tuple | None = None
    back: tuple | None = None

    def surface(self, skeleton, layers, world):
        held = self._held(skeleton, layers)
        return pose.skin(held.V, held.joints, held.weights, pose.skin_matrices(skeleton, world))

    def skin(self, skeleton, layer):
        own = bound_to(layer, self.region)
        if self.within:
            point = skeleton.positions[self.joint] + np.asarray(self.offset, float)
            own &= np.linalg.norm(layer.V - point, axis=1) < self.within
        return own

    def rests(self, kind):
        return self.joint is None or bool(self.within and kind == "plane")

    def _held(self, skeleton, layers):
        return _held(self, pose.Own(skeleton), tuple(pose.Own(layer) for layer in layers.values()))

    def point(self, world):
        return world[..., self.joint, :3, :3] @ np.asarray(self.offset, float) + world[..., self.joint, :3, 3]

    def at(self, skeleton, layers, world, target=None):
        kind = target.kind if target else None
        if not self.rests(kind):
            return self.point(world)
        if kind != "plane":
            raise ValueError(f"anchor {self.name} is a region: it can only rest on a plane")
        return self._held(skeleton, layers).lowest(pose.skin_matrices(skeleton, world), target.direction)

    def whole(self, skeleton):
        return self.joint is None and len(self.region) == len(skeleton.names)

    def rested(self, skeleton, layers, world, target):
        if self.whole(skeleton) and target.half is not None:
            P = self.surface(skeleton, layers, world)
            P = P[target.over(P)]
            if len(P):
                return P[np.argmin(P @ target.direction)]
        return self.at(skeleton, layers, world, target)


@functools.lru_cache(maxsize=256)
def _held(anchor, skeleton, layers):
    parts = []
    for layer in (own.it for own in layers):
        own = anchor.skin(skeleton.it, layer)
        parts.append((layer.V[own], layer.joints[own], layer.weights[own]))
    return pose.Skinned(skeleton.it, *(np.concatenate(part) for part in zip(*parts)))


def resting(hold, anchors):
    return {name for name, entry in hold.items() if anchors[name].rests(entry["kind"])}


def bound_to(layer, joints):
    return (layer.weights * np.isin(layer.joints, joints)).sum(axis=1) > 0.5


def _region(skeleton, names, side):
    joints = []
    for name in names:
        found = skeleton.joints(name)
        if side and found == [f"{name}_r", f"{name}_l"]:
            found = [name + side]
        joints += [skeleton.index(joint) for joint in found]
    return tuple(sorted({j for joint in joints for j in (joint, *skeleton.helpers(joint))}))


def load(skeleton, path=RIG / "anchors.yaml"):
    out = {"body": Anchor("body", region=tuple(range(len(skeleton.names))))}
    out.update(parse(skeleton, carried(skeleton, tables.read(path)["anchors"])))
    for name in list(out):
        if hand := ring_hand(skeleton, out, name):
            out[name] = replace(out[name], along=tuple(pose.rounded(hand[0])), back=tuple(pose.rounded(hand[1])))
    return out


def parse(skeleton, specs):
    out = {}
    for name, spec in specs.items():
        if unknown := set(spec) - set(ENTRIES):
            raise ValueError(f"anchor {name}: unknown entries {sorted(unknown)}")
        if "joint" not in spec and not spec.get("region"):
            raise ValueError(f"anchor {name} needs a joint or a region")
        if "within" in spec and not ("joint" in spec and spec.get("region") and spec["within"] > 0):
            raise ValueError(f"anchor {name}: `within` takes a point, a region and a distance")
        facing = None if spec.get("facing") is None else np.array(spec["facing"], float)
        if facing is not None and ("joint" not in spec or facing.shape != (3,) or not np.linalg.norm(facing)):
            raise ValueError(f"anchor {name}: `facing` takes a point and a direction")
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
                    raise ValueError(f"anchor {name}: no joint {spec['joint']!r}")
                joint = skeleton.index(joint_name)
            offset = np.array(spec.get("at", (0.0, 0.0, 0.0)), float) * flip
            try:
                region = _region(skeleton, spec.get("region", ()), side)
            except (KeyError, ValueError):
                raise ValueError(f"anchor {name}: its region names a joint the skeleton lacks") from None
            within = float(spec.get("within", 0.0))
            turned = None if facing is None else tuple(pose.rounded(facing / np.linalg.norm(facing) * flip))
            out[name + side] = Anchor(name + side, joint, tuple(float(v) for v in offset), region, within, turned)
    return out


def carried(skeleton, specs):
    if skeleton.body == BODIES[0]:
        return specs
    out, stature = {}, bodies.load(skeleton.body)["stature"]
    for name, spec in specs.items():
        joint = spec.get("joint")
        joint = joint if joint in skeleton.names else f"{joint}_r"
        if joint not in skeleton.names:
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
    side = skeleton.names[anchor.joint][len("hand") :]
    if anchor.name.startswith(("false_grip", "palm_heel")):
        return np.array([-1.0 if side == "_l" else 1.0, 0.0, 0.0])
    at = skeleton.positions
    across = at[skeleton.index("little_01" + side)] - at[skeleton.index("index_01" + side)]
    return across / np.linalg.norm(across)


def ring_hand(skeleton, anchors, name):
    base, side = (name[:-2], name[-2:]) if name.endswith(("_r", "_l")) else (name, "")
    anchor, back = anchors.get(name), anchors.get("hand_back" + side)
    if base not in props.RING_GRIPS or anchor is None or anchor.joint is None or back is None or back.facing is None:
        return None
    if skeleton.names[anchor.joint] != "hand" + side:
        return None
    return grip_line(skeleton, anchor), np.array(back.facing, float)


def _on(anchors, name, written, where):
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
    return [(anchors[name], anchors[e["anchor"]]) for name, e in description.items() if e["kind"] == BODY]


def held(description, anchors, setup=None):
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
                setup[entry["prop"]].half if entry["kind"] == "plane" and entry["prop"] in (setup or {}) else None,
            )
        )
    return out


def rings(setup, held, world):
    out = {name: prop.hanging() for name, prop in setup.items() if prop.kind == "ring"}
    for anchor, target, on in held:
        if on in out and target is not PIN and target.tilt is not None:
            turn = world[anchor.joint, :3, :3]
            out[on] = setup[on].held(
                anchor.point(world), turn @ np.array(anchor.along), turn @ np.array(anchor.back), target.tilt
            )
    return out


def bands(setup, anchors, world):
    out = {}
    for name, prop in setup.items():
        if prop.kind == "band":
            out[name] = prop.stretched(anchors[prop.anchor].point(world))
    return out


def swinging(holds, frames):
    spans = [(e["from"], entry["time"]) for entry in holds[1:] for e in entry["hold"].values() if "from" in e]
    return sorted({f for a, b in spans for f in range(int(a * pose.FPS), min(frames, int(b * pose.FPS) + 2))})


def ring_targets(holds, setup, frame):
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
    spec = motion.poses[name]
    setup, props_ = _setup(motion, spec, f"pose {name}")
    if "hold" not in spec:
        return setup, None
    if spec.get("lift"):
        raise ValueError(f"pose {name}: `lift` belongs to the floor rule; with a hold it means nothing")
    return setup, described(spec["hold"], motion.anchors, props_, f"pose {name}")


def clip_holds(motion, name):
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
    names = [a for n in keys[k][2]["let_go"] for a in ([n] if n in motion.anchors else [f"{n}_r", f"{n}_l"])]
    hold = timeline[-1]["hold"] if timeline else {}
    if missing := [a for a in names if a not in hold]:
        raise ValueError(f"{where}: lets go of {missing[0]}, which it does not hold")
    if k == len(keys) - 1:
        raise ValueError(f"{where}: lets go at the last key; a later key has to follow")
    return {"time": float(keys[k][0]), "hold": {a: e for a, e in _settled(hold).items() if a not in names}}


def _moved(hold, before, since):
    out = {}
    for anchor, entry in hold.items():
        was = before.get(anchor, {})
        moves = "tilt" in entry and "tilt" in was and was["prop"] == entry["prop"]
        moves = moves and (was["point"], was["tilt"]) != (entry["point"], entry["tilt"])
        out[anchor] = {**entry, "from": float(since)} if moves else entry
    return out


def holding(hold):
    return any(e["kind"] != BODY for e in hold.values())


def _arm(skeleton):
    return skeleton.config.get("drivers", {}).get("shoulder_rhythm", {}).get("arm")


def _is_arm(skeleton, joint):
    return skeleton.names[joint][:-2] == _arm(skeleton)


def _reaching(motion, written, hold, where):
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
    spec = motion.poses[name]
    return _reaching(motion, spec.get("reach"), spec.get("hold"), f"pose {name}")


def clip_reach(motion, name):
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
    hold: dict = field(default_factory=dict)
    targets: tuple = ()
    touches: tuple = ()
    flying: bool = False


def pose_frame(hold, anchors, setup=None):
    hold = hold or {}
    targets = held({name: entry for name, entry in hold.items() if entry["kind"] != PIN}, anchors, setup)
    return HeldFrame(
        hold, tuple((a, t, hold[a.name]["prop"]) for a, t in targets.items()), tuple(touches(hold, anchors))
    )


def clip_frames(skeleton, rotations, root, holds, anchors, setup):
    frames = len(rotations)
    first = [int(round(entry["time"] * pose.FPS)) for entry in holds] + [frames]
    targets, by, air = [[] for _ in range(frames)], [None] * frames, [False] * frames
    pins, before = {}, []
    for k, entry in enumerate(holds):
        world = pose.world_matrices(skeleton, rotations[first[k]], root[first[k]])
        found = held(entry["hold"], anchors, setup)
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

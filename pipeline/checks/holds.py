import numpy as np

from .. import anchors, balance, judged, limbs, masses, parallel, pose, props, shapes
from ..paths import DIST
from . import keep_worst
from .files import FILES, _metadata, glb_clips

HOLD_LIMITS = {"miss": 0.005, "gap": 0.005, "sunk": 0.008, "pressed": 0.015, "loop": 0.001, "strap": 0.005}
STANCE_LIMITS = {"off": 0.005, "slide": 0.005, "roll": 3.0, "inside": 0.10, "outside": 0.05}
TOUCH, UP = balance.TOUCH, np.array([0.0, 1.0, 0.0])


def _note(worst, measure, value, where):
    if value > worst.get(measure, (-1.0,))[0]:
        worst[measure] = (float(value), where)


class Against:
    def __init__(self, m, figure=None, closed=None):
        self.m, self.skeleton = m, m.skeleton
        self.figure, self.closed = figure or judged.Figure(pose.Surface(m)), closed
        self.regions = {}

    def region(self, figure, joints):
        return self._kept((figure, joints), lambda: figure.surface.bound(joints))

    def resting(self, anchor):
        layers = self.m.layers.values()
        return self._kept(anchor, lambda: np.concatenate([anchor.skin(self.skeleton, layer) for layer in layers]))

    def _kept(self, key, own):
        if key not in self.regions:
            own = own()
            self.regions[key] = judged.Region(key[0] if isinstance(key, tuple) else self.figure, own), bool(own.any())
        return self.regions[key]


def against_props(against, worlds, frames):
    alike = {}
    for k, (setup, held) in enumerate(frames):
        kinds = ((id(anchor), on, t.kind, t.tilt is None, t.half is None) for anchor, t, on in held)
        alike.setdefault((id(setup), *kinds), []).append(k)
    out = [None] * len(frames)
    for own in alike.values():
        held = [frames[k][1] for k in own]
        for k, found in zip(own, _Held(against, worlds[own], frames[own[0]][0], held).judged()):
            out[k] = found
    return out


class _Held:
    def __init__(self, against, worlds, setup, held):
        self.against, self.skeleton, self.worlds = against, against.skeleton, worlds
        self.setup, self.held, self.first = setup, held, held[0]
        self.stack, self.every = pose.skin_matrices(self.skeleton, worlds), np.arange(len(worlds))
        self.shapes = {name: prop for name, prop in setup.items() if prop.kind != "band"}
        moved = [
            on for _, target, on in self.first if on in setup and setup[on].kind == "ring" and target.tilt is not None
        ]
        rings = [anchors.rings({on: setup[on] for on in moved}, *frame) for frame in zip(held, worlds)] if moved else []
        self.moved = {on: [frame[on] for frame in rings] for on in moved}
        self.notes, self.beyond = [], [[] for _ in worlds]

    def note(self, measure, metres, said):
        self.notes.append((measure, metres, said))

    def judged(self):
        deep, away, low = self._pressed()
        gaps, rests = iter(away.T), iter(low.transpose(1, 0, 2))
        for k, (anchor, target, on) in enumerate(self.first):
            targets = [frame[k][1] for frame in self.held]
            at = next(rests) if k in self.rests else self._at(anchor, targets)
            self._anchored(anchor, target, on, targets, at)
            if k in self.gaps:
                self.note("gap", next(gaps), f"{anchor.name} from {on}")
        for on, (free, held) in zip(self.on, deep.transpose(1, 2, 0)):
            self.note("sunk", free, f"into {on}")
            self.note("pressed", held, f"into {on} where it holds")
        if self.against.closed and self.shapes:
            self._cored()
        return self._worst()

    def _at(self, anchor, targets):
        if not anchor.rests(targets[0].kind):
            return anchor.point(self.worlds)
        layers = self.against.m.layers
        return np.array([anchor.rested(self.skeleton, layers, *frame) for frame in zip(self.worlds, targets)])

    def _anchored(self, anchor, target, on, targets, at):
        off = at - np.array([target.point for target in targets])
        if target.kind != "point":
            along = np.array([target.direction for target in targets])
            by = np.einsum("fa,fa->f", off, along)[:, None] * along
            off = by if target.kind == "plane" else off - by
        self.note("miss", np.linalg.norm(off, axis=1), f"{anchor.name} off {on or 'its pin'}")
        if on is None:
            return
        if target.tilt is not None:
            long = self.setup[on].strap
            off = [shape.length - long for shape in self.moved[on]]
            said = [f"{on}'s strap {'longer' if by > 0 else 'shorter'} than it is: it would "
                    f"{'stretch' if by > 0 else 'push (a strap sags)'}" for by in off]  # fmt: skip
            self.note("strap", np.abs(off), said)
        if on != props.FLOOR and target.kind != "point":
            for beyond, *own in zip(self.beyond, targets, at):
                if not self.setup[on].carries(*own):
                    beyond.append(f"{anchor.name} beyond the end of {on}")

    def _pressed(self):
        against, regions = self.against, {}

        def numbered(region):
            return regions.setdefault(region, len(regions))

        self.on = [props.FLOOR, *self.shapes]
        self.rests, self.gaps, soft, gaps, rests = [], [], [], [], []
        for k, (anchor, target, on) in enumerate(self.first):
            if anchor.rests(target.kind) and target.kind == "plane":
                if not (anchor.whole(self.skeleton) and target.half is not None):
                    self.rests.append(k)
                    rests.append(numbered(against.resting(anchor)[0]))
            if on is None:
                continue
            region, there = against.region(against.figure, anchor.region)
            soft.append((self.on.index(on), numbered(region)))
            if anchor.joint is not None and there:
                self.gaps.append(k)
                gaps.append(soft[-1])
        table, rows = [], np.empty((len(self.every), len(self.on)), np.int64)
        for k, on in enumerate(self.on):
            own = self.moved.get(on, [self.shapes.get(on)])
            rows[:, k] = len(table) + (self.every if on in self.moved else 0)
            table += map(shapes.numbers, own)
        ways = np.array([[frame[k][1].direction for k in self.rests] for frame in self.held], float)
        order = np.argsort([entry for entry, _ in gaps], kind="stable")
        asked = (
            np.stack([np.repeat(self.every, len(self.on)), rows.ravel()], axis=1),
            self._in_each(sorted(soft)),
            self._in_each([gaps[k] for k in order]),
            np.stack([np.repeat(self.every, len(rests)), np.tile(np.array(rests, np.int64), len(self.every))], axis=1),
        )
        deep, away, low = judged.pressed(against.figure, regions, self.stack, np.array(table), *asked, ways)
        away = away.reshape(len(self.every), -1)[:, np.argsort(order)]
        return deep.reshape(len(self.every), -1, 2), away, low.reshape(len(self.every), -1, 3)

    def _in_each(self, rows, entries=None):
        rows, entries = np.array(rows, np.int64).reshape(-1, 2), len(self.on) if entries is None else entries
        return (rows + (self.every * entries)[:, None, None] * [1, 0]).reshape(-1, 2)

    def _cored(self):
        closed, regions, sets, columns = self.against.closed, {}, [], []
        on = [name for name in self.shapes]
        for name in on:
            columns.append(len(sets) + (self.every if name in self.moved else 0 * self.every))
            sets += [shape.cores() for shape in self.moved.get(name, [self.shapes[name]])]
        soft = [
            (on.index(name), regions.setdefault(self.against.region(closed, anchor.region)[0], len(regions)))
            for anchor, _, name in self.first
            if name in on
        ]
        cores = np.stack([np.repeat(self.every, len(on)), np.stack(columns, axis=1).ravel()], axis=1)
        deep, points = judged.cored(closed, regions, self.stack, sets, cores, self._in_each(sorted(soft), len(on)))
        deep, points = (found.reshape(len(self.every), len(on), 2) for found in (deep, points))
        carrying = closed.surface.joints[points, np.argmax(closed.surface.weights[points], axis=-1)]
        for k, name in enumerate(on):
            for measure, metres, joints, more in zip(
                ("sunk", "pressed"), deep[:, k].T, carrying[:, k].T, ("", " where it holds")
            ):
                if metres.any():
                    said = [f"{name} into {self.skeleton.names[joint]}{more}" for joint in joints]
                    self.note(measure, metres, said)

    def _worst(self):
        out = [dict.fromkeys(("miss", "gap", "sunk", "pressed"), (0.0, "")) for _ in self.worlds]
        for measure in dict.fromkeys(measure for measure, *_ in self.notes):
            metres, said = zip(*(note[1:] for note in self.notes if note[0] == measure))
            most = np.argmax(metres, axis=0)
            for frame, (found, k, deep) in enumerate(zip(out, most.tolist(), np.max(metres, axis=0).tolist())):
                if deep > 0 or measure == "strap":
                    found[measure] = deep, said[k] if isinstance(said[k], str) else said[k][frame]
        return list(zip(out, self.beyond))


def against_body(m, layers, world, touches):
    sk = m.skeleton
    worst, away = dict.fromkeys(("miss", "pressed"), (0.0, "")), []
    for held, on in touches:
        at = held.at(sk, layers, world)
        contact = on.surface(sk, layers, world) if on.region else on.at(sk, layers, world)[None]
        gap = np.linalg.norm(contact - at, axis=1)
        if gap.min() > worst["miss"][0]:
            worst["miss"] = (float(gap.min()), f"{held.name} off {on.name}")
        if on.facing is None:
            continue
        normal = world[on.joint, :3, :3] @ np.asarray(on.facing)
        if held.facing is not None and normal @ (world[held.joint, :3, :3] @ np.asarray(held.facing)) > 0:
            away.append(f"{held.name} faces away from {on.name}")
        if held.region:
            c = contact[np.argmin(gap)]
            tissue = held.surface(sk, layers, world)
            tissue = tissue[np.linalg.norm(tissue - c, axis=1) < 0.03]
            depth = float(np.max(-(tissue - c) @ normal, initial=0.0))
            if depth > worst["pressed"][0]:
                worst["pressed"] = (depth, f"{held.name} into {on.name}")
    return worst, away


def written(m):
    meta = _metadata()
    sk = m.skeleton
    index = {name: j for j, name in enumerate(sk.names)}
    poses = []
    for name, entry in meta["poses"].items():
        q = np.tile(pose.IDENTITY, (len(sk.names), 1))
        for joint, rotation in entry["rotations"].items():
            q[index[joint]] = rotation
        poses.append((f"pose {name}", q, np.array(entry["rootTranslation"]), entry.get("setup"), entry.get("hold")))
    baked = glb_clips(DIST / FILES["full"]["glb"])
    clips = [(c["name"], *baked[c["name"]], c.get("holds", ()), c.get("setup"), c["loop"]) for c in meta["clips"]]
    return anchors.listed(sk, meta["anchors"]), props.load(meta["setups"]), poses, clips


def check_anchors(m, named, setups, poses, clips, against=None, values=None):
    sk, against = m.skeleton, against or Against(m)
    body = against.figure.surface
    worst = dict.fromkeys(HOLD_LIMITS, (0.0, ""))
    beyond, frames, with_holds = [], 0, 0

    tasks = [(where, where, q, root, setup, anchors.pose_frame(hold, named, setups.get(setup)))
             for where, q, root, setup, hold in poses]  # fmt: skip
    for name, rotations, root, holds, setup, _loops in clips:
        held = anchors.clip_frames(sk, rotations, root, holds, named, setups.get(setup, {}))
        tasks += [(f"clip {name}", f"{name} frame {f}", rotations[f], root[f], setup, frame)
                  for f, frame in enumerate(held)]  # fmt: skip

    unique, task_keys, bare = {}, [], {}
    for _example, _where, q, root, setup, frame in tasks:
        props_, targets = setups.get(setup, bare), frame.targets
        key = q.tobytes(), np.asarray(root).tobytes(), id(props_), *(id(part) for held in targets for part in held)
        task_keys.append(key)
        unique.setdefault(key, (q, root, props_, targets))
    found_in = {}
    if unique:
        q, root, *held = zip(*unique.values())
        worlds = pose.world_matrices(sk, np.array(q), np.array(root))
        found_in = dict(zip(unique, against_props(against, worlds, list(zip(*held)))))

    def posed(q, root):
        return body.posed(pose.skin_matrices(sk, pose.world_matrices(sk, q, root)))

    for (example, where, q, root, _setup, frame), key in zip(tasks, task_keys):
        found, off = found_in[key]
        if frame.touches:
            on_body, away = against_body(m, m.layers, pose.world_matrices(sk, q, root), frame.touches)
            found = {k: max(v, on_body.get(k, (0.0, "")), key=lambda e: e[0]) for k, v in found.items()}
            off = [*off, *away]
        for measure, (metres, what) in found.items():
            keep_worst(values, example, measure, metres)
            if metres > worst[measure][0]:
                worst[measure] = (metres, f"{where}: {what}")
        beyond.extend(f"{where}: {what}" for what in off)
        frames += 1
        with_holds += bool(frame.targets or frame.touches)
    for name, rotations, root, _holds, _setup, loops in clips:
        apart = float(np.linalg.norm(posed(rotations[-1], root[-1]) - posed(rotations[0], root[0]), axis=1).max())
        apart = apart if loops else 0.0
        if loops:
            keep_worst(values, f"clip {name}", "loop", apart)
        if apart > worst["loop"][0]:
            worst["loop"] = (apart, f"{name} ends away from where it began")
    problems = beyond[:5] + [
        f"{worst[measure][1]} by {worst[measure][0] * 1000:.1f} mm (limit {limit * 1000:g})"
        for measure, limit in HOLD_LIMITS.items()
        if worst[measure][0] > limit
    ]

    def mm(measure):
        return f"{worst[measure][0] * 1000:.1f} mm" + (f" ({worst[measure][1]})" if worst[measure][0] >= 5e-5 else "")

    detail = f"{with_holds} of {frames} poses and frames held"
    if with_holds:
        detail += f"; anchors at most {mm('miss')} off, held tissue {mm('gap')} away and {mm('pressed')} pressed in"
    if worst["strap"][1]:
        detail += f"; straps of held rings at most {mm('strap')} off their length"
    detail += f"; body at most {mm('sunk')} into a prop or the floor; loops close to {mm('loop')}"
    return not problems, "; ".join(problems + [detail])


class Feet:
    SIDES = ("_r", "_l")

    def __init__(self, m, named):
        sk = m.skeleton
        self.sk = sk
        self.pelvis = sk.index("pelvis")
        self.sides = {}
        for side in self.SIDES:
            heel, ball = named["heel" + side], named["ball" + side]
            foot = [sk.index(f"foot{side}"), sk.index(f"toes{side}")]
            under, sole = [], []
            for layer in m.layers.values():
                for picks, own in ((under, heel.skin(sk, layer)), (sole, anchors.bound_to(layer, foot))):
                    picks.append((layer.V[own].astype(np.float64), layer.joints[own], layer.weights[own]))
            self.sides[side] = {
                "heel": heel, "ball": ball, "shin": sk.index(f"shin{side}"), "foot": foot[0],
                "across": limbs.across(sk, heel, ball),
                **{name: pose.Skinned(sk, *(np.concatenate(part) for part in zip(*picks)))
                   for name, picks in (("under", under), ("sole", sole))},
            }  # fmt: skip
            V, joints, weights = (getattr(self.sides[side]["sole"], name) for name in ("V", "joints", "weights"))
            reach = np.full(len(sk.names), -np.inf)
            for k in range(joints.shape[1]):
                own = weights[:, k] > 0
                np.maximum.at(reach, joints[own, k], np.linalg.norm(V[own] - sk.positions[joints[own, k]], axis=1))
            self.sides[side]["reach"] = reach
        self.named, self.mass = named, masses.segments(sk)
        layers = list(m.layers.values())
        self.surface = [np.concatenate([la.V for la in layers]).astype(np.float64),
                        np.concatenate([la.joints for la in layers]),
                        np.concatenate([la.weights for la in layers]).astype(np.float64)]  # fmt: skip
        self.resting = {}

    def bears(self, q, root, entries, sides):
        flat = {part + side for part in ("heel", "ball") for side in sides}
        others = tuple(sorted(name for name in entries if name not in flat))
        if not others or not balance.on_floor(entries):
            return True
        V, J, W = self.surface
        key = (others, tuple(sides))
        if key not in self.resting:
            places = [j for name in others for j in self.named[name].region]
            feet = [self.sk.index(part + side) for side in sides for part in ("foot", "toes")]
            on = (W * np.isin(J, places)).sum(axis=1) > 0.5
            own = on & ((W * np.isin(J, feet)).sum(axis=1) <= 0.5)
            self.resting[key] = pose.Skinned(self.sk, V[own], J[own], W[own])
        resting, world = self.resting[key], pose.world_matrices(self.sk, q, root)
        matrices = pose.skin_matrices(self.sk, world)
        P = resting.skinned(np.flatnonzero(resting.along(matrices, UP) < 2 * TOUCH), matrices)
        support = balance.hull(P[P[:, 1] < TOUCH][:, [0, 2]])
        return balance.inside(support, self.mass.centre(world)[[0, 2]]) < balance.MARGIN

    def off_floor(self, world, side):
        return bool((world[:, 1, 3] - self.sides[side]["reach"]).min() > TOUCH)

    def measure(self, q, root, side, world=None):
        s, sk = self.sides[side], self.sk
        world = pose.world_matrices(sk, q, root) if world is None else world
        matrices = pose.skin_matrices(sk, world)
        heel, ball = (s[name].point(world) for name in ("heel", "ball"))
        across = world[s["foot"], :3, :3] @ s["across"]
        along = (ball - heel) * [1.0, 0.0, 1.0]
        normal = np.cross([0.0, 1.0, 0.0], along / np.linalg.norm(along))
        inward = world[self.pelvis, :3, 0] * (1.0 if side == "_r" else -1.0)
        normal *= 1.0 if normal @ inward >= 0 else -1.0
        return {
            "heel": heel,
            "ball": ball,
            "low": (s["under"].lowest(matrices, UP)[1], ball[1]),
            "roll": float(np.degrees(np.arcsin(min(1.0, abs(across[1]))))),
            "knee": float((world[s["shin"], :3, 3] - heel) @ normal),
            "touch": float(s["sole"].lowest(matrices, UP)[1]),
        }


def flat_on_floor(entries, side):
    for part in ("heel", "ball"):
        target, prop = entries.get(part + side, (None, None))
        if target is None:
            return False
        on_floor = target.kind == "plane" and prop == props.FLOOR
        pinned = prop is None and target.kind == "point" and abs(target.point[1]) <= STANCE_LIMITS["off"]
        if not (on_floor or pinned):
            return False
    return True


def stance(m, named, setups, poses, clips, not_bearing=None, per_example=None):
    feet = Feet(m, named)
    worst = dict.fromkeys(STANCE_LIMITS, (0.0, ""))
    judged = 0

    def slide(got, start):
        return max(np.linalg.norm((got[p] - start[p]) * [1.0, 0.0, 1.0]) for p in ("heel", "ball"))

    def judge(ex_worst, where, got, start=None, bears=True):
        nonlocal judged
        judged += 1
        for bucket in (worst, ex_worst):
            _note(bucket, "off", max(abs(v) for v in got["low"]), where)
            _note(bucket, "roll", got["roll"], where)
            if bears:
                _note(bucket, "inside", got["knee"], where)
                _note(bucket, "outside", -got["knee"], where)
            if start is not None:
                _note(bucket, "slide", slide(got, start), where)
        if not bears and not_bearing is not None:
            not_bearing.append(where)

    for where, q, root, _setup, hold in poses:
        ex_worst, ex_before = dict.fromkeys(STANCE_LIMITS, (0.0, "")), judged
        entries = {a.name: (t, prop) for a, t, prop in anchors.pose_frame(hold, named).targets}
        sides = [side for side in Feet.SIDES if flat_on_floor(entries, side)]
        bears = bool(sides) and feet.bears(q, root, entries, sides)
        for side in sides:
            judge(ex_worst, f"{where}, {side[1:]} foot", feet.measure(q, root, side), bears=bears)
        if per_example is not None:
            per_example[where] = (ex_worst, judged - ex_before)
    for name, rotations, root, holds, setup, _loops in clips:
        ex_worst, ex_before = dict.fromkeys(STANCE_LIMITS, (0.0, "")), judged
        frames = anchors.clip_frames(m.skeleton, rotations, root, holds, named, setups.get(setup, {}))
        worlds = pose.world_matrices(m.skeleton, rotations, root)
        bearing = {}
        for side in Feet.SIDES:
            start = free = None
            for f in range(len(rotations)):
                if frames[f].flying:
                    start = free = None
                    continue
                entries = {a.name: (t, prop) for a, t, prop in frames[f].targets}
                flat = flat_on_floor(entries, side)
                foot_held = any(a.endswith(side) and a.startswith(("heel", "ball", "toes")) for a in entries)
                if not flat and (foot_held or feet.off_floor(worlds[f], side)):
                    start = free = None
                    continue
                got = feet.measure(rotations[f], root[f], side, worlds[f])
                where = f"{name} frame {f}, {side[1:]} foot"
                if flat:
                    if f not in bearing:
                        sides = [s for s in Feet.SIDES if flat_on_floor(entries, s)]
                        bearing[f] = feet.bears(rotations[f], root[f], entries, sides)
                    start, free = start or got, None
                    judge(ex_worst, where, got, start, bearing[f])
                    continue
                start = None
                if got["touch"] > TOUCH:
                    free = None
                    continue
                free = free or got
                s_val = slide(got, free)
                _note(worst, "slide", s_val, where)
                _note(ex_worst, "slide", s_val, where)
        if per_example is not None:
            per_example[f"clip {name}"] = (ex_worst, judged - ex_before)
    return worst, judged


def stance_detail(worst, judged, not_bearing=()):

    def show(measure, value):
        return f"{value:.1f} degrees" if measure == "roll" else f"{value * 1000:.1f} mm"

    problems = [
        f"{worst[k][1]}: {k} {show(k, worst[k][0])} (limit {show(k, limit)})"
        for k, limit in STANCE_LIMITS.items()
        if worst[k][0] > limit
    ]
    free = f", {len(not_bearing)} of them bearing no weight (knee not judged)" if not_bearing else ""
    detail = f"{judged} feet held flat on the floor in poses and frames{free}; " + ", ".join(
        f"{k} {show(k, worst[k][0])}" + (f" ({worst[k][1]})" if worst[k][1] else "") for k in STANCE_LIMITS
    )
    return not problems, "; ".join(problems + [detail])


def check_stance(m, named, setups, poses, clips, values=None):
    not_bearing, each = [], {}
    found = stance(m, named, setups, poses, clips, not_bearing=not_bearing, per_example=each)
    for example, (worst, feet) in each.items():
        for measure, (value, _) in worst.items() if feet else ():
            keep_worst(values, example, measure, value)
    return stance_detail(*found, not_bearing)


GRIP_LIMITS = {"palm": 30.0, "false_grip": 30.0, "palm_heel": 30.0, "slide": 0.005}
GRIPS = {"palm": "knuckles", "false_grip": "wrist", "palm_heel": "wrist"}


def grip_name(anchor):
    name = anchor.name[:-2] if anchor.name.endswith(("_r", "_l")) else anchor.name
    return name if name in GRIPS else None


def on_bars(sk, world, held, setup):
    out = {}
    for anchor, target, on in held:
        bar = setup.get(on)
        if bar is None or bar.kind not in ("cylinder", "ring") or grip_name(anchor) is None or anchor.joint is None:
            continue
        across = world[anchor.joint, :3, :3] @ anchors.grip_line(sk, anchor)
        at = anchor.point(world)
        if bar.kind == "ring":
            to_top = (np.array(bar.at) - at) / np.linalg.norm(np.array(bar.at) - at)
            out[anchor.name] = (float(np.degrees(np.arcsin(min(1.0, abs(across @ to_top))))), 0.0, False)
            continue
        turn = float(np.degrees(np.arccos(min(1.0, abs(across @ bar.direction)))))
        out[anchor.name] = (turn, float((at - bar.at) @ bar.direction), target.kind == "line")
    return out


def grip(m, named, setups, poses, clips, per_example=None):
    sk = m.skeleton
    worst = dict.fromkeys(GRIP_LIMITS, (0.0, ""))
    judged = 0

    for where, q, root, setup, hold in poses:
        ex_worst, ex_before = dict.fromkeys(GRIP_LIMITS, (0.0, "")), judged
        held = anchors.pose_frame(hold, named).targets
        for name, (turn, _, _) in on_bars(sk, pose.world_matrices(sk, q, root), held, setups.get(setup, {})).items():
            judged += 1
            _note(worst, grip_name(named[name]), turn, f"{where}: {name}")
            _note(ex_worst, grip_name(named[name]), turn, f"{where}: {name}")
        if per_example is not None:
            per_example[where] = (ex_worst, judged - ex_before)
    for name, rotations, root, holds, setup, _ in clips:
        ex_worst, ex_before = dict.fromkeys(GRIP_LIMITS, (0.0, "")), judged
        frames = anchors.clip_frames(sk, rotations, root, holds, named, setups.get(setup, {}))
        running = {}
        for f in range(len(rotations)):
            seen = on_bars(sk, pose.world_matrices(sk, rotations[f], root[f]), frames[f].targets, setups.get(setup, {}))
            for hand, (turn, along, on_line) in seen.items():
                judged += 1
                _note(worst, grip_name(named[hand]), turn, f"{name} frame {f}: {hand}")
                _note(ex_worst, grip_name(named[hand]), turn, f"{name} frame {f}: {hand}")
                if on_line:
                    low, high = running.get(hand, (along, along))
                    running[hand] = (min(low, along), max(high, along))
                    s_val = running[hand][1] - running[hand][0]
                    _note(worst, "slide", s_val, f"{name} frame {f}: {hand}")
                    _note(ex_worst, "slide", s_val, f"{name} frame {f}: {hand}")
            running = {hand: r for hand, r in running.items() if hand in seen and seen[hand][2]}
        if per_example is not None:
            per_example[f"clip {name}"] = (ex_worst, judged - ex_before)
    return worst, judged


def check_grip(m, named, setups, poses, clips, values=None):
    each = {}
    worst, judged = grip(m, named, setups, poses, clips, per_example=each)
    for example, (most, held) in each.items():
        if held:
            keep_worst(values, example, "grip", max(most[k][0] for k in GRIPS))
            keep_worst(values, example, "grip_slide", most["slide"][0])
    problems = [
        f"{worst[k][1]}: slid {worst[k][0] * 1000:.1f} mm along the bar (limit {limit * 1000:g})"
        if k == "slide"
        else f"{worst[k][1]}: the bar or ring {worst[k][0]:.1f} degrees off the hand's line (limit {limit:g})"
        for k, limit in GRIP_LIMITS.items()
        if worst[k][0] > limit
    ]
    turned = ", ".join(f"{k} {worst[k][0]:.1f} degrees" for k in GRIPS if worst[k][1])
    detail = f"{judged} holds on a bar or ring in poses and frames; " + (
        f"the bar off the hand's line by at most {turned}; " if turned else ""
    )
    return not problems, "; ".join(problems + [detail + f"slid at most {worst['slide'][0] * 1000:.1f} mm"])


BAND_LIMITS = {"sunk": 0.008}
BAND_END, BAND_STEP = 0.02, 0.005
NUDGE = np.array([1.234e-7, 2.345e-7, 3.456e-7])


def crossings(P0, P1, V, F):
    d = P1 - P0
    a = V[F[:, 0]]
    e1, e2 = V[F[:, 1]] - a, V[F[:, 2]] - a
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = P0 - a
    u = np.einsum("ij,ij->i", s, h) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    return np.sort(t[ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)])


def band_inside(band, V, F, tree):
    t = crossings(band.start + NUDGE, band.end + NUDGE, V, F)
    n = max(2, int(np.ceil(band.length / BAND_STEP)) + 1)
    s = np.linspace(0.0, 1.0, n)
    inside = (np.searchsorted(t, s, side="right") % 2 == 1) & (s * band.length <= band.length - BAND_END)
    if not inside.any():
        return 0.0, 0.0
    depth, _ = tree.query(band.start + np.outer(s[inside], band.end - band.start))
    k = int(np.argmax(depth))
    return float(depth[k]), float(s[inside][k] * band.length)


def against_bands(m, light, q, root, setup, named):
    world = pose.world_matrices(m.skeleton, q, root)
    drawn = anchors.bands(setup, named, world)
    if not drawn:
        return {}
    from scipy.spatial import cKDTree

    layer = next(iter(light.layers.values()))
    V = pose.skin(layer.V.astype(np.float64), layer.joints, layer.weights, pose.skin_matrices(m.skeleton, world))
    F, tree = layer.F.astype(np.int64), cKDTree(V)
    out = {}
    for name, band in drawn.items():
        body, _ = band_inside(band, V, F, tree)
        n = max(2, int(np.ceil(band.length / BAND_STEP)) + 1)
        P = band.start + np.outer(np.linspace(0.0, 1.0, n), band.end - band.start)
        near = np.linalg.norm(P - band.start, axis=1) > BAND_END
        into = {props.FLOOR: float(np.max(-P[:, 1], initial=0.0))}
        for other, prop in setup.items():
            if prop.kind in ("box", "cylinder", "ring"):
                into[other] = float(np.max(-prop.distance(P[near]), initial=0.0))
        where = max(into, key=into.get)
        out[name] = {"short": band.band.length - band.length, "over": band.length - band.band.longest, "body": body,
                     "props": into[where], "where": where}  # fmt: skip
    return out


def check_bands(m, named, setups, poses, clips, light, values=None):
    worst = {key: (-np.inf, "") for key in ("short", "over", "body", "props")}
    judged = 0
    has_band = {s for s, props_ in setups.items() if any(p.kind == "band" for p in props_.values())}

    tasks = []
    for where, q, root, setup, _ in poses:
        if setup in has_band:
            tasks.append((where, where, q, root, setup))
    for name, rotations, root, _, setup, _ in clips:
        if setup in has_band:
            for f in range(len(rotations)):
                tasks.append((f"clip {name}", f"{name} frame {f}", rotations[f], root[f], setup))

    unique = {}
    task_keys = []
    for _example, _where, q, root, setup in tasks:
        key = (q.tobytes(), np.asarray(root).tobytes(), setup)
        task_keys.append(key)
        if key not in unique:
            unique[key] = (q, root, setups.get(setup, {}))
    measure_bands = lambda item: against_bands(m, light, *item, named)  # noqa: E731
    local_cache = dict(zip(unique, parallel.tmap(measure_bands, list(unique.values())))) if unique else {}

    for (example, where, _q, _root, _setup), key in zip(tasks, task_keys):
        for name, found in local_cache[key].items():
            judged += 1
            for k in worst:
                keep_worst(values, example, f"band_{k}", found[k])
                if found[k] > worst[k][0]:
                    worst[k] = (
                        found[k],
                        f"{where}: {name}" + (f" into {found['where']}" if k == "props" else ""),
                    )
    if not judged:
        return True, "no bands"
    problems = []
    if worst["short"][0] > 0:
        problems.append(f"{worst['short'][1]} slack by {worst['short'][0] * 1000:.1f} mm: a band is drawn taut only")
    if worst["over"][0] > 0:
        problems.append(f"{worst['over'][1]} stretched {worst['over'][0] * 1000:.1f} mm past its longest")
    for key, what in (("body", "through the body"), ("props", "through")):
        if worst[key][0] > (limit := BAND_LIMITS["sunk"]):
            text = worst[key][1] if key == "body" else worst[key][1].replace(" into ", f" {what} ")
            text += f" {what}" if key == "body" else ""
            problems.append(f"{text} by {worst[key][0] * 1000:.1f} mm (limit {limit * 1000:g})")
    detail = (
        f"{judged} bands in poses and frames; at least {-worst['short'][0] * 1000:.0f} mm longer than at rest and "
        f"{-worst['over'][0] * 1000:.0f} mm short of their longest; into the body "
        f"{max(worst['body'][0], 0) * 1000:.1f} mm, into a prop or the floor {max(worst['props'][0], 0) * 1000:.1f} mm"
    )
    return not problems, "; ".join(problems + [detail])

import numpy as np

from .. import anchors, balance, judged, limbs, masses, native, pose, props, shapes
from ..paths import DIST
from . import first_worst, keep_worst, worse
from .files import FILES, _metadata, glb_clips

HOLD_LIMITS = {
    "miss": 0.005,
    "gap": 0.005,
    "sunk": 0.008,
    "pressed": 0.015,
    "loop": 0.001,
    "strap": 0.005,
    "jump": 0.02,
}
STANCE_LIMITS = {"off": 0.005, "slide": 0.005, "roll": 3.0, "inside": 0.10, "outside": 0.05}
TOUCH, UP = balance.TOUCH, np.array([0.0, 1.0, 0.0])


def _note(worst, measure, value, where):
    worst[measure] = worse(worst.get(measure, (-1.0,)), float(value), where)


class Against(judged.Regions):
    def __init__(self, m, figure=None, closed=None):
        super().__init__(m, figure or judged.Figure(pose.Surface(m)))
        self.closed = closed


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
            region, there = against.bound(anchor.region)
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
            (on.index(name), regions.setdefault(self.against.bound(anchor.region, closed)[0], len(regions)))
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
            most = first_worst(metres, axis=0)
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
        worst["miss"] = worse(worst["miss"], float(gap.min()), f"{held.name} off {on.name}")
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
            worst["pressed"] = worse(worst["pressed"], depth, f"{held.name} into {on.name}")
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


def _jumps(worlds, held):
    places = {}
    for f, frame in enumerate(held):
        for anchor, target, on in frame.targets:
            if anchor.joint is not None and (on is None or target.kind == "plane"):
                places.setdefault((anchor, on), {})[f] = target.direction
    for (anchor, on), ups in places.items():
        frames, at = np.array([*ups]), anchor.point(worlds[[*ups]])
        if on is not None:
            up = np.array([*ups.values()], float)
            at = at - np.einsum("fa,fa->f", at, up)[:, None] * up
        far = np.linalg.norm(np.diff(at, n=2, axis=0), axis=1) * (frames[2:] - frames[:-2] == 2)
        if len(far):
            yield float(far.max()), f"frame {frames[1 + np.argmax(far)]}: {anchor.name} jumps"


def check_anchors(m, named, setups, poses, clips, against=None, values=None, shown=None):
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
        for metres, where in _jumps(pose.world_matrices(sk, rotations, root), held):
            keep_worst(values, f"clip {name}", "jump", metres)
            worst["jump"] = worse(worst["jump"], metres, f"{name} {where}")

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
            on_body, away = against_body(m, (shown or m).layers, pose.world_matrices(sk, q, root), frame.touches)
            found = {k: max(v, on_body.get(k, (0.0, "")), key=lambda e: e[0]) for k, v in found.items()}
            off = [*off, *away]
        for measure, (metres, what) in found.items():
            keep_worst(values, example, measure, metres)
            worst[measure] = worse(worst[measure], metres, f"{where}: {what}")
        beyond.extend(f"{where}: {what}" for what in off)
        frames += 1
        with_holds += bool(frame.targets or frame.touches)
    for name, rotations, root, _holds, _setup, loops in clips:
        apart = float(np.linalg.norm(posed(rotations[-1], root[-1]) - posed(rotations[0], root[0]), axis=1).max())
        apart = apart if loops else 0.0
        if loops:
            keep_worst(values, f"clip {name}", "loop", apart)
        worst["loop"] = worse(worst["loop"], apart, f"{name} ends away from where it began")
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
    if worst["jump"][1]:
        detail += f"; held places jump at most {mm('jump')}"
    return not problems, "; ".join(problems + [detail])


class Feet:
    SIDES = ("_r", "_l")
    PARTS = {"heel": slice(0, 3), "ball": slice(3, 6), "under": 6, "roll": 7, "knee": 8, "touch": 9}

    def __init__(self, m, named, regions=None):
        sk = m.skeleton
        self.sk, self.named, self.mass, self.regions = sk, named, masses.segments(sk), regions or Against(m)
        joints, offsets, self.under = [], [], []
        for side in self.SIDES:
            heel, ball, foot = named["heel" + side], named["ball" + side], sk.index(f"foot{side}")
            joints.append((heel.joint, ball.joint, foot, sk.index(f"shin{side}")))
            offsets.append((heel.offset, ball.offset, limbs.across(sk, heel, ball)))
            self.under += [self.regions.resting(heel)[0], self.regions.bound((foot, sk.index(f"toes{side}")))[0]]
        self.joints, self.offsets = np.array(joints, np.int64), np.array(offsets, np.float64)

    def measured(self, worlds):
        out = np.empty((len(worlds), len(self.SIDES), 10))
        matrices, count = pose.skin_matrices(self.sk, worlds), len(self.sk.names)
        given = self.regions.figure, judged.handles(self.under), self.joints, self.offsets, self.sk.index("pelvis")
        native.compiled("judged", "feet")(*given, worlds, matrices, count, out.reshape(-1, 10))
        return {part: out[:, :, own] for part, own in self.PARTS.items()}

    def bears(self, world, entries, sides):
        flat = {part + side for part in ("heel", "ball") for side in sides}
        others = tuple(sorted(name for name in entries if name not in flat))
        if not others or not balance.on_floor(entries):
            return True
        places = tuple(j for name in others for j in self.named[name].region)
        feet = tuple(self.sk.index(part + side) for side in sides for part in ("foot", "toes"))
        surface = self.regions.figure.surface
        region, _ = self.regions.region((places, feet), lambda: surface.bound(places) & ~surface.bound(feet))
        given = self.regions.figure, region, pose.skin_matrices(self.sk, world), self.mass.centre(world), TOUCH
        return native.compiled("judged", "rested")(*given) < balance.MARGIN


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


def stance(m, named, setups, poses, clips, not_bearing=None, per_example=None, regions=None):
    feet = Feet(m, named, regions)
    worst = dict.fromkeys(STANCE_LIMITS, (0.0, ""))
    judged, known = 0, {}

    def held_flat(targets):
        if id(targets) not in known:
            entries = {a.name: (t, prop) for a, t, prop in targets}
            sides = [side for side in Feet.SIDES if flat_on_floor(entries, side)]
            parts = [a[-2:] for a in entries if a.startswith(("heel", "ball", "toes"))]
            known[id(targets)] = targets, entries, sides, parts
        return known[id(targets)][1:]

    def slide(got, k, f, start):
        return max(np.hypot(*(got[p][f, k] - got[p][start, k])[[0, 2]]) for p in ("heel", "ball"))

    def judge(ex_worst, where, got, k, f, start, bears):
        nonlocal judged
        judged += 1
        for bucket in (worst, ex_worst):
            _note(bucket, "off", max(abs(got["under"][f, k]), abs(got["ball"][f, k, 1])), where)
            _note(bucket, "roll", got["roll"][f, k], where)
            if bears:
                _note(bucket, "inside", got["knee"][f, k], where)
                _note(bucket, "outside", -got["knee"][f, k], where)
            if start is not None:
                _note(bucket, "slide", slide(got, k, f, start), where)
        if not bears and not_bearing is not None:
            not_bearing.append(where)

    for where, q, root, _setup, hold in poses:
        ex_worst, ex_before = dict.fromkeys(STANCE_LIMITS, (0.0, "")), judged
        _, sides, _ = found = held_flat(anchors.pose_frame(hold, named).targets)
        if sides:
            world = pose.world_matrices(m.skeleton, q, root)
            got, bears = feet.measured(world[None]), feet.bears(world, *found[:2])
            for side in sides:
                judge(ex_worst, f"{where}, {side[1:]} foot", got, Feet.SIDES.index(side), 0, None, bears)
        if per_example is not None:
            per_example[where] = (ex_worst, judged - ex_before)
    for name, rotations, root, holds, setup, _loops in clips:
        ex_worst, ex_before = dict.fromkeys(STANCE_LIMITS, (0.0, "")), judged
        frames = anchors.clip_frames(m.skeleton, rotations, root, holds, named, setups.get(setup, {}))
        worlds = pose.world_matrices(m.skeleton, rotations, root)
        got, bearing = feet.measured(worlds), {}
        for k, side in enumerate(Feet.SIDES):
            start = free = None
            for f, frame in enumerate(frames):
                entries, sides, parts = held_flat(frame.targets)
                if side in sides and not frame.flying:
                    if f not in bearing:
                        bearing[f] = feet.bears(worlds[f], entries, sides)
                    start, free = f if start is None else start, None
                    judge(ex_worst, f"{name} frame {f}, {side[1:]} foot", got, k, f, start, bearing[f])
                    continue
                start = None
                if frame.flying or side in parts or got["touch"][f, k] > TOUCH:
                    free = None
                    continue
                free = f if free is None else free
                for bucket in (worst, ex_worst):
                    _note(bucket, "slide", slide(got, k, f, free), f"{name} frame {f}, {side[1:]} foot")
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


def check_stance(m, named, setups, poses, clips, values=None, regions=None):
    not_bearing, each = [], {}
    found = stance(m, named, setups, poses, clips, not_bearing=not_bearing, per_example=each, regions=regions)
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


def _in_props(band, setup, rings):
    many = max(2, int(np.ceil(band.length / BAND_STEP)) + 1)
    P = band.start + np.outer(np.linspace(0.0, 1.0, many), band.end - band.start)
    near = P[np.linalg.norm(P - band.start, axis=1) > BAND_END]
    into = {props.FLOOR: float(np.max(-P[:, 1], initial=0.0))}
    for name, prop in setup.items():
        if prop.kind != "band":
            into[name] = float(np.max(-rings.get(name, prop).distance(near), initial=0.0))
    where = max(into, key=into.get)
    return {"props": into[where], "where": where}


def against_bands(skeleton, closed, named, frames):
    rotations, roots, setups, held = zip(*frames)
    worlds = pose.world_matrices(skeleton, np.array(rotations), np.array(roots))
    drawn = [anchors.bands(setup, named, world) for setup, world in zip(setups, worlds)]
    hung = [anchors.rings(*own) for own in zip(setups, held, worlds)]
    of = [n for n, bands in enumerate(drawn) for _ in bands]
    lines = np.array([(band.start, band.end) for bands in drawn for band in bands.values()])
    deep = iter(judged.threaded(closed, pose.skin_matrices(skeleton, worlds), of, lines, BAND_END).tolist())
    return [
        {
            name: {"short": band.band.length - band.length, "over": band.length - band.band.longest, "body": next(deep)}
            | _in_props(band, setup, rings)
            for name, band in bands.items()
        }
        for bands, setup, rings in zip(drawn, setups, hung)
    ]


def check_bands(m, named, setups, poses, clips, closed, values=None):
    worst = {key: (-np.inf, "") for key in ("short", "over", "body", "props")}
    judged = 0
    has_band = {s for s, props_ in setups.items() if any(p.kind == "band" for p in props_.values())}

    tasks = []
    for where, q, root, setup, hold in poses:
        if setup in has_band:
            tasks.append((where, where, q, root, setup, anchors.pose_frame(hold, named).targets))
    for name, rotations, root, hold, setup, _ in clips:
        if setup in has_band:
            frames = anchors.clip_frames(m.skeleton, rotations, root, hold, named, setups[setup])
            for f, frame in enumerate(frames):
                tasks.append((f"clip {name}", f"{name} frame {f}", rotations[f], root[f], setup, frame.targets))

    unique = {}
    task_keys = []
    for _example, _where, q, root, setup, held in tasks:
        leaning = tuple((on, *target.point, target.tilt) for _, target, on in held if target.tilt is not None)
        key = (q.tobytes(), np.asarray(root).tobytes(), setup, leaning)
        task_keys.append(key)
        if key not in unique:
            unique[key] = (q, root, setups[setup], held)
    if unique:
        unique = dict(zip(unique, against_bands(m.skeleton, closed, named, list(unique.values()))))

    for (example, where, *_), key in zip(tasks, task_keys):
        for name, found in unique[key].items():
            judged += 1
            for k in worst:
                keep_worst(values, example, f"band_{k}", found[k])
                on = f" into {found['where']}" if k == "props" else ""
                worst[k] = worse(worst[k], found[k], f"{where}: {name}{on}")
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

import copy
import json
from dataclasses import dataclass, field, replace
from functools import cache, partial
from itertools import chain
from pathlib import Path

import numpy as np

from . import (
    anchors,
    balance,
    bodies,
    check_run,
    examples,
    kept,
    limits,
    lite,
    masses,
    model,
    motionfile,
    parallel,
    placing,
    pose,
    props,
    refit,
    trace,
)
from .paths import BODIES, BODY, BUILD

HAND = 0.03
ROUNDS = 3
STEPS = 4
JUMP = 0.02
EVERY_FRAME = (
    "range of motion",
    "anchors and props",
    "anchors and props, lite",
    "grip on a bar",
    "stance",
    "stance, lite",
    "balance",
)
SOME_FRAMES = ("limbs out of the trunk",)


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


def _past(figure, clip):
    past = figure.rules.excess_of(clip["rotations"])
    return np.where(np.isfinite(past), past, -np.inf)


def _pressed(her, name, clip, his):
    keys, past, out = her.motion.clips[name]["keys"], _past(her, clip), {}
    if (past <= her.between).all():
        return out
    past -= np.maximum(her.between, his().max(axis=0))
    at = refit.reached(keys, len(past))
    for before, (_, key, *_), after in zip([at[0], *at], keys, [*at[1:], at[-1]]):
        if (far := past[before : after + 1].max(axis=0)).max() > 0:
            out[key] = np.maximum(out.get(key, -np.inf), far)
    return out


def _tipping(her, name, clip, his):
    inside, way = her.borne(clip)
    if (inside >= 0.9 * refit.STEADY).all():
        return {}
    lack, out = np.minimum(refit.STEADY, his().min()) - inside, {}
    at = refit.reached(her.motion.clips[name]["keys"], len(lack))
    for pair in zip(at, at[1:]):
        worst = pair[0] + int(np.argmax(lack[pair[0] : pair[1] + 1]))
        if lack[worst] > 0:
            world = pose.world_matrices(her.sk, clip["rotations"][worst], clip["root_translation"][worst])
            falls = her.mass.centre(world)[1] / -masses.GRAVITY[1]
            moves = np.isin(at, pair)
            if clip["loop"]:
                moves[[0, -1]] = moves[0] or moves[-1]
            moved = np.interp(range(len(lack)), at, moves)
            gain = max(1.0, (moved - falls * balance._rate(moved, clip["loop"]))[worst])
            for f in pair:
                out[name, f] = max(out.get((name, f), way[:0]), lack[worst] * way[worst] / gain, key=np.linalg.norm)
    return out


def _held_back(her, name, far):
    own = her.rules.excess_of(her.motion.local(name)[0][None])[0]
    return np.where(far > 0, far - np.where(np.isfinite(own), own, np.inf), -np.inf)


def _as_played(sk, touch, hers):
    key, out = touch.key, []
    grips = refit.grips(sk, key.reach, key.held)
    turned = (key.q, key.shown[0], hers["rotations"][touch.played[1]]) if grips else ()
    turned = [pose.world_matrices(sk, q, np.zeros(3))[:, :3, :3] for q in turned]
    for hand, way in grips.items():
        posed, shown, wanted = (turns[hand] for turns in turned)
        turn = wanted @ shown.T @ posed
        out += [(hand, turn.T @ along, along) for along in (turn.T[:2] if way is None else [way])]
    return out


def _problems(her, poses, played):
    placed, out, clips = {}, [], []
    try:
        for name in poses:
            placed[name] = placing.place_pose(her.m, her.motion, name)
        for clip in played:
            if isinstance(clip, ValueError):
                raise clip
            far, frame, joint = _jump(her.sk, clip)
            if far > JUMP:
                out.append(f"steps: {clip['name']} frame {frame}: {joint} jumps by {far * 1000:.0f} mm")
            clips.append(clip)
    except ValueError as problem:
        return [f"placement: {problem}"]
    thinned = [_thinned(clip, her.motion.clips[clip["name"]]) for clip in clips]
    for checks, shown in ((EVERY_FRAME, clips), (SOME_FRAMES, thinned)):
        results, _ = check_run.run(check_run.Placed(her.m, her.light, her.motion, placed, shown), checks, _quiet)
        out += [f"{r['name']}: {r['detail'].split('; ')[0]}" for r in results if not r["ok"]]
    return out


def _fails(her, poses, played):
    if not _problems(her, poses, played.values()):
        return {}
    units = [(("pose", name), ([name], [])) for name in poses]
    units += [(("clip", name), ([], [clip])) for name, clip in played.items()]
    found = parallel.tmap(lambda unit: _problems(her, *unit[1]), units)
    return {unit: problems for (unit, _), problems in zip(units, found) if problems}


def _quiet(*_):
    pass


@trace.once
def _figure(body):
    m = model.build(_quiet, body)
    return refit.Figure(m, lite.build(_quiet, body), None), pose.Body(m), anchors.load(m.skeleton)


def _playing(body, own, before):
    figure, solid, places = _figure(body)
    parts = [motionfile.examples(body), own] if before else [own]
    return figure.playing(pose.Motion(figure.sk, parts, solid, places))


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


@dataclass
class _Try:
    her: refit.Figure
    changes: dict
    played: dict
    clips: dict = field(default_factory=dict)
    fails: dict = field(default_factory=dict)

    def judged(self, names, clips):
        self.fails = _fails(self.her, names, {name: self.played[name] for name in clips})
        return self

    def reaching(self, written):
        out, found = {}, dict(self.fails)
        for name in [name for kind, name in self.fails if kind == "clip"]:
            if spec := _reaching(written, name):
                her = self.her.playing(self.her.motion.replaced(clips={name: spec}))
                left = _problems(her, [], [her.played(name)])
                if len(left) < len(found["clip", name]):
                    out[name], found["clip", name] = spec, left
        return replace(self, clips=out, fails={unit: left for unit, left in found.items() if left})

    def many(self):
        return sum(map(len, self.fails.values()))


class _Fits:
    def __init__(self, him, her, poses, clips, *, align=False):
        self.align = align
        self.him, self.written, self.her = him, her, her
        self.his = cache(him.played)
        self.his_past = lambda name: _past(him, self.his(name))
        self.his_support = lambda name: him.borne(self.his(name))[0]
        self.size, flat = bodies.load(BODY)["stature"], her.motion.poses
        self.poses = {name: flat[name] for name in poses}
        keyed = {key[1] for clip in her.motion.clips.values() for key in clip["keys"]}
        units = [([], [name]) for name in clips] + [([name], []) for name in poses]
        self.alike = _alike({name: spec for name, spec in self.poses.items() if not set(spec) <= {"public"}})
        self.own = {name: k for k, names in enumerate(self.alike) for name in names}
        self.seen, self.back, self.changes = [[] for _ in self.alike], [-np.inf] * len(self.alike), {}
        for touch in chain.from_iterable(parallel.tmap(lambda unit: refit.touches(him, *unit, keyed), units)):
            if touch.pose in self.own:
                self.seen[self.own[touch.pose]].append(touch)
        self.played, self.first, open_, stale = {}, None, range(len(self.alike)), clips
        for left in reversed(range(ROUNDS)):
            self._fit(open_)
            self.played.update(zip(stale, parallel.tmap(self.her.played, stale)))
            if not left or not (open_ := self._press(stale)):
                break
            self.first = self.first or self.now()
            stale = [name for name in clips if any(self.own.get(k[1]) in open_ for k in her.motion.clips[name]["keys"])]

    def now(self):
        return _Try(self.her, dict(self.changes), dict(self.played))

    def _fit(self, those):
        def fitted(k):
            given = self.seen[k], self.alike[k], self.size, self.him.sk.offsets[0], self.back[k]
            return refit.Fit(self.written, *given).solve(align=self.align)

        for k, (angles, change) in zip(those, parallel.tmap(fitted, those)):
            for name in self.alike[k]:
                spec, self.changes[name] = self.poses[name], change
                kept = {key: spec[key] for key in motionfile.NOT_ANGLES if key in spec and key != "hang"}
                self.poses[name] = kept | angles
        self.her = self.her.playing(self.her.motion.replaced(self.poses))

    def _press(self, names):
        played = {name: c for name, c in self.played.items() if not isinstance(c, ValueError)}
        pressed, tipping = set(), {}
        for name in (name for name in names if name in played):
            for key, far in _pressed(self.her, name, played[name], partial(self.his_past, name)).items():
                if (k := self.own.get(key)) is not None:
                    self.back[k] = np.maximum(self.back[k], _held_back(self.her, key, far))
                    pressed.add(k)
            tipping |= _tipping(self.her, name, played[name], partial(self.his_support, name))
        for k, touch in ((k, touch) for k, seen in enumerate(self.seen) for touch in seen):
            if touch.played in tipping:
                touch.over = touch.over - tipping[touch.played] / self.size
                pressed.add(k)
        for touch in chain.from_iterable(self.seen[k] for k in pressed):
            if touch.played and touch.played[0] in played:
                touch.kept = _as_played(self.her.sk, touch, played[touch.played[0]])
        return sorted(pressed)


def _arm_turns(original, motion, clip):
    if anchors.clip_reach(motion, clip):
        return {}
    rules = limits.Together(motion.skeleton)
    past = rules.excess_of(motion.sample(clip)[1]).max(axis=0)
    if not any(rule == "arm_turn" and d > limits.SLACK for (rule, _), d in zip(rules.terms, past)):
        return {}
    names = list(dict.fromkeys(key[1] for key in motion.clips[clip]["keys"]))
    before = limits.Together(original.skeleton)
    source = before.rows([original.angles(original.poses[n]) for n in names])
    target = rules.rows([motion.angles(motion.poses[n]) for n in names])
    changed = {n: {} for n in names}
    for joint in rules.arms:
        key = f"{joint}.turn"
        shift = source[:, before.column[key]] - target[:, rules.column[key]]
        for n, delta in zip(names, (shift + 180) % 360 - 180):
            if any(joint in original.skeleton.joints(group) for group in original.poses[n].get("hang", ())):
                continue
            arm = motion.angles(motion.poses[n]).get(joint, {})
            changed[n][joint] = round(arm.get("rotation", 0.0) + float(delta), 3)
    return changed


def _resting(written, todo):
    motion = written.motion

    def alone(hold):
        if not hold or len(hold) != 1:
            return False
        ((name, entry),) = hold.items()
        anchor = motion.anchors[name]
        return entry.get("prop") == props.FLOOR and anchor.joint is None and not anchor.whole(motion.skeleton)

    def test(group):
        names, clips, _ = group
        if not all(alone(anchors.pose_hold(motion, n)[1]) for n in names):
            return None
        if not all(alone(h["hold"]) for c in clips for h in anchors.clip_holds(motion, c)[1]):
            return None
        trial = _Try(written, {}, {name: written.played(name) for name in clips}).judged(names, clips)
        return None if trial.fails else trial

    return parallel.tmap(test, todo)


def _work(data, flat, before, todo):
    him, written = _playing(BODIES[0], data, before), _playing(BODY, flat, before)
    resting = _resting(written, todo)
    fit = [group for group, kept in zip(todo, resting) if kept is None]
    if fit:
        fits = _Fits(him, written, *([name for group in fit for name in group[own]] for own in (0, 1)))

    def tries(names, clips):
        eased = fits.now().judged(names, clips)
        contacts = [touch for name in names if name in fits.own for touch in fits.seen[fits.own[name]]]
        if any(t.joined or (eased.fails and (t.soles or t.floor)) for t in contacts):
            closer = _Fits(him, written, names, clips, align=True)
            yield (precise := closer.now().judged(names, clips))
            yield precise.reaching(written.motion)
        yield eased
        yield eased.reaching(written.motion)
        changed = {}
        for clip in clips:
            if ("clip", clip) not in eased.fails:
                continue
            for name, arms in _arm_turns(him.motion, eased.her.motion, clip).items():
                turned = changed.setdefault(name, copy.deepcopy(eased.her.motion.poses[name]))
                for arm, rotation in arms.items():
                    turned.setdefault(arm, {})["rotation"] = rotation
        if changed:
            her = eased.her.playing(eased.her.motion.replaced(changed))
            yield _Try(her, eased.changes, {name: her.played(name) for name in clips}).judged(names, clips)
        if fits.first and any(fits.first.her.motion.poses[name] != fits.poses[name] for name in names):
            yield fits.first.judged(names, clips)
        yield _Try(written, {}, {name: written.played(name) for name in clips}).judged(names, clips)

    def settled(item):
        (names, clips, _), kept = item
        best = first = None
        for one in (kept,) if kept else tries(names, clips):
            first = first or one
            best = one if best is None or one.many() < best.many() else best
            if not best.fails:
                break
        said = [f"{kind} {name}: {problem}" for (kind, name), found in first.fails.items() for problem in found]
        return {
            "poses": {name: best.her.motion.poses[name] for name in names},
            "clips": best.clips,
            "changes": {name: best.changes[name] for name in names if name in best.changes},
            "fails": [[kind, name, found] for (kind, name), found in best.fails.items()],
            "as_written": f"as written: {', '.join(names)} (fitted, {'; '.join(said)})"
            if best.her is written and kept is None
            else None,
        }

    return parallel.tmap(settled, list(zip(todo, resting)))


def _written(data, before):
    skeleton = _figure(BODY)[0].sk
    every = {**(motionfile.load(motionfile.examples(BODIES[0]))["poses"] if before else {}), **data["poses"]}
    flat = {name: motionfile.based(every, name) for name in data["poses"]}
    flat = {**sized({**data, "poses": flat}, bodies.load(BODY)["stature"]), "body": skeleton.body}
    return {**flat, "anchors": anchors.carried(skeleton, data["anchors"])}


def _pieces(data, flat):
    groups = _groups(flat)
    grouped = {clip for _, played in groups for clip in played}
    alone = [([], [clip]) for clip in flat["clips"] if clip not in grouped]
    return [_group(names, played, data, flat) for names, played in [*groups, *alone]]


def carried(data, before=True, log=print):
    size, flat = bodies.load(BODY)["stature"], _written(data, before)
    items = _pieces(data, flat)
    poses, changes, clips, fails = {}, {}, {}, {}
    store = "carry-groups" if before else "carry-examples"
    for found in kept.each(store, partial(_work, data, flat, before), items, size, before):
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
        reused = len(items) - kept.ran(store)
        log(
            f"{len(poses)} poses and {len(data['clips'])} clips on the {BODY} body; the most an angle changes "
            f"is {middle:.1f} degrees in the middle pose, {abs(degrees):.1f} in {most} ({joint}.{rotation})"
            + (f" ({reused} of {len(items)} groups kept)" if reused else "")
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

"""Checks on the figure on its equipment and the floor, read from dist/: anchors and props, and the stance."""

import pickle
import threading

import numpy as np

from .. import anchors, balance, parallel, pose, props
from ..paths import DIST
from .files import FILES, _metadata, glb_clips

# metres, for the figure on its equipment and the floor: an anchor may be this far off its target (`miss`) and
# the tissue round it this far from the prop it is held on (`gap`); the body may sink this deep into a prop
# or the floor (`sunk`), deeper where it is held, because soft tissue gives way (`pressed`); a looping clip
# ends this near to where it began (`loop`); the strap of a held ring, drawn from its top to the ring, is this much
# longer or shorter than it is (`strap`: the miss an anchor may have, DESIGN §40)
HOLD_LIMITS = {"miss": 0.005, "gap": 0.005, "sunk": 0.008, "pressed": 0.015, "loop": 0.001, "strap": 0.005}
# the stance (DESIGN §17), metres and degrees. A foot is held flat on the floor where its heel and ball are held, each
# on the floor or by a pin that lies within `off` of it. Then heel and ball stay within `off` of the floor (the heel by
# its underside, as it rests) and within `slide` of where they were when the foot was first held so, the sole is
# turned at most `roll` off level about its length, and, where the feet bear weight (`Feet.bears`: not where the
# body rests on the other places held on the floor, seated leaning back on the hands), the knee lies at most `inside`
# from the line through heel and ball towards the body's middle and `outside` away from it. A foot that stands on the
# floor unheld (its lowest point within TOUCH) keeps heel and ball within `slide` of where they came down. `off` and
# `slide` are the 5 mm an anchor may miss its target; `roll` lifts an edge of a sole 9 cm wide by as much; the knees
# of a squat to thighs level on feet 30 degrees out lie 80 mm inside the feet's lines, of the examples' 70 mm, where
# the knees fallen together lay 179 mm; `outside`, half a foot's width, puts the knee beyond the foot's outer edge
STANCE_LIMITS = {"off": 0.005, "slide": 0.005, "roll": 3.0, "inside": 0.10, "outside": 0.05}
TOUCH = 0.01


class Surface:
    """Every vertex of a model, for the figure against its equipment and the floor.

    A sample of every third vertex saw 3 mm of a muscle that stood 9 mm into a wall. All vertices are posed
    as one sparse product per frame: their weighted rest positions times the stacked skin matrices.
    """

    def __init__(self, m):
        from scipy import sparse

        layers = list(m.layers.values())
        self.joints = np.concatenate([la.joints for la in layers])
        self.weights = np.concatenate([la.weights for la in layers]).astype(np.float64)
        n, k = self.joints.shape
        homogeneous = np.concatenate([np.concatenate([la.V for la in layers]), np.ones((n, 1))], axis=1)
        columns = self.joints[:, :, None].astype(np.int64) * 4 + np.arange(4)
        values = self.weights[:, :, None] * homogeneous[:, None, :]
        shape = (n, 4 * len(m.skeleton.names))
        self.blend = sparse.csr_matrix((values.ravel(), columns.ravel(), np.arange(n + 1) * 4 * k), shape=shape)
        starts = np.cumsum([0] + [len(la.V) for la in layers[:-1]])
        self.faces = np.concatenate([la.F.astype(np.int64) + s for la, s in zip(layers, starts)])
        self._bound = {}
        self._lock = threading.Lock()

    def bound(self, joints):
        """Which vertices follow the joints (a tuple) with more than half their weight: an anchor's region, worked
        out once for every frame that holds it."""
        with self._lock:
            found = self._bound.get(joints)
        if found is None:
            found = (self.weights * np.isin(self.joints, joints)).sum(axis=1) > 0.5
            with self._lock:
                self._bound[joints] = found
        return found

    def posed(self, matrices):
        """Positions (n, 3) for skin matrices (J, 4, 4)."""
        return self.blend @ matrices[:, :3, :].transpose(0, 2, 1).reshape(-1, 3)


def against_props(m, body, q, root, setup, held, closed=None):
    """One placed frame against its equipment and the floor.

    body: a Surface; setup: {id: Prop}; held: [(Anchor, Target, id of the prop it is held on, `floor`, or None
    for a pin)]; closed: the Surface of a closed model (the lighter one, which stands for the body's solid of both),
    to find the props' solid inside the body as well (`through`), or None for the body's points alone. Returns the
    worst of each measure of HOLD_LIMITS as {measure: (metres, what)} (`strap` where a ring is held), and the anchors
    that are held beyond the end of their prop. A ring and its strap are where the hand that holds it puts them, else
    hanging (anchors.rings).
    """
    sk = m.skeleton
    world = pose.world_matrices(sk, q, root)
    matrices = pose.skin_matrices(sk, world)
    P = body.posed(matrices)
    worst = dict.fromkeys(("miss", "gap", "sunk", "pressed"), (0.0, ""))
    beyond, soft, soft_closed = [], {}, {}  # per prop, the surface points of what is held on it (of `closed` too)
    shapes = {**setup, **anchors.rings(setup, held, world)}

    def note(measure, metres, what):
        if metres > worst.get(measure, (-1.0,))[0]:
            worst[measure] = (float(metres), what)

    def depth(on):
        return -P[:, 1] if on == props.FLOOR else -shapes[on].distance(P)

    for anchor, target, on in held:
        at = anchor.at(sk, m.layers, world, target)
        note("miss", target.miss(at), f"{anchor.name} off {on or 'its pin'}")
        if on is None:
            continue
        if target.tilt is not None:
            off = shapes[on].length - setup[on].strap
            would = "stretch" if off > 0 else "push (a strap sags)"
            note("strap", abs(off), f"{on}'s strap {'longer' if off > 0 else 'shorter'} than it is: it would {would}")
        region = body.bound(anchor.region)
        soft[on] = soft.get(on, False) | region
        if closed is not None:
            soft_closed[on] = soft_closed.get(on, False) | closed.bound(anchor.region)
        if on != props.FLOOR and not setup[on].carries(target, at):
            beyond.append(f"{anchor.name} beyond the end of {on}")
        if anchor.joint is not None and region.any():  # a region by itself rests on its plane: that is its miss
            note("gap", -depth(on)[region].max(), f"{anchor.name} from {on}")
    for on in (props.FLOOR, *setup):
        held_here = soft.get(on, np.zeros(len(P), bool))
        if not held_here.all():
            note("sunk", depth(on)[~held_here].max(), f"into {on}")
        if held_here.any():
            note("pressed", depth(on)[held_here].max(), f"into {on} where it holds")
    if closed is not None:  # the prop's solid inside the body, which a prop thinner than the gaps hides
        box = P.min(axis=0), P.max(axis=0)
        near = {on: shape.cores() for on, shape in shapes.items()}  # props within 5 cm of the shown surface
        near = {on: c for on, c in near.items() if any(meets(p.min(axis=0), p.max(axis=0), box, 0.05) for p, _ in c)}
        solid = Solid(P if closed is body else closed.posed(matrices), closed.faces) if near else None
        for on, cores in near.items():
            held_here = soft_closed.get(on, np.zeros(len(solid.V), bool))
            for metres, v in through(solid, cores):
                part = sk.names[closed.joints[v, np.argmax(closed.weights[v])]]
                if held_here[v]:
                    note("pressed", metres, f"{on} into {part} where it holds")
                else:
                    note("sunk", metres, f"{on} into {part}")
    return worst, beyond


def against_body(m, layers, world, touches):
    """Places held on the same body in one posed frame: {measure: (metres, what)} for "miss" (a held point from the
    surface its target rests with, or from the target's point) and "pressed" (how far the held part's tissue lies
    under the target's surface, along the target's facing), and the touches whose places face away from each other.

    layers: of the model judged; world: pose.world_matrices; touches: [(Anchor, Anchor it is held on)].
    """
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


def written(m, variant="full"):
    """What `check_anchors` judges, read from dist/: (anchors by name, setups by name, poses, clips) of the metadata
    and the GLB of `variant`. The clips' rotations are those of the written animations."""
    meta = _metadata()
    sk = m.skeleton
    index = {name: j for j, name in enumerate(sk.names)}
    poses = []
    for name, entry in meta["poses"].items():
        q = np.tile(pose.IDENTITY, (len(sk.names), 1))
        for joint, rotation in entry["rotations"].items():
            q[index[joint]] = rotation
        poses.append((f"pose {name}", q, np.array(entry["rootTranslation"]), entry.get("setup"), entry.get("hold")))
    baked = glb_clips(DIST / FILES[variant]["glb"])
    clips = [(c["name"], *baked[c["name"]], c.get("holds", ()), c.get("setup"), c["loop"]) for c in meta["clips"]]
    return anchors.listed(sk, meta["anchors"]), props.load(meta["setups"]), poses, clips


def _props_key(m, shown, closed, q, root, setup, held):
    return ("props", id(m), id(shown), id(closed), q.tobytes(), np.asarray(root).tobytes(), pickle.dumps((setup, held)))


def once_against_props(memo, m, body, shown, q, root, setup, held, closed, enclosing):
    """`against_props` of a frame, once for everyone who asks with the same models (`m`, `shown` and `closed`, by
    identity), rotations, root, props and holds: `memo`, the dict a verification shares among its checks and the
    record of the examples (checks.body.once), keeps it. Without a memo nothing is kept."""
    if memo is None:
        return against_props(m, body, q, root, setup, held, enclosing)
    key = _props_key(m, shown, closed, q, root, setup, held)
    if key not in memo:
        memo[key] = against_props(m, body, q, root, setup, held, enclosing)
    return memo[key]


def check_anchors(m, named, setups, poses, clips, shown=None, closed=None, memo=None, body=None, enclosing=None):
    """Held anchors stay on their targets, and the body stays out of the equipment and the floor.

    named: {name: Anchor}, those of `m`, the full model, which places the figure; setups: {name: {id: Prop}};
    poses: [(where, q, root, setup name, hold)], holds in the metadata's form; clips: [(name, rotations, root, holds,
    setup name, loops)] with the clip's `holds`. The surface against props and floor is that of `shown` (default
    `m`); `closed`, the lighter model, gives the body's closed surface, inside which the props' solid is sought as
    well (`through`). `written` reads all of it from dist/. `memo`: see `once_against_props`.
    """
    sk = m.skeleton
    shown_m = shown or m
    body = Surface(shown_m) if body is None else body
    if enclosing is None and closed is not None:
        enclosing = body if closed is shown_m else Surface(closed)
    worst = dict.fromkeys(HOLD_LIMITS, (0.0, ""))
    beyond, frames, with_holds = [], 0, 0

    tasks = []
    for where, q, root, setup, hold in poses:
        hold = {a: h for a, h in (hold or {}).items() if h["kind"] != anchors.PIN}
        targets = anchors.held(hold, named)
        held = [(anchor, target, hold[anchor.name]["prop"]) for anchor, target in targets.items()]
        tasks.append((where, q, root, setup, held, anchors.touches(hold, named)))
    for name, rotations, root, holds, setup, _loops in clips:
        held = anchors.held_frames(sk, m.layers, rotations, root, holds, named, setups.get(setup, {}))
        touching = anchors.touch_frames(holds, named, len(rotations))
        for f in range(len(rotations)):
            tasks.append((f"{name} frame {f}", rotations[f], root[f], setup, held[f], touching[f]))

    # Parallelize unique against_props frames (NumPy/SciPy release GIL) while keeping reduction order deterministic
    unique = {}
    task_keys = []
    for _where, q, root, setup, held, _touches in tasks:
        props_ = setups.get(setup, {})
        key = _props_key(m, shown_m, closed, q, root, props_, held)
        task_keys.append(key)
        if (memo is None or key not in memo) and key not in unique:
            unique[key] = (q, root, props_, held)
    local_cache = {}
    if unique:
        keys = list(unique)
        vals = parallel.tmap(
            lambda item: against_props(m, body, item[0], item[1], item[2], item[3], enclosing), list(unique.values())
        )
        local_cache = dict(zip(keys, vals))
        if memo is not None:
            memo.update(local_cache)

    def posed(q, root):
        return body.posed(pose.skin_matrices(sk, pose.world_matrices(sk, q, root)))

    for (where, q, root, _setup, held, touches), key in zip(tasks, task_keys):
        found, off = memo[key] if memo is not None else local_cache[key]
        if touches:
            on_body, away = against_body(m, shown_m.layers, pose.world_matrices(sk, q, root), touches)
            found = {k: max(v, on_body.get(k, (0.0, "")), key=lambda e: e[0]) for k, v in found.items()}
            off = [*off, *away]
        for measure, (metres, what) in found.items():
            if metres > worst[measure][0]:
                worst[measure] = (metres, f"{where}: {what}")
        beyond.extend(f"{where}: {what}" for what in off)
        frames += 1
        with_holds += bool(held or touches)
    for name, rotations, root, _holds, _setup, loops in clips:
        # where the body is, not only the root: holds may turn the root as well
        apart = float(np.linalg.norm(posed(rotations[-1], root[-1]) - posed(rotations[0], root[0]), axis=1).max())
        apart = apart if loops else 0.0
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
    """Both feet of a posed figure against the floor: heel and ball, the sole's roll, the knee beside the foot's line,
    the heel's underside and the lowest point of the foot; and whether feet held flat bear weight.

    The points come from the anchors (`heel_r`, `ball_r` and the left twins); the heel's underside and the foot's
    surface from the model `shown`, every vertex of the part.
    """

    SIDES = ("_r", "_l")

    def __init__(self, m, named, shown=None):
        sk = m.skeleton
        self.sk = sk
        self.pelvis = sk.index("pelvis")
        self.sides = {}
        for side in self.SIDES:
            heel, ball = named["heel" + side], named["ball" + side]
            foot = [sk.index(f"foot{side}"), sk.index(f"toes{side}")]
            point = sk.positions[heel.joint] + np.asarray(heel.offset)
            under, sole = [], []
            for layer in (shown or m).layers.values():
                for picks, own in ((under, anchors.bound_to(layer, heel.region) &
                                    (np.linalg.norm(layer.V - point, axis=1) < heel.within)),
                                   (sole, anchors.bound_to(layer, foot))):  # fmt: skip
                    picks.append((layer.V[own].astype(np.float64), layer.joints[own], layer.weights[own]))
            self.sides[side] = {
                "heel": heel, "ball": ball, "shin": sk.index(f"shin{side}"), "foot": foot[0],
                "across": pose.across(sk, heel, ball),
                "under": [np.concatenate(p) for p in zip(*under)], "sole": [np.concatenate(p) for p in zip(*sole)],
            }  # fmt: skip
        self.named, self.mass = named, balance.Mass(sk)
        layers = list((shown or m).layers.values())
        self.surface = [np.concatenate([la.V for la in layers]).astype(np.float64),
                        np.concatenate([la.joints for la in layers]),
                        np.concatenate([la.weights for la in layers]).astype(np.float64)]  # fmt: skip
        self.resting = {}  # (other places held, flat feet): the vertices those places rest on, without the feet

    def bears(self, q, root, entries, sides):
        """Whether the feet of `sides`, held flat on the floor, bear weight: unless the figure rests on the floor alone
        and its centre of mass lies balance.MARGIN inside the support of the other places held there, the points of
        their regions within TOUCH of the floor. entries: {anchor name: (Target, prop id or None for a pin)}."""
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
            self.resting[key] = on & ((W * np.isin(J, feet)).sum(axis=1) <= 0.5)
        own = self.resting[key]
        world = pose.world_matrices(self.sk, q, root)
        P = pose.skin(V[own], J[own], W[own], pose.skin_matrices(self.sk, world))
        support = balance.hull(P[P[:, 1] < TOUCH][:, [0, 2]])
        return balance.inside(support, self.mass.centre(world)[[0, 2]]) < balance.MARGIN

    def measure(self, q, root, side):
        """{heel, ball: points (3,); low: heights of the heel's underside and of the ball; roll: degrees the sole
        is turned off level about its length; knee: metres the knee lies from the foot's line towards the body's
        middle (negative: away from it); touch: height of the lowest point of the foot}"""
        s, sk = self.sides[side], self.sk
        world = pose.world_matrices(sk, q, root)
        matrices = pose.skin_matrices(sk, world)
        heel, ball = (
            world[a.joint, :3, :3] @ np.asarray(a.offset) + world[a.joint, :3, 3] for a in (s["heel"], s["ball"])
        )
        across = world[s["foot"], :3, :3] @ s["across"]
        along = (ball - heel) * [1.0, 0.0, 1.0]
        normal = np.cross([0.0, 1.0, 0.0], along / np.linalg.norm(along))
        inward = world[self.pelvis, :3, 0] * (1.0 if side == "_r" else -1.0)  # the pelvis's x points to the body's left
        normal *= 1.0 if normal @ inward >= 0 else -1.0
        return {
            "heel": heel,
            "ball": ball,
            "low": (pose.skin(*s["under"], matrices)[:, 1].min(), ball[1]),
            "roll": float(np.degrees(np.arcsin(min(1.0, abs(across[1]))))),
            "knee": float((world[s["shin"], :3, 3] - heel) @ normal),
            "touch": float(pose.skin(*s["sole"], matrices)[:, 1].min()),
        }


def flat_on_floor(entries, side):
    """Whether the heel and ball of a side are held flat on the floor: each on the floor, or by a pin that lies within
    STANCE_LIMITS["off"] of it. entries: {anchor name: (Target, prop id or None for a pin)}."""
    for part in ("heel", "ball"):
        target, prop = entries.get(part + side, (None, None))
        if target is None:
            return False
        on_floor = target.kind == "plane" and prop == props.FLOOR
        pinned = prop is None and target.kind == "point" and abs(target.point[1]) <= STANCE_LIMITS["off"]
        if not (on_floor or pinned):
            return False
    return True


def stance(m, named, poses, clips, shown=None, not_bearing=None, feet=None, per_example=None):
    """The worst of each measure of STANCE_LIMITS as {measure: (value, where)}, and how many feet it judged.

    poses: [(where, q, root, hold)], holds in the metadata's form; clips: [(name, rotations, root, holds)] with the
    clip's `holds`. The anchors are those of `m`, which places the figure; the surface is that of `shown`. The knee is
    judged where the feet bear weight (`Feet.bears`); `not_bearing`, a list, takes where each foot is that does not.
    `per_example`, when given (a dict), is filled with {example: (worst, judged)} per pose and clip.
    """
    feet = Feet(m, named, shown) if feet is None else feet
    worst = dict.fromkeys(STANCE_LIMITS, (0.0, ""))
    judged = 0

    def note(target, measure, value, where):
        if value > target[measure][0]:
            target[measure] = (float(value), where)

    def slide(got, start):
        return max(np.linalg.norm((got[p] - start[p]) * [1.0, 0.0, 1.0]) for p in ("heel", "ball"))

    def judge(ex_worst, where, got, start=None, bears=True):
        nonlocal judged
        judged += 1
        for bucket in (worst, ex_worst):
            note(bucket, "off", max(abs(v) for v in got["low"]), where)
            note(bucket, "roll", got["roll"], where)
            if bears:
                note(bucket, "inside", got["knee"], where)
                note(bucket, "outside", -got["knee"], where)
            if start is not None:
                note(bucket, "slide", slide(got, start), where)
        if not bears and not_bearing is not None:
            not_bearing.append(where)

    for where, q, root, hold in poses:
        ex_worst, ex_before = dict.fromkeys(STANCE_LIMITS, (0.0, "")), judged
        targets = anchors.held({a: h for a, h in (hold or {}).items() if h["kind"] != anchors.PIN}, named)
        entries = {a.name: (t, hold[a.name].get("prop")) for a, t in targets.items()}
        sides = [side for side in Feet.SIDES if flat_on_floor(entries, side)]
        bears = bool(sides) and feet.bears(q, root, entries, sides)
        for side in sides:
            judge(ex_worst, f"{where}, {side[1:]} foot", feet.measure(q, root, side), bears=bears)
        if per_example is not None:
            per_example[where] = (ex_worst, judged - ex_before)
    for name, rotations, root, holds in clips:
        ex_worst, ex_before = dict.fromkeys(STANCE_LIMITS, (0.0, "")), judged
        frames = anchors.held_frames(m.skeleton, m.layers, rotations, root, holds, named)
        air = anchors.flying(holds, len(rotations))
        bearing = {}  # frame: whether its feet held flat bear weight
        for side in Feet.SIDES:
            start = free = None  # where the foot was when it was first held flat, or came down unheld
            for f in range(len(rotations)):
                if air[f]:  # in a clip's flight no foot stands, near the floor or not
                    start = free = None
                    continue
                entries = {a.name: (t, prop) for a, t, prop in frames[f]}
                got = feet.measure(rotations[f], root[f], side)
                where = f"{name} frame {f}, {side[1:]} foot"
                if flat_on_floor(entries, side):
                    if f not in bearing:
                        flat = [s for s in Feet.SIDES if flat_on_floor(entries, s)]
                        bearing[f] = feet.bears(rotations[f], root[f], entries, flat)
                    start, free = start or got, None
                    judge(ex_worst, where, got, start, bearing[f])
                    continue
                start = None
                foot_held = any(a.endswith(side) and a.startswith(("heel", "ball", "toes")) for a in entries)
                if foot_held or got["touch"] > TOUCH:
                    free = None
                    continue
                free = free or got
                s_val = slide(got, free)
                note(worst, "slide", s_val, where)
                note(ex_worst, "slide", s_val, where)
        if per_example is not None:
            per_example[f"clip {name}"] = (ex_worst, judged - ex_before)
    return worst, judged


def stance_detail(worst, judged, not_bearing=()):
    """(ok, detail) of `stance`'s result."""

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


def check_stance(m, variant="full", shown=None, written_data=None, feet=None, per_example=None):
    """Feet held flat on the floor stay flat and in place, the knees over them; feet standing unheld do not slide.

    Judged from what was written to dist/, as `check_anchors` reads it: the anchors are those of `m`, the full model;
    the surface (the heel's underside, what touches the floor) that of `shown`, whose GLB of `variant` gives the clips.
    """
    if written_data is not None:
        named, _, raw_poses, raw_clips = written_data
        poses = [(w, q, r, h) for w, q, r, _, h in raw_poses]
        clips = [(n, rot, r, h) for n, rot, r, h, _, _ in raw_clips]
    else:
        meta = _metadata()
        sk = m.skeleton
        named = anchors.listed(sk, meta["anchors"])
        index = {name: j for j, name in enumerate(sk.names)}
        poses = []
        for name, entry in meta["poses"].items():
            q = np.tile(pose.IDENTITY, (len(sk.names), 1))
            for joint, rotation in entry["rotations"].items():
                q[index[joint]] = rotation
            poses.append((f"pose {name}", q, np.array(entry["rootTranslation"]), entry.get("hold")))
        baked = glb_clips(DIST / FILES[variant]["glb"])
        clips = [(c["name"], *baked[c["name"]], c.get("holds", ())) for c in meta["clips"]]
    not_bearing = []
    return stance_detail(
        *stance(m, named, poses, clips, shown, not_bearing, feet=feet, per_example=per_example), not_bearing
    )


# a hand on a bar (DESIGN §30): the angle between the bar and the line of the hand that a bar lies along, per anchor a
# bar is held by (degrees), and how far a hold on the bar's line slides along it (metres). The worst of the examples:
# the palm 1.2 degrees and the slide 2.7 mm (the chin-up), the false grip and the heel of the palm 12.1 degrees (a
# muscle-up in tests/data); the limits lie 17.9 degrees and 2.3 mm above them: the knuckles stand 24 degrees off
# square to the forearm, so a straight wrist on a bar square to it is a hold the hand makes, and 5 mm along is the miss
# an anchor may have
GRIP_LIMITS = {"palm": 30.0, "false_grip": 30.0, "palm_heel": 30.0, "slide": 0.005}
GRIPS = {"palm": "knuckles", "false_grip": "wrist", "palm_heel": "wrist"}  # the line of the hand a bar lies along


def grip_name(anchor):
    """The name of an anchor a bar is held by (`palm` for `palm_r`) or None."""
    name = anchor.name[:-2] if anchor.name.endswith(("_r", "_l")) else anchor.name
    return name if name in GRIPS else None


def grip_axis(sk, anchor):
    """The line of the hand that a bar lies along when `anchor` holds it, a unit vector in the rest pose: along the
    knuckles, from the index finger's first joint to the little finger's (as in a fist), or across the wrist, the hand
    joint's own x axis (the crease the false grip lies in)."""
    return anchors.grip_line(sk, anchor)


def on_bars(sk, world, held, setup):
    """Where each hand that holds a bar is on it in one posed frame: {anchor name: (degrees between the bar and the line
    of the hand it lies along, metres of the anchor from the bar's middle along it, whether it is held on the bar's
    line)}.

    world: pose.world_matrices; held: [(Anchor, Target, id of the prop it is held on or None)]; setup: {id: Prop}. A
    bar is a cylinder; the anchors are those of GRIPS, on a hand joint. A ring's tube lies along the hand's line made
    square to the line to the strap's top (props.Prop.held), so on a ring the angle is how far the hand's line is off
    square to that line, and nothing slides (DESIGN §40).
    """
    out = {}
    for anchor, target, on in held:
        bar = setup.get(on)
        if bar is None or bar.kind not in ("cylinder", "ring") or grip_name(anchor) is None or anchor.joint is None:
            continue
        across = world[anchor.joint, :3, :3] @ grip_axis(sk, anchor)
        at = world[anchor.joint, :3, :3] @ np.asarray(anchor.offset, float) + world[anchor.joint, :3, 3]
        if bar.kind == "ring":
            to_top = (np.array(bar.at) - at) / np.linalg.norm(np.array(bar.at) - at)
            out[anchor.name] = (float(np.degrees(np.arcsin(min(1.0, abs(across @ to_top))))), 0.0, False)
            continue
        turn = float(np.degrees(np.arccos(min(1.0, abs(across @ bar.direction)))))
        out[anchor.name] = (turn, float((at - bar.at) @ bar.direction), target.kind == "line")
    return out


def grip(m, named, setups, poses, clips, per_example=None):
    """The worst of each measure of GRIP_LIMITS as {measure: (value, where)}, and how many holds on bars it judged.

    Arguments as check_anchors takes them. A slide is the range of an anchor's place along the bar over the frames of a
    clip that hold it on the bar's line without a break.
    """
    sk = m.skeleton
    worst = dict.fromkeys(GRIP_LIMITS, (0.0, ""))
    judged = 0

    def note(target, measure, value, where):
        if value > target[measure][0]:
            target[measure] = (float(value), where)

    for where, q, root, setup, hold in poses:
        ex_worst, ex_before = dict.fromkeys(GRIP_LIMITS, (0.0, "")), judged
        hold = {a: h for a, h in (hold or {}).items() if h["kind"] != anchors.PIN}
        held = [(a, t, hold[a.name]["prop"]) for a, t in anchors.held(hold, named).items()]
        for name, (turn, _, _) in on_bars(sk, pose.world_matrices(sk, q, root), held, setups.get(setup, {})).items():
            judged += 1
            note(worst, grip_name(named[name]), turn, f"{where}: {name}")
            note(ex_worst, grip_name(named[name]), turn, f"{where}: {name}")
        if per_example is not None:
            per_example[where] = (ex_worst, judged - ex_before)
    for name, rotations, root, holds, setup, _ in clips:
        ex_worst, ex_before = dict.fromkeys(GRIP_LIMITS, (0.0, "")), judged
        frames = anchors.held_frames(sk, m.layers, rotations, root, holds, named, setups.get(setup, {}))
        running = {}  # anchor: (lowest, highest) place along the bar since it was held
        for f in range(len(rotations)):
            seen = on_bars(sk, pose.world_matrices(sk, rotations[f], root[f]), frames[f], setups.get(setup, {}))
            for hand, (turn, along, on_line) in seen.items():
                judged += 1
                note(worst, grip_name(named[hand]), turn, f"{name} frame {f}: {hand}")
                note(ex_worst, grip_name(named[hand]), turn, f"{name} frame {f}: {hand}")
                if on_line:
                    low, high = running.get(hand, (along, along))
                    running[hand] = (min(low, along), max(high, along))
                    s_val = running[hand][1] - running[hand][0]
                    note(worst, "slide", s_val, f"{name} frame {f}: {hand}")
                    note(ex_worst, "slide", s_val, f"{name} frame {f}: {hand}")
            running = {hand: r for hand, r in running.items() if hand in seen and seen[hand][2]}
        if per_example is not None:
            per_example[f"clip {name}"] = (ex_worst, judged - ex_before)
    return worst, judged


def check_grip(m, named, setups, poses, clips, per_example=None):
    """A hand that holds a bar holds it as a fist does: the bar along the line of the hand, not sliding along it.

    Arguments as check_anchors takes them (`written` reads them from dist/). Anchors and props judges the held point,
    which a hold on the bar's line keeps on the bar for any turn of the hand and any slide along it.
    """
    worst, judged = grip(m, named, setups, poses, clips, per_example=per_example)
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


# a band (DESIGN §40): metres its straight line may lie inside the body (the lighter model's closed surface, which
# stands for both), a prop or the floor, as the body may sink into a prop (`sunk`), the last `END` at the body's end
# left out (it lies on the full model's skin; the lighter surface lies a few mm off there); it may be neither slack
# nor stretched past its `longest`, and is judged every `STEP` along it
BAND_LIMITS = {"sunk": 0.008}
BAND_END, BAND_STEP = 0.02, 0.005
NUDGE = np.array([1.234e-7, 2.345e-7, 3.456e-7])  # off the mirror plane, whose edges a line in it would cross twice


def crossings(P0, P1, V, F):
    """Parameters t in [0, 1] where the segment P0-P1 crosses the triangles (V, F) (Moller and Trumbore)."""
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


# metres between the points judged along a line of a prop's solid where it lies inside the body (DESIGN §42)
THROUGH_STEP = 0.002


class Solid:
    """A closed surface posed in one frame, to find the parts of lines that lie inside it: by the parity of the line's
    crossings with it, counted from a point whose own side a ray straight up from it gives."""

    def __init__(self, V, F):
        self.V, self.F = V, F
        self.box = V.min(axis=0), V.max(axis=0)
        self._bounds = self._tree = None

    def near(self, low, high, faces=None):
        """The faces (of `faces`, indices into F) whose bounding boxes meet the box low-high."""
        if self._bounds is None:
            a, b, c = (self.V[self.F[:, k]] for k in range(3))
            self._bounds = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
        faces = np.arange(len(self.F)) if faces is None else faces
        below, above = self._bounds[0][faces], self._bounds[1][faces]
        return faces[np.all(above >= low, axis=1) & np.all(below <= high, axis=1)]

    def inside(self, p, faces=None):
        """Whether the point p lies inside; `faces`: those a ray straight up from it may meet, if known."""
        if np.any(p < self.box[0]) or np.any(p > self.box[1]):
            return False
        top = p + [0.0, self.box[1][1] - p[1] + 1.0, 0.0]
        return len(crossings(p + NUDGE, top + NUDGE, self.V, self.F[self.near(p, top, faces)])) % 2 == 1

    def depth(self, X):
        """(metres to the surface, nearest vertex) of points X (k, 3)."""
        if self._tree is None:
            from scipy.spatial import cKDTree

            self._tree = cKDTree(self.V)
        reach, nearest = self._tree.query(X)
        F = self.F[self.near(X.min(axis=0) - reach.max(), X.max(axis=0) + reach.max())]
        A, B, C = (self.V[F[:, k]] for k in range(3))
        chunk = max(1, 100_000 // len(F))  # points at a time, to keep the arrays of point and triangle small
        metres = np.concatenate([_to_triangles(X[i : i + chunk], A, B, C).min(axis=1) for i in range(0, len(X), chunk)])
        return metres, nearest


def meets(low, high, box, margin=0.0):
    """Whether the box low-high comes within `margin` of `box` (low, high)."""
    return bool(np.all(high >= box[0] - margin) and np.all(low <= box[1] + margin))


def through(solid, cores, step=THROUGH_STEP):
    """Where the lines of a prop's solid (props.Prop.cores) lie inside the closed surface of `solid` (a Solid):
    [(metres, nearest vertex)] of points along them `step` apart, each the line's radius and the point's distance to
    the surface: how far the prop would have to move to leave the body there, its radius where a line just enters."""
    cores = [(points, radius) for points, radius in cores if meets(points.min(axis=0), points.max(axis=0), solid.box)]
    if not cores:
        return []
    low = np.min([points.min(axis=0) for points, _ in cores], axis=0) - 1e-6
    high = np.max([points.max(axis=0) for points, _ in cores], axis=0) + 1e-6
    column = solid.near(low, [high[0], solid.box[1][1] + 1.0, high[2]])  # what a ray up from the prop may meet
    found = []
    for points, radius in cores:
        inside = solid.inside(points[0], column)
        for a, b in zip(points, points[1:]):
            near = solid.F[solid.near(np.minimum(a, b) - 1e-6, np.maximum(a, b) + 1e-6, column)]
            t = crossings(a + NUDGE, b + NUDGE, solid.V, near)
            cuts = np.concatenate([[0.0], t, [1.0]])
            for k in range(len(t) + 1):
                if (k % 2 == 0) != inside:
                    continue
                n = max(2, int(np.ceil((cuts[k + 1] - cuts[k]) * np.linalg.norm(b - a) / step)) + 1)
                s = np.linspace(cuts[k], cuts[k + 1], n)
                metres, nearest = solid.depth(a + np.outer(s, b - a))
                deepest = int(np.argmax(metres))  # on a ridge of the distance, between two points: looked at closer
                closer = np.linspace(s[max(deepest - 1, 0)], s[min(deepest + 1, n - 1)], 21)
                more, also = solid.depth(a + np.outer(closer, b - a))
                found.extend(zip(radius + np.append(metres, more), np.append(nearest, also)))
            inside ^= len(t) % 2 == 1
    return found


def _to_segments(X, A, B):
    """(k, m) metres from points X (k, 3) to segments A-B (m, 3)."""
    d = B - A
    t = np.clip(np.einsum("kmi,mi->km", X[:, None] - A, d) / np.maximum(np.einsum("mi,mi->m", d, d), 1e-30), 0, 1)
    return np.linalg.norm(X[:, None] - (A + t[..., None] * d), axis=2)


def _to_triangles(X, A, B, C):
    """(k, m) metres from points X (k, 3) to triangles ABC (m, 3): to the plane where the point lies over the
    triangle, else to its nearest edge."""
    e1, e2 = B - A, C - A
    n = np.cross(e1, e2)
    nn = np.einsum("mi,mi->m", n, n)
    W = X[:, None] - A
    # barycentric coordinates of the point's projection onto the triangle's plane
    v = np.einsum("kmi,mi->km", np.cross(W, e2), n) / np.maximum(nn, 1e-30)
    w = np.einsum("kmi,mi->km", np.cross(e1, W), n) / np.maximum(nn, 1e-30)
    over = (v >= 0) & (w >= 0) & (v + w <= 1) & (nn > 1e-30)
    plane = np.abs(np.einsum("kmi,mi->km", W, n)) / np.sqrt(np.maximum(nn, 1e-30))
    edges = np.minimum(np.minimum(_to_segments(X, A, B), _to_segments(X, B, C)), _to_segments(X, C, A))
    return np.where(over, plane, edges)


def band_inside(band, V, F, tree):
    """(metres, metres from its fixed end) of the deepest point of a band inside the closed surface (V, F), whose
    vertices `tree` (a cKDTree) holds; its fixed end lies outside, the last BAND_END at the body's end is left out."""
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
    """One posed frame's bands: {band id: {"short": metres it is shorter than at rest, "over": metres beyond its
    longest, "body": metres into the body, "props": metres into a prop or the floor, "where": what for "props"}}."""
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
        near = np.linalg.norm(P - band.start, axis=1) > BAND_END  # leaving what it is tied to
        into = {props.FLOOR: float(np.max(-P[:, 1], initial=0.0))}
        for other, prop in setup.items():
            if prop.kind in ("box", "cylinder", "ring"):
                into[other] = float(np.max(-prop.distance(P[near]), initial=0.0))
        where = max(into, key=into.get)
        out[name] = {"short": band.band.length - band.length, "over": band.length - band.band.longest, "body": body,
                     "props": into[where], "where": where}  # fmt: skip
    return out


def once_against_bands(memo, m, light, q, root, setup_name, props_, named):
    if memo is None:
        return against_bands(m, light, q, root, props_, named)
    key = ("bands", id(m), id(light), q.tobytes(), np.asarray(root).tobytes(), setup_name)
    if key not in memo:
        memo[key] = against_bands(m, light, q, root, props_, named)
    return memo[key]


def check_bands(m, named, setups, poses, clips, light, memo=None):
    """A band is taut, no longer than its longest, and its straight line runs outside the body, the props and the floor.

    Arguments as check_anchors takes them; `light`, the lighter model, gives the body's closed surface.
    """
    worst = {key: (-np.inf, "") for key in ("short", "over", "body", "props")}
    judged = 0
    has_band = {s for s, props_ in setups.items() if any(p.kind == "band" for p in props_.values())}

    tasks = []
    for where, q, root, setup, _ in poses:
        if setup in has_band:
            tasks.append((where, q, root, setup))
    for name, rotations, root, _, setup, _ in clips:
        if setup in has_band:
            for f in range(len(rotations)):
                tasks.append((f"{name} frame {f}", rotations[f], root[f], setup))

    unique = {}
    task_keys = []
    for _where, q, root, setup in tasks:
        key = ("bands", id(m), id(light), q.tobytes(), np.asarray(root).tobytes(), setup)
        task_keys.append(key)
        if (memo is None or key not in memo) and key not in unique:
            unique[key] = (q, root, setups.get(setup, {}))
    local_cache = {}
    if unique:
        keys = list(unique)
        vals = parallel.tmap(
            lambda item: against_bands(m, light, item[0], item[1], item[2], named), list(unique.values())
        )
        local_cache = dict(zip(keys, vals))
        if memo is not None:
            memo.update(local_cache)

    for (where, _q, _root, _setup), key in zip(tasks, task_keys):
        res = memo[key] if memo is not None else local_cache[key]
        for name, found in res.items():
            judged += 1
            for k in worst:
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
        if worst[key][0] > BAND_LIMITS["sunk"]:
            text = worst[key][1] if key == "body" else worst[key][1].replace(" into ", f" {what} ")
            problems.append(f"{text}{' ' + what if key == 'body' else ''} by {worst[key][0] * 1000:.1f} mm (limit 8)")
    detail = (
        f"{judged} bands in poses and frames; at least {-worst['short'][0] * 1000:.0f} mm longer than at rest and "
        f"{-worst['over'][0] * 1000:.0f} mm short of their longest; into the body "
        f"{max(worst['body'][0], 0) * 1000:.1f} mm, into a prop or the floor {max(worst['props'][0], 0) * 1000:.1f} mm"
    )
    return not problems, "; ".join(problems + [detail])

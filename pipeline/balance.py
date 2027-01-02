from typing import NamedTuple

import numpy as np

from . import anchors, judged, masses, native, pose, props
from .checks import first_worst, worse

ASKED = 19
TOUCH = 0.01
STAND = 0.005
MARGIN = 0.01
HELD = 0.075
KINDS = ("on surfaces", "on a bar or ring")
TOWARD = (("to the left", "to the right"), ("towards the head", "towards the feet"), ("in front", "behind"))


def toward(world, pelvis, direction):
    if not np.any(direction):
        return ""
    axes = world[pelvis, :3, :3][[0, 2]]
    k = int(np.argmax(np.abs(direction @ axes)))
    return TOWARD[k][0 if direction @ axes[:, k] > 0 else 1]


LIMITS = TOUCH, STAND, -masses.GRAVITY[1], pose.FPS


class Support:
    CARRIES = {"ring": 0, "cylinder": 1, "box": 2}

    def __init__(self, shown, figure=None):
        self.skeleton = shown.skeleton
        self.regions = judged.Regions(shown, figure or judged.Figure(pose.Surface(shown)))

    def _asked(self, held, setup, regions):
        out = []
        for anchor, target, on in held:
            prop = setup.get(on)
            if prop is None or prop.kind not in self.CARRIES:
                continue
            rests, line = anchor.rests(target.kind), target.kind == "line" and abs(target.direction[1]) < 1e-9
            if rests and target.kind != "plane" and prop.kind != "ring":
                raise ValueError(f"anchor {anchor.name} is a region: it can only rest on a plane")
            region = self.regions.resting(anchor)[0] if anchor.region else None
            whole = prop.kind == "box" and target.half is not None and anchor.whole(self.skeleton)
            out.append((
                self.CARRIES[prop.kind], -1 if anchor.joint is None else anchor.joint, *anchor.offset,
                -1 if region is None else regions.setdefault(region, len(regions)), rests, whole, grip(anchor),
                target.point[1] if line else np.nan, *(np.zeros(3) if target.direction is None else target.direction),
                *(prop.at if prop.kind == "ring" else target.point),
                *(np.full(3, np.inf) if target.half is None else target.half),
            ))  # fmt: skip
        return np.array(out, np.float64).reshape(-1, ASKED)

    def of(self, worlds, held, setups, runs):
        known, asked, regions, of = {}, [], {}, np.full(len(worlds), -1)
        for f, (own, setup) in enumerate(zip(held, setups)):
            if own is not None:
                key = id(setup), *(id(part) for entry in own for part in entry)
                if key not in known:
                    known[key] = len(asked)
                    asked.append(self._asked(own, setup, regions))
                of[f] = known[key]
        first, mass = np.cumsum([0, *map(len, asked)]), masses.segments(self.skeleton)
        found = np.zeros((len(worlds), 4))
        native.compiled("judged", "borne")(
            self.regions.figure, judged.handles(regions), mass.laid, mass.rod, first,
            np.concatenate(asked) if asked else self._asked((), {}, regions), of, np.array(runs, np.int64), worlds,
            pose.skin_matrices(self.skeleton, worlds), LIMITS, found,
        )  # fmt: skip
        return found


def borne(places, centre, bars=(), faces=(), moved=(), speeds=(), shares=()):
    given = (np.reshape(np.asarray(rows, np.float64), (-1, n)) for rows, n in ((places, 3), (bars, 4), (faces, 5)))
    moving, out = (np.reshape(np.asarray(rows, np.float64), (-1, 3)) for rows in (moved, speeds)), np.empty(2)
    shares = np.asarray(shares, np.float64)
    return native.compiled("judged", "borne_by")(*given, centre, *moving, shares, LIMITS, out), out


def on_floor(entries):
    return all(prop in (props.FLOOR, None) for _, prop in entries.values())


def grip(anchor):
    return anchor.name.removesuffix("_r").removesuffix("_l") in props.RING_GRIPS


SMOOTH = 2


def _rate(P, loop, second=True):
    n = SMOOTH + 1
    if loop and len(P) > 2:
        Q = P[:-1]
        padded = Q[np.arange(-n, len(Q) + n) % len(Q)]
    else:
        padded = np.concatenate([P[:1].repeat(n, axis=0), P, P[-1:].repeat(n, axis=0)])
    if second:
        out = (padded[2:] - 2 * padded[1:-1] + padded[:-2]) * pose.FPS**2
    else:
        out = (padded[2:] - padded[:-2]) * pose.FPS / 2
    out = sum(out[k : len(out) - 2 * SMOOTH + k] for k in range(2 * SMOOTH + 1)) / (2 * SMOOTH + 1)
    return np.concatenate([out, out[:1]]) if loop and len(P) > 2 else out


class _Run(NamedTuple):
    example: str
    names: list
    rotations: np.ndarray
    root: np.ndarray
    held: list
    setup: dict
    loops: bool = False
    still: bool = True


def judge(m, named, poses, clips, shown, keys=frozenset(), setups=None, still=False, support=None, per_example=None):
    sk, setups, runs = m.skeleton, setups or {}, []
    least = dict.fromkeys(KINDS, (np.inf, "", ""))
    counts = dict.fromkeys(
        ("judged", KINDS[1], "in the air", "in flight", "keys of clips without a hold of their own"), 0
    )
    for where, q, root, setup, hold in poses:
        alone = where in keys and not hold
        counts["keys of clips without a hold of their own"] += alone
        held = None if alone else anchors.pose_frame(hold, named, setups.get(setup)).targets
        runs.append(_Run(where, [where], q[None], np.reshape(root, (1, 3)), [held], setups.get(setup, {})))
    for name, rotations, root, holds, setup, loops in clips:
        frames = anchors.clip_frames(sk, rotations, root, holds, named, setups.get(setup, {}))
        counts["in flight"] += sum(frame.flying for frame in frames)
        held = [None if frame.flying else frame.targets for frame in frames]
        names = [f"{name} frame {f}" for f in range(len(rotations))]
        runs.append(_Run(f"clip {name}", names, rotations, root, held, setups.get(setup, {}), loops, still))
    if not runs:
        return least, counts
    ends = np.cumsum([0, *(len(run.names) for run in runs)])
    worlds = pose.world_matrices(
        sk, *(np.concatenate([getattr(run, part) for run in runs]) for part in ("rotations", "root"))
    )
    held, setups_ = [own for run in runs for own in run.held], [run.setup for run in runs for _ in run.held]
    spans = [(start, end, run.loops, run.still) for start, end, run in zip(ends, ends[1:], runs)]
    found = (support or Support(shown)).of(worlds, held, setups_, spans)
    asked = np.array([own is not None for own in held])
    counts["in the air"] = int((asked & (found[:, 3] == 0)).sum())
    counts["judged"], counts[KINDS[1]] = int((found[:, 3] > 0).sum()), int((found[:, 3] == 2).sum())
    pelvis = sk.index("pelvis")
    for run, start, end in zip(runs, ends, ends[1:]):
        own = dict.fromkeys(KINDS, (np.inf, "", ""))
        for k, kind in enumerate(KINDS):
            off = np.where(found[start:end, 3] == k + 1, found[start:end, 0], np.inf)
            f = int(first_worst(-off))
            if off[f] < np.inf:
                way = toward(worlds[start + f], pelvis, found[start + f, 1:3])
                own[kind] = float(off.min()), run.names[f], way
                d, *place = worse((-least[kind][0], *least[kind][1:]), -own[kind][0], *own[kind][1:])
                least[kind] = -d, *place
        if per_example is not None:
            per_example[run.example] = own
    return least, counts


def keyed(motion, clips):
    return {f"pose {key[1]}" for name in clips for key in motion.clips[name]["keys"]}


def said(d):
    return f"{abs(d) * 1000:.1f} mm {'inside' if d >= 0 else 'off'}"


def check(m, named, setups, poses, clips, shown, keys=frozenset(), support=None, per_example=None):
    least, counts = judge(m, named, poses, clips, shown, keys, setups, support=support, per_example=per_example)
    left = ", ".join(f"{n} {k}" for k, n in counts.items() if k not in ("judged", KINDS[1]) and n)
    detail = f"{counts['judged']} poses and frames judged"
    detail += f", {counts[KINDS[1]]} of them on a bar or ring" if counts[KINDS[1]] else ""
    detail += f"; not judged: {left}" if left else ""
    problems = []
    for kind, limit in zip(KINDS, (MARGIN, -HELD)):
        d, where, way = least[kind]
        if d == np.inf:
            continue
        place = "the support" if kind == KINDS[0] else "what holds it"
        detail += f"; {kind}: centre of mass {'at least' if d >= 0 else 'at most'} {said(d)} {place}"
        detail += f" ({where}{', ' + way if way else ''})"
        if d < limit:
            bound = f"at least {limit * 1000:g}" if limit > 0 else f"at most {-limit * 1000:g} off"
            problems.append(f"{where}: centre of mass {said(d)} {place} ({bound}){', ' + way if way else ''}")
    return not problems, "; ".join(problems + [detail])

import functools

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from . import anchors, masses, pose, props

TOUCH = 0.01
STAND = 0.005
MARGIN = 0.01
HELD = 0.075
STILL = np.zeros(3)
KINDS = ("on surfaces", "on a bar or ring")
TOWARD = (("to the left", "to the right"), ("towards the head", "towards the feet"), ("in front", "behind"))


def hull(points):
    try:
        return points[ConvexHull(points).vertices]
    except (QhullError, ValueError):
        return points[:0]


def inside(corners, p):
    if len(corners) < 3:
        return -np.inf
    edge = np.roll(corners, -1, axis=0) - corners
    side = edge[:, 0] * (p[1] - corners[:, 1]) - edge[:, 1] * (p[0] - corners[:, 0])
    return float((side / np.linalg.norm(edge, axis=1)).min())


class Base:
    def __init__(self, points, across=(), ways=()):
        self.across, self.boundless = across, len(across) > 1 or _everywhere(across, ways)
        if len(ways) and not self.boundless:
            points = np.concatenate([points, *(points + FAR * np.asarray(w) for w in ways)])
        self.points = points

    @functools.cached_property
    def _edges(self):
        corners = hull(self.points)
        if len(corners) < 3:
            return None
        edge = np.roll(corners, -1, axis=0) - corners
        return corners, np.column_stack([edge[:, 1], -edge[:, 0]]) / np.linalg.norm(edge, axis=1)[:, None]

    def within(self, p):
        if self.boundless:
            return np.inf, None
        points = self.points
        if len(self.across) == 1:
            normal = np.array([-self.across[0][1], self.across[0][0]])
            s, low, high = p @ normal, (points @ normal).min(), (points @ normal).max()
            if high - low < 1e-9:
                return -abs(float(s - low)), normal if s > low else -normal
            return (float(s - low), -normal) if s - low < high - s else (float(high - s), normal)
        if self._edges:
            corners, out = self._edges
            side = ((corners - p) * out).sum(axis=1)
            if side.min() >= 0:
                return float(side.min()), out[np.argmin(side)]
            a, b = corners, np.roll(corners, -1, axis=0)
        else:
            a = points[[np.argmin(points @ (points[-1] - points[0]))]] if len(points) > 1 else points[:1]
            b = points[[np.argmax(((points - a) ** 2).sum(axis=1))]]
        along = b - a
        t = np.clip(((p - a) * along).sum(axis=1) / np.maximum((along**2).sum(axis=1), 1e-18), 0.0, 1.0)
        off = p - (a + t[:, None] * along)
        far = np.linalg.norm(off, axis=1)
        k = np.argmin(far)
        return -float(far[k]), off[k] / far[k] if far[k] > 0 else None


def within(points, p, across=(), ways=()):
    return Base(points, across, ways).within(p)


def toward(world, pelvis, direction):
    if direction is None:
        return ""
    axes = world[pelvis, :3, :3][[0, 2]]
    k = int(np.argmax(np.abs(direction @ axes)))
    return TOWARD[k][0 if direction @ axes[:, k] > 0 else 1]


class Support:
    def __init__(self, shown, surface=None):
        self.surface = surface = surface or pose.Surface(shown)
        reach = np.zeros(len(shown.skeleton.names))
        for joints, weights in zip(surface.joints.T, surface.weights.T):
            far = np.linalg.norm(surface.V - shown.skeleton.positions[joints], axis=1)
            np.maximum.at(reach, joints, np.where(weights > 0, far, 0.0))
        self.reach = reach

    def near_floor(self, matrices):
        V = self.surface.skinned(self.surface.along(matrices, (0, 1, 0)) < 2 * TOUCH, matrices)
        return V[V[:, 1] < TOUCH][:, [0, 2]], bool(V[:, 1].min(initial=np.inf) < STAND)

    def off_floor(self, world):
        return bool((world[:, 1, 3] - self.reach).min() > TOUCH)


def on_floor(entries):
    return all(prop in (props.FLOOR, None) for _, prop in entries.values())


def grip(anchor):
    return anchor.name.removesuffix("_r").removesuffix("_l") in props.RING_GRIPS


def holding(skeleton, layers, world, held, setup):
    places, bars, upright, hung = [], [], [], False
    for anchor, target, on in held:
        prop = setup.get(on)
        if prop is None:
            continue
        if prop.kind == "ring":
            places.append(np.array(prop.at, float))
            hung = True
        elif prop.kind == "cylinder":
            point = anchor.at(skeleton, layers, world, target)
            places.append(point)
            hung = True
            if grip(anchor):
                level = target.kind == "line" and abs(target.direction[1]) < 1e-9
                bars.append((point, target.point[1] if level else point[1]))
        elif prop.kind == "box":
            point = anchor.rested(skeleton, layers, world, target)
            P = anchor.surface(skeleton, layers, world) if anchor.region else point[None]
            P = P[(P - point) @ target.direction < TOUCH]
            P = P[target.over(P)]
            places.extend(P if len(P) else [point])
            if abs(target.direction[1]) < 1e-9:
                upright.append((point, target.direction[[0, 2]]))
    return np.reshape(places, (-1, 3)), bars, upright, hung


def spans(bars):
    out = []
    for i, (a, ha) in enumerate(bars):
        for b, hb in bars[i + 1 :]:
            if abs(ha - hb) <= TOUCH:
                continue
            d = (b - a)[[0, 2]]
            if np.linalg.norm(d) <= TOUCH:
                return [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
            d = d / np.linalg.norm(d)
            if not out:
                out.append(d)
            elif abs(out[0][0] * d[1] - out[0][1] * d[0]) > 1e-3:
                return [out[0], d]
    return out


def pushes(bars, upright):
    out = []
    for point, normal in upright:
        for _, height in bars:
            if abs(height - point[1]) > TOUCH:
                way = normal if height > point[1] else -normal
                if not any(np.allclose(way, w) for w in out):
                    out.append(way)
    return out


def _everywhere(across, ways):
    turns = np.sort([np.arctan2(d[1], d[0]) for d in (*across, *(-a for a in across), *ways)])
    return len(turns) > 2 and np.diff(np.append(turns, turns[0] + 2 * np.pi)).max() < np.pi - 1e-9


FAR = 100.0


SMOOTH = 2


def _rate(P, loop, second=True):
    n = SMOOTH + 1
    if loop and len(P) > 2:
        Q = P[:-1]
        padded = np.concatenate([Q[-n:], Q, Q[:n]])
    else:
        padded = np.concatenate([P[:1].repeat(n, axis=0), P, P[-1:].repeat(n, axis=0)])
    if second:
        out = (padded[2:] - 2 * padded[1:-1] + padded[:-2]) * pose.FPS**2
    else:
        out = (padded[2:] - padded[:-2]) * pose.FPS / 2
    out = sum(out[k : len(out) - 2 * SMOOTH + k] for k in range(2 * SMOOTH + 1)) / (2 * SMOOTH + 1)
    return np.concatenate([out, out[:1]]) if loop and len(P) > 2 else out


def moving(mass, worlds, loop):
    C = np.array([mass.centre(w) for w in worlds])
    X = np.array([mass.spread(w) for w in worlds])
    w = np.concatenate([mass.mass, mass.mass]) / 2
    return _rate(C, loop), np.einsum("k,fki->fi", w, np.cross(X - C[:, None], _rate(X, loop)))


def momentum(mass, worlds, loop):
    X = np.array([mass.spread(w) for w in worlds])
    return X, _rate(X, loop, second=False)


def pushed(centre, accel, turning, low, high, base):
    force = accel - masses.GRAVITY
    if force[1] <= 0:
        return -np.inf, None
    best = (-np.inf, None)
    for y in np.linspace(low, high, 9) if high - low > TOUCH else [low]:
        p = centre[[0, 2]] + ((y - centre[1]) * force[[0, 2]] + [turning[2], -turning[0]]) / force[1]
        best = max(best, base.within(p), key=lambda e: e[0])
    return best


def carried(mass, centre, points, speeds, low, base):
    d, out = base.within(centre[[0, 2]])
    h = centre[1] - low
    if out is None or not np.isfinite(d) or h <= 0:
        return d, out
    edge = np.array([centre[0] + d * out[0], low, centre[2] + d * out[1]])
    axis = np.array([-out[1], 0.0, out[0]])
    r = points - edge
    w = np.concatenate([mass.mass, mass.mass]) / 2
    L = float(w @ (np.cross(r, speeds) @ axis))
    if L <= 0:
        return d, out
    k = L * L / (2 * float(w @ ((r * r).sum(axis=1) - (r @ axis) ** 2)) * -masses.GRAVITY[1])
    return d + float(np.sqrt(k * k + 2 * h * k)), out


def judge(
    m, named, poses, clips, shown, keys=frozenset(), setups=None, still=False, mass=None, support=None, per_example=None
):
    sk = m.skeleton
    mass = masses.segments(sk) if mass is None else mass
    support = Support(shown) if support is None else support
    setups, pelvis = setups or {}, sk.index("pelvis")
    least = dict.fromkeys(KINDS, (np.inf, "", ""))
    counts = dict.fromkeys(
        ("judged", KINDS[1], "in the air", "in flight", "keys of clips without a hold of their own"), 0
    )

    def one(ex_least, where, world, held, setup, accel=STILL, turning=STILL, points=None, speeds=None):
        floor = any(p in (props.FLOOR, None) for _, _, p in held)
        places, bars, upright, hung = holding(sk, shown.layers, world, held, setup)
        if floor or not len(places) or not support.off_floor(world):
            touching, resting = support.near_floor(pose.skin_matrices(sk, world))
            if resting:
                on = np.column_stack([touching[:, 0], np.zeros(len(touching)), touching[:, 1]])
                places = np.concatenate([places, on])
        if not len(places):
            counts["in the air"] += 1
            return
        counts["judged"] += 1
        counts[KINDS[1]] += hung
        kind = KINDS[hung]
        centre, low, high = mass.centre(world), places[:, 1].min(), places[:, 1].max()
        base = Base(places[:, [0, 2]], spans(bars), pushes(bars, upright))
        d, out = pushed(centre, STILL, STILL, low, high, base)
        if accel.any() or turning.any():
            d, out = max((d, out), pushed(centre, accel, turning, low, high, base), key=lambda e: e[0])
        if speeds is not None:
            d, out = max((d, out), carried(mass, centre, points, speeds, low, base), key=lambda e: e[0])
        if d < least[kind][0]:
            least[kind] = (d, where, toward(world, pelvis, out))
        if d < ex_least[kind][0]:
            ex_least[kind] = (d, where, toward(world, pelvis, out))

    for where, q, root, setup, hold in poses:
        ex_least = dict.fromkeys(KINDS, (np.inf, "", ""))
        if where in keys and not hold:
            counts["keys of clips without a hold of their own"] += 1
        else:
            held = anchors.pose_frame(hold, named, setups.get(setup)).targets
            one(ex_least, where, pose.world_matrices(sk, q, root), held, setups.get(setup, {}))
        if per_example is not None:
            per_example[where] = ex_least
    for name, rotations, root, holds, setup, loops in clips:
        ex_least = dict.fromkeys(KINDS, (np.inf, "", ""))
        frames = anchors.clip_frames(sk, rotations, root, holds, named, setups.get(setup, {}))
        worlds = pose.world_matrices(sk, rotations, root)
        accel, turning = (np.zeros((len(worlds), 3)),) * 2 if still else moving(mass, worlds, loops)
        points, speeds = (None, [None] * len(worlds)) if still else momentum(mass, worlds, loops)
        for f, frame in enumerate(frames):
            if frame.flying:
                counts["in flight"] += 1
                continue
            moved = (accel[f], turning[f], None if still else points[f], speeds[f])
            one(ex_least, f"{name} frame {f}", worlds[f], frame.targets, setups.get(setup, {}), *moved)
        if per_example is not None:
            per_example[f"clip {name}"] = ex_least
    return least, counts


def keyed(motion, clips):
    return {f"pose {key[1]}" for name in clips for key in motion.clips[name]["keys"]}


def said(d):
    return f"{abs(d) * 1000:.1f} mm {'inside' if d >= 0 else 'off'}"


def check(m, named, setups, poses, clips, shown, keys=frozenset(), mass=None, support=None, per_example=None):
    least, counts = judge(
        m, named, poses, clips, shown, keys, setups, mass=mass, support=support, per_example=per_example
    )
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

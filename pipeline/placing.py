import functools

import numpy as np

from . import anchors, limbs, limits, masses, pose, props

FLOOR_STEP = 3


def floor_offset(skeleton, layers, local_q, lift=0.0, step=FLOOR_STEP):
    matrices = pose.skin_matrices(skeleton, pose.world_matrices(skeleton, local_q))
    low = _sampled(pose.Own(skeleton), pose.Own(layers), step).lowest(matrices, np.array([0.0, 1.0, 0.0]))[1]
    return np.array([0.0, lift - low, 0.0])


@functools.lru_cache(maxsize=4)
def _sampled(skeleton, layers, step):
    parts = ([getattr(la, a)[::step] for la in layers.it.values()] for a in ("V", "joints", "weights"))
    return pose.Skinned(skeleton.it, *map(np.concatenate, parts))


MET = 1e-6
TURNS = 50
TURN_CUT = 1e-3


def _translation(skeleton, layers, local_q, held, near, weights):
    world = pose.world_matrices(skeleton, local_q)
    A, b, points = np.zeros((3, 3)), np.zeros(3), []
    for (anchor, target), w in zip(held, weights):
        points.append(anchor.at(skeleton, layers, world, target))
        A += w * w * target.fixes
        b += w * w * target.fixes @ (target.point - points[-1])
    return near + np.linalg.pinv(A, rcond=1e-9, hermitian=True) @ (b - A @ near), np.array(points), A, world[0, :3, 3]


SOFT = 1e-3


def placement(skeleton, layers, local_q, lift=0.0, held=(), near=(0.0, 0.0, 0.0), turn=pose.IDENTITY, soft=()):
    if not held:
        return pose.IDENTITY, floor_offset(skeleton, layers, local_q, lift)
    if lying(skeleton, held):
        return rest(skeleton, layers, local_q, *held[0], near)
    near = np.asarray(near, float)
    fixes = [target.fixes for _, target in held]
    weights = [SOFT if anchor.name in soft else 1.0 for anchor, _ in held]
    if min(weights) == SOFT == max(weights):
        weights = [1.0] * len(held)
    root, P, A, pivot = _translation(skeleton, layers, pose.turned(local_q, turn), held, near, weights)
    last = (np.inf, turn, root)
    alike = min(weights) == max(weights)
    for _ in range(TURNS):
        residual = [w * M @ (p + root - target.point) for w, M, p, (_, target) in zip(weights, fixes, P, held)]
        worst = max(np.linalg.norm(r) for r in residual)
        if worst < MET * min(weights):
            break
        off = worst if alike else float(np.sqrt(sum(r @ r for r in residual)))
        if off >= last[0]:
            _, turn, root = last
            break
        last = (off, turn, root)
        moves = [np.cross(np.eye(3), p - pivot).T for p in P]
        follow = np.linalg.pinv(A, rcond=1e-9, hermitian=True) @ sum(
            w * w * M @ C for w, M, C in zip(weights, fixes, moves)
        )
        J = np.concatenate([w * M @ (C - follow) for w, M, C in zip(weights, fixes, moves)])
        step = -np.linalg.lstsq(J, np.concatenate(residual), rcond=TURN_CUT)[0]
        angle = float(np.linalg.norm(step))
        if angle < 1e-12:
            break
        turn = pose.qmul(pose.quat(step / angle, np.degrees(angle)), turn)
        turn = turn / np.linalg.norm(turn)
        root, P, A, pivot = _translation(skeleton, layers, pose.turned(local_q, turn), held, near, weights)
    return turn, root


REST_TOUCH = 1e-6
REST_NEAR, REST_WIDE = 0.003, 0.05
REST_STEPS = 100


def lying(skeleton, held):
    if len(held) != 1:
        return False
    anchor, target = held[0]
    return anchor.whole(skeleton) and target.kind == "plane" and target.direction[1] > 1 - 1e-9


def rest(skeleton, layers, local_q, anchor, target, near=(0.0, 0.0, 0.0)):

    near = np.asarray(near, float)
    world = pose.world_matrices(skeleton, local_q, near)
    c, height = masses.segments(skeleton).centre(world), float(target.point[1])
    held, matrices = anchor._held(skeleton, layers), pose.skin_matrices(skeleton, world)
    P = held.posed(matrices)
    on = target.over(P)
    on = np.flatnonzero(on if on.any() else ~on)
    x, y, z = every = P[on].T
    low = y - y.min()
    squares = ((x - x.min()) / REST_WIDE).astype(int) + 1000 * ((z - z.min()) / REST_WIDE).astype(int)
    lowest = np.full(squares.max() + 1, np.inf)
    np.minimum.at(lowest, squares, low)
    some, missed = low == lowest[squares], True
    while missed:
        some |= low < REST_NEAR
        rolling = np.flatnonzero(some)
        rolling = np.resize(rolling, -(-len(rolling) // 16) * 16)
        moves, stopped = _rolled(held.skinned(on[rolling], matrices), c, height)
        low = np.min([R[1] @ every + T[1] for R, T in moves], axis=0) - height
        if stopped:
            low[:] = 0.0
        missed = (low < REST_TOUCH + 1e-9)[~some].any()
    R, T = moves[-1]
    o = skeleton.offsets[0] + near
    root = near + R @ o + T - o
    root[[0, 2]] = near[[0, 2]]
    return pose.mat_quat(R), root


def _rolled(P, c, height):
    R, T = np.eye(3), np.array([0.0, height - P[:, 1].min(), 0.0])
    P, c, moves = P + T, c + T, [(R, T)]
    for _ in range(REST_STEPS):
        touching = P[:, 1] < height + REST_TOUCH
        tip = _tip(_hull(P[touching][:, [0, 2]]), c[[0, 2]])
        if tip is None:
            break
        p = np.array([tip[0][0], height, tip[0][1]])
        out = (c - p) * [1.0, 0.0, 1.0]
        if tip[1] is not None:
            along = np.array([tip[1][0], 0.0, tip[1][1]])
            out -= (out @ along) * along
        out /= np.linalg.norm(out)
        u, w = (P - p) @ out, P[:, 1] - height
        beyond = (u > 1e-12) & ~touching
        if not beyond.any():
            return moves, True
        angle = float(np.arctan2(w[beyond], u[beyond]).min())
        step = pose.qmat(pose.quat(np.cross([0.0, 1.0, 0.0], out), np.degrees(angle)))
        P, c, R, T = (P - p) @ step.T + p, step @ (c - p) + p, step @ R, step @ (T - p) + p
        down = height - P[:, 1].min()
        P[:, 1] += down
        c[1] += down
        T[1] += down
        moves.append((R, T))
    return moves, False


def _hull(points):
    points = np.unique(points, axis=0)
    if len(points) < 3:
        return points

    def chain(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and (
                (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0]) <= 0
            ):
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(chain(points) + chain(points[::-1]))


def _tip(corners, g):
    n = len(corners)
    if n >= 3:
        edge = np.roll(corners, -1, axis=0) - corners
        if (edge[:, 0] * (g[1] - corners[:, 1]) - edge[:, 1] * (g[0] - corners[:, 0]) >= 0).all():
            return None
    best = (np.inf, corners[0], None)
    for k in range(n if n >= 3 else n - 1):
        a, d = corners[k], corners[(k + 1) % n] - corners[k]
        t = float(np.clip((g - a) @ d / (d @ d), 0.0, 1.0))
        dist = float(np.linalg.norm(g - a - t * d))
        if dist < best[0]:
            best = (dist, a + t * d, d / np.linalg.norm(d) if 0.0 < t < 1.0 else None)
    return best[1], best[2]


def legs(skeleton, reach, fixed, world, written=None):
    by_name = {anchor.name: (anchor, target) for anchor, target in fixed}
    out = []
    for joint in reach:
        if anchors._is_arm(skeleton, joint):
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
    kind = "pin" if source is anchors.PIN else source.kind
    if kind == "line":
        keep = ((turn.T @ source.direction, source.direction),)
    elif source is not anchors.PIN and source.tilt is not None:
        keep = ()
    elif kind == "plane" and target.kind == "plane":
        keep = ((turn.T @ target.direction, target.direction),)
    else:
        keep = ((np.array([1.0, 0.0, 0.0]), turn[:, 0].copy()), (np.array([0.0, 1.0, 0.0]), turn[:, 1].copy()))
    rule = skeleton.config.get("drivers", {}).get("shoulder_rhythm")
    girdle = tuple(pose.girdle(skeleton, rule, skeleton.names[limb][-2:])) if rule else ()
    return limbs.Limb(joints, ((anchor, target),), keep, girdle=girdle)


def place_pose(m, motion, name):
    q, lift = motion.local(name)
    setup, hold = anchors.pose_hold(motion, name)
    targets = anchors.held(hold or {}, motion.anchors, motion.setups.get(setup))
    fixed = [(anchor, target) for anchor, target in targets.items() if target is not anchors.PIN]
    reach = anchors.pose_reach(motion, name)
    turn, root = placement(m.skeleton, m.layers, q, lift, fixed, soft=held_by(m.skeleton, reach, dict(fixed)))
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
    setup, written = anchors.clip_holds(motion, name)
    setup = motion.setups.get(setup, {})
    holds = [(h["time"], anchors.held(h["hold"], motion.anchors, setup)) for h in written]
    moves = [anchors.held(anchors.ring_targets(written, setup, f), motion.anchors) for f in range(len(rotations))]
    reach = [(r["time"], r["reach"]) for r in anchors.clip_reach(motion, name)]
    timeline = []
    for time in sorted({t for t, _ in holds} | {t for t, _ in reach}):
        legs_now = next((r for t, r in reversed(reach) if t <= time), [])
        for hold in [h for t, h in holds if t == time] or [next(h for t, h in reversed(holds) if t <= time)]:
            timeline.append((int(round(time * pose.FPS)), hold, legs_now))
    ranges = limits.load(m.skeleton) if reach else None
    plumbed = anchors.clip_plumb(motion, name)
    if plumbed and not holds:
        raise ValueError(f"clip {name}: plumb needs a hold: it turns the figure about the axis its holds leave free")
    try:
        keys = [key[0] for key in motion.clips[name]["keys"]]
        return roots(m.skeleton, m.layers, rotations, lift, timeline, ranges, keys, plumbed, moves)
    except ValueError as problem:
        raise ValueError(f"clip {name} {problem}") from None


def roots(skeleton, layers, rotations, lift, timeline=(), ranges=None, keys=(), plumb=(), moves=None):
    if not timeline:
        return rotations, np.array([placement(skeleton, layers, q, h)[1] for q, h in zip(rotations, lift)])
    begins = {}
    for entry in timeline:
        begins.setdefault(entry[0], []).append((entry[1], entry[2] if len(entry) > 2 else []))
    out_q, out = rotations.copy(), np.empty((len(rotations), 3))
    fixed, pins, near, turn, bent, soft, started = [], {}, np.zeros(3), pose.IDENTITY, [], set(), False
    fading, shifts, takeoff = [], [], None
    placed_by = [([], [])] * len(rotations)
    for f, q in enumerate(rotations):
        try:
            if takeoff is not None and f not in begins:
                _fade(skeleton, out_q, f, fading)
                continue
            if takeoff is not None:
                near, turn, pins, started = out[takeoff[0]], takeoff[1], {}, False
            reached, now, flies = {leg.joints[0]: leg for leg in bent}, None, False
            start, start_soft, made = fixed, soft, set()
            for hold, reach in begins.get(f, ()):
                if not hold:
                    flies = True
                    continue
                first, started, now = not started, True, reach
                before = (
                    [(anchor, target) for anchor, target in hold.items() if target is not anchors.PIN]
                    if first
                    else fixed
                )
                if first:
                    soft = held_by(skeleton, reach, hold)
                was_turn, root = placement(skeleton, layers, q, held=before, near=near, turn=turn, soft=soft)
                placed = pose.turned(q, was_turn)
                if first:
                    bent = legs(skeleton, reach, before, pose.world_matrices(skeleton, placed, root), hold)
                if bent:
                    was_turn, root, placed = limbs.settle(skeleton, layers, q, was_turn, root, before, bent, ranges)
                if first and takeoff is not None:
                    root = root + _landing(skeleton, placed, root, out_q[takeoff[0]], out[takeoff[0]], before, soft)
                world = pose.world_matrices(skeleton, placed, root)
                names = held_by(skeleton, reach, hold)
                if not first:
                    was = dict(before)
                    taken = {a: t for a, t in hold.items() if a.name in names and a not in was and t is not anchors.PIN}
                    coming = [
                        leg
                        for leg in legs(skeleton, reach, before + list(taken.items()), world, hold)
                        if any(anchor in taken for anchor, _ in leg.held)
                    ]
                    if coming:
                        placed = limbs.reach(skeleton, layers, placed, root, coming, ranges)
                        world = pose.world_matrices(skeleton, placed, root)
                feet = {a for a, t in hold.items() if a.name in names and (t is anchors.PIN or t.kind != "point")}
                made |= {
                    anchor
                    for anchor, target in hold.items()
                    if (target is anchors.PIN or anchor in feet) and anchor not in pins
                }
                pins = {
                    anchor: pins.get(anchor) or props.Target("point", anchor.at(skeleton, layers, world))
                    for anchor, target in hold.items()
                    if target is anchors.PIN or anchor in feet
                }
                fixed = [(anchor, pins.get(anchor, target)) for anchor, target in hold.items()]
                bent = legs(skeleton, reach, fixed, world, hold)
                soft = {anchor.name for leg in bent for anchor, _ in leg.held}
                reached.update({leg.joints[0]: leg for leg in bent})
            if moves and moves[f]:
                fixed = [(anchor, moves[f].get(anchor, target)) for anchor, target in fixed]
                bent = [leg._replace(held=tuple((a, moves[f].get(a, t)) for a, t in leg.held)) for leg in bent]
            reaching = {leg.joints[0] for leg in bent}
            gone = [leg for j, leg in reached.items() if now is not None and j not in reaching]
            before = near, turn
            turn, out[f] = placement(skeleton, layers, q, held=fixed, near=near, turn=turn, soft=soft)
            if not flies and takeoff is None and _eased(start, fixed, made):
                _, kept = placement(skeleton, layers, q, held=start, near=before[0], turn=before[1], soft=start_soft)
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

    mass, out_q, out = masses.segments(skeleton), q.copy(), root.copy()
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
    return next((t for t in keys if int(round(t * pose.FPS)) > f), f / pose.FPS)


def _keep(f, start, end):
    span = end - start / pose.FPS
    s = min(1.0, (f - start) / pose.FPS / span) if span > 0 else float(f > start)
    return 1 - pose.ease(s)


def _eased(before, now, made):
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
    weights = [SOFT if anchor.name in soft else 1.0 for anchor, _ in held]
    if min(weights, default=1.0) == SOFT == max(weights):
        weights = [1.0] * len(held)
    A = sum((w * w * target.fixes for w, (_, target) in zip(weights, held)), np.zeros((3, 3)))
    return np.linalg.pinv(A, rcond=1e-9, hermitian=True) @ A


def _fading(leg, f, keys, placed, own):
    return leg, f, _next_key(keys, f), {j: pose.qmul(placed[j], pose.qconj(own[j])) for j in leg.joints}


def _fade(skeleton, q, f, fading):
    for _, start, end, turns in fading:
        if start >= f:
            continue
        keep = _keep(f, start, end)
        for j, d in turns.items():
            q[f, j] = pose.qmul(pose.slerp(pose.IDENTITY, d, keep), q[f, j])
        pose.eased(skeleton, q[f], turns)
    fading[:] = [e for e in fading if f / pose.FPS < e[2]]


def _landing(skeleton, q, root, took, there, held, soft):

    mass = masses.segments(skeleton)
    off = mass.centre(pose.world_matrices(skeleton, took, there)) - mass.centre(pose.world_matrices(skeleton, q, root))
    return (np.eye(3) - _fixed_by(held, soft)) @ off


def _flight(skeleton, q, root, rotations, takeoff, landing, turn):

    mass, start = masses.segments(skeleton), takeoff[0]
    a = mass.centre(pose.world_matrices(skeleton, q[start], root[start]))
    b = mass.centre(pose.world_matrices(skeleton, q[landing], root[landing]))
    span = (landing - start) / pose.FPS
    for f in range(start + 1, landing):
        t = (f - start) / pose.FPS
        q[f, 0] = pose.qmul(pose.slerp(takeoff[1], turn, t / span), rotations[f, 0])
        centre = a + (b - a) * t / span + 0.5 * masses.GRAVITY * t * (t - span)
        root[f] = centre - mass.centre(pose.world_matrices(skeleton, q[f]))


def held_by(skeleton, reach, hold):
    out = set()
    for joint in reach:
        if anchors._is_arm(skeleton, joint):
            below = skeleton.below(joint)
            out |= {anchor.name for anchor in hold if anchor.joint in below}
        else:
            side = skeleton.names[joint][-2:]
            out |= {f"heel{side}", f"ball{side}"}
    return out

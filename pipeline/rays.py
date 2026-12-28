import itertools

import numpy as np

from . import kept, native, parallel, pictures

STEP = 0.008
DOUBT, FINE_STEP = 0.001, 0.002
SEEN_STEP = 0.004
DIRECTIONS = np.array(
    [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    + [(x, y, z) for x in (1, -1) for y in (1, -1) for z in (1, -1)],
    float,
)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1, keepdims=True)
ELEVATION = (-15, 60)
_ELEVATIONS = np.degrees(np.arcsin(-DIRECTIONS[:, 1]))
VIEWED = (_ELEVATIONS >= ELEVATION[0]) & (_ELEVATIONS <= ELEVATION[1])
FIST = {"fingers_01": {"flexion": 90}, "fingers_02": {"flexion": 110}, "fingers_03": {"flexion": 80},
        "thumb_01": {"flexion": 50}, "thumb_02": {"flexion": 80}}  # fmt: skip
COMBINED = {
    "pike": {"thigh": {"flexion": 150}, "spine": {"flexion": 84}},
    "fold_bent": {"thigh": {"flexion": 150}, "spine": {"flexion": 84}, "shin": {"flexion": 160}},
    "squat": {"thigh": {"flexion": 150}, "shin": {"flexion": 160}, "foot": {"dorsiflexion": 35}},
    "back_bend": {"thigh": {"flexion": -55}, "spine": {"flexion": -56}, "neck": {"flexion": -75}},
    "quad_stretch": {"thigh": {"flexion": -55}, "shin": {"flexion": 160}},
    "straddle": {"thigh": {"flexion": 90, "abduction": 90}, "spine": {"flexion": 84}},
    "side_split_lean": {"thigh": {"abduction": 90}, "spine": {"side_bend": 44}},
    "side_split_lean_r": {"thigh": {"abduction": 90}, "spine": {"side_bend": -44}},
    "butterfly": {"thigh": {"flexion": 120, "abduction": 45, "rotation": 60}, "shin": {"flexion": 150}},
    "seated_in": {"thigh": {"flexion": 90, "rotation": -45}, "shin": {"flexion": 90}},
    "seated_out": {"thigh": {"flexion": 90, "rotation": 60}, "shin": {"flexion": 90}},
    "hip_abd_flex_back": {"thigh": {"flexion": -55, "abduction": 45}},
    "hip_add_flex": {"thigh": {"flexion": 120, "abduction": -30}},
    "twist": {"pelvis": {"rotation": 60}, "spine": {"rotation": 45}, "neck": {"rotation": 84}},
    "twist_r": {"pelvis": {"rotation": -60}, "spine": {"rotation": -45}, "neck": {"rotation": -84}},
    "side_bend_full": {"pelvis": {"side_bend": 40}, "spine": {"side_bend": 44}},
    "side_bend_full_r": {"pelvis": {"side_bend": -40}, "spine": {"side_bend": -44}},
    "forward_full": {"pelvis": {"flexion": 90}, "spine": {"flexion": 84}, "neck": {"flexion": 60}},
    "backward_full": {"pelvis": {"flexion": -45}, "spine": {"flexion": -56}, "neck": {"flexion": -75}},
    "reach_up": {"upper_arm": {"flexion": 180}, "scapula": {"upward": 60, "elevation": 25}},
    "reach_side": {"upper_arm": {"abduction": 180}, "scapula": {"upward": 60, "elevation": 25}},
    "across_chest": {"upper_arm": {"horizontal": 90, "flexion": 80}, "scapula": {"protraction": 25}},
    "across_high": {"upper_arm": {"horizontal": 90, "abduction": 90}, "scapula": {"protraction": 25}},
    "open_chest": {"upper_arm": {"horizontal": -45, "abduction": 90}, "scapula": {"protraction": -20}},
    "arms_back": {"upper_arm": {"flexion": -60}, "scapula": {"protraction": -20, "elevation": -10}},
    "arms_back_in": {"upper_arm": {"flexion": -60, "rotation": 90}, "forearm": {"flexion": 120}},
    "rot_out_90": {"upper_arm": {"abduction": 90, "rotation": -90}, "forearm": {"flexion": 90}},
    "rot_in_90": {"upper_arm": {"abduction": 90, "rotation": 90}, "forearm": {"flexion": 90}},
    "arm_in_body": {"upper_arm": {"abduction": -40, "rotation": 90}, "forearm": {"flexion": 150}},
    "shrug_up": {"upper_arm": {"abduction": 90}, "scapula": {"elevation": 25, "protraction": 25}},
    "hang_wide": {"upper_arm": {"abduction": 160, "flexion": 20}, "scapula": {"elevation": 25}},
    "behind_back": {
        "upper_arm": {"flexion": -40, "abduction": 20, "rotation": 90},
        "forearm": {"flexion": 150},
        "radius": {"supination": -170},
    },
    "overhead_bent": {"upper_arm": {"flexion": 180, "rotation": -60}, "forearm": {"flexion": 150}},
    "elbow_pron": {"forearm": {"flexion": 150}, "radius": {"supination": -170}},
    "elbow_sup": {"forearm": {"flexion": 150}, "radius": {"supination": 10}},
    "elbow_straight_pron": {"forearm": {"flexion": -8}, "radius": {"supination": -170}},
    "fist_flexed": {"hand": {"flexion": 90}, **FIST},
    "fist_extended": {"hand": {"flexion": -115}, **FIST},
    "open_extended": {
        "hand": {"flexion": -115, "deviation": 40},
        "fingers_01": {"flexion": -30},
        "thumb_01": {"flexion": -20},
    },
    "open_flexed": {"hand": {"flexion": 90, "deviation": -25}, "fingers_01": {"flexion": -30}},
    "foot_up_toes_up": {"foot": {"dorsiflexion": 35}, "toes": {"extension": 80}},
    "foot_down_toes_down": {"foot": {"dorsiflexion": -60, "inversion": 35}, "toes": {"extension": -40}},
    "foot_down_toes_up": {"foot": {"dorsiflexion": -60, "inversion": -25}, "toes": {"extension": 80}},
    "neck_spine_fwd": {"neck": {"flexion": 60}, "spine": {"flexion": 84}},
    "neck_spine_back": {"neck": {"flexion": -75}, "spine": {"flexion": -56}},
    "neck_side": {"neck": {"side_bend": 45, "rotation": 84}, "spine": {"side_bend": 44}},
}


def across(direction, step):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    t = np.cross(d, (1.0, 0.0, 0.0) if abs(d[0]) < 0.9 else (0.0, 1.0, 0.0))
    t /= np.linalg.norm(t)
    return np.stack([t / step, np.cross(d, t) / step, d])


def looks(V, F, directions, step):
    return native.looks(V, F, directions, step)


def first_hits(V, F, direction, step):
    return next(looks(V, F, [direction], step))


def picture(V, F, direction, step):
    if not len(F):
        return np.full((1, 1), -1)
    axes = across(direction, step) @ np.ascontiguousarray(np.asarray(V, float).T)
    low = np.floor(axes[:2].min(axis=1, initial=0)).astype(np.int64)
    tall, wide = np.ceil(axes[:2].max(axis=1)).astype(np.int64) - low + 1
    out = np.full((tall, wide), -1)
    native.compiled("rays", "pictured")(axes, np.ascontiguousarray(F, np.int64), low, wide, out)
    met = [np.flatnonzero((out >= 0).any(axis=axis)) for axis in (1, 0)]
    begin = [int(k.min(initial=-o)) for k, o in zip(met, low)]
    return out[tuple(slice(b, k.max(initial=b) + 1) for k, b in zip(met, begin))]


def window(q, F, size, some=None):
    some = np.arange(len(F)) if some is None else some
    keys = pictures.windowed(q.T, F, some, size)
    face, depth, behind = np.full(keys.shape, -1), np.full(keys.shape, np.inf), np.zeros(keys.shape, bool)
    if (hit := keys != native.NONE).any():
        found, bits = keys[hit], int(len(some) - 1).bit_length()
        face[hit], depth[hit] = some[found & ((1 << bits) - 1)], (found >> bits + 1) * 1e-7
        behind[hit] = found >> bits & 1
    return face, depth, behind


def looking(view):
    az, el = np.radians(view["azimuth"]), np.radians(view["elevation"])
    return -np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])


def see_through(V, F, fronts=True):
    from . import gpu

    back = hit = 0
    front = np.zeros(len(F), bool) if fronts else None
    cast = VIEWED | fronts
    for viewed, (face, behind) in zip(VIEWED[cast], gpu.looks(V, F, DIRECTIONS[cast], STEP)):
        if viewed:
            back, hit = back + int(behind.sum()), hit + len(behind)
        if fronts:
            front[face[~behind]] = True
    if back > DOUBT * hit:
        fine = [behind for _, behind in gpu.looks(V, F, DIRECTIONS[VIEWED], FINE_STEP)]
        back = round(hit * np.concatenate(fine).mean())
    return back, hit, front


def seen(V, F, directions=DIRECTIONS, step=SEEN_STEP):
    from . import gpu

    out = np.zeros(len(F), bool)
    for face, behind in gpu.looks(V, F, directions, step):
        out[face[~behind]] = True
    return out


def sweeps(motion):
    from . import limits

    sk, specs = motion.skeleton, {}

    def written(spec):
        return {
            target: {rotation: limits.shared(sk, target, rotation, angle) for rotation, angle in turns.items()}
            for target, turns in spec.items()
        }

    for target, rotations in limits.spans(sk).items():
        for rotation, r in rotations.items():
            low, high = r["limit"]
            for angle in (low, low / 2, high / 2, high):
                if angle:
                    specs[f"{target}.{rotation} {angle:g}"] = {target: {rotation: angle}}
    specs.update({f"combined {name}": spec for name, spec in COMBINED.items()})
    specs = {name: written(spec) for name, spec in specs.items()}
    return {name: motion.solve(spec, name) for name, spec in specs.items()}


def joined(m):
    layers = list(m.layers.values())
    offsets = np.cumsum([0] + [len(la.V) for la in layers[:-1]])
    return (
        np.concatenate([la.V for la in layers]).astype(np.float64),
        np.concatenate([la.joints for la in layers]),
        np.concatenate([la.weights for la in layers]).astype(np.float64),
        np.concatenate([la.F.astype(np.int64) + o for la, o in zip(layers, offsets)]),
    )


def placed(m, matrices):
    """The points of `joined` in a pose, with what it takes of the shapes."""
    from . import pose  # here, not above: see `measured`

    return np.concatenate([pose.skinned(layer, matrices) for layer in m.layers.values()])


_posing = {}  # in a worker of `casting`: the surfaces it poses


def _pose_these(surfaces):
    _posing.update(surfaces)


def _look(asked):
    name, stack = asked
    return _looked(*_posing[name], stack)


def _looked(surface, faces, look, stack):
    return [look(P, faces) for P in surface.each(stack)]


@contextmanager
def casting(surfaces, frames):
    """For `surfaces` {name: (a pose.Skinned, its faces, `look`)} a function of a name and a stack of skin matrices
    (F, J, 4, 4) that gives `look(P, faces)` of the surface in each frame. The threads of `parallel.tmap` ask it for
    their blocks, of so many `frames` in all. With a graphics card they pose while it casts for one of them; compiled,
    each casts for itself. Without either NumPy casts, whose steps are so short that threads wait for each other at
    Python's lock: each block goes to a process of its own, where there are enough of them."""
    from . import gpu, native  # here, not above: see `see_through`

    if gpu.card() or native.cast() or frames <= FEW or parallel.jobs() == 1:
        yield lambda name, stack: _looked(*surfaces[name], stack)
        return
    with parallel.Pool(_pose_these, (surfaces,)) as pool:
        yield lambda name, stack: pool.call(_look, (name, stack))


def _seen_in_bits(P, faces):
    back, hit, front = see_through(P, faces)
    return back, hit, np.packbits(front)


def measured(models, frames, log=print):
    from . import pose

    sk = next(iter(models.values())).skeleton
    meshes = {variant: joined(m) for variant, m in models.items()}
    matrices = {name: pose.skin_matrices(sk, pose.world_matrices(sk, q)) for name, q in frames.items()}
    faces = {v: len(mesh[3]) for v, mesh in meshes.items()}
    items = [(v, matrices[name]) for v in models for name in frames]
    measuring = []

    def measure(todo):
        measuring.append(len(todo))
        blocks, surfaces = [], {v: pose.Surface(m) for v, m in models.items()}
        for v in models:
            stack = [M for w, M in todo if w == v]
            blocks += [(v, np.array(stack[part])) for part in parallel.runs(len(stack), pose.BLOCK)]
        found = parallel.tmap(lambda block: _seen_in_bits(surfaces[block[0]], block[1]), blocks)
        return list(itertools.chain.from_iterable(found))

    found = iter(kept.each("see-through", measure, items, meshes, prune=True))
    if measuring:
        log(f"see-through rays measured in {measuring[0]} postures ({len(items) - measuring[0]} frames kept)")
    counts = {v: {} for v in models}
    seen = {v: np.zeros(n, bool) for v, n in faces.items()}
    fronts = {v: {} for v in models}
    for v in models:
        for name in frames:
            back, hit, front = next(found)
            counts[v][name] = (int(back), int(hit))
            fronts[v][name] = front
            seen[v] |= np.unpackbits(front, count=faces[v]).astype(bool)
    return counts, seen, fronts

import itertools
from contextlib import contextmanager

import numpy as np

from . import kept, parallel

STEP = 0.008
DOUBT, FINE_STEP = 0.001, 0.002
SEEN_STEP = 0.004
FACES = 8_000
FEW = 100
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


def _corners(V, F):
    axes, corners = np.ascontiguousarray(np.asarray(V, float).T), [np.ascontiguousarray(F[:, k]) for k in range(3)]
    return np.array([[axis[corner] for axis in axes] for corner in corners])


def across(direction, step):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    t = np.cross(d, (1.0, 0.0, 0.0) if abs(d[0]) < 0.9 else (0.0, 1.0, 0.0))
    t /= np.linalg.norm(t)
    return np.stack([t / step, np.cross(d, t) / step, d])


def _crossings(corners, direction, step, asked=None):
    axes, count = across(direction, step), corners.shape[2]
    size = FACES if parallel.jobs() == 1 and asked is None else max(count, 1)
    found = [
        _laid(axes @ corners[:, :, some], asked, some.start) for some in parallel.runs(count, size) or [slice(0, 0)]
    ]
    i, j, depth, behind, face = (np.concatenate(part) for part in zip(*found))
    low = j.min(initial=0)
    line = (i - i.min(initial=0)) * (j.max(initial=0) - low + 1) + (j - low)
    return line.astype(np.int64), depth, behind, face


def _laid(corners, asked, first):
    (u0, w0, z0), (u1, w1, z1), (u2, w2, z2) = corners
    i0, i1 = np.ceil(np.minimum(np.minimum(u0, u1), u2)), np.floor(np.maximum(np.maximum(u0, u1), u2))
    j0, j1 = np.ceil(np.minimum(np.minimum(w0, w1), w2)), np.floor(np.maximum(np.maximum(w0, w1), w2))
    e0u, e0w, e1u, e1w = u1 - u0, w1 - w0, u2 - u0, w2 - w0
    area = e0u * e1w - e0w * e1u
    met = (i0 <= i1) & (j0 <= j1) & (np.abs(area) > 1e-12)
    met = np.flatnonzero(met if asked is None else met & asked(i0, i1, j0, j1, area))
    i, j, u, w, e0u, e0w, e1u, e1w, area = (a[met] for a in (i0, j0, u0, w0, e0u, e0w, e1u, e1w, area))
    ni, nj = i1[met] - i + 1, j1[met] - j + 1

    def through(own, i, j):
        qu, qw, a = i - u[own], j - w[own], area[own]
        b1 = (qu * e1w[own] - qw * e1u[own]) / a
        b2 = (e0u[own] * qw - e0w[own] * qu) / a
        inside = np.flatnonzero((b1 >= -1e-9) & (b2 >= -1e-9) & (b1 + b2 <= 1 + 1e-9))
        return np.arange(len(met))[own][inside], i[inside], j[inside], b1[inside], b2[inside]

    more = np.flatnonzero((ni > 1) | (nj > 1))
    count = (ni[more] * nj[more]).astype(np.int64) - 1
    own, n = np.repeat(more, count), np.repeat(nj[more], count)
    k = np.arange(1, len(own) + 1) - np.repeat(np.cumsum(count) - count, count)
    column = np.floor(k / n)
    parts = through(slice(None), i, j), through(own, i[own] + column, j[own] + (k - column * n))
    at, i, j, b1, b2 = (np.concatenate(part) for part in zip(*parts))
    face = met[at]
    z = z0[face]
    depth = np.rint((z + b1 * (z1[face] - z) + b2 * (z2[face] - z)) * 1e7).astype(np.int64)
    return i, j, depth, area[at] > 0, face + first


def _nearest(line, depth, behind, face):
    if not len(line):
        return face, behind
    bits = int(face.max()).bit_length()
    none = np.iinfo(np.int64).max
    least = np.full(int(line.max()) + 1, none)
    np.minimum.at(least, line, ((depth * 2 + behind) << bits) + face)
    least = least[least != none]
    return least & ((1 << bits) - 1), (least >> bits) & 1 == 1


def looks(V, F, directions, step):
    corners, kept_lines = _corners(V, F), {}
    for d in (tuple(np.asarray(d, float).tolist()) for d in directions):
        if (opposite := tuple(-x for x in d)) in kept_lines:
            line, depth, behind, face = kept_lines.pop(opposite)
            yield _nearest(line, -depth, ~behind, face)
        else:
            kept_lines[d] = _crossings(corners, d, step)
            yield _nearest(*kept_lines[d])


def first_hits(V, F, direction, step):
    return next(looks(V, F, [direction], step))


def picture(V, F, direction, step):
    from . import native

    if (pictured := native.compiled("rays", "pictured")) and len(F):
        axes = across(direction, step) @ np.ascontiguousarray(np.asarray(V, float).T)
        low = np.floor(axes[:2].min(axis=1, initial=0)).astype(np.int64)
        tall, wide = np.ceil(axes[:2].max(axis=1)).astype(np.int64) - low + 1
        out = np.full((tall, wide), -1)
        pictured(axes, np.ascontiguousarray(F, np.int64), low, wide, out)
        met = [np.flatnonzero((out >= 0).any(axis=axis)) for axis in (1, 0)]
        begin = [int(k.min(initial=-o)) for k, o in zip(met, low)]
        return out[tuple(slice(b, k.max(initial=b) + 1) for k, b in zip(met, begin))]
    i, j, depth, _, face = _laid(across(direction, step) @ _corners(V, F), None, 0)
    i, j = ((k - k.min(initial=0)).astype(np.int64) for k in (i, j))
    size, bits = (i.max(initial=0) + 1, j.max(initial=0) + 1), len(face).bit_length()
    none = np.iinfo(np.int64).max
    least, last = np.full(size, none), np.arange(len(face))[::-1]
    np.minimum.at(least, (i, j), ((depth - depth.min(initial=0)) << bits) + last)
    out, hit = np.full(size, -1), least != none
    out[hit] = face[::-1][least[hit] & ((1 << bits) - 1)]
    return out


def window(q, F, size):
    from . import native

    out = np.full((size, size), native.NONE)
    if len(F):
        axes, F = np.ascontiguousarray(q.T), np.ascontiguousarray(F, np.int64)
        (i0, i1), (j0, j1) = ((int(np.floor(k[F].min())), int(np.ceil(k[F].max()))) for k in axes[:2])
        wide, bits = j1 - j0 + 1, int(len(F) - 1).bit_length()
        there, back = np.full((2, (i1 - i0 + 1) * wide), native.NONE)
        if cast := native.compiled("rays", "cast"):
            cast(axes, F, (i0, j0), wide, bits, there, back)
        else:
            i, j, depth, behind, face = _laid(_corners(q, F), None, 0)
            line = ((i - i0) * wide + j - j0).astype(np.int64)
            np.minimum.at(there, line, ((depth * 2 + behind) << bits) + face)
        i, j = (slice(max(k, 0), min(k_end + 1, size)) for k, k_end in ((i0, i1), (j0, j1)))
        out[i, j] = there.reshape(-1, wide)[i.start - i0 : i.stop - i0, j.start - j0 : j.stop - j0]
    face, depth, behind = np.full(out.shape, -1), np.full(out.shape, np.inf), np.zeros(out.shape, bool)
    if (hit := out != native.NONE).any():
        keys = out[hit]
        face[hit], depth[hit], behind[hit] = keys & ((1 << bits) - 1), (keys >> bits + 1) * 1e-7, keys >> bits & 1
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


_posing = {}


def _pose_these(surfaces):
    _posing.update(surfaces)


def _look(asked):
    name, stack = asked
    return _looked(*_posing[name], stack)


def _looked(surface, faces, look, stack):
    return [look(P, faces) for P in surface.each(stack)]


@contextmanager
def casting(surfaces, frames):
    from . import gpu, native

    if gpu.card() or native.compiled("rays", "cast") or frames <= FEW or parallel.jobs() == 1:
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
        with casting({v: (s, s.faces, _seen_in_bits) for v, s in surfaces.items()}, len(todo)) as cast:
            return list(itertools.chain.from_iterable(parallel.tmap(lambda block: cast(*block), blocks)))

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

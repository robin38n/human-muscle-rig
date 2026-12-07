"""Rays from outside onto the posed figure: where it shows its inside, and which faces are ever seen (DESIGN §13.7).

Rays run parallel, one every few millimetres across the figure, from 14 directions. The first face a ray meets
is found by projecting the faces onto the plane across the rays: a ray through a face's triangle there meets it
at the depth between its corners, and the nearest such face is the one seen. A ray that meets that face from
behind looks into the figure, which back-face culling leaves empty. See-through counts only the directions of the
views an app gives (DESIGN §23, §36): a camera from 15 degrees below to 60 degrees above the orbit point.
"""

import numpy as np
import yaml

from . import cache, parallel, pose
from .paths import BUILD, RIG

STEP = 0.008  # metres between see-through rays
SEEN_STEP = 0.004  # and between the rays that find the faces seen at rest and in the shots
DIRECTIONS = np.array(
    [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    + [(x, y, z) for x in (1, -1) for y in (1, -1) for z in (1, -1)],
    float,
)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1, keepdims=True)
# rays travelling along d come from a camera at the elevation asin(-d.y): the level ones and those from 35 degrees
# above are an app's views; from straight above or below and from 35 degrees below no app looks
VIEWED = (np.degrees(np.arcsin(-DIRECTIONS[:, 1])) >= -15) & (np.degrees(np.arcsin(-DIRECTIONS[:, 1])) <= 60)
FIST = {"fingers_01": {"flexion": 90}, "fingers_02": {"flexion": 110}, "fingers_03": {"flexion": 80},
        "thumb_01": {"flexion": 50}, "thumb_02": {"flexion": 80}}  # fmt: skip
# the combined sweeps of DESIGN §13.1, beside each single rotation at both ends of its range and halfway
COMBINED = {
    # hip with spine and knee
    "pike": {"thigh": {"flexion": 150}, "spine": {"flexion": 18}},
    "fold_bent": {"thigh": {"flexion": 150}, "spine": {"flexion": 18}, "shin": {"flexion": 160}},
    "squat": {"thigh": {"flexion": 150}, "shin": {"flexion": 160}, "foot": {"dorsiflexion": 35}},
    "back_bend": {"thigh": {"flexion": -65}, "spine": {"flexion": -12}, "neck": {"flexion": -25}},
    "quad_stretch": {"thigh": {"flexion": -65}, "shin": {"flexion": 160}},
    "straddle": {"thigh": {"flexion": 90, "abduction": 90}, "spine": {"flexion": 18}},
    "side_split_lean": {"thigh": {"abduction": 90}, "spine": {"side_bend": 9}},
    "side_split_lean_r": {"thigh": {"abduction": 90}, "spine": {"side_bend": -9}},
    "butterfly": {"thigh": {"flexion": 120, "abduction": 45, "rotation": 60}, "shin": {"flexion": 150}},
    "seated_in": {"thigh": {"flexion": 90, "rotation": -45}, "shin": {"flexion": 90}},
    "seated_out": {"thigh": {"flexion": 90, "rotation": 60}, "shin": {"flexion": 90}},
    "hip_abd_flex_back": {"thigh": {"flexion": -65, "abduction": 45}},
    "hip_add_flex": {"thigh": {"flexion": 120, "abduction": -30}},
    "twist": {"pelvis": {"rotation": 60}, "spine": {"rotation": 10}, "neck": {"rotation": 28}},
    "twist_r": {"pelvis": {"rotation": -60}, "spine": {"rotation": -10}, "neck": {"rotation": -28}},
    "side_bend_full": {"pelvis": {"side_bend": 40}, "spine": {"side_bend": 9}},
    "side_bend_full_r": {"pelvis": {"side_bend": -40}, "spine": {"side_bend": -9}},
    "forward_full": {"pelvis": {"flexion": 90}, "spine": {"flexion": 18}, "neck": {"flexion": 20}},
    "backward_full": {"pelvis": {"flexion": -45}, "spine": {"flexion": -12}, "neck": {"flexion": -25}},
    # shoulder with shoulder blade, elbow and forearm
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
    # wrist with fingers, ankle with toes, neck with spine
    "fist_flexed": {"hand": {"flexion": 90}, **FIST},
    "fist_extended": {"hand": {"flexion": -115}, **FIST},  # the wrist's limit (rig/limits.yaml)
    "open_extended": {
        "hand": {"flexion": -115, "deviation": 40},
        "fingers_01": {"flexion": -30},
        "thumb_01": {"flexion": -20},
    },
    "open_flexed": {"hand": {"flexion": 90, "deviation": -25}, "fingers_01": {"flexion": -30}},
    "foot_up_toes_up": {"foot": {"dorsiflexion": 35}, "toes": {"extension": 80}},
    "foot_down_toes_down": {"foot": {"dorsiflexion": -60, "inversion": 35}, "toes": {"extension": -40}},
    "foot_down_toes_up": {"foot": {"dorsiflexion": -60, "inversion": -25}, "toes": {"extension": 80}},
    "neck_spine_fwd": {"neck": {"flexion": 20}, "spine": {"flexion": 18}},
    "neck_spine_back": {"neck": {"flexion": -25}, "spine": {"flexion": -12}},
    "neck_side": {"neck": {"side_bend": 15, "rotation": 28}, "spine": {"side_bend": 9}},
}


def first_hits(V, F, direction, step):
    """Parallel rays along `direction`, `step` metres apart: the face each ray meets first, for the rays that meet
    one, and whether it meets that face from behind."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    t = np.cross(d, (1.0, 0.0, 0.0) if abs(d[0]) < 0.9 else (0.0, 1.0, 0.0))
    t /= np.linalg.norm(t)
    P = np.asarray(V, float) @ np.stack([t / step, np.cross(d, t) / step, d], axis=1)  # ray units across
    c0, c1, c2 = F[:, 0], F[:, 1], F[:, 2]
    # one coordinate of the corners at a time: the minima and maxima run along flat arrays, not over three corners
    u, w, z = (np.ascontiguousarray(P[:, axis]) for axis in range(3))
    u0, u1, u2, w0, w1, w2 = u[c0], u[c1], u[c2], w[c0], w[c1], w[c2]
    i0 = np.ceil(np.minimum(np.minimum(u0, u1), u2)).astype(np.int64)
    j0 = np.ceil(np.minimum(np.minimum(w0, w1), w2)).astype(np.int64)
    ni = np.maximum(np.floor(np.maximum(np.maximum(u0, u1), u2)).astype(np.int64) - i0 + 1, 0)
    nj = np.maximum(np.floor(np.maximum(np.maximum(w0, w1), w2)).astype(np.int64) - j0 + 1, 0)
    e0u, e0w, e1u, e1w = u1 - u0, w1 - w0, u2 - u0, w2 - w0
    area = e0u * e1w - e0w * e1u  # > 0: the face turns its back on the rays
    count = np.where(np.abs(area) > 1e-12, ni * nj, 0)  # rays through the face's box; edge-on faces meet none
    face = np.repeat(np.arange(len(F)), count)
    k = np.arange(len(face)) - np.repeat(np.cumsum(count) - count, count)
    row, column = np.divmod(k, ni[face])
    i, j = i0[face] + column, j0[face] + row
    qu, qw, a = i - u0[face], j - w0[face], area[face]
    b1 = (qu * e1w[face] - qw * e1u[face]) / a
    b2 = (e0u[face] * qw - e0w[face] * qu) / a
    inside = (b1 >= -1e-9) & (b2 >= -1e-9) & (b1 + b2 <= 1 + 1e-9)
    face, i, j, b1, b2 = face[inside], i[inside], j[inside], b1[inside], b2[inside]
    if not len(face):
        return face, np.zeros(0, bool)
    z0 = z[c0[face]]
    depth = z0 + b1 * (z[c1[face]] - z0) + b2 * (z[c2[face]] - z0)
    ray = (i - i.min()) * (j.max() - j.min() + 1) + (j - j.min())
    behind = area[face] > 0
    # a ray along the rim of the figure meets a front and a back face at one depth: the front one is seen. The order
    # is that of (ray, depth rounded to 1e-7, front first), ties by position: as one integer key, np.round(depth, 7)
    # being rint(depth * 1e7) / 1e7
    micro = np.rint(depth * 1e7)
    low, span = micro.min(), micro.max() - micro.min() + 1
    if np.isfinite(span) and (int(ray.max()) + 1) * int(span) * 2 < 1 << 62:
        order = np.argsort((ray * int(span) + (micro - low).astype(np.int64)) * 2 + behind, kind="stable")
    else:
        order = np.lexsort((behind, np.round(depth, 7), ray))
    first = order[np.r_[True, ray[order][1:] != ray[order][:-1]]]
    return face[first], behind[first]


def see_through(V, F, step=STEP, fronts=True):
    """(rays whose first face is met from behind, rays that meet the figure, both over the directions an app views
    from (VIEWED), and faces met first from the front over all directions). Without `fronts` only the viewed
    directions are cast and the faces are None."""
    back = hit = 0
    front = np.zeros(len(F), bool) if fronts else None
    for d, viewed in zip(DIRECTIONS, VIEWED):
        if not (viewed or fronts):
            continue
        face, behind = first_hits(V, F, d, step)
        if viewed:
            back, hit = back + int(behind.sum()), hit + len(behind)
        if fronts:
            front[face[~behind]] = True
    return back, hit, front


def seen(V, F, directions=DIRECTIONS, step=SEEN_STEP):
    """Faces that some ray from these directions meets first, from the front."""
    out = np.zeros(len(F), bool)
    for d in directions:
        face, behind = first_hits(V, F, d, step)
        out[face[~behind]] = True
    return out


def sweeps(motion):
    """{name: local rotations} of the range sweeps: every rotation of rig/limits.yaml at both ends of its range
    and halfway, both sides at once, and the combined sweeps."""
    specs = {}
    for target, rotations in yaml.safe_load(open(RIG / "limits.yaml", encoding="utf-8"))["limits"].items():
        for rotation, r in rotations.items():
            low, high = r["limit"]
            for angle in (low, low / 2, high / 2, high):
                if angle:
                    specs[f"{target}.{rotation} {angle:g}"] = {target: {rotation: angle}}
    specs.update({f"combined {name}": spec for name, spec in COMBINED.items()})
    return {name: motion.solve(spec, name) for name, spec in specs.items()}


def joined(m):
    """All layers of a model as one mesh: rest positions, joints, weights, faces."""
    layers = list(m.layers.values())
    offsets = np.cumsum([0] + [len(la.V) for la in layers[:-1]])
    return (
        np.concatenate([la.V for la in layers]).astype(np.float64),
        np.concatenate([la.joints for la in layers]),
        np.concatenate([la.weights for la in layers]).astype(np.float64),
        np.concatenate([la.F.astype(np.int64) + o for la, o in zip(layers, offsets)]),
    )


_shared = {}


def _attach(folder):
    _shared.update(parallel.attach(folder))


def _measure(item):
    variant, matrices, fronts = item
    V, J, W, F = (_shared[f"{variant}_{k}"] for k in "VJWF")
    back, hit, front = see_through(pose.skin(V, J, W, matrices), F, fronts=fronts)
    return back, hit, None if front is None else np.packbits(front)


def measure_postings(arrays, items, fronts=True):
    """[(rays met from behind, rays, faces met from the front as packed bits)] of items [(variant, skin matrices)] in
    order, over the meshes `arrays` (`joined` of each variant, by `variant_V` and so on). Items that pose the body
    alike (a hold in a clip) are measured once. Without `fronts` the faces are None (`see_through`)."""
    posed = {(variant, M.tobytes()): (variant, M, fronts) for variant, M in items}
    with parallel.shared(**arrays) as folder:
        found = dict(zip(posed, parallel.imap(_measure, posed.values(), _attach, (folder,))))
    return [found[variant, M.tobytes()] for variant, M in items]


def measured(models, frames, log=print):
    """For models {variant: model.Model} in frames {name: local rotations}: {variant: {frame: (rays met from
    behind, rays)}}, {variant: faces met first from the front in any frame} and {variant: {frame: those faces in the
    frame, packed bits}}. Reused from build/verify/ while models, frames and this code are unchanged."""
    sk = next(iter(models.values())).skeleton
    meshes = {variant: joined(m) for variant, m in models.items()}
    matrices = {name: pose.skin_matrices(sk, pose.world_matrices(sk, q)) for name, q in frames.items()}
    key = cache.key(*cache.sources("rays"), meshes, list(frames), list(matrices.values()), STEP)
    stored, stamp = BUILD / "verify" / "see-through.npz", BUILD / "verify" / "see-through.key"
    faces = {v: len(mesh[3]) for v, mesh in meshes.items()}
    if cache.valid(stamp, key, stored):
        data = np.load(stored)
        counts = {v: dict(zip(frames, map(tuple, data[v].tolist()))) for v in models}
        fronts = {v: dict(zip(frames, data[f"{v}_fronts"])) for v in models}
        return counts, {v: np.unpackbits(data[f"{v}_seen"], count=faces[v]).astype(bool) for v in models}, fronts
    arrays = {f"{v}_{k}": a for v, mesh in meshes.items() for k, a in zip("VJWF", mesh)}
    items = [(v, M) for v in models for M in matrices.values()]
    counts, seen = {v: {} for v in models}, {v: np.zeros(n, bool) for v, n in faces.items()}
    fronts = {v: {} for v in models}
    for (variant, _), name, (back, hit, front) in zip(items, [*frames] * len(models), measure_postings(arrays, items)):
        counts[variant][name] = (back, hit)
        fronts[variant][name] = front
        seen[variant] |= np.unpackbits(front, count=faces[variant]).astype(bool)
    stored.parent.mkdir(parents=True, exist_ok=True)
    np.savez(stored, **{v: np.array([counts[v][f] for f in frames]) for v in models},
             **{f"{v}_seen": np.packbits(seen[v]) for v in models},
             **{f"{v}_fronts": np.array([fronts[v][f] for f in frames]) for v in models})  # fmt: skip
    stamp.write_text(key)
    log(f"see-through rays measured in {len(items)} frames")
    return counts, seen, fronts

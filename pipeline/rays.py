"""Rays from outside onto the posed figure: where it shows its inside, and which faces are ever seen (ADR 13.1).

Rays run parallel, one every few millimetres across the figure, from 14 directions. The first face a ray meets
is found by projecting the faces onto the plane across the rays: a ray through a face's triangle there meets it
at the depth between its corners, and the nearest such face is the one seen. A ray that meets that face from
behind looks into the figure, which back-face culling leaves empty. See-through counts only the directions of the
views an app gives (ADR 23, 36): a camera from 15 degrees below to 60 degrees above the orbit point.
"""

import itertools
from contextlib import contextmanager

import numpy as np

from . import kept, parallel

STEP = 0.008  # metres between see-through rays
# where more than this share meets a face from behind, and the metres between the rays that then say how many: by where
# those of STEP happen to lie one figure reads from 0.11 to 0.18 %, by these from 0.141 to 0.152 % (ADR 36)
DOUBT, FINE_STEP = 0.001, 0.002
SEEN_STEP = 0.004  # and between the rays that find the faces seen at rest and in the shots
FACES = 8_000  # faces that lines are laid through at once by a process that casts alone: they stay in its core's cache
FEW = 100  # frames up to which starting processes to cast in takes longer than casting (`casting`)
DIRECTIONS = np.array(
    [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    + [(x, y, z) for x in (1, -1) for y in (1, -1) for z in (1, -1)],
    float,
)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1, keepdims=True)
# rays travelling along d come from a camera at the elevation asin(-d.y): the level ones and those from 35 degrees
# above are an app's views; from straight above or below and from 35 degrees below no app looks
ELEVATION = (-15, 60)  # degrees, from below to above
_ELEVATIONS = np.degrees(np.arcsin(-DIRECTIONS[:, 1]))
VIEWED = (_ELEVATIONS >= ELEVATION[0]) & (_ELEVATIONS <= ELEVATION[1])
FIST = {"fingers_01": {"flexion": 90}, "fingers_02": {"flexion": 110}, "fingers_03": {"flexion": 80},
        "thumb_01": {"flexion": 50}, "thumb_02": {"flexion": 80}}  # fmt: skip
# sweeps of several rotations, beside each single rotation at both ends of its range and halfway; an angle of the
# spine or the neck is the sum over their joints (limits.shared)
COMBINED = {
    # hip with spine and knee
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
    "neck_spine_fwd": {"neck": {"flexion": 60}, "spine": {"flexion": 84}},
    "neck_spine_back": {"neck": {"flexion": -75}, "spine": {"flexion": -56}},
    "neck_side": {"neck": {"side_bend": 45, "rotation": 84}, "spine": {"side_bend": 44}},
}


def _corners(V, F):
    """The positions of the three corners of every face, (3 corners, 3 axes, faces)."""
    axes, corners = np.ascontiguousarray(np.asarray(V, float).T), [np.ascontiguousarray(F[:, k]) for k in range(3)]
    return np.array([[axis[corner] for axis in axes] for corner in corners])


def across(direction, step):
    """The axes of the lines along `direction`, `step` metres apart: two across them, a step long, and the one along."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    t = np.cross(d, (1.0, 0.0, 0.0) if abs(d[0]) < 0.9 else (0.0, 1.0, 0.0))
    t /= np.linalg.norm(t)
    return np.stack([t / step, np.cross(d, t) / step, d])


def _crossings(corners, direction, step, asked=None):
    """Where the lines along `direction`, `step` metres apart, go through the faces: (line, numbered across the grid;
    depth along the direction in 1e-7 metres; whether the face turns its back on the direction; face). `asked`: which
    faces to look at, told from the first and last line through the box round each both ways (i0, i1, j0, j1) and from
    its area as the direction sees it, below 0 from the front."""
    axes, count = across(direction, step), corners.shape[2]
    size = FACES if parallel.jobs() == 1 and asked is None else max(count, 1)  # threads work better in long steps
    found = [
        _laid(axes @ corners[:, :, some], asked, some.start) for some in parallel.runs(count, size) or [slice(0, 0)]
    ]
    i, j, depth, behind, face = (np.concatenate(part) for part in zip(*found))
    low = j.min(initial=0)
    line = (i - i.min(initial=0)) * (j.max(initial=0) - low + 1) + (j - low)
    return line.astype(np.int64), depth, behind, face


def _laid(corners, asked, first):
    """`_crossings` of the faces with these corners, in ray units across the lines and metres along them, of which the
    first has the number `first`: (line both ways, depth, whether from behind, face)."""
    # one coordinate of one corner of every face at a time
    (u0, w0, z0), (u1, w1, z1), (u2, w2, z2) = corners
    i0, i1 = np.ceil(np.minimum(np.minimum(u0, u1), u2)), np.floor(np.maximum(np.maximum(u0, u1), u2))
    j0, j1 = np.ceil(np.minimum(np.minimum(w0, w1), w2)), np.floor(np.maximum(np.maximum(w0, w1), w2))
    e0u, e0w, e1u, e1w = u1 - u0, w1 - w0, u2 - u0, w2 - w0
    area = e0u * e1w - e0w * e1u  # > 0: the face turns its back on the direction
    met = (i0 <= i1) & (j0 <= j1) & (np.abs(area) > 1e-12)  # edge-on faces meet none
    met = np.flatnonzero(met if asked is None else met & asked(i0, i1, j0, j1, area))
    i, j, u, w, e0u, e0w, e1u, e1w, area = (a[met] for a in (i0, j0, u0, w0, e0u, e0w, e1u, e1w, area))
    ni, nj = i1[met] - i + 1, j1[met] - j + 1

    def through(own, i, j):
        """Of the lines (i, j) in the boxes of the faces met[own], those that go through the face, and where."""
        qu, qw, a = i - u[own], j - w[own], area[own]
        b1 = (qu * e1w[own] - qw * e1u[own]) / a
        b2 = (e0u[own] * qw - e0w[own] * qu) / a
        inside = np.flatnonzero((b1 >= -1e-9) & (b2 >= -1e-9) & (b1 + b2 <= 1 + 1e-9))
        return np.arange(len(met))[own][inside], i[inside], j[inside], b1[inside], b2[inside]

    # the first line of every box, and the others of those that hold more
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
    """On every line that meets a face the one with the least depth, and whether from behind. A line along the rim of
    the figure meets a front and a back face at one depth: the front one is seen; of two alike the first listed."""
    if not len(line):
        return face, behind
    bits = int(face.max()).bit_length()
    none = np.iinfo(np.int64).max
    least = np.full(int(line.max()) + 1, none)
    np.minimum.at(least, line, ((depth * 2 + behind) << bits) + face)
    least = least[least != none]
    return least & ((1 << bits) - 1), (least >> bits) & 1 == 1


def looks(V, F, directions, step):
    """`first_hits` in each of `directions`, one after the other; the rays of two opposite ones run along the same
    lines, which are laid through the faces once."""
    corners, kept_lines = _corners(V, F), {}
    for d in (tuple(np.asarray(d, float).tolist()) for d in directions):
        if (opposite := tuple(-x for x in d)) in kept_lines:
            line, depth, behind, face = kept_lines.pop(opposite)
            yield _nearest(line, -depth, ~behind, face)
        else:
            kept_lines[d] = _crossings(corners, d, step)
            yield _nearest(*kept_lines[d])


def first_hits(V, F, direction, step):
    """Parallel rays along `direction`, `step` metres apart: the face each ray meets first, for the rays that meet
    one, and whether it meets that face from behind."""
    return next(looks(V, F, [direction], step))


def picture(V, F, direction, step):
    """The face that each of the lines along `direction`, `step` metres apart, meets first, as rows and columns across
    it: -1 where it meets none."""
    i, j, depth, _, face = _laid(across(direction, step) @ _corners(V, F), None, 0)
    i, j = ((k - k.min(initial=0)).astype(np.int64) for k in (i, j))
    out = np.full((i.max(initial=0) + 1, j.max(initial=0) + 1), -1)
    nearest_last = np.argsort(-depth, kind="stable")
    out[i[nearest_last], j[nearest_last]] = face[nearest_last]
    return out


def looking(view):
    """The direction in which rays leave the camera of a shot's view (azimuth and elevation in degrees)."""
    az, el = np.radians(view["azimuth"]), np.radians(view["elevation"])
    return -np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])


def see_through(V, F, fronts=True):
    """(rays whose first face is met from behind, rays that meet the figure, both over the directions an app views
    from (VIEWED), and faces met first from the front over all directions). Without `fronts` only the viewed
    directions are cast and the faces are None. Where more than DOUBT are met from behind, near the limits, it is told
    by rays FINE_STEP apart what share they are."""
    from . import gpu  # here, not above: the lighter model, made with first_hits, would be made anew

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
    """Faces that some ray from these directions meets first, from the front."""
    from . import gpu  # here, not above: see `see_through`

    out = np.zeros(len(F), bool)
    for face, behind in gpu.looks(V, F, directions, step):
        out[face[~behind]] = True
    return out


def sweeps(motion):
    """{name: local rotations} of the range sweeps: every rotation of rig/limits.yaml at both ends of its range
    and halfway, both sides and all joints of a chain at once, and the combined sweeps. They measure the model over its
    ranges, also where the rules leave a body less (limits.rules)."""
    from . import limits  # here, not above: see `_measure`

    sk, specs = motion.skeleton, {}

    def written(spec):
        """A chain's angle, the sum over its joints, shared out."""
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
    """All layers of a model as one mesh: rest positions, joints, weights, faces."""
    layers = list(m.layers.values())
    offsets = np.cumsum([0] + [len(la.V) for la in layers[:-1]])
    return (
        np.concatenate([la.V for la in layers]).astype(np.float64),
        np.concatenate([la.joints for la in layers]),
        np.concatenate([la.weights for la in layers]).astype(np.float64),
        np.concatenate([la.F.astype(np.int64) + o for la, o in zip(layers, offsets)]),
    )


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
    """For models {variant: model.Model} in frames {name: local rotations}: {variant: {frame: (rays met from
    behind, rays)}}, {variant: faces met first from the front in any frame} and {variant: {frame: those faces in the
    frame, packed bits}}. Kept per posture while the meshes and what measures them are as they were (kept.each)."""
    from . import pose  # here, not above: the lighter model is made with first_hits and would be made anew for pose

    sk = next(iter(models.values())).skeleton
    meshes = {variant: joined(m) for variant, m in models.items()}
    matrices = {name: pose.skin_matrices(sk, pose.world_matrices(sk, q)) for name, q in frames.items()}
    faces = {v: len(mesh[3]) for v, mesh in meshes.items()}
    items = [(v, matrices[name]) for v in models for name in frames]
    measuring = []

    def measure(todo):  # model by model, as `items` lists them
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

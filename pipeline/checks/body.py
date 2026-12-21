"""Checks on the body in every authored pose and clip frame: deformation, structures kept apart, limbs out of the
trunk, the ends of the joint limits, and left/right symmetry."""

import threading

import numpy as np

from .. import catalog, parallel, pose
from . import keep_worst

STRETCH_LIMIT = (0.35, 2.8)  # a triangle whose area changes beyond this range counts as distorted
# per pose or clip frame: share of triangles that may be distorted or flipped, range of per-structure volume change.
# A frame of a clip is a pose and is judged as one (ADR 36). The shares count folds no view shows (of the 1574
# triangles a hanging knee raise flips, 188 are seen); what shows of a fold is what "see-through" counts. Flipped: a
# hang with hips and knees bent to the ends of their ranges looks right at 1.90 %, while a blade turned up past the
# combined limit looks wrong at 0.94 % and fails see-through
LIMITS = dict.fromkeys(("clip", "pose"), {"distorted": 0.02, "flipped": 0.02, "volume": (0.3, 2.6)})
# the lighter model (ADR 13.6, 36): one surface stretches over armpit and groin where the full model's muscles
# pass through each other; a cell is a patch of that surface, not a closed solid, so there is no volume to keep. A
# hang with hips and knees bent 140 and 150 looks right at 2.34 % flipped, to the ends of their ranges at 4.07 %
# distorted; arms overhead with the blade turned up 60 look wrong at 2.67 % flipped and pass see-through
LITE_LIMITS = dict.fromkeys(("clip", "pose"), {"distorted": 0.041, "flipped": 0.024})
CROSSING = 0.002  # metres a structure may sink into its neighbour before it counts
# share of the facing surface points that may cross in a pose or clip frame, most of them ribs under the intercostals
CONTACT_LIMITS = dict.fromkeys(("clip", "pose"), 0.035)
# metres a limb may reach into the trunk in a pose or clip frame. Upper arm and thigh rest against the body and
# both give way: the hanging upper arm reaches 17 mm into the stretched flank of the side bend. From elbow and
# knee down a limb only touches it: 9 mm where the forearm rests on that flank. Forearms that went into the
# chest at the top of the first chin-up reached 19 mm.
LIMB_LIMITS = {"upper": 0.02, "lower": 0.01}
# at the end of a joint's range: share of the triangles between it and the rest of the body that may be
# distorted or flipped. An arm straight overhead reaches 13 % and 19 %.
JOINT_LIMITS = {"distorted": 0.20, "flipped": 0.22}
# the lighter model, from its first build with a quarter in hand (owner): with the arm
# straight overhead the one surface stretches over the armpit, 29 % of the triangles round the shoulder distorted
LITE_JOINT_LIMITS = {"distorted": 0.36, "flipped": 0.22}
# rotations whose range is that of a bent joint (rig/limits.yaml): their ends are also posed with the joint bent, by
# the given angle of another of its rotations and at the far end of that one's limit
BENT = {"shin": {"rotation": ("flexion", 90)}}


_rest = {}  # id of a layer: its rest positions, faces and cells as last seen, and what `faces` reads of them
_rest_lock = threading.Lock()


def _at_rest(layer):
    """What `faces` measures on a layer in the rest pose: its positions and faces as it computes with them, the
    areas and normals of the faces, the cell of each face and the volume of each cell. Worked out once per layer
    while its rest positions, faces and cells stay as they are."""
    from .. import meshops

    with _rest_lock:
        known = _rest.get(id(layer))
        if known and all(np.array_equal(a, b) for a, b in zip(known[0], (layer.V, layer.F, layer.cell))):
            return known[1]
    V0 = layer.V.astype(np.float64)
    F = layer.F.astype(np.int64)
    n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]])
    cells_of = layer.cell[F[:, 0]]
    vol0 = np.bincount(cells_of, np.einsum("ij,ij->i", V0[F[:, 0]], np.cross(V0[F[:, 1]], V0[F[:, 2]])))
    found = V0, F, meshops.face_areas(V0, F), n0, cells_of, vol0
    with _rest_lock:
        _rest[id(layer)] = ((layer.V.copy(), layer.F.copy(), layer.cell.copy()), found)
        while len(_rest) > 16:  # the layers of the models of a run; older ones are let go
            del _rest[next(iter(_rest))]
    return found


def each_frame(qs, compute):
    """[`compute(q)`] of the frames with local rotations `qs`, each pose of the body once, in threads (NumPy and SciPy
    let go of Python's lock)."""
    unique = {q.tobytes(): q for q in qs}
    found = dict(zip(unique, parallel.tmap(compute, list(unique.values()))))
    return [found[q.tobytes()] for q in qs]


def faces(m, q):
    """One posed frame, face by face over all layers in order: the cell of each face, whether it counts, whether it is
    distorted and whether it has flipped; and the volume change of every structure (cell)."""
    from .. import meshops

    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q))
    cell, counted, distorted, flipped, volume = [], [], [], [], {}
    for layer in m.layers.values():
        V0, F, a0, n0, cells_of, vol0 = _at_rest(layer)
        V1 = pose.skin(V0, layer.joints, layer.weights, matrices)
        ok = a0 > 1e-6  # ignore triangles under 1 mm2: their ratio is noise
        ratio = meshops.face_areas(V1, F) / np.where(ok, a0, 1.0)
        # a triangle that turns against its rest normal (rotated with its dominant joint) has flipped
        n1 = np.cross(V1[F[:, 1]] - V1[F[:, 0]], V1[F[:, 2]] - V1[F[:, 0]])
        R = matrices[layer.joints[F[:, 0], 0], :3, :3]
        turned = np.einsum("ij,ij->i", np.einsum("nij,nj->ni", R, n0), n1) < 0
        cell.append(cells_of)
        counted.append(ok)
        distorted.append(ok & ((ratio < STRETCH_LIMIT[0]) | (ratio > STRETCH_LIMIT[1])))
        flipped.append(ok & turned)
        # volume per structure (all meshes are closed, so the signed volume is meaningful)
        vol1 = np.bincount(cells_of, np.einsum("ij,ij->i", V1[F[:, 0]], np.cross(V1[F[:, 1]], V1[F[:, 2]])))
        for c in np.flatnonzero(vol0):
            volume[int(c)] = float(vol1[c] / vol0[c])
    return *map(np.concatenate, (cell, counted, distorted, flipped)), volume


def limb(skeleton, joint):
    """A joint (index), its in-between joints and every joint below it."""
    return sorted({*skeleton.eases.get(joint, ()), *skeleton.below(joint)})


def between(m, joints):
    """Per face, as `faces` lists them, whether it lies between `joints` (indices) and the rest of the body: it follows
    them neither fully nor not at all."""
    found = []
    for layer in m.layers.values():
        share = (layer.weights * np.isin(layer.joints, joints)).sum(axis=1)[layer.F]
        found.append((share.max(axis=1) > 0.05) & (share.min(axis=1) < 0.95))
    return np.concatenate(found)


def deformation(m, q, around=None):
    """One posed frame: shares of distorted and flipped triangles, and the volume change of every structure. With
    `around` (joint indices) only the tissue `between` those joints and the rest of the body counts."""
    _, counted, distorted, flipped, volume = faces(m, q)
    if around is not None:
        beside = between(m, around)
        counted, distorted, flipped = counted & beside, distorted & beside, flipped & beside
    total = max(int(counted.sum()), 1)
    return int(distorted.sum()) / total, int(flipped.sum()) / total, volume


def check_deformation(m, clips, motion, limits=LIMITS, variant="full", values=None):
    """Triangle distortion, flips and per-structure volume change in sampled clip frames and in every pose.

    Linear blend skinning always folds a little tissue on the inside of a bend, so the limits are
    fractions of all triangles rather than zero; a weighting bug exceeds them by orders of magnitude.
    A frame of a clip is judged as a pose is. Limits without `volume` (the lighter model's) leave the volume out.
    A failure names its value, the limit, the frame and the structure with the most of it.
    """
    cell_name = {i.cell: i.id for i in m.instances}
    frames = _sampled(clips, motion)
    start = {"distorted": (0.0, "", None), "flipped": (0.0, "", None), "volume": (1.0, "", None)}  # value, where, q
    worst = {kind: dict(start) for kind in limits}
    for layer in m.layers.values():
        _at_rest(layer)
    found = each_frame([q for *_, q in frames], lambda q: deformation(m, q))
    for (kind, example, where, q), (distorted, flipped, volume) in zip(frames, found):
        keep_worst(values, example, variant, "distorted", distorted)
        keep_worst(values, example, variant, "flipped", flipped)
        if variant == "full":
            keep_worst(values, example, variant, "volume_low", min(volume.values()))
            keep_worst(values, example, variant, "volume_high", max(volume.values()))
        w = worst[kind]
        if distorted > w["distorted"][0]:
            w["distorted"] = (distorted, where, q)
        if flipped > w["flipped"][0]:
            w["flipped"] = (flipped, where, q)
        cell = max(volume, key=lambda c: abs(np.log(max(volume[c], 1e-9))))
        if abs(np.log(max(volume[cell], 1e-9))) > abs(np.log(w["volume"][0])):
            w["volume"] = (volume[cell], f"{cell_name.get(cell, f'cell {cell}')} in {where}", q)
    problems, details = [], []
    for kind, limit in limits.items():
        w = worst[kind]
        for measure in ("distorted", "flipped"):
            value, where, q = w[measure]
            if value > limit[measure]:
                cells, _, distorted, flipped, _ = faces(m, q)
                cell = int(np.bincount(cells[distorted if measure == "distorted" else flipped]).argmax())
                problems.append(f"{kind}s: {value:.2%} of the triangles {measure} (limit {limit[measure]:.1%}) in "
                                f"{where}, most on {cell_name.get(cell, f'cell {cell}')}")  # fmt: skip
        if "volume" in limit and not limit["volume"][0] <= w["volume"][0] <= limit["volume"][1]:
            low, high = limit["volume"]
            problems.append(f"{kind}s: volume x{w['volume'][0]:.2f} (limit {low:g} to {high:g}) of {w['volume'][1]}")
        volume = f", worst volume x{w['volume'][0]:.2f} ({w['volume'][1]})" if "volume" in limit else ""
        details.append(
            f"{kind}s: distorted {w['distorted'][0]:.2%} ({w['distorted'][1]}), flipped {w['flipped'][0]:.2%} "
            f"({w['flipped'][1]}){volume}"
        )
    return not problems, "; ".join(problems + details)


class Contacts:
    """Surface points of different structures that face each other in the rest pose, followed through poses.

    A point and its partner, which lies within `reach` on its outer side, should keep that order. Where
    the partner ends up below the point's surface, one structure has sunk into the other (or a bone
    shows through the tissue lying on it). Bone against bone is left out: that is what joints do.
    """

    def __init__(self, m, reach=0.004):
        from scipy.spatial import cKDTree

        from .. import meshops

        layers = list(m.layers.values())
        self.m = m
        self.V = np.concatenate([la.V for la in layers]).astype(np.float64)
        self.joints = np.concatenate([la.joints for la in layers])
        self.weights = np.concatenate([la.weights for la in layers])
        self.cell = np.concatenate([la.cell for la in layers])
        offsets = np.cumsum([0] + [len(la.V) for la in layers[:-1]])
        self.F = np.concatenate([la.F.astype(np.int64) + o for la, o in zip(layers, offsets)])
        bone = np.concatenate([np.full(len(la.V), la.name == "bones") for la in layers])
        distance, index = cKDTree(self.V).query(self.V, k=12, distance_upper_bound=reach)
        partner = np.full(len(self.V), -1)
        for k in range(11, 0, -1):  # nearest last, so it wins
            j = np.where(np.isfinite(distance[:, k]), index[:, k], 0)
            ok = np.isfinite(distance[:, k]) & (self.cell[j] != self.cell) & ~(bone & bone[j])
            partner[ok] = j[ok]
        a = np.flatnonzero(partner >= 0)
        b = partner[a]
        normals = meshops.vertex_normals(self.V, self.F)
        outside = np.einsum("ij,ij->i", self.V[b] - self.V[a], normals[a]) > -0.0005
        self.a, self.b = a[outside], b[outside]

    def crossed(self, q):
        """Per pair: how far (metres) the partner lies below the point's surface in a pose; 0 where it does not."""
        from .. import meshops

        sk = self.m.skeleton
        P = pose.skin(self.V, self.joints, self.weights, pose.skin_matrices(sk, pose.world_matrices(sk, q)))
        between = P[self.b] - P[self.a]
        gap = np.einsum("ij,ij->i", between, meshops.vertex_normals(P, self.F)[self.a])
        still_facing = np.linalg.norm(between, axis=1) < 0.02
        return np.where(still_facing, np.maximum(-gap, 0.0), 0.0)


def _sampled(clips, motion):
    """(kind, example, frame, local rotations) of every sixth frame of each clip, from its first, and of every pose:
    the frames the checks of deformation, contacts and follow judge."""
    frames = [("clip", f"clip {c['name']}", f"{c['name']} frame {f}", c["rotations"][f]) for c in clips
              for f in range(0, len(c["times"]), 6)]  # fmt: skip
    return frames + [("pose", f"pose {name}", f"pose {name}", motion.local(name)[0]) for name in motion.poses]


def crossing_share(contacts, q):
    """The share of the facing points that cross in a frame."""
    return float((contacts.crossed(q) > CROSSING).mean())


def most_crossed(contacts, crossing):
    """The two cells that share most of the pairs `crossing` (a mask), the one that sinks first; None without any."""
    pairs = {}
    for pair in zip(contacts.cell[contacts.a[crossing]], contacts.cell[contacts.b[crossing]]):
        pairs[pair] = pairs.get(pair, 0) + 1
    return max(pairs, key=pairs.get, default=None)


def check_contacts(m, clips, motion, values=None):
    """Neighbouring structures keep their order in every pose and clip: none sinks into the next."""
    contacts = Contacts(m)
    name = {i.cell: i.id for i in m.instances}
    frames = _sampled(clips, motion)
    worst = {kind: (0.0, "", None) for kind in CONTACT_LIMITS}  # share, frame, q
    shares = each_frame([q for *_, q in frames], lambda q: crossing_share(contacts, q))
    for (kind, example, where, q), share in zip(frames, shares):
        keep_worst(values, example, "full", "crossing", share)
        if share > worst[kind][0]:
            worst[kind] = (share, where, q)
    described = {}
    for kind, (share, where, q) in worst.items():
        if q is not None and share > 0.0:
            bad = contacts.crossed(q) > CROSSING
            a, b = most_crossed(contacts, bad)
            described[kind] = (float(bad.mean()), where, f"mostly {name[int(a)]} through {name[int(b)]}")
        else:
            described[kind] = (share, where, "")
    problems = [
        f"{kind}s: {described[kind][0]:.2%} of the facing points cross (limit {limit:.1%}) "
        f"in {described[kind][1]}, {described[kind][2]}"
        for kind, limit in CONTACT_LIMITS.items()
        if described[kind][0] > limit
    ]
    detail = "; ".join(
        f"{kind}s: {described[kind][0]:.2%} of the facing points cross ({described[kind][1]}, {described[kind][2]})"
        for kind in CONTACT_LIMITS
    )
    return not problems, "; ".join(problems + [f"{len(contacts.a)} facing points; {detail}"])


class Limbs:
    """How deep the surface points of the limbs (`limbs` in joints.yaml) reach into the trunk in a pose.

    The body is filled in the rest pose on a lattice, and each filled cell goes to the trunk or a limb by its
    nearest vertex; the trunk's cells keep their depth below its surface. A posed limb point is taken back
    into the rest pose by the skinning of the trunk point nearest to it and reads the depth there. Points
    within `joined` of the limb's joint are left out: there limb and trunk are one piece of tissue. Each
    point belongs to the upper part (the limb's joint: upper arm, thigh) or to the lower part (all below it).
    """

    def __init__(self, m, spacing=0.004, step=3):
        from scipy import ndimage
        from scipy.spatial import cKDTree

        from .. import voxel

        sk = m.skeleton
        layers = list(m.layers.values())
        V = np.concatenate([la.V for la in layers]).astype(np.float64)
        joints = np.concatenate([la.joints for la in layers])
        weights = np.concatenate([la.weights for la in layers]).astype(np.float64)
        offsets = np.cumsum([0] + [len(la.V) for la in layers[:-1]])
        F = np.concatenate([la.F.astype(np.int64) + o for la, o in zip(layers, offsets)])
        in_limbs = np.zeros(len(V))
        points, lower = [], []
        for name, spec in (sk.config.get("limbs") or {}).items():
            for joint in sk.joints(name):
                j = sk.index(joint)
                upper, whole = {j, *sk.eases.get(j, ())}, limb(sk, j)
                share = (weights * np.isin(joints, whole)).sum(axis=1)
                in_limbs += share
                apart = np.linalg.norm(V - sk.positions[j], axis=1) > (spec or {}).get("joined", 0.0)
                mine = np.flatnonzero((share > 0.5) & apart)
                points.append(mine)
                lower.append((weights[mine] * np.isin(joints[mine], sorted(set(whole) - upper))).sum(axis=1) > 0.5)
        trunk = in_limbs < 0.5
        self.grid = voxel.Grid.around(V.min(0), V.max(0), spacing, pad=2)
        filled = np.argwhere(ndimage.binary_fill_holes(voxel.voxelize(V, F, self.grid)))
        nearest = cKDTree(V).query(self.grid.world(filled))[1]
        solid = np.zeros(self.grid.shape, bool)
        solid[tuple(filled[trunk[nearest]].T)] = True
        self.depth_field = ndimage.distance_transform_edt(solid) * spacing
        # farther than this from all trunk tissue a point lies outside the trunk: no place in it is deeper
        self.reach = float(self.depth_field.max()) + 0.02
        self.skeleton = m.skeleton
        self.V, self.joints, self.weights = V, joints, weights
        self.cell = np.concatenate([la.cell for la in layers])
        self.trunk = np.flatnonzero(trunk)[::step]  # enough to find the nearest trunk tissue and how it moved
        self.points = np.concatenate(points)
        self.lower = np.concatenate(lower)

    def depth(self, q):
        """Per limb point (`points`): how deep (metres) it lies in the trunk for local joint rotations; 0 outside."""
        from scipy import ndimage
        from scipy.spatial import cKDTree

        sk = self.skeleton
        matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q))

        def moved(pick):
            M = np.einsum("nk,nkij->nij", self.weights[pick], matrices[self.joints[pick]])
            return M, np.einsum("nij,nj->ni", M[:, :3, :3], self.V[pick]) + M[:, :3, 3]

        T, at = moved(self.trunk)
        _, P = moved(self.points)
        distance, nearest = cKDTree(at).query(P, distance_upper_bound=self.reach)
        near = np.isfinite(distance)
        M = T[nearest[near]]
        back = np.linalg.solve(M[:, :3, :3], (P[near] - M[:, :3, 3])[..., None])[..., 0]
        out = np.zeros(len(P))
        out[near] = ndimage.map_coordinates(self.depth_field, self.grid.index(back).T, order=1, cval=0.0)
        return out


def deepest(limbs, q):
    """In a frame, per part of the limbs (upper arm and thigh; from elbow and knee down): the limb point that lies
    deepest in the trunk by its index among `limbs.points`, its depth, and the greatest depth of the part (metres)."""
    depth = limbs.depth(q)
    found = []
    for own in (~limbs.lower, limbs.lower):
        reach = np.where(own, depth, 0.0)
        k = int(np.argmax(reach))
        found.append((k, float(depth[k]), float(reach.max())))
    return found


def check_limbs(m, clips, motion, limbs=None, values=None):
    """No limb reaches into the trunk, in any frame of a clip or any pose: an arm may rest on the body, not enter it."""
    limbs = Limbs(m) if limbs is None else limbs
    name = {i.cell: i.id for i in m.instances}
    frames = [(f"clip {c['name']}", f"{c['name']} frame {f}", c["rotations"][f]) for c in clips
              for f in range(len(c["times"]))]  # fmt: skip
    frames += [(f"pose {pose_name}", f"pose {pose_name}", motion.local(pose_name)[0]) for pose_name in motion.poses]
    worst = dict.fromkeys(LIMB_LIMITS, (0.0, ""))
    for (example, where, _), found in zip(frames, each_frame([q for *_, q in frames], lambda q: deepest(limbs, q))):
        keep_worst(values, example, "full", "limbs_upper", found[0][2])
        keep_worst(values, example, "full", "limbs_lower", found[1][2])
        for part, (k, depth, _) in zip(("upper", "lower"), found):
            if depth > worst[part][0]:
                worst[part] = (depth, f"{where}, {name.get(int(limbs.cell[limbs.points[k]]), 'a limb')}")
    problems = [
        f"{worst[part][1]} {worst[part][0] * 1000:.1f} mm in the trunk (limit {limit * 1000:g})"
        for part, limit in LIMB_LIMITS.items()
        if worst[part][0] > limit
    ]
    detail = (
        f"{len(frames)} poses and frames; upper arm and thigh at most {worst['upper'][0] * 1000:.1f} mm in the trunk "
        f"({worst['upper'][1]}), from elbow and knee down {worst['lower'][0] * 1000:.1f} mm ({worst['lower'][1]})"
    )
    return not problems, "; ".join(problems + [detail])


def outside_limits(motion, ranges):
    """Every angle a pose gives that leaves the range of motion: the poses that ship and those that are only keys."""
    outside = []
    for name, spec in motion.poses.items():
        for joint, rotations in motion.angles(spec, f"pose {name}").items():
            for rotation, angle in rotations.items():
                low, high = ranges.get(joint, {}).get(rotation, {}).get("limit", (-np.inf, np.inf))
                if not low <= angle <= high:
                    outside.append(f"pose {name}: {joint}.{rotation} {angle:g} outside {low:g}..{high:g}")
    return outside


def check_limits(m, motion, joint_limits=JOINT_LIMITS, bent=BENT, trunk=False, limbs=None):
    """Every pose stays inside the range of motion, and the tissue round each joint holds at both ends of it. With
    `trunk`, the rotations of a limb's own joints also keep its upper arm or thigh out of the trunk there (the upper
    arm lay 51 mm in the head at abduction 180).

    A clip only ever passes through its key poses, so the keys count as poses here, public or not. A rotation of
    `bent` is posed at its ends alone and with its joint bent as well.
    """
    from .. import limits

    sk = m.skeleton
    ranges = limits.load(sk)
    outside = outside_limits(motion, ranges)
    used = {key[1] for clip in motion.clips.values() for key in clip["keys"]}
    worst = {"distorted": (0.0, ""), "flipped": (0.0, ""), "trunk": (0.0, "")}
    limbs = (limbs or Limbs(m)) if trunk else None
    tops = [sk.index(joint) for name in sk.config.get("limbs") or {} for joint in sk.joints(name)]
    moved = {j for top in tops for j in sk.below(top)}  # an arm from the upper arm down, a leg from the thigh
    tasks = []
    for joint, rotations in ranges.items():
        if joint.endswith("_l"):  # the mirror image of the right side
            continue
        j = sk.index(joint)
        around = limb(sk, j)
        for rotation, r in rotations.items():
            bends = [{}]
            if (bend := bent.get(joint[:-2] if joint.endswith("_r") else joint, {}).get(rotation)) is not None:
                other, angle = bend
                bends += [{other: angle}, {other: max(rotations[other]["limit"], key=abs)}]
            for angle in r["limit"]:
                if not angle:
                    continue
                for bend in bends:
                    where = f"{joint}.{rotation} {angle:g}" + "".join(f" {k} {v:g}" for k, v in bend.items())
                    q = motion.solve({joint: {rotation: angle, **bend}}, where)
                    tasks.append((where, q, around, j in moved))
    for layer in m.layers.values():
        _at_rest(layer)

    def _eval(task):
        where, q, around, check_trunk = task
        distorted, flipped, _ = deformation(m, q, around)
        depth = float(np.max(np.where(limbs.lower, 0.0, limbs.depth(q)))) if limbs is not None and check_trunk else None
        return where, distorted, flipped, depth

    for where, distorted, flipped, depth in parallel.tmap(_eval, tasks):
        if distorted > worst["distorted"][0]:
            worst["distorted"] = (distorted, where)
        if flipped > worst["flipped"][0]:
            worst["flipped"] = (flipped, where)
        if depth is not None and depth > worst["trunk"][0]:
            worst["trunk"] = (depth, where)
    broken = [key for key in joint_limits if worst[key][0] > joint_limits[key]]
    detail = (
        f"{len(motion.poses)} poses, {len(used)} of them keys of clips; {sum(len(r) for r in ranges.values())} "
        f"rotations; round the joint at most {worst['distorted'][0]:.1%} "
        f"distorted ({worst['distorted'][1]}) and {worst['flipped'][0]:.1%} flipped ({worst['flipped'][1]})"
    )
    if limbs is not None:
        detail += f"; upper arm and thigh at most {worst['trunk'][0] * 1000:.1f} mm in the trunk ({worst['trunk'][1]})"
        if worst["trunk"][0] > LIMB_LIMITS["upper"]:
            broken.append("trunk")
    problems = outside + [
        f"upper arm or thigh {worst[key][0] * 1000:.1f} mm in the trunk at {worst[key][1]}"
        if key == "trunk"
        else f"too many {key} triangles at {worst[key][1]}"
        for key in broken
    ]
    return not problems, "; ".join(problems + [detail])


def check_symmetry(m, patches=()):
    """Every left structure is the exact mirror image of its right twin: positions and weights. So is every
    patch (`patches` of the metadata) on a left structure."""
    worst = 0.0
    twins = [(s.cell, s.id) for s in catalog.load() if s.paired]
    twins += [(p["cell"], f"patch {p['cell']}") for p in patches if p["covering"].endswith("_r")]
    for layer in m.layers.values():
        cells = np.unique(layer.cell)
        for cell, what in twins:
            if cell not in cells:
                continue
            right, left = layer.cell == cell, layer.cell == cell + 1
            if right.sum() != left.sum():
                return False, f"{what}: sides differ in vertex count"
            mirrored = layer.V[left] * np.array([-1, 1, 1], np.float32)
            worst = max(
                worst,
                float(np.abs(mirrored - layer.V[right]).max()),
                float(np.abs(layer.weights[left] - layer.weights[right]).max()),
            )
    return worst < 1e-6, f"max left/right difference {worst:.2e}"

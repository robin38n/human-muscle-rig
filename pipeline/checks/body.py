"""Checks on the body in every authored pose and clip frame: deformation, structures kept apart, limbs out of the
trunk, the ends of the joint limits, and left/right symmetry."""

import threading

import numpy as np

from .. import catalog, parallel, pose

STRETCH_LIMIT = (0.35, 2.8)  # a triangle whose area changes beyond this range counts as distorted
# per pose or clip frame: share of triangles that may be distorted or flipped, range of per-structure volume change.
# A frame of a clip is a pose and is judged as one (DESIGN §36). The shares count folds no view shows (of the 1574
# triangles a hanging knee raise flips, 188 are seen); what shows of a fold is what "see-through" counts. Flipped: a
# hang with hips and knees bent to the ends of their ranges looks right at 1.90 %, while a blade turned up past the
# combined limit looks wrong at 0.94 % and fails see-through
LIMITS = dict.fromkeys(("clip", "pose"), {"distorted": 0.02, "flipped": 0.02, "volume": (0.3, 2.6)})
# the lighter model (DESIGN §13.6, §36): one surface stretches over armpit and groin where the full model's muscles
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
# the lighter model, from its first build with a quarter in hand (owner, 2026-11-19): with the arm
# straight overhead the one surface stretches over the armpit, 29 % of the triangles round the shoulder distorted
LITE_JOINT_LIMITS = {"distorted": 0.36, "flipped": 0.22}
# rotations whose range is that of a bent joint (rig/limits.yaml): their ends are also posed with the joint bent, by
# the given angle of another of its rotations and at the far end of that one's limit
BENT = {"shin": {"rotation": ("flexion", 90)}}


def once(memo, measure, variant, q, compute):
    """`compute()` for the frame with local rotations `q`, once for everyone who asks: `memo`, a dict one verification
    shares among the checks and the record of the examples (record.py), keeps it by measure, model variant and
    rotations. Without a memo nothing is kept."""
    if memo is None:
        return compute()
    key = (measure, variant, q.tobytes())
    if key not in memo:
        memo[key] = compute()
    return memo[key]


_rest = {}  # id of a layer: its rest positions, faces and cells as last seen, and what `deformation` reads of them
_rest_lock = threading.Lock()


def _at_rest(layer):
    """What `deformation` measures on a layer in the rest pose: its positions and faces as it computes with them, the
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


def _fill_memo(memo, measure, variant, qs, compute):
    """Compute unique frames missing from `memo` in parallel (GIL-releasing NumPy/SciPy), preserving determinism."""
    unique = {}
    for q in qs:
        k = (measure, variant, q.tobytes())
        if (memo is None or k not in memo) and k not in unique:
            unique[k] = q
    if not unique:
        return {}
    keys = list(unique)
    vals = parallel.tmap(compute, list(unique.values()))
    got = dict(zip(keys, vals))
    if memo is not None:
        memo.update(got)
    return got


def deformation(m, q, around=None, cells=None):
    """One posed frame: shares of distorted and flipped triangles, and the volume change of every structure.

    With `around` (joint indices) only the tissue between those joints and the rest of the body counts:
    triangles that neither follow them fully nor not at all. A dict `cells` gets, per measure, the count of
    distorted and flipped triangles of each cell.
    """
    from .. import meshops

    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q))
    distorted = flipped = total = 0
    volume = {}
    for layer in m.layers.values():
        V0, F, a0, n0, cells_of, vol0 = _at_rest(layer)
        V1 = pose.skin(V0, layer.joints, layer.weights, matrices)
        a1 = meshops.face_areas(V1, F)
        ok = a0 > 1e-6  # ignore triangles under 1 mm2: their ratio is noise
        if around is not None:
            share = (layer.weights * np.isin(layer.joints, around)).sum(axis=1)[F]
            ok &= (share.max(axis=1) > 0.05) & (share.min(axis=1) < 0.95)
        ratio = a1[ok] / a0[ok]
        stretched = (ratio < STRETCH_LIMIT[0]) | (ratio > STRETCH_LIMIT[1])
        distorted += int(stretched.sum())
        total += int(ok.sum())
        # a triangle that turns against its rest normal (rotated with its dominant joint) has flipped
        n1 = np.cross(V1[F[:, 1]] - V1[F[:, 0]], V1[F[:, 2]] - V1[F[:, 0]])
        R = matrices[layer.joints[F[:, 0], 0], :3, :3]
        turned = np.einsum("ij,ij->i", np.einsum("nij,nj->ni", R, n0), n1)[ok] < 0
        flipped += int(turned.sum())
        if cells is not None:
            for measure, bad in (("distorted", stretched), ("flipped", turned)):
                count = cells.setdefault(measure, {})
                for cell, n in zip(*np.unique(layer.cell[F[ok][bad, 0]], return_counts=True)):
                    count[int(cell)] = count.get(int(cell), 0) + int(n)
        # volume per structure (all meshes are closed, so the signed volume is meaningful)
        vol1 = np.bincount(cells_of, np.einsum("ij,ij->i", V1[F[:, 0]], np.cross(V1[F[:, 1]], V1[F[:, 2]])))
        for cell in np.flatnonzero(vol0):
            volume[int(cell)] = float(vol1[cell] / vol0[cell])
    return distorted / max(total, 1), flipped / max(total, 1), volume


def check_deformation(m, clips, motion, limits=LIMITS, memo=None, variant="full"):
    """Triangle distortion, flips and per-structure volume change in sampled clip frames and in every pose.

    Linear blend skinning always folds a little tissue on the inside of a bend, so the limits are
    fractions of all triangles rather than zero; a weighting bug exceeds them by orders of magnitude.
    A frame of a clip is judged as a pose is. Limits without `volume` (the lighter model's) leave the volume out.
    A failure names its value, the limit, the frame and the structure with the most of it.
    """
    cell_name = {i.cell: i.id for i in m.instances}
    frames = [
        ("clip", f"{clip['name']} frame {frame}", clip["rotations"][frame])
        for clip in clips
        for frame in range(0, len(clip["times"]), 6)
    ]
    frames += [("pose", f"pose {name}", motion.local(name)[0]) for name in motion.poses]
    start = {"distorted": (0.0, "", None), "flipped": (0.0, "", None), "volume": (1.0, "", None)}  # value, where, q
    worst = {kind: dict(start) for kind in limits}
    for layer in m.layers.values():
        _at_rest(layer)
    local_cache = _fill_memo(memo, "deformation", variant, [q for _, _, q in frames], lambda q: deformation(m, q))
    for kind, where, q in frames:
        key = ("deformation", variant, q.tobytes())
        distorted, flipped, volume = memo[key] if memo is not None else local_cache[key]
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
                counted = {}
                deformation(m, q, cells=counted)
                cell = max(counted[measure], key=counted[measure].get)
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


def crossing_share(contacts, q):
    """The share of the facing points that cross in a frame."""
    return float((contacts.crossed(q) > CROSSING).mean())


def check_contacts(m, clips, motion, memo=None):
    """Neighbouring structures keep their order in every pose and clip: none sinks into the next."""
    contacts = Contacts(m)
    name = {i.cell: i.id for i in m.instances}
    frames = [
        ("clip", f"{clip['name']} frame {frame}", clip["rotations"][frame])
        for clip in clips
        for frame in range(0, len(clip["times"]), 6)
    ]
    frames += [("pose", f"pose {pose_name}", motion.local(pose_name)[0]) for pose_name in motion.poses]
    worst = {kind: (0.0, "", None) for kind in CONTACT_LIMITS}  # share, frame, q
    local_cache = _fill_memo(memo, "crossing", "full", [q for _, _, q in frames], lambda q: crossing_share(contacts, q))
    for kind, where, q in frames:
        key = ("crossing", "full", q.tobytes())
        share = memo[key] if memo is not None else local_cache[key]
        if share > worst[kind][0]:
            worst[kind] = (share, where, q)
    described = {}
    for kind, (share, where, q) in worst.items():
        if q is not None and share > 0.0:
            bad = contacts.crossed(q) > CROSSING
            pairs = {}
            for a, b in zip(contacts.cell[contacts.a[bad]], contacts.cell[contacts.b[bad]]):
                pairs[(a, b)] = pairs.get((a, b), 0) + 1
            a, b = max(pairs, key=pairs.get)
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
                upper = {j, *sk.eases.get(j, ())}
                limb = set(upper)
                for k, parent in enumerate(sk.parents):  # parents come before their children
                    if parent in limb:
                        limb.add(k)
                share = (weights * np.isin(joints, sorted(limb))).sum(axis=1)
                in_limbs += share
                apart = np.linalg.norm(V - sk.positions[j], axis=1) > (spec or {}).get("joined", 0.0)
                mine = np.flatnonzero((share > 0.5) & apart)
                points.append(mine)
                lower.append((weights[mine] * np.isin(joints[mine], sorted(limb - upper))).sum(axis=1) > 0.5)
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


def check_limbs(m, clips, motion, memo=None, limbs=None):
    """No limb reaches into the trunk, in any frame of a clip or any pose: an arm may rest on the body, not enter it."""
    limbs = Limbs(m) if limbs is None else limbs
    name = {i.cell: i.id for i in m.instances}
    frames = [(f"{clip['name']} frame {f}", clip["rotations"][f]) for clip in clips for f in range(len(clip["times"]))]
    frames += [(f"pose {pose_name}", motion.local(pose_name)[0]) for pose_name in motion.poses]
    worst = dict.fromkeys(LIMB_LIMITS, (0.0, ""))
    local_cache = _fill_memo(memo, "limbs", "full", [q for _, q in frames], lambda q: deepest(limbs, q))
    for where, q in frames:
        key = ("limbs", "full", q.tobytes())
        found = memo[key] if memo is not None else local_cache[key]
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
    moved = set()
    for name in sk.config.get("limbs") or {}:  # an arm from the upper arm down, a leg from the thigh
        moved |= {sk.index(joint) for joint in sk.joints(name)}
    for k, parent in enumerate(sk.parents):  # parents come before their children
        if parent in moved:
            moved.add(k)
    tasks = []
    for joint, rotations in ranges.items():
        if joint.endswith("_l"):  # the mirror image of the right side
            continue
        j = sk.index(joint)
        limb = {j, *sk.eases.get(j, ())}
        for k, parent in enumerate(sk.parents):  # parents come before their children
            if parent in limb:
                limb.add(k)
        around = sorted(limb)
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

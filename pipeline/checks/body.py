"""Checks on the body in every authored pose and clip frame: deformation, structures kept apart, limbs out of the
trunk, the ends of the joint limits, and left/right symmetry."""

import itertools

import numpy as np

from .. import catalog, parallel, pose
from . import TIE, keep_worst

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


def _volumes(V, F, cells_of):
    """Six times the volume of every cell, about the middle of its own faces: the source's small muscles of hand and
    foot have an open edge here and there, which counts for the more the farther from there it is measured."""
    A, B, C = (V[F[:, k]] for k in range(3))
    count = np.maximum(np.bincount(cells_of), 1)
    middle = np.stack([np.bincount(cells_of, (A + B + C)[:, axis]) / 3 / count for axis in range(3)], axis=1)[cells_of]
    return np.bincount(cells_of, np.einsum("ij,ij->i", A - middle, np.cross(B - middle, C - middle)))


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
    found = V0, F, meshops.face_areas(V0, F), n0, cells_of, _volumes(V0, F, cells_of)
    with _rest_lock:
        _rest[id(layer)] = ((layer.V.copy(), layer.F.copy(), layer.cell.copy()), found)
        while len(_rest) > 16:  # the layers of the models of a run; older ones are let go
            del _rest[next(iter(_rest))]
    return found


def each_frame(qs, compute):
    """[`compute(q)`] of the frames with local rotations `qs`, each pose of the body once, in threads (NumPy and SciPy
    let go of Python's lock)."""
    unique = {q.tobytes(): q for q in qs}
    if not unique:
        return []
    stack = pose.skin_matrices(skeleton, pose.world_matrices(skeleton, np.array(list(unique.values()))))
    blocks = [stack[k : k + pose.BLOCK] for k in range(0, len(stack), pose.BLOCK)]
    found = dict(zip(unique, itertools.chain.from_iterable(parallel.tmap(compute, blocks))))
    return [found[q.tobytes()] for q in qs]


def _corners(P, F):
    """The corners of the faces F at the positions P, each as its three coordinates."""
    axes = [np.ascontiguousarray(P[:, a]) for a in range(3)]
    return [[axis[F[:, k]] for axis in axes] for k in range(3)]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _across(a, b, c):
    """Of faces by their corners: the normals, twice as long as the faces are large."""
    return _cross([q - p for p, q in zip(a, b)], [q - p for p, q in zip(a, c)])


class Faces:
    """The faces of a model in posed frames against the rest pose, listed by the joint that carries them (`cell`: the
    cell of each; `counted`: whether its ratio is no noise, a triangle over 1 mm2)."""

    def __init__(self, m, surface=None):
        self.surface = surface = surface or pose.Surface(m)
        self.skeleton = m.skeleton
        lead = surface.joints[surface.faces[:, 0], 0]
        order = np.argsort(lead, kind="stable")
        self.F = np.asfortranarray(surface.faces[order])
        ends = np.searchsorted(lead[order], np.arange(len(m.skeleton.names) + 1))
        self.carried = [(j, slice(a, b)) for j, (a, b) in enumerate(zip(ends, ends[1:])) if a < b]
        self.cell = surface.cell[self.F[:, 0]]
        corners = _corners(surface.V, self.F)
        self.normals = np.array(_across(*corners))
        area = np.sqrt(_dot(self.normals, self.normals)) / 2
        self.counted = area > 1e-6
        self.area = np.where(self.counted, area, 1.0)
        of, self.solids = surface.cell[surface.faces[:, 0]], {}
        for c in (int(c) for layer in m.layers.values() for c in np.unique(layer.cell[layer.F[:, 0]])):
            own, faces = np.unique(surface.faces[of == c], return_inverse=True)
            if volume := self._volume(surface.V[own], faces):
                self.solids[c] = own, faces, volume
        self.volume = np.array([volume for *_, volume in self.solids.values()])

    @staticmethod
    def _volume(P, faces):
        """Six times what the faces enclose: the tetrahedra from them to the origin (all meshes are closed)."""
        a, b, c = (P[faces[:, k]] for k in range(3))
        return np.bincount(np.zeros(len(faces), int), np.einsum("ij,ij->i", a, np.cross(b, c)))[0]

    def judged(self, P, matrices):
        """Of a frame with the vertices at P and these skin matrices, per face whether it is distorted and whether it
        has flipped, and the volume change of every structure (cell)."""
        corners = _corners(P, self.F)
        n = _across(*corners)
        ratio = np.sqrt(_dot(n, n)) / 2 / self.area
        distorted = self.counted & ((ratio < STRETCH_LIMIT[0]) | (ratio > STRETCH_LIMIT[1]))
        # a triangle that turns against its rest normal (rotated with its dominant joint) has flipped
        n1 = np.cross(V1[F[:, 1]] - V1[F[:, 0]], V1[F[:, 2]] - V1[F[:, 0]])
        R = matrices[layer.joints[F[:, 0], 0], :3, :3]
        turned = np.einsum("ij,ij->i", np.einsum("nij,nj->ni", R, n0), n1) < 0
        cell.append(cells_of)
        counted.append(ok)
        distorted.append(ok & ((ratio < STRETCH_LIMIT[0]) | (ratio > STRETCH_LIMIT[1])))
        flipped.append(ok & turned)
        vol1 = _volumes(V1, F, cells_of)
        for c in np.flatnonzero(vol0):
            volume[int(c)] = float(vol1[c] / vol0[c])
    return *map(np.concatenate, (cell, counted, distorted, flipped)), volume


def limb(skeleton, joint):
    """A joint (index), its in-between joints and every joint below it."""
    return sorted({*skeleton.eases.get(joint, ()), *skeleton.below(joint)})


def check_deformation(m, clips, motion, limits=LIMITS, variant="full", values=None, faces=None):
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
    faces = faces or Faces(m)
    found = each_frame(m.skeleton, [q for *_, q in frames], lambda stack: [faces.shares(f) for f in faces(stack)])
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
        if "volume" not in limits[kind]:
            continue
        cell = max(volume, key=lambda c: abs(np.log(max(volume[c], 1e-9))))
        if abs(np.log(max(volume[cell], 1e-9))) > abs(np.log(max(w["volume"][0], 1e-9))):
            w["volume"] = (volume[cell], f"{cell_name.get(cell, f'cell {cell}')} in {where}", q)
    problems, details = [], []
    for kind, limit in limits.items():
        w = worst[kind]
        for measure in ("distorted", "flipped"):
            value, where, q = w[measure]
            if value > limit[measure]:
                distorted, flipped, _ = faces.of(q)
                cell = int(np.bincount(faces.cell[distorted if measure == "distorted" else flipped]).argmax())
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

    def __init__(self, m, surface=None, reach=0.004):
        from scipy import sparse
        from scipy.spatial import cKDTree

        from .. import meshops

        self.surface = surface = surface or pose.Surface(m)
        self.skeleton, self.cell = m.skeleton, surface.cell
        V, F = surface.V, surface.faces
        bone = np.concatenate([np.full(len(la.V), la.name == "bones") for la in m.layers.values()])
        distance, index = cKDTree(V).query(V, k=12, distance_upper_bound=reach)
        partner = np.full(len(V), -1)
        for k in range(11, 0, -1):  # nearest last, so it wins
            j = np.where(np.isfinite(distance[:, k]), index[:, k], 0)
            ok = np.isfinite(distance[:, k]) & (self.cell[j] != self.cell) & ~(bone & bone[j])
            partner[ok] = j[ok]
        a = np.flatnonzero(partner >= 0)
        b = partner[a]
        normals = meshops.vertex_normals(V, F)
        outside = np.einsum("ij,ij->i", V[b] - V[a], normals[a]) > -0.0005
        self.a, self.b = a[outside], b[outside]
        # the faces round the points, and which of them make up the normal of each (meshops.vertex_normals)
        round_them = np.isin(F, self.a)
        faces = np.flatnonzero(round_them.any(axis=1))
        self.F = np.asfortranarray(F[faces])
        corner, face = np.nonzero(round_them[faces].T)
        point = np.searchsorted(self.a, self.F[face, corner])
        shape = len(self.a), len(faces)
        self.round = sparse.coo_matrix((np.ones(len(face)), (point, face)), shape=shape).tocsr()
        self.one = np.zeros(len(self.a), np.int64)
        self.one[point] = face  # the last of them

    def __call__(self, stack):
        """Per frame of a stack of skin matrices (F, J, 4, 4) and per pair how far (metres) the partner lies below the
        point's surface; 0 where it does not."""
        return [self._crossed(P) for P in self.surface.each(stack)]

    def _crossed(self, P):
        between = P[self.b] - P[self.a]
        across = np.stack(_across(*_corners(P, self.F)), axis=1)
        normals = self.round @ across
        length = np.linalg.norm(normals, axis=1)
        lost = np.flatnonzero(length < 1e-12)  # on a paper-thin edge the normals of its faces cancel out: one of them
        normals[lost] = across[self.one[lost]]
        length[lost] = np.linalg.norm(normals[lost], axis=1)
        normals[length < 1e-12], length[length < 1e-12] = (0.0, 1.0, 0.0), 1.0
        gap = np.einsum("ij,ij->i", between, normals / length[:, None])
        still_facing = np.linalg.norm(between, axis=1) < 0.02
        return np.where(still_facing, np.maximum(-gap, 0.0), 0.0)

    def crossed(self, q):
        """The same in the pose with local rotations q."""
        return self(pose.skin_matrices(self.skeleton, pose.world_matrices(self.skeleton, q[None])))[0]


def _sampled(clips, motion):
    """(kind, example, frame, local rotations) of every sixth frame of each clip, from its first, and of every pose:
    the frames the checks of deformation, contacts and follow judge."""
    frames = [("clip", f"clip {c['name']}", f"{c['name']} frame {f}", c["rotations"][f]) for c in clips
              for f in range(0, len(c["times"]), 6)]  # fmt: skip
    return frames + [("pose", f"pose {name}", f"pose {name}", motion.local(name)[0]) for name in motion.poses]


def most_crossed(contacts, crossing):
    """The two cells that share most of the pairs `crossing` (a mask), the one that sinks first; None without any."""
    pairs = {}
    for pair in zip(contacts.cell[contacts.a[crossing]], contacts.cell[contacts.b[crossing]]):
        pairs[pair] = pairs.get(pair, 0) + 1
    return max(pairs, key=pairs.get, default=None)


def check_contacts(m, clips, motion, values=None, contacts=None):
    """Neighbouring structures keep their order in every pose and clip: none sinks into the next."""
    contacts = contacts or Contacts(m)
    name = {i.cell: i.id for i in m.instances}
    frames = _sampled(clips, motion)
    worst = {kind: (0.0, "", None) for kind in CONTACT_LIMITS}  # share, frame, q
    shares = each_frame(m.skeleton, [q for *_, q in frames],
                        lambda stack: [float((c > CROSSING).mean()) for c in contacts(stack)])  # fmt: skip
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

    def __init__(self, m, surface=None, spacing=0.004, step=3):
        from scipy import ndimage, sparse
        from scipy.spatial import cKDTree

        from .. import voxel

        sk = m.skeleton
        surface = surface or pose.Surface(m)
        V, F, joints, weights = surface.V, surface.faces, surface.joints, surface.weights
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
        filled = np.argwhere(ndimage.binary_fill_holes(voxel.voxelize(V, F, self.grid, chunk=100_000)))
        nearest = cKDTree(V).query(self.grid.world(filled))[1]
        solid = np.zeros(self.grid.shape, bool)
        solid[tuple(filled[trunk[nearest]].T)] = True
        box = [slice(own.min() - 1, own.max() + 2) for own in np.nonzero(solid)]  # outside it nothing lies in the trunk
        self.corner = [own.start for own in box]
        self.depth_field = ndimage.distance_transform_edt(solid[tuple(box)]) * spacing
        # farther than this from all trunk tissue a point lies outside the trunk: no place in it is deeper
        self.reach = float(self.depth_field.max()) + 0.02
        self.skeleton, self.surface, self.cell = sk, surface, surface.cell
        self.trunk = near = np.flatnonzero(trunk)[::step]  # enough to find the nearest trunk tissue and how it moved
        self.points = np.concatenate(points)
        self.lower = np.concatenate(lower)
        own = np.concatenate([near, self.points])  # the trunk's vertices, then the limbs'
        self.moving = pose.Skinned(sk, V[own], joints[own], weights[own])
        rows = np.repeat(np.arange(len(near)), joints.shape[1]), joints[near].ravel()
        self.carries = sparse.csr_matrix((weights[near].ravel(), rows), shape=(len(near), len(sk.names)))

    def __call__(self, stack):
        """Per frame of a stack of skin matrices (F, J, 4, 4) and per limb point (`points`): how deep (metres) it lies
        in the trunk; 0 outside."""
        return [self._depth(P, matrices) for P, matrices in zip(self.moving.each(stack), stack)]

    def _read(self, rest):
        """The depth below the trunk's surface at places in the rest pose."""
        from scipy import ndimage

        index = self.grid.index(rest) - self.corner
        return ndimage.map_coordinates(self.depth_field, index.T, order=1, cval=0.0)

    def _moved(self, vertices, matrices):
        """The matrices that carry these vertices, and where they lie."""
        joints, weights = self.surface.joints[vertices], self.surface.weights[vertices]
        M = np.einsum("nk,nkij->nij", weights, matrices[joints])
        return M, np.einsum("nij,nj->ni", M[:, :3, :3], self.surface.V[vertices]) + M[:, :3, 3]

    def _depth(self, P, matrices):
        from scipy.spatial import cKDTree

        at, P = np.ascontiguousarray(P[: len(self.trunk)]), P[len(self.trunk) :]
        out = np.zeros(len(P))
        low, high = at.min(axis=0) - self.reach, at.max(axis=0) + self.reach
        close = np.flatnonzero(np.all((P > low) & (P < high), axis=1))
        # a tree split in the middle of its boxes: built and asked sooner than a balanced one
        tree = cKDTree(at, leafsize=32, balanced_tree=False, compact_nodes=False)
        distance, nearest = tree.query(P[close], distance_upper_bound=self.reach)
        near = np.isfinite(distance)
        close, nearest = close[near], nearest[near]
        # back into the rest pose by the skinning of the trunk's vertex, whose own place it keeps
        turn = (self.carries @ matrices[:, :3, :3].reshape(len(matrices), 9))[nearest].T.reshape(3, 3, -1)
        x, y, z = turn[:, 0], turn[:, 1], turn[:, 2]
        off = (P[close] - at[nearest]).T
        across = _cross(y, z), _cross(z, x), _cross(x, y)
        back = np.stack([_dot(row, off) for row in across], axis=1) / _dot(x, across[0])[:, None]
        out[close] = depth = self._read(self.surface.V[self.trunk[nearest]] + back)
        # what `deepest` picks from: of each part the deepest points, and the first of all where a part has none
        lower, top = self.lower[close], close == 0
        for own in (lower, ~lower):
            top |= own & (depth > 0) & (depth >= depth[own].max(initial=0.0) - TIE)
        if top.any():
            M, _ = self._moved(self.trunk[nearest[top]], matrices)
            _, P = self._moved(self.points[close[top]], matrices)
            out[close[top]] = self._read(np.linalg.solve(M[:, :3, :3], (P - M[:, :3, 3])[..., None])[..., 0])
        return out

    def depth(self, q):
        """The same for local joint rotations q."""
        return self(pose.skin_matrices(self.skeleton, pose.world_matrices(self.skeleton, q[None])))[0]


def deepest(limbs, depth):
    """In a frame with these depths of the limb points (`Limbs`), per part of the limbs (upper arm and thigh; from elbow
    and knee down): the limb point that lies deepest in the trunk by its index among `limbs.points`, its depth, and the
    greatest depth of the part (metres)."""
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
    depths = each_frame(m.skeleton, [q for *_, q in frames], lambda stack: [deepest(limbs, d) for d in limbs(stack)])
    for (example, where, _), found in zip(frames, depths):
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


def check_limits(m, motion, joint_limits=JOINT_LIMITS, bent=BENT, trunk=False, limbs=None, faces=None):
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
    limbs, faces, beside = (limbs or Limbs(m)) if trunk else None, faces or Faces(m), {}
    tops = [sk.index(joint) for name in sk.config.get("limbs") or {} for joint in sk.joints(name)]
    moved = {j for top in tops for j in sk.below(top)}  # an arm from the upper arm down, a leg from the thigh
    tasks = []
    for joint, rotations in ranges.items():
        if joint.endswith("_l"):  # the mirror image of the right side
            continue
        j = sk.index(joint)
        beside[j] = faces.between(limb(sk, j))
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
                    tasks.append((where, q, j))
    for (where, _, j), judged in zip(tasks, each_frame(sk, [q for _, q, _ in tasks], faces)):
        distorted, flipped, _ = faces.shares(judged, beside[j])
        if distorted > worst["distorted"][0]:
            worst["distorted"] = (distorted, where)
        if flipped > worst["flipped"][0]:
            worst["flipped"] = (flipped, where)
    if limbs is not None:
        near = [(where, q) for where, q, j in tasks if j in moved]
        depths = each_frame(sk, [q for _, q in near], lambda stack: [deepest(limbs, d)[0][2] for d in limbs(stack)])
        for (where, _), depth in zip(near, depths):
            if depth > worst["trunk"][0]:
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

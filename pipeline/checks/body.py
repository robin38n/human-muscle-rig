"""Checks on the body in every authored pose and clip frame: deformation, structures kept apart, one part of a muscle
over another, limbs out of the trunk, the ends of the joint limits, and left/right symmetry."""

import copy
import itertools

import numpy as np
from scipy import ndimage

from .. import catalog, native, parallel, pose, rays
from . import TIE, keep_worst

STRETCH_LIMIT = (0.35, 2.8)  # a triangle whose area changes beyond this range counts as distorted
# per pose or clip frame: share of triangles that may be distorted or flipped, range of per-structure volume change.
# A frame of a clip is a pose and is judged as one (ADR 36). The shares count folds no view shows (of the 1574
# triangles a hanging knee raise flips, 188 are seen); what shows of a fold is what "see-through" counts. Flipped: a
# hang with hips and knees bent to the ends of their ranges looks right at 1.90 %, while a blade turned up past the
# combined limit looks wrong at 0.94 % and fails see-through
LIMITS = dict.fromkeys(("clip", "pose"), {"distorted": 0.02, "flipped": 0.02, "volume": (0.3, 2.6)})
# the lighter model (ADR 13.1, 36): one surface stretches over armpit and groin where the full model's muscles
# pass through each other; a cell is a patch of that surface, not a closed solid, so there is no volume to keep. A
# hang with hips and knees bent 140 and 150 looks right at 2.34 % flipped, to the ends of their ranges at 4.07 %
# distorted; arms overhead with the blade turned up 60 look wrong at 2.67 % flipped and pass see-through
LITE_LIMITS = dict.fromkeys(("clip", "pose"), {"distorted": 0.041, "flipped": 0.024})
CROSSING = 0.002  # metres a structure may sink into its neighbour before it counts
# share of the facing surface points that may cross in a pose or clip frame, most of them ribs under the intercostals
CONTACT_LIMITS = dict.fromkeys(("clip", "pose"), 0.035)
# metres a limb may reach into the trunk, the lighter model's solid (Limbs), in a pose or clip frame. Upper arm and
# thigh rest against the body and both give way: the hanging upper arm reaches 21.6 mm into the stretched flank of the
# side bend, one laid across the chest at 80 and 40 past the middle 35.5 mm into the breast muscle, a thigh bent 145
# with the trunk upright 36 mm into the belly, and all look right; an arm across the chest at 60 lies 62 mm in it and
# looks sunk into it. From elbow and knee down a limb only touches the trunk: 10.4 mm where the forearm rests on that
# flank; an arm drawn in 15 reaches 49 mm with the forearm, which looks wrong.
LIMB_LIMITS = {"upper": 0.036, "thigh": 0.037, "lower": 0.012}
TURNED = 0.5  # share by which the way back may change the distance of a limb's point from what it is read by (`Limbs`)
FILLED = 0.2  # share by which the volume a lattice holds of a closed surface may differ from the surface's own
# metres further than at rest from what is beneath it at which a point of a broad muscle (`laid` in rig/joints.yaml)
# stands off it, with the arm of its side over the shoulder and under it, and the share of such points that the inner
# side of one may have. Strung over the ribs in straight lines, latissimus stood out like a wing with up to 5.4 % of it
# off, the arm at 100 to 160 (hers 4 to 6 in a hang); laid over them it has 1.1 there. With the arm lower it crosses
# from the flank to the arm as the back wall of the armpit does: up to 23 mm off, which looks right.
OFF, LYING_LIMIT = (0.018, 0.024), 0.04
# share of an app's looks at a muscle laid round the trunk that meet what it lies on up to THROUGH metres before it, and
# metres between the looks, which go round the trunk as if it stood, from its own place: a muscle that faces the floor
# is hardly looked at. Up to 5.7 % over 394 motions, at rest none; latissimus drawn in by 10 mm has 6 to 8, by 15 mm 13
# to 15. While sinking in cost it too little (laid.CONTACT), ribs came through beside the spine in a hang in over 20 %,
# which no other check saw
THROUGH_LIMIT, THROUGH, LOOKS = 0.07, 0.03, 0.003
POINTS = 60  # points the inner side needs for a share of them to say something: the rhomboids' has 24
COVERED = {"serratus_anterior"}  # not judged: it leaves the ribs with the blade, and what comes through it lies covered
FREE = 0.010  # metres off the trunk, at rest, from which on a muscle that goes on to the arm lies on nothing
# The first part of a muscle lies over the edge of the second, and so much of the second may show in it on one side,
# apart from the rest: a seam bent sideways sheds up to 9 mm2, which looks right; 65 mm2 beside the spine look wrong.
OVER = "trapezius_lower", "trapezius_middle"
FLECK_LIMIT, FLECK_STEP = 20e-6, 0.001
# at the end of a joint's range: share of the triangles between it and the rest of the body that may be
# distorted or flipped. An arm straight overhead reaches 13 % and 19 %.
JOINT_LIMITS = {"distorted": 0.20, "flipped": 0.22}
# the lighter model, from its first build with a quarter in hand (owner): with the arm
# straight overhead the one surface stretches over the armpit, 29 % of the triangles round the shoulder distorted
LITE_JOINT_LIMITS = {"distorted": 0.36, "flipped": 0.22}
# the rotations that reach an end of their range only with others moved (rig/limits.yaml, `together` and `contact`), and
# how a body gets there; what is still in the way gives way by itself (limits.Together.settled)
WITH = {
    ("scapula", "upward", 1): [{"upper_arm": {"abduction": 30}}],
    ("upper_arm", "horizontal", 1): [{"upper_arm": {"abduction": 80}}],
    ("upper_arm", "abduction", -1): [{"upper_arm": {"flexion": 80}}],
    ("upper_arm", "abduction", 1): [{"upper_arm": {"rotation": 60}}],
    ("upper_arm", "rotation", 1): [{"upper_arm": {"abduction": 80}}],
    ("thigh", "flexion", -1): [{"thigh": {"abduction": 30, "rotation": 25}}],
    ("thigh", "flexion", 1): [{"thigh": {"abduction": 8}, "shin": {"flexion": 120}}],
    ("thigh", "abduction", -1): [{"thigh": {"flexion": 60}}],
    ("thigh", "abduction", 1): [{"thigh": {"flexion": 45, "rotation": 20}}],
    ("shin", "rotation", -1): [{"shin": {"flexion": 90}}, {"shin": {"flexion": 160}}],
    ("shin", "rotation", 1): [{"shin": {"flexion": 90}}, {"shin": {"flexion": 160}}],
    ("foot", "dorsiflexion", 1): [{"shin": {"flexion": 60}}],
}
# how far a pose may lie past a rule (degrees), whose angles are fitted to its holds, and a frame, read back from its
# joints' rotations between two poses; and past what two contact shapes may overlap (metres): the capsules stand for the
# body to 10 mm, and how deep a limb lies in the trunk is measured on the surface (check_limbs)
BETWEEN, SHAPES = 0.5, 0.010


def _volumes(V, F, cells_of):
    """Six times the volume of every cell, about the middle of its own faces: the source's small muscles of hand and
    foot have an open edge here and there, which counts for the more the farther from there it is measured."""
    A, B, C = (V[F[:, k]] for k in range(3))
    count = np.maximum(np.bincount(cells_of), 1)
    middle = np.stack([np.bincount(cells_of, (A + B + C)[:, axis]) / 3 / count for axis in range(3)], axis=1)[cells_of]
    return np.bincount(cells_of, np.einsum("ij,ij->i", A - middle, np.cross(B - middle, C - middle)))


def each_frame(skeleton, qs, compute):
    """What `compute` gives for each of the frames with local rotations `qs`, each pose of the body once: it takes the
    skin matrices of a block of frames (F, J, 4, 4) and gives a list. In threads (NumPy and SciPy let go of Python's
    lock)."""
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
        self.lead, self.cell = lead[order].astype(np.int64), surface.cell[self.F[:, 0]].astype(np.int64)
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
        self.count = 3 * np.maximum(np.bincount(self.cell), 1)  # corners of the faces of each cell

    @staticmethod
    def _volume(P, faces):
        """Six times what the faces enclose."""
        return _volumes(P, faces, np.zeros(len(faces), int))[0]

    def only(self, own):
        """The same of the faces `own` (a mask) alone, for `folded`."""
        out = copy.copy(self)
        vertices, F = np.unique(self.F[own], return_inverse=True)
        out.F = np.asfortranarray(F.reshape(-1, 3))
        out.surface = pose.Skinned(
            self.skeleton, *(a[vertices] for a in (self.surface.V, self.surface.joints, self.surface.weights))
        )
        out.normals, out.counted, out.area = self.normals[:, own], self.counted[own], self.area[own]
        ends = np.r_[0, np.cumsum(own)]
        carried = [(j, slice(int(ends[s.start]), int(ends[s.stop]))) for j, s in self.carried]
        out.carried = [(j, s) for j, s in carried if s.start < s.stop]
        return out

    def folded(self, stack):
        """Of each frame of a stack of skin matrices (F, J, 4, 4): per face whether it is distorted and whether it has
        flipped."""
        return [self._folded(_corners(P, self.F), M)[:2] for P, M in zip(self.surface.each(stack), stack)]

    def _folded(self, corners, matrices):
        """What `folded` says of the faces with these corners, and the normals of the faces, twice their size."""
        n = _across(*corners)
        ratio = np.sqrt(_dot(n, n)) / 2 / self.area
        distorted = self.counted & ((ratio < STRETCH_LIMIT[0]) | (ratio > STRETCH_LIMIT[1]))
        # a triangle that turns against its rest normal (rotated with its dominant joint) has flipped
        turned = np.empty_like(self.normals)
        for j, own in self.carried:
            turned[:, own] = matrices[j, :3, :3] @ self.normals[:, own]
        return distorted, self.counted & (_dot(turned, n) < 0), n

    def judged(self, P, matrices):
        """Of a frame with the vertices at P and these skin matrices, per face whether it is distorted and whether it
        has flipped, and the volume change of every structure (cell)."""
        distorted, flipped, enclosed = (self._compared if native.folded() else self._compared_by_numpy)(P, matrices)
        volume = dict(zip(self.solids, (enclosed[list(self.solids)] / self.volume).tolist()))
        low, high = min(volume.values()) + TIE, max(volume.values()) - TIE
        for c in [c for c, v in volume.items() if v <= low or v >= high]:
            own, faces, at_rest = self.solids[c]
            volume[c] = float(self._volume(self.surface.skinned(own, matrices), faces) / at_rest)
        return distorted, flipped, volume

    def _compared(self, P, matrices):
        """Per face whether it is distorted and whether it has flipped, and six times what each cell's enclose."""
        distorted, flipped = np.empty((2, len(self.F)), bool)
        middle, enclosed = np.empty((len(self.count), 3)), np.empty(len(self.count))
        P, turns = np.ascontiguousarray(P), np.ascontiguousarray(matrices[:, :3, :3])
        at_rest = self.normals, self.area, self.counted, self.lead, self.cell
        native.folded()(P, self.F, len(self.F), *at_rest, turns, *STRETCH_LIMIT, self.count, len(self.count),
                        distorted, flipped, middle, enclosed)  # fmt: skip
        return distorted, flipped, enclosed

    def _compared_by_numpy(self, P, matrices):
        corners = _corners(P, self.F)
        distorted, flipped, n = self._folded(corners, matrices)
        middle = [
            (np.bincount(self.cell, a + b + c) / self.count)[self.cell] for a, b, c in zip(*corners)
        ]  # as _volumes
        inside = _dot([a - m for a, m in zip(corners[0], middle)], n)
        return distorted, flipped, np.bincount(self.cell, inside)

    def __call__(self, stack):
        """`judged` of each frame of a stack of skin matrices (F, J, 4, 4)."""
        return [self.judged(P, matrices) for P, matrices in zip(self.surface.each(stack), stack)]

    def of(self, q):
        """`judged` of the pose with local rotations q."""
        return self(pose.skin_matrices(self.skeleton, pose.world_matrices(self.skeleton, q[None])))[0]

    def between(self, joints):
        """Per face whether it lies between `joints` (indices) and the rest of the body: it follows them neither fully
        nor not at all."""
        share = (self.surface.weights * np.isin(self.surface.joints, joints)).sum(axis=1)[self.F]
        return (share.max(axis=1) > 0.05) & (share.min(axis=1) < 0.95)

    def shares(self, judged, beside=True):
        """Of a frame as `judged`: shares of distorted and flipped triangles, of those `beside` a joint alone where
        that mask (`between`) is given, and the volume change of every structure."""
        distorted, flipped, volume = judged
        total = max(int((self.counted & beside).sum()), 1)
        return int((distorted & beside).sum()) / total, int((flipped & beside).sum()) / total, volume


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


def solid(m, spacing):
    """(lattice, whether each of its cells lies inside) of a model's body in the rest pose.

    Only a closed surface has an inside: an open edge, or a lattice that holds another volume than the surface does,
    raises a ValueError, since a body left hollow lets every limb pass.
    """
    from .. import meshops, voxel

    layers = list(m.layers.values())
    offsets = np.cumsum([0] + [len(la.V) for la in layers[:-1]])
    V, F = meshops.weld(np.concatenate([la.V for la in layers]).astype(np.float64),
                        np.concatenate([la.F.astype(np.int64) + o for la, o in zip(layers, offsets)]))  # fmt: skip
    if any(edges := meshops.edge_stats(F)):
        raise ValueError(f"the body cannot be filled: its surface has {edges[0]} open, {edges[1]} non-manifold edges")
    grid = voxel.Grid.around(V.min(0), V.max(0), spacing, pad=2)
    inside = voxel.voxelize(V, F, grid)
    held, own = float(inside.sum()) * spacing**3, meshops.volume(V, F)
    if abs(held - own) > FILLED * own:
        raise ValueError(f"the body cannot be filled: the lattice holds {held:.4f} m3 of its {own:.4f} m3")
    return grid, inside


class Limbs:
    """How deep the surface points of the limbs (`limbs` in joints.yaml) reach into the trunk in a pose.

    The body is the inside of `closed` (`solid`), a model whose one surface closes round it with its cavities: the
    lighter one. The full model has no inside of its own, since small muscles of hand and foot have open edges and the
    face lets the outside into the chest. Each cell of the body in the rest pose goes to the trunk or a limb by its
    nearest vertex; the trunk's cells keep their depth below its surface. A posed limb point is taken back
    into the rest pose by the skinning of the trunk point nearest to it and reads the depth there. By the
    trunk's own structures alone, those that lie mostly on it: by the head of triceps on the blade a kneecap
    5 cm off the body lay 23 mm in it. And only where the way back keeps the distance between the two
    (TURNED): tissue between joints that are turned far apart shrinks, and one 3 cm off was read 86 mm deep.
    Points within `joined` of the limb's joint are left out: there limb and trunk are one piece of tissue. Each
    point belongs to one part: `upper` (the limb's joint, an upper arm), `thigh` or `lower` (all below it);
    `parts`: {part: which of the points are of it}.
    """

    def __init__(self, m, closed=None, surface=None, spacing=0.004):
        from scipy import ndimage, sparse
        from scipy.spatial import cKDTree

        sk = m.skeleton
        surface = surface or pose.Surface(m)
        V, joints, weights = surface.V, surface.joints, surface.weights
        in_limbs = np.zeros(len(V))
        points, part = [], []
        for name, spec in (sk.config.get("limbs") or {}).items():
            for joint in sk.joints(name):
                j = sk.index(joint)
                upper, whole = {j, *sk.helpers(j)}, sk.limb(j)
                share = (weights * np.isin(joints, whole)).sum(axis=1)
                in_limbs += share
                apart = np.linalg.norm(V - sk.positions[j], axis=1) > (spec or {}).get("joined", 0.0)
                mine = np.flatnonzero((share > 0.5) & apart)
                points.append(mine)
                below = (weights[mine] * np.isin(joints[mine], sorted(set(whole) - upper))).sum(axis=1) > 0.5
                part.append(np.where(below, "lower", "thigh" if name == "thigh" else "upper"))
        trunk = in_limbs < 0.5
        self.grid, inside = solid(closed or m, spacing)
        cells = np.argwhere(inside)
        nearest = cKDTree(V).query(self.grid.world(cells), workers=parallel.cores())[1]
        inside[tuple(cells[~trunk[nearest]].T)] = False
        box = [slice(own.min() - 1, own.max() + 2) for own in np.nonzero(inside)]  # nothing of the trunk is outside
        self.corner = [own.start for own in box]
        self.depth_field = ndimage.distance_transform_edt(inside[tuple(box)]) * spacing
        # farther than this from all trunk tissue a point lies outside the trunk: no place in it is deeper
        self.reach = float(self.depth_field.max()) + 0.02
        self.skeleton, self.surface, self.cell = sk, surface, surface.cell
        which = np.unique(surface.cell, return_inverse=True)[1]
        of_trunk = (np.bincount(which, in_limbs > 0.5) / np.bincount(which) < 0.5)[which]
        self.trunk = near = np.flatnonzero(trunk & of_trunk)
        self.order = native.beside(V[near])
        self.points, part = np.concatenate(points), np.concatenate(part)
        self.turn = native.beside(V[self.points])
        self.parts = {name: part == name for name in LIMB_LIMITS}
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
        at, P = P[: len(self.trunk)], P[len(self.trunk) :]
        out = np.zeros(len(P))
        nearest = native.nearest(at, self.order, P, self.reach, self.turn)
        close = np.flatnonzero(nearest >= 0)
        nearest = nearest[close]
        # back into the rest pose by the skinning of the trunk's vertex, whose own place it keeps
        turn = (self.carries @ matrices[:, :3, :3].reshape(len(matrices), 9))[nearest].T.reshape(3, 3, -1)
        x, y, z = turn[:, 0], turn[:, 1], turn[:, 2]
        off = (P[close] - at[nearest]).T
        distance = np.sqrt((off * off).sum(axis=0))
        across = _cross(y, z), _cross(z, x), _cross(x, y)
        back = np.stack([_dot(row, off) for row in across], axis=1) / _dot(x, across[0])[:, None]
        turned = np.abs(np.linalg.norm(back, axis=1) - distance) < TURNED * distance + TIE
        out[close] = depth = np.where(turned, self._read(self.surface.V[self.trunk[nearest]] + back), 0.0)
        # what `deepest` picks from: of each part the deepest points, and the first of all where a part has none
        top = close == 0
        for part in self.parts.values():
            own = part[close]
            top |= own & (depth > 0) & (depth >= depth[own].max(initial=0.0) - TIE)
        top &= turned
        if top.any():
            M, _ = self._moved(self.trunk[nearest[top]], matrices)
            _, P = self._moved(self.points[close[top]], matrices)
            out[close[top]] = self._read(np.linalg.solve(M[:, :3, :3], (P - M[:, :3, 3])[..., None])[..., 0])
        return out

    def depth(self, q):
        """The same for local joint rotations q."""
        return self(pose.skin_matrices(self.skeleton, pose.world_matrices(self.skeleton, q[None])))[0]


def deepest(limbs, depth):
    """In a frame with these depths of the limb points (`Limbs`), per part of the limbs (LIMB_LIMITS): the limb point
    that lies deepest in the trunk, by its index among `limbs.points`, and its depth (metres)."""
    found = {}
    for part, own in limbs.parts.items():
        reach = np.where(own, depth, 0.0)
        k = int(np.argmax(reach))
        found[part] = (k, float(reach[k]))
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
        for part, (k, depth) in found.items():
            keep_worst(values, example, "full", f"limbs_{part}", depth)
            if depth > worst[part][0]:
                worst[part] = (depth, f"{where}, {name.get(int(limbs.cell[limbs.points[k]]), 'a limb')}")
    problems = [
        f"{worst[part][1]} {worst[part][0] * 1000:.1f} mm in the trunk (limit {limit * 1000:g})"
        for part, limit in LIMB_LIMITS.items()
        if worst[part][0] > limit
    ]
    detail = f"{len(frames)} poses and frames; in the trunk at most " + ", ".join(
        f"{of} {worst[part][0] * 1000:.1f} mm ({worst[part][1]})"
        for part, of in (("upper", "an upper arm"), ("thigh", "a thigh"), ("lower", "a limb from elbow or knee down"))
    )
    return not problems, "; ".join(problems + [detail])


def _come_through(P, faces, U, below):
    """For each of the faces of a muscle, of points P (frames, n, 3), how many looks of an app's views meet it from
    outside in every frame, and how many of those meet a face of what it lies on (`below`, of points U) at most THROUGH
    metres before it."""
    if (count := native.through()) is None:
        return _come_through_by_numpy(P, faces, U, below)
    looks, late = np.zeros((2, len(P), len(faces)), np.int64)
    P, U = (np.ascontiguousarray(X.transpose(0, 2, 1)) for X in (P, U))
    faces, below = (np.ascontiguousarray(F, np.int64) for F in (faces, below))
    for direction in rays.DIRECTIONS[rays.VIEWED]:
        axes = rays.across(direction, LOOKS)
        own, under = axes @ P, axes @ U
        count(len(P), own, own.shape[2], faces, len(faces), under, under.shape[2], below, len(below), THROUGH * 1e7,
              looks, late)  # fmt: skip
    return looks, late


def _come_through_by_numpy(P, faces, U, below):
    """`_come_through` where nothing compiles. The frames of a block go through each step at once: a step for each held
    up the other threads."""
    frames = len(P)

    def corners(X, F):
        """Those of the faces in every frame, one frame after the other, and the frame of each."""
        all_ = (F + X.shape[1] * np.arange(frames)[:, None, None]).reshape(-1, 3)
        return rays._corners(X.reshape(-1, 3), all_), np.repeat(np.arange(frames), len(F))

    (own, of), (under, of_under) = corners(P, faces), corners(U, below)
    # only what comes that near the muscle can be met so shortly before it
    spread = own.reshape(3, 3, frames, -1)
    low, high = spread.min(axis=(0, 3)) - THROUGH - 1e-6, spread.max(axis=(0, 3)) + THROUGH + 1e-6
    near = ((under.max(axis=0) >= low[:, of_under]) & (under.min(axis=0) <= high[:, of_under])).all(axis=0)
    both, of = np.concatenate([own, under[:, :, near]], axis=2), np.concatenate([of, of_under[near]])
    count = frames * len(faces)  # the muscle's, before the others

    def asked(i0, i1, j0, j1, area):
        """The faces seen from the front, and of those beneath the ones on whose lines the muscle has any."""
        front = (area < 0) & (i0 <= i1) & (j0 <= j1)
        mine, theirs = np.flatnonzero(front[:count]), np.flatnonzero(front[count:]) + count
        if not len(mine):
            return np.zeros(len(front), bool)
        first = [int(i0[mine].min()), int(j0[mine].min())]
        size = int(i1[mine].max()) - first[0] + 2, int(j1[mine].max()) - first[1] + 2
        # how many of the muscle's boxes hold each line of each frame, and how many of the lines up to each are in one
        a, b = (of[mine] * size[0] + (i[mine] - first[0]).astype(np.int64) for i in (i0, i1))
        c, d = ((j[mine] - first[1]).astype(np.int64) for j in (j0, j1))
        held = np.zeros(frames * size[0] * size[1], np.int64)
        for i, j, way in ((a, c, 1), (b + 1, c, -1), (a, d + 1, -1), (b + 1, d + 1, 1)):
            held += way * np.bincount(i * size[1] + j, minlength=len(held))
        upto = np.zeros((frames * size[0] + 1, size[1] + 1), np.int64)
        held = held.reshape(-1, size[1]).cumsum(axis=0).cumsum(axis=1) > 0
        upto[1:, 1:] = held.cumsum(axis=0).cumsum(axis=1)
        a, b = (np.clip(i[theirs] - first[0] + more, 0, size[0]).astype(np.int64) for i, more in ((i0, 0), (i1, 1)))
        c, d = (np.clip(j[theirs] - first[1] + more, 0, size[1]).astype(np.int64) for j, more in ((j0, 0), (j1, 1)))
        a, b = a + of[theirs] * size[0], b + of[theirs] * size[0]
        front[theirs] = upto[b, d] - upto[a, d] - upto[b, c] + upto[a, c] > 0
        return front

    looks, late = np.zeros((2, count), np.int64)
    for direction in rays.DIRECTIONS[rays.VIEWED]:
        line, depth, _, face = rays._crossings(both, direction, LOOKS, asked)
        line += of[face] * (line.max(initial=0) + 1)
        place = line * 10**9 + depth - depth.min(initial=0)  # one after the other along every line, in 1e-7 metres
        own, other = face < count, face >= count
        looks += np.bincount(face[own], minlength=count)
        before = np.sort(place[other])
        if len(before):
            last = np.searchsorted(before, place[own]) - 1
            near = (last >= 0) & (place[own] - before[last] < THROUGH * 1e7)
            late += np.bincount(face[own][near], minlength=count)
    return looks.reshape(frames, -1), late.reshape(frames, -1)


class Lying:
    """How the broad muscles laid over others (`laid` in rig/joints.yaml) lie on them in posed frames, each side of the
    body alone: the share of the points of their inner sides that are OFF further from it than at rest, by where the arm
    of that side is; and of those that go round the trunk the share of the looks at them that meet it before them."""

    def __init__(self, m):
        from scipy.spatial import cKDTree

        layers = list(m.layers.values())
        V, N, joints, weights, cell = (
            np.concatenate([getattr(la, name) for la in layers]) for name in ("V", "N", "joints", "weights", "cell")
        )
        ends = np.cumsum([0, *(len(la.V) for la in layers)])
        F = np.concatenate([la.F.astype(np.int64) + end for la, end in zip(layers, ends)])

        def of(ids, side):
            here = [i.cell for i in m.instances if i.structure.id in ids and i.side in (side, "m")]
            return np.flatnonzero(np.isin(cell, here))

        self.skeleton = m.skeleton
        # (name, its points, what it lies on, the order of that (native.beside); which of the points are its inner
        # side, metres between the two at rest; its faces that show at rest and those of what it lies on, or None)
        self.muscles = []
        for name, spec in m.skeleton.config["binding"].get("laid", {}).get("sheets", {}).items():
            if "poses" in spec or name in COVERED:  # the first are not laid by the arm
                continue
            for side in "rl":
                own, under = of(spec.get("muscles", [name]), side), of(spec["under"], side)
                laid_on = under
                away, nearest = cKDTree(V[under]).query(V[own])
                inner = np.einsum("ij,ij->i", V[under][nearest] - V[own], N[own]) > 0.5 * away
                if "begins" in spec:  # it lies on the trunk up to the armpit, and an arm may come before it
                    laid_on = of(spec["begins"]["from"], side)
                    inner &= cKDTree(V[laid_on]).query(V[own])[0] < FREE
                if inner.sum() < POINTS:
                    continue
                shows = None
                if spec.get("trunk"):
                    faces = np.searchsorted(own, F[np.isin(F[:, 0], own)])
                    below = np.searchsorted(under, F[np.isin(F[:, 0], laid_on)])
                    faces = faces[~inner[faces].any(axis=1)]
                    P, on = (V[k][None] - m.skeleton.positions[m.skeleton.index("spine_05")] for k in (own, under))
                    shows = faces[_come_through(P, faces, on, below)[1][0] == 0], below
                moving = [pose.Skinned(m.skeleton, V[k], joints[k], weights[k]) for k in (own, under)]
                order = native.beside(V[under])
                self.muscles.append((f"{name}_{side}", *moving, order, np.flatnonzero(inner), away[inner], shows))

    def raised(self, stack, side):
        """Per frame whether the arm of a side points up from its shoulder, as the trunk stands."""
        sk = self.skeleton
        shoulder, elbow, trunk = (sk.index(name) for name in (f"upper_arm_{side}", f"forearm_{side}", "spine_05"))
        way = sk.positions[elbow] - sk.positions[shoulder]
        return np.einsum("fab,b,fa->f", stack[:, shoulder, :3, :3], way, stack[:, trunk, :3, 1]) > 0

    def __call__(self, stack):
        """Per frame of a stack of skin matrices (F, J, 4, 4): (the greatest share of one that stands off, its name) and
        (the greatest share of the looks at one that meet what it lies on first, its name)."""
        worst = [[(0.0, ""), (0.0, "")] for _ in stack]
        for name, own, under, order, inner, away, shows in self.muscles:
            off = np.where(self.raised(stack, name[-1]), *OFF)
            trunk = self.skeleton.index("spine_05")
            turns, places = stack[:, trunk, :3, :3], stack[:, trunk, :3] @ [*self.skeleton.positions[trunk], 1.0]
            shares, stood = np.zeros((2, len(stack))), []
            for f, (P, on) in enumerate(zip(own.each(stack), under.each(stack))):
                apart = P[inner] - on[native.nearest(on, order, P[inner], np.inf)]
                shares[0, f] = (np.linalg.norm(apart, axis=1) - away > off[f]).mean()
                if shows:  # the looks go round the trunk as if it stood, however and wherever the body lies
                    stood.append(((P - places[f]) @ turns[f], (on - places[f]) @ turns[f]))
            for part in parallel.runs(len(stood), max(parallel.BLOCK // len(shows[1]), 1)) if stood else ():
                P, on = map(np.stack, zip(*stood[part]))
                looks, late = _come_through(P, shows[0], on, shows[1])
                shares[1, part] = late.sum(axis=1) / np.maximum(looks.sum(axis=1), 1)
            for f, both in enumerate(shares.T.tolist()):
                worst[f] = [max(one, (share, name)) for one, share in zip(worst[f], both)]
        return worst


def check_lying(m, clips, motion, values=None, lying=None):
    """The broad muscles lie on what is beneath them in every pose and clip: none stands off the body like a wing, and
    what one lies on does not come through it."""
    frames = _sampled(clips, motion)
    found = each_frame(m.skeleton, [q for *_, q in frames], lying or Lying(m))
    worst = [(0.0, "", "")] * 2
    for (_, example, where, _), both in zip(frames, found):
        for k, (value, (share, name)) in enumerate(zip(("standing_off", "come_through"), both)):
            keep_worst(values, example, "full", value, share)
            if share > worst[k][0]:
                worst[k] = share, name, where
    stands = f"of the inner side of a broad muscle stand {OFF[0] * 1000:g} mm further off than at rest "
    stands += f"({OFF[1] * 1000:g} with the arm under the shoulder)"
    ok, said = True, []
    for (share, name, where), limit, what in zip(
        worst, (LYING_LIMIT, THROUGH_LIMIT), (stands, "of the looks at one meet what it lies on first")
    ):
        ok &= share <= limit
        said.append(f"{share:.1%} {what}" + (f" ({name}, {where})" if name else ""))
        said[-1] += "" if share <= limit else f" (limit {limit:.0%})"
    return ok, f"{len(frames)} poses and frames; at most " + "; ".join(said)


def flecks(P, F, under, step=FLECK_STEP):
    """Square metres of the faces `under` (a mask) that show apart from the rest of them, seen from behind."""
    seen = rays.picture(P, F, (0.0, 0.0, 1.0), step)
    islands, _ = ndimage.label(under[seen] & (seen >= 0), np.ones((3, 3)))
    areas = np.bincount(islands.ravel())[1:]
    return float(areas.sum() - areas.max(initial=0)) * step**2


def check_flecks(m, clips, motion):
    """The part of a muscle that another part of it lies over (OVER) does not come through that in flecks, seen from
    behind the trunk, however and wherever the body lies, in every pose and clip."""
    layer, trunk = m.layers["muscles"], m.skeleton.index("spine_05")
    cell, of = {i.id: i.cell for i in m.instances}, layer.cell[layer.F[:, 0]]
    parts = {}
    for side in "rl":
        over, under = (cell[f"{part}_{side}"] for part in OVER)
        faces = layer.F[np.isin(of, (over, under))].astype(np.int64)
        points, faces = np.unique(faces, return_inverse=True)
        skinned = pose.Skinned(m.skeleton, layer.V[points], layer.joints[points], layer.weights[points])
        faces = faces.reshape(-1, 3)
        parts[side] = skinned, faces, layer.cell[points][faces[:, 0]] == under

    def shown(stack):
        turns, places = stack[:, trunk, :3, :3], stack[:, trunk, :3] @ [*m.skeleton.positions[trunk], 1.0]
        by_side = [
            [flecks((P - places[f]) @ turns[f], faces, under) for f, P in enumerate(skinned.each(stack))]
            for skinned, faces, under in parts.values()
        ]
        return [max(zip(sides, parts)) for sides in zip(*by_side)]

    frames = _sampled(clips, motion)
    found = each_frame(m.skeleton, [q for *_, q in frames], shown)
    (most, side), where = max(zip(found, (where for _, _, where, _ in frames)))
    detail = f"{len(frames)} poses and frames; at most {most * 1e6:.0f} mm2 of {OVER[1]} come through {OVER[0]}_{side}"
    return most <= FLECK_LIMIT, f"{detail} (limit {FLECK_LIMIT * 1e6:.0f}), {where}"


def outside_limits(motion, together, placed=(), clips=()):
    """All that lies outside of what a body can take (limits.Together), one line each: the poses by the angles they
    give, those that ship and those that are only keys, and every frame of the sampled `clips`, of which the farthest
    is named. A pose with a limb that hangs or reaches is judged as that limb comes to lie, by its rotations in
    `placed`, [(`pose <name>`, rotations, ...)], where given."""
    rotations = {where: q for where, q, *_ in placed}
    worked = {name for name, spec in motion.poses.items() if spec.get("hang") or spec.get("reach")}
    written = {name: motion.angles(spec, f"pose {name}") for name, spec in motion.poses.items() if name not in worked}
    lines = []
    for (name, angles), past in zip(written.items(), together.excess(list(written.values())) if written else ()):
        for breach in together.breaches(past, touch=SHAPES):
            if breach.rule == "range":  # an angle written past its range is no rounding
                joint, _, rotation = breach.of[0].rpartition(".")
                low, high = together.ranges[joint][rotation]["limit"]
                lines.append(f"pose {name}: {breach.of[0]} {angles[joint][rotation]:g} outside {low:g}..{high:g}")
            elif breach.rule == "contact" or breach.by > BETWEEN:
                lines.append(f"pose {name}: {breach}")
    frames = [(f"pose {name}", rotations.get(f"pose {name}", motion.local(name)[0])[None]) for name in sorted(worked)]
    for where, q in frames + [(f"clip {clip['name']}", clip["rotations"]) for clip in clips]:
        past = together.excess_of(q)
        for breach in together.breaches(past.max(axis=0), BETWEEN, SHAPES):
            frame = int(past[:, together.terms.index((breach.rule, breach.of))].argmax())
            lines.append(f"{where}{f' frame {frame}' if len(q) > 1 else ''}: {breach}")
    return lines


def range_ends(together):
    """({where: (joint, {joint: {rotation: degrees}})}, [ends no pose reaches]): each rotation at both ends of its
    range, alone as far as it gets that way and, where the others have to move for the end itself (WITH), with them.
    The left side is the right one in the mirror."""
    out, missed = {}, []
    for joint, rotations in together.ranges.items():
        if joint.endswith("_l"):
            continue
        side = "_r" if joint.endswith("_r") else ""
        for rotation, r in rotations.items():
            for sign, end, alone in zip((-1, 1), r["limit"], together.room(joint, rotation, {})):
                where = f"{joint}.{rotation} "
                if alone:
                    out[f"{where}{round(alone, 1):g}"] = (joint, {joint: {rotation: alone}})
                if abs(alone - end) < 0.01:
                    continue
                for others in WITH.get((joint.removesuffix(side), rotation, sign), [{}]):
                    angles = {name + side: dict(turns) for name, turns in others.items()}
                    angles.setdefault(joint, {})[rotation] = end
                    settled = together.settled(angles, [(joint, rotation)])
                    if settled is None:
                        missed.append(f"no pose reaches {where}{end:g}")
                        continue
                    moved = [
                        f"{'' if name == joint else name + '.'}{turn} {degrees:.0f}"
                        for name, turns in settled.items()
                        for turn, degrees in turns.items()
                        if (name, turn) != (joint, rotation) and abs(degrees) >= 0.5
                    ]
                    out[f"{where}{end:g} with {', '.join(moved)}"] = (joint, settled)
    return out, missed


def posed_ends(motion, together):
    """(the poses at the ends of the ranges (`range_ends`) as [(where, local rotations, the joint that turns)], [ends no
    pose reaches]): the same on every model of a body."""
    ends, missed = range_ends(together)
    index = motion.skeleton.index
    return [(where, motion.solve(angles, where), index(joint)) for where, (joint, angles) in ends.items()], missed


def check_limits(
    m,
    motion,
    joint_limits=JOINT_LIMITS,
    trunk=False,
    limbs=None,
    faces=None,
    together=None,
    placed=(),
    clips=(),
    ends=None,
):
    """Every pose and frame stays inside what a body can take (`outside_limits`), and the tissue round each joint holds
    at both ends of each of its rotations (`range_ends`). With `trunk`, the rotations of a limb's own joints also keep
    the limb out of the trunk there (the upper arm lay 51 mm in the head at abduction 180): by LIMB_LIMITS, and from
    elbow and knee down, where the contact shapes stop it, to SHAPES past that.

    A clip only ever passes through its key poses, so the keys count as poses here, public or not. `ends`: what
    `posed_ends` gives for the motion, where it is at hand.
    """
    from .. import limits

    sk = m.skeleton
    together = together or limits.Together(sk)
    outside = outside_limits(motion, together, placed, clips)
    tasks, missed = ends or posed_ends(motion, together)
    used = {key[1] for clip in motion.clips.values() for key in clip["keys"]}
    worst = {key: (0.0, "") for key in ("distorted", "flipped", *LIMB_LIMITS)}
    limbs, faces = (limbs or Limbs(m)) if trunk else None, faces or Faces(m)
    tops = [sk.index(joint) for name in sk.config.get("limbs") or {} for joint in sk.joints(name)]
    moved = {j for top in tops for j in sk.below(top)}  # an arm from the upper arm down, a leg from the thigh
    turning = {}  # by joint, the faces between what it moves and the rest of the body are all that counts there
    for _, q, j in tasks:
        turning.setdefault(j, []).append(q)

    def folded(j):
        beside = faces.only(faces.between(sk.limb(j)))
        stack = pose.skin_matrices(sk, pose.world_matrices(sk, np.array(turning[j])))
        total = max(int(beside.counted.sum()), 1)
        return iter([[int(kind.sum()) / total for kind in kinds] for kinds in beside.folded(stack)])

    found = dict(zip(turning, parallel.tmap(folded, turning)))
    for where, _, j in tasks:
        distorted, flipped = next(found[j])
        if distorted > worst["distorted"][0]:
            worst["distorted"] = (distorted, where)
        if flipped > worst["flipped"][0]:
            worst["flipped"] = (flipped, where)
    if limbs is not None:
        near = [(where, q) for where, q, j in tasks if j in moved]
        depths = each_frame(sk, [q for _, q in near], lambda stack: [deepest(limbs, d) for d in limbs(stack)])
        for (where, _), found in zip(near, depths):
            for part, (_, metres) in found.items():
                if metres > worst[part][0]:
                    worst[part] = (metres, where)
    broken = [key for key in joint_limits if worst[key][0] > joint_limits[key]]
    detail = (
        f"{len(motion.poses)} poses, {len(used)} of them keys of clips, and "
        f"{sum(len(clip['rotations']) for clip in clips)} frames; {sum(len(r) for r in together.ranges.values())} "
        f"rotations at {len(tasks)} ends; round the joint at most {worst['distorted'][0]:.1%} "
        f"distorted ({worst['distorted'][1]}) and {worst['flipped'][0]:.1%} flipped ({worst['flipped'][1]})"
    )
    parts = {"upper": "upper arm", "thigh": "thigh", "lower": "limb from elbow or knee down"}
    allowed = LIMB_LIMITS | {"lower": LIMB_LIMITS["lower"] + SHAPES}
    if limbs is not None:
        deep = ", ".join(f"{of} {worst[part][0] * 1000:.1f} mm ({worst[part][1]})" for part, of in parts.items())
        detail += f"; in the trunk at most {deep}"
        broken += [part for part in parts if worst[part][0] > allowed[part]]
    mm = {part: f"{parts[part]} {worst[part][0] * 1000:.1f} mm in the trunk at {worst[part][1]}" for part in parts}
    problems = (
        outside
        + missed
        + [
            f"{mm[key]} (limit {allowed[key] * 1000:g})"
            if key in parts
            else f"too many {key} triangles at {worst[key][1]}"
            for key in broken
        ]
    )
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

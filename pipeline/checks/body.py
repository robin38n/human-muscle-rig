import copy
import itertools

import numpy as np
from scipy import ndimage

from .. import catalog, native, parallel, pose, rays
from . import TIE, keep_worst

STRETCH_LIMIT = (0.35, 2.8)
LIMITS = dict.fromkeys(("clip", "pose"), {"distorted": 0.02, "flipped": 0.02, "volume": (0.3, 2.6)})
CROSSING, FACING = 0.002, 0.02
CONTACT_LIMITS = dict.fromkeys(("clip", "pose"), 0.035)
LIMB_LIMITS = {"upper": 0.036, "thigh": 0.037, "lower": 0.012}
TURNED = 0.5
FILLED = 0.2
OFF, LYING_LIMIT = (0.018, 0.024), 0.04
THROUGH_LIMIT, THROUGH, LOOKS = 0.07, 0.03, 0.003
POINTS = 60
NOT_JUDGED = {"serratus_anterior", "tensor_fasciae_latae"}
FREE = 0.010
OVER = "trapezius_lower", "trapezius_middle"
FLECK_LIMIT, FLECK_STEP = 20e-6, 0.001
JOINT_LIMITS = {"distorted": 0.20, "flipped": 0.22}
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
BETWEEN, SHAPES = 0.5, 0.010


def _volumes(V, F, cells_of):
    A, B, C = (V[F[:, k]] for k in range(3))
    count = np.maximum(np.bincount(cells_of), 1)
    middle = np.stack([np.bincount(cells_of, (A + B + C)[:, axis]) / 3 / count for axis in range(3)], axis=1)[cells_of]
    return np.bincount(cells_of, np.einsum("ij,ij->i", A - middle, np.cross(B - middle, C - middle)))


def each_frame(skeleton, qs, compute):
    unique = {q.tobytes(): q for q in qs}
    if not unique:
        return []
    stack = pose.skin_matrices(skeleton, pose.world_matrices(skeleton, np.array(list(unique.values()))))
    blocks = [stack[k : k + pose.BLOCK] for k in range(0, len(stack), pose.BLOCK)]
    found = dict(zip(unique, itertools.chain.from_iterable(parallel.tmap(compute, blocks))))
    return [found[q.tobytes()] for q in qs]


def _corners(P, F):
    axes = [np.ascontiguousarray(P[:, a]) for a in range(3)]
    return [[axis[F[:, k]] for axis in axes] for k in range(3)]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _across(a, b, c):
    return _cross([q - p for p, q in zip(a, b)], [q - p for p, q in zip(a, c)])


class Faces:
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
        self.count = 3 * np.maximum(np.bincount(self.cell), 1)

    @staticmethod
    def _volume(P, faces):
        return _volumes(P, faces, np.zeros(len(faces), int))[0]

    def only(self, own):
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
        return [self._folded(_corners(P, self.F), M)[:2] for P, M in zip(self.surface.each(stack), stack)]

    def _folded(self, corners, matrices):
        n = _across(*corners)
        ratio = np.sqrt(_dot(n, n)) / 2 / self.area
        distorted = self.counted & ((ratio < STRETCH_LIMIT[0]) | (ratio > STRETCH_LIMIT[1]))
        turned = np.empty_like(self.normals)
        for j, own in self.carried:
            turned[:, own] = matrices[j, :3, :3] @ self.normals[:, own]
        return distorted, self.counted & (_dot(turned, n) < 0), n

    def judged(self, P, matrices):
        compared = self._compared if native.compiled("folded") else self._compared_by_numpy
        distorted, flipped, enclosed = compared(P, matrices)
        volume = dict(zip(self.solids, (enclosed[list(self.solids)] / self.volume).tolist()))
        low, high = min(volume.values()) + TIE, max(volume.values()) - TIE
        for c in [c for c, v in volume.items() if v <= low or v >= high]:
            own, faces, at_rest = self.solids[c]
            volume[c] = float(self._volume(self.surface.skinned(own, matrices), faces) / at_rest)
        return distorted, flipped, volume

    def _compared(self, P, matrices):
        (distorted, flipped), enclosed = np.empty((2, len(self.F)), bool), np.empty(len(self.count))
        P, turns = np.ascontiguousarray(P), np.ascontiguousarray(matrices[:, :3, :3])
        at_rest = self.normals, self.area, self.counted, self.lead, self.cell
        found = distorted, flipped, enclosed
        native.compiled("folded")(P, self.F.T, *at_rest, turns, *STRETCH_LIMIT, self.count, *found)
        return distorted, flipped, enclosed

    def _compared_by_numpy(self, P, matrices):
        corners = _corners(P, self.F)
        distorted, flipped, n = self._folded(corners, matrices)
        middle = [(np.bincount(self.cell, a + b + c) / self.count)[self.cell] for a, b, c in zip(*corners)]
        inside = _dot([a - m for a, m in zip(corners[0], middle)], n)
        return distorted, flipped, np.bincount(self.cell, inside)

    def __call__(self, stack):
        return [self.judged(P, matrices) for P, matrices in zip(self.surface.each(stack), stack)]

    def of(self, q):
        return self(pose.skin_matrices(self.skeleton, pose.world_matrices(self.skeleton, q[None])))[0]

    def between(self, joints):
        share = (self.surface.weights * np.isin(self.surface.joints, joints)).sum(axis=1)[self.F]
        return (share.max(axis=1) > 0.05) & (share.min(axis=1) < 0.95)

    def shares(self, judged, beside=True):
        distorted, flipped, volume = judged
        total = max(int((self.counted & beside).sum()), 1)
        return int((distorted & beside).sum()) / total, int((flipped & beside).sum()) / total, volume


def check_deformation(m, clips, motion, values=None, faces=None):
    cell_name = {i.cell: i.id for i in m.instances}
    frames = _sampled(clips, motion)
    start = {"distorted": (0.0, "", None), "flipped": (0.0, "", None), "volume": (1.0, "", None)}
    worst = {kind: dict(start) for kind in LIMITS}
    faces = faces or Faces(m)
    found = each_frame(m.skeleton, [q for *_, q in frames], lambda stack: [faces.shares(f) for f in faces(stack)])
    for (kind, example, where, q), (distorted, flipped, volume) in zip(frames, found):
        keep_worst(values, example, "distorted", distorted)
        keep_worst(values, example, "flipped", flipped)
        keep_worst(values, example, "volume_low", min(volume.values()))
        keep_worst(values, example, "volume_high", max(volume.values()))
        w = worst[kind]
        if distorted > w["distorted"][0]:
            w["distorted"] = (distorted, where, q)
        if flipped > w["flipped"][0]:
            w["flipped"] = (flipped, where, q)
        cell = max(volume, key=lambda c: abs(np.log(max(volume[c], 1e-9))))
        if abs(np.log(max(volume[cell], 1e-9))) > abs(np.log(max(w["volume"][0], 1e-9))):
            w["volume"] = (volume[cell], f"{cell_name.get(cell, f'cell {cell}')} in {where}", q)
    problems, details = [], []
    for kind, limit in LIMITS.items():
        w = worst[kind]
        for measure in ("distorted", "flipped"):
            value, where, q = w[measure]
            if value > limit[measure]:
                distorted, flipped, _ = faces.of(q)
                cell = int(np.bincount(faces.cell[distorted if measure == "distorted" else flipped]).argmax())
                problems.append(f"{kind}s: {value:.2%} of the triangles {measure} (limit {limit[measure]:.1%}) in "
                                f"{where}, most on {cell_name.get(cell, f'cell {cell}')}")  # fmt: skip
        low, high = limit["volume"]
        if not low <= w["volume"][0] <= high:
            problems.append(f"{kind}s: volume x{w['volume'][0]:.2f} (limit {low:g} to {high:g}) of {w['volume'][1]}")
        details.append(
            f"{kind}s: distorted {w['distorted'][0]:.2%} ({w['distorted'][1]}), flipped {w['flipped'][0]:.2%} "
            f"({w['flipped'][1]}), worst volume x{w['volume'][0]:.2f} ({w['volume'][1]})"
        )
    return not problems, "; ".join(problems + details)


class Contacts:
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
        for k in range(11, 0, -1):
            j = np.where(np.isfinite(distance[:, k]), index[:, k], 0)
            ok = np.isfinite(distance[:, k]) & (self.cell[j] != self.cell) & ~(bone & bone[j])
            partner[ok] = j[ok]
        a = np.flatnonzero(partner >= 0)
        b = partner[a]
        normals = meshops.vertex_normals(V, F)
        outside = np.einsum("ij,ij->i", V[b] - V[a], normals[a]) > -0.0005
        self.a, self.b = a[outside], b[outside]
        round_them = np.isin(F, self.a)
        faces = np.flatnonzero(round_them.any(axis=1))
        self.F = np.asfortranarray(F[faces], np.int64)
        corner, face = np.nonzero(round_them[faces].T)
        point = np.searchsorted(self.a, self.F[face, corner])
        shape = len(self.a), len(faces)
        self.round = sparse.coo_matrix((np.ones(len(face)), (point, face)), shape=shape).tocsr()
        self.one = np.zeros(len(self.a), np.int64)
        self.one[point] = face

    def __call__(self, stack):
        return [self._crossed(P) for P in self.surface.each(stack)]

    def _crossed(self, P):
        if in_rust := native.compiled("contacts"):
            crossed = np.empty(len(self.a))
            in_rust(P, self.F.T, self.a, self.b, self.round.indptr, self.round.indices, self.one, FACING, crossed)
            return crossed
        between = P[self.b] - P[self.a]
        across = np.stack(_across(*_corners(P, self.F)), axis=1)
        normals = self.round @ across
        length = np.linalg.norm(normals, axis=1)
        lost = np.flatnonzero(length < 1e-12)
        normals[lost] = across[self.one[lost]]
        length[lost] = np.linalg.norm(normals[lost], axis=1)
        normals[length < 1e-12], length[length < 1e-12] = (0.0, 1.0, 0.0), 1.0
        gap = np.einsum("ij,ij->i", between, normals / length[:, None])
        still_facing = np.linalg.norm(between, axis=1) < FACING
        return np.where(still_facing, np.maximum(-gap, 0.0), 0.0)

    def crossed(self, q):
        return self(pose.skin_matrices(self.skeleton, pose.world_matrices(self.skeleton, q[None])))[0]


def _sampled(clips, motion):
    frames = [("clip", f"clip {c['name']}", f"{c['name']} frame {f}", c["rotations"][f]) for c in clips
              for f in range(0, len(c["times"]), 6)]  # fmt: skip
    return frames + [("pose", f"pose {name}", f"pose {name}", motion.local(name)[0]) for name in motion.poses]


def most_crossed(contacts, crossing):
    pairs = {}
    for pair in zip(contacts.cell[contacts.a[crossing]], contacts.cell[contacts.b[crossing]]):
        pairs[pair] = pairs.get(pair, 0) + 1
    return max(pairs, key=pairs.get, default=None)


def check_contacts(m, clips, motion, values=None, contacts=None):
    contacts = contacts or Contacts(m)
    name = {i.cell: i.id for i in m.instances}
    frames = _sampled(clips, motion)
    worst = {kind: (0.0, "", None) for kind in CONTACT_LIMITS}
    shares = each_frame(m.skeleton, [q for *_, q in frames],
                        lambda stack: [float((c > CROSSING).mean()) for c in contacts(stack)])  # fmt: skip
    for (kind, example, where, q), share in zip(frames, shares):
        keep_worst(values, example, "crossing", share)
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
    def __init__(self, m, closed=None, surface=None, spacing=0.004):
        from scipy import sparse

        from .. import voxel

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
        in_blocks = np.lexsort((cells // 4).T)
        nearest = native.nearest(V, native.beside(V), self.grid.world(cells), np.inf, in_blocks)
        inside[tuple(cells[~trunk[nearest]].T)] = False
        box = [slice(own.min() - 1, own.max() + 2) for own in np.nonzero(inside)]
        self.corner = [own.start for own in box]
        self.depth_field = voxel.distance(~inside[tuple(box)]) * spacing
        self.reach = float(self.depth_field.max()) + 0.02
        self.skeleton, self.surface, self.cell = sk, surface, surface.cell
        which = np.unique(surface.cell, return_inverse=True)[1]
        of_trunk = (np.bincount(which, in_limbs > 0.5) / np.bincount(which) < 0.5)[which]
        self.trunk = near = np.flatnonzero(trunk & of_trunk)
        self.order, self.rest = native.beside(V[near]), np.ascontiguousarray(V[near], float)
        self.points, part = np.concatenate(points), np.concatenate(part)
        self.turn = native.beside(V[self.points])
        self.parts = {name: part == name for name in LIMB_LIMITS}
        own = np.concatenate([near, self.points])
        self.moving = pose.Skinned(sk, V[own], joints[own], weights[own])
        rows = np.repeat(np.arange(len(near)), joints.shape[1]), joints[near].ravel()
        self.carries = sparse.csr_matrix((weights[near].ravel(), rows), shape=(len(near), len(sk.names)))

    def __call__(self, stack):
        return [self._depth(P, matrices) for P, matrices in zip(self.moving.each(stack), stack)]

    def _read(self, rest):
        from scipy import ndimage

        index = self.grid.index(rest) - self.corner
        return ndimage.map_coordinates(self.depth_field, index.T, order=1, cval=0.0)

    def _moved(self, vertices, matrices):
        joints, weights = self.surface.joints[vertices], self.surface.weights[vertices]
        M = np.einsum("nk,nkij->nij", weights, matrices[joints])
        return M, np.einsum("nij,nj->ni", M[:, :3, :3], self.surface.V[vertices]) + M[:, :3, 3]

    def _depth(self, P, matrices):
        at, P = P[: len(self.trunk)], P[len(self.trunk) :]
        nearest = native.nearest(at, self.order, P, self.reach, self.turn)
        out, turned = self._sunk(at, P, nearest, matrices)
        top = np.zeros(len(P), bool)
        for own in self.parts.values():
            top |= own & (out > 0) & (out >= out[own].max(initial=0.0) - TIE)
        top &= turned
        if top.any():
            M, _ = self._moved(self.trunk[nearest[top]], matrices)
            _, P = self._moved(self.points[top], matrices)
            out[top] = self._read(np.linalg.solve(M[:, :3, :3], (P - M[:, :3, 3])[..., None])[..., 0])
        return out

    def _sunk(self, at, P, nearest, matrices):
        out, turned = np.zeros(len(P)), np.zeros(len(P), bool)
        if in_rust := native.compiled("limbs"):
            carries, field, grid = self.carries, self.depth_field, self.grid
            held = carries.indptr, carries.indices, carries.data, np.ascontiguousarray(matrices), P, nearest
            in_rust(at, self.rest, *held, field, field.shape, grid.lo, self.corner, grid.h, TURNED, TIE, out, turned)
            return out, turned
        close = np.flatnonzero(nearest >= 0)
        nearest = nearest[close]
        turn = (self.carries @ matrices[:, :3, :3].reshape(len(matrices), 9))[nearest].T.reshape(3, 3, -1)
        x, y, z = turn[:, 0], turn[:, 1], turn[:, 2]
        off = (P[close] - at[nearest]).T
        distance = np.sqrt((off * off).sum(axis=0))
        across = _cross(y, z), _cross(z, x), _cross(x, y)
        back = np.stack([_dot(row, off) for row in across], axis=1) / _dot(x, across[0])[:, None]
        turned[close] = np.abs(np.linalg.norm(back, axis=1) - distance) < TURNED * distance + TIE
        out[close] = np.where(turned[close], self._read(self.rest[nearest] + back), 0.0)
        return out, turned

    def depth(self, q):
        return self(pose.skin_matrices(self.skeleton, pose.world_matrices(self.skeleton, q[None])))[0]


def deepest(limbs, depth):
    found = {}
    for part, own in limbs.parts.items():
        reach = np.where(own, depth, 0.0)
        k = int(np.argmax(reach))
        found[part] = (k, float(reach[k]))
    return found


def check_limbs(m, clips, motion, limbs=None, values=None):
    limbs = Limbs(m) if limbs is None else limbs
    name = {i.cell: i.id for i in m.instances}
    frames = [(f"clip {c['name']}", f"{c['name']} frame {f}", c["rotations"][f]) for c in clips
              for f in range(len(c["times"]))]  # fmt: skip
    frames += [(f"pose {pose_name}", f"pose {pose_name}", motion.local(pose_name)[0]) for pose_name in motion.poses]
    worst = dict.fromkeys(LIMB_LIMITS, (0.0, ""))
    depths = each_frame(m.skeleton, [q for *_, q in frames], lambda stack: [deepest(limbs, d) for d in limbs(stack)])
    for (example, where, _), found in zip(frames, depths):
        for part, (k, depth) in found.items():
            keep_worst(values, example, f"limbs_{part}", depth)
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
    if (count := native.compiled("through")) is None:
        return _come_through_by_numpy(P, faces, U, below)
    looks, late = np.zeros((2, len(P), len(faces)), np.int64)
    P, U = (np.ascontiguousarray(X.transpose(0, 2, 1)) for X in (P, U))
    faces, below = (np.ascontiguousarray(F, np.int64) for F in (faces, below))
    for direction in rays.DIRECTIONS[rays.VIEWED]:
        axes = rays.across(direction, LOOKS)
        count(len(P), axes @ P, faces, axes @ U, below, THROUGH * 1e7, looks, late)
    return looks, late


def _come_through_by_numpy(P, faces, U, below):
    frames = len(P)

    def corners(X, F):
        all_ = (F + X.shape[1] * np.arange(frames)[:, None, None]).reshape(-1, 3)
        return rays._corners(X.reshape(-1, 3), all_), np.repeat(np.arange(frames), len(F))

    (own, of), (under, of_under) = corners(P, faces), corners(U, below)
    spread = own.reshape(3, 3, frames, -1)
    low, high = spread.min(axis=(0, 3)) - THROUGH - 1e-6, spread.max(axis=(0, 3)) + THROUGH + 1e-6
    near = ((under.max(axis=0) >= low[:, of_under]) & (under.min(axis=0) <= high[:, of_under])).all(axis=0)
    both, of = np.concatenate([own, under[:, :, near]], axis=2), np.concatenate([of, of_under[near]])
    count = frames * len(faces)

    def asked(i0, i1, j0, j1, area):
        front = (area < 0) & (i0 <= i1) & (j0 <= j1)
        mine, theirs = np.flatnonzero(front[:count]), np.flatnonzero(front[count:]) + count
        if not len(mine):
            return np.zeros(len(front), bool)
        first = [int(i0[mine].min()), int(j0[mine].min())]
        size = int(i1[mine].max()) - first[0] + 2, int(j1[mine].max()) - first[1] + 2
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
        place = line * 10**9 + depth - depth.min(initial=0)
        own, other = face < count, face >= count
        looks += np.bincount(face[own], minlength=count)
        before = np.sort(place[other])
        if len(before):
            last = np.searchsorted(before, place[own]) - 1
            near = (last >= 0) & (place[own] - before[last] < THROUGH * 1e7)
            late += np.bincount(face[own][near], minlength=count)
    return looks.reshape(frames, -1), late.reshape(frames, -1)


class Lying:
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
        self.muscles = []
        sheets = m.skeleton.config["binding"].get("laid", {}).get("sheets", {})
        for name, spec in {tuple(spec.get("muscles", [name])): (name, spec) for name, spec in sheets.items()}.values():
            if name in NOT_JUDGED:
                continue
            for side in "rl":
                own, under = of(spec.get("muscles", [name]), side), of(spec["under"], side)
                laid_on = under
                away, nearest = cKDTree(V[under]).query(V[own])
                inner = np.einsum("ij,ij->i", V[under][nearest] - V[own], N[own]) > 0.5 * away
                if "begins" in spec:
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
        sk = self.skeleton
        shoulder, elbow, trunk = (sk.index(name) for name in (f"upper_arm_{side}", f"forearm_{side}", "spine_05"))
        way = sk.positions[elbow] - sk.positions[shoulder]
        return np.einsum("fab,b,fa->f", stack[:, shoulder, :3, :3], way, stack[:, trunk, :3, 1]) > 0

    def __call__(self, stack):
        worst = [[(0.0, ""), (0.0, "")] for _ in stack]
        for name, own, under, order, inner, away, shows in self.muscles:
            off = np.where(self.raised(stack, name[-1]), *OFF)
            trunk = self.skeleton.index("spine_05")
            turns, places = stack[:, trunk, :3, :3], stack[:, trunk, :3] @ [*self.skeleton.positions[trunk], 1.0]
            shares, stood = np.zeros((2, len(stack))), []
            for f, (P, on) in enumerate(zip(own.each(stack), under.each(stack))):
                apart = P[inner] - on[native.nearest(on, order, P[inner], np.inf)]
                shares[0, f] = (np.linalg.norm(apart, axis=1) - away > off[f]).mean()
                if shows:
                    stood.append(((P - places[f]) @ turns[f], (on - places[f]) @ turns[f]))
            for part in parallel.runs(len(stood), max(parallel.BLOCK // len(shows[1]), 1)) if stood else ():
                P, on = map(np.stack, zip(*stood[part]))
                looks, late = _come_through(P, shows[0], on, shows[1])
                shares[1, part] = late.sum(axis=1) / np.maximum(looks.sum(axis=1), 1)
            for f, both in enumerate(shares.T.tolist()):
                worst[f] = [max(one, (share, name)) for one, share in zip(worst[f], both)]
        return worst


def check_lying(m, clips, motion, values=None, lying=None):
    frames = _sampled(clips, motion)
    found = each_frame(m.skeleton, [q for *_, q in frames], lying or Lying(m))
    worst = [(0.0, "", "")] * 2
    for (_, example, where, _), both in zip(frames, found):
        for k, (value, (share, name)) in enumerate(zip(("standing_off", "come_through"), both)):
            keep_worst(values, example, value, share)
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
    seen = rays.picture(P, F, (0.0, 0.0, 1.0), step)
    islands, _ = ndimage.label(under[seen] & (seen >= 0), np.ones((3, 3)))
    areas = np.bincount(islands.ravel())[1:]
    return float(areas.sum() - areas.max(initial=0)) * step**2


def check_flecks(m, clips, motion):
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
    rotations = {where: q for where, q, *_ in placed}
    worked = {name for name, spec in motion.poses.items() if spec.get("hang") or spec.get("reach")}
    written = {name: motion.angles(spec, f"pose {name}") for name, spec in motion.poses.items() if name not in worked}
    lines = []
    for (name, angles), past in zip(written.items(), together.excess(list(written.values())) if written else ()):
        for breach in together.breaches(past, touch=SHAPES):
            if breach.rule == "range":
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
    ends, missed = range_ends(together)
    index = motion.skeleton.index
    return [(where, motion.solve(angles, where), index(joint)) for where, (joint, angles) in ends.items()], missed


def check_limits(m, motion, limbs=None, faces=None, together=None, placed=(), clips=(), ends=None):
    from .. import limits

    sk = m.skeleton
    together = together or limits.Together(sk)
    outside = outside_limits(motion, together, placed, clips)
    tasks, missed = ends or posed_ends(motion, together)
    used = {key[1] for clip in motion.clips.values() for key in clip["keys"]}
    worst = {key: (0.0, "") for key in ("distorted", "flipped", *LIMB_LIMITS)}
    faces = faces or Faces(m)
    tops = [sk.index(joint) for name in sk.config.get("limbs") or {} for joint in sk.joints(name)]
    moved = {j for top in tops for j in sk.below(top)}
    turning = {}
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
    broken = [key for key in JOINT_LIMITS if worst[key][0] > JOINT_LIMITS[key]]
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

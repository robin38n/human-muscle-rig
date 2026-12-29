import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import bodies, meshops, skin

CONTACT = 0.004
SAMPLING = 0.002
TOUCH = 0.004
MIDLINE = 0.006
EVEN = 30
ACROSS = 20
HELD = 0.002, 0.005
SIDE = 0.015, 0.115


def muscles(binding):
    entries = [*binding.get("strung", {}).items(), *binding.get("laid", {}).get("sheets", {}).items()]
    return {sid for name, spec in entries for sid in spec.get("muscles", [name])}


class _Sheet:
    def __init__(self, parts):
        V, F = meshops.merge(parts)
        self.at, self.of = np.unique(np.round(V, 7), axis=0, return_inverse=True)
        self.of = self.of.reshape(-1)
        F, part = self.of[F], np.zeros(len(self.at), int)
        part[self.of] = np.repeat(np.arange(len(parts)), [len(points) for points, _ in parts])
        edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        beside = cKDTree(self.at).query_pairs(TOUCH, output_type="ndarray")
        edges = np.unique(np.concatenate([edges, beside[part[beside[:, 0]] != part[beside[:, 1]]]]), axis=0)
        i, j = edges[edges[:, 0] != edges[:, 1]].T
        length, n = np.linalg.norm(self.at[i] - self.at[j], axis=1), len(self.at)
        self.ways = coo_matrix((length, (i, j)), shape=(n, n)).tocsr()
        a, b = self._through(meshops.vertex_normals(self.at, F))
        i, j = np.r_[i, a], np.r_[j, b]
        beside = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
        self.mean = diags(1 / np.maximum(np.asarray(beside.sum(axis=1)).ravel(), 1)) @ beside

    def _through(self, normals, most=0.03):
        distance, near = cKDTree(self.at).query(self.at, k=min(24, len(self.at)), distance_upper_bound=most)
        there = np.isfinite(distance)
        there[there] = np.einsum("ij,ij->i", normals[np.nonzero(there)[0]], normals[near[there]]) < -0.3
        a, b = np.nonzero(there & (np.cumsum(there, axis=1) <= 2))
        return a, near[a, b]

    def way(self, seeds):
        start = np.unique(self.of[seeds])
        far = dijkstra(self.ways, directed=False, indices=start, min_only=True)
        if (lost := np.isinf(far)).any():
            off, near = cKDTree(self.at[~lost]).query(self.at[lost])
            far[lost] = far[~lost][near] + off
        return far[self.of]

    def evened(self, values, rounds=EVEN, fixed=()):
        x, held = np.zeros(len(self.at)), np.zeros(len(self.at), bool)
        x[self.of] = values
        if len(fixed):
            held[self.of[fixed]] = True
        given = x
        for _ in range(rounds):
            x = np.where(held, given, (x + self.mean @ x) / 2)
        return x[self.of]


def _near(V, meshes, bones):
    parts = [meshops.surface_points(P, F, SAMPLING)[0] for sid in bones for _, P, F in meshes[sid]]
    return skin.apart(V, np.concatenate(parts))


def _along(line, points):
    line, row = np.broadcast_to(line, (len(points), *np.shape(line)[-2:])), np.arange(len(points))
    if line.shape[1] == 1:
        return np.zeros(len(points)), np.linalg.norm(points - line[:, 0], axis=1)
    start, step = line[:, :-1], np.diff(line, axis=1)
    share = np.einsum("nkd,nkd->nk", points[:, None] - start, step) / np.maximum((step**2).sum(axis=2), 1e-12)
    share = np.clip(share, 0, 1)
    off = np.linalg.norm(points[:, None] - (start + share[..., None] * step), axis=2)
    nearest = off.argmin(axis=1)
    return nearest + share[row, nearest], off[row, nearest]


def weights(skeleton, spec, parts, given, meshes, bone_weights):

    def riders(names):
        joints = [skeleton.index(name + "_r") for name in names]
        return joints, skeleton.positions[joints]

    def shared(weight, joints, places):
        for k, rider in enumerate(joints):
            W[:, rider] += weight * (np.clip(1 - np.abs(places - k), 0, 1) if len(joints) > 1 else 1)

    V, shoulder = np.concatenate([P for P, _ in parts]).astype(float), skeleton.positions[skeleton.index("upper_arm_r")]
    off, sheet, W = np.linalg.norm(V - shoulder, axis=1), _Sheet(parts), np.zeros((len(V), len(skeleton.names)))
    to, ends = riders(spec["to"])

    if "joins" in spec:
        insertion = (off > spec["joins"]) & (V[:, 1] < shoulder[1])
    else:
        insertion = (_along(ends, V)[1] < spec["within"]) & (_near(V, meshes, spec["insertion"]) < CONTACT)
    on_origin = _near(V, meshes, spec["origin"])
    if spec.get("midline"):
        on_origin = np.where(V[:, 0] > -MIDLINE, 0.0, on_origin)
    origin = (on_origin < spec.get("reach", CONTACT)) & (off > spec.get("clear", 0.0)) & ~insertion
    beside, off_riders = _along(ends, V)
    origin &= off_riders > np.interp(beside, np.arange(len(ends)), np.broadcast_to(spec.get("away", 0.0), len(ends)))
    if not insertion.any() or not origin.any():
        raise ValueError("strung: a muscle that lies on no bone of its origin or its insertion")
    from_origin, from_insertion = sheet.way(np.flatnonzero(origin)), sheet.way(np.flatnonzero(insertion))
    t = sheet.evened(from_origin / np.maximum(from_origin + from_insertion, 1e-9), fixed=origin | insertion)

    joints, starts = riders(spec.get("from", ()))
    if "starts" in spec:
        trunk = skeleton.positions[skeleton.index("spine_05")]
        starts = np.array([trunk + bodies.place(skeleton, "spine_05", at)[0] for at in spec["starts"]])
    fibre = np.zeros(len(V))
    if max(len(starts), len(ends)) > 1:
        fibre = _along((1 - t)[:, None, None] * starts + t[:, None, None] * ends, V)[0]
        fibre = sheet.evened(fibre, ACROSS)

    first, last = spec["ends"]
    to_bone = np.clip((t - 1) / last + 1, 0, 1)
    to_origin = np.clip(1 - t / first, 0, 1) if first else np.zeros(len(t))
    if "from" in spec:
        lying = np.clip((HELD[1] - on_origin) / (HELD[1] - HELD[0]), 0, 1) * np.clip(1.6 - 2 * t, 0, 1)
        to_origin = np.maximum(to_origin, sheet.evened(lying, 6) * (1 - to_bone))
    strung = 1 - to_bone - to_origin
    near, far = strung * (1 - t), strung * t
    if "round" in spec:
        (rider,), (way,) = riders([spec["round"]])
        there = np.median(t[np.linalg.norm(V - way, axis=1) < 0.03])
        much = sheet.evened(np.clip((SIDE[1] - (V[:, 2] - way[2])) / (SIDE[1] - SIDE[0]), 0, 1), 40)
        before, after = np.clip(t / there, 0, 1), np.clip((t - there) / (1 - there), 0, 1)
        near, far = (strung * ((1 - much) * a + much * b) for a, b in ((1 - t, 1 - before), (t, after)))
        W[:, rider] += strung * much * (before - after)

    shared(far, to, fibre)
    if "joins" in spec:
        W += to_bone[:, None] * given
    else:
        shared(to_bone, [skeleton.parents[rider] for rider in to], fibre)

    if "from" in spec:
        shared(near, joints, fibre)
    else:
        to_origin = to_origin + near
    own = np.zeros(len(skeleton.names), bool)
    for sid in spec["origin"]:
        for key, *_ in meshes[sid]:
            own |= bone_weights.get((sid, key), 0) > 0
    W += to_origin[:, None] * skin.restrict(given, np.flatnonzero(own), V)
    return W / W.sum(axis=1, keepdims=True)

"""Muscles strung between the places they attach to (`strung` under `binding` in rig/joints.yaml, ADR 9).

A muscle that crosses the shoulder runs from its origin on trunk, collarbone or blade to the humerus, and straight from
one to the other wherever the arm goes. Handed over between those bones by the field, in stages about the joint, it
swings round the joint with the arm instead. Here every point of it has its place t along its fibre, 0 at the origin and
1 at the insertion. Its weights are 1 - t on a joint that rides on the bone of the origin and t on one that rides on the
humerus. Where both keep the same turn (`riders`; turns close to each other thin it a little), what lies between them
keeps to the straight line between the two places, however far the bones turn against each other:

    (1 - t) (O' + R (p - O)) + t (I' + R (p - I)) = (1 - t) O' + t I' + R d,    p = (1 - t) O + t I + d

A broad origin has several such riders along it, and a point takes the two its fibre starts between. Both ends are held
by the bones themselves.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import bodies, meshops, skin

CONTACT = 0.004  # metres from a bone that count as lying on it, where `reach` does not say otherwise
SAMPLING = 0.002  # metres between the points that stand for a bone's surface
TOUCH = 0.004  # metres between points of two parts of a muscle that hold together
MIDLINE = 0.006  # metres from the body's midline that count as lying on it
EVEN = 30  # rounds of evening out the places along the fibres over the muscle
ACROSS = 20  # rounds of evening out the places across them
HELD = 0.002, 0.005  # metres from the bones of its origin up to which they hold what lies on them, and where that ends
SIDE = 0.015, 0.115  # metres in front of the rider `round` a bone up to which it carries a muscle whole, and not at all


def muscles(binding):
    """The ids of the muscles whose weights this module or laid.py gives, by `binding` in rig/joints.yaml."""
    entries = [*binding.get("strung", {}).items(), *binding.get("laid", {}).get("sheets", {}).items()]
    return {sid for name, spec in entries for sid in spec.get("muscles", [name])}


class _Sheet:
    """The surface of a muscle's parts as one graph: points welded where they lie on each other, and parts linked where
    they touch; for evening values out, also through the muscle to its other side."""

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
        """Pairs of points on opposite sides of the muscle, each point with the two nearest that look the other way."""
        distance, near = cKDTree(self.at).query(self.at, k=min(24, len(self.at)), distance_upper_bound=most)
        there = np.isfinite(distance)
        there[there] = np.einsum("ij,ij->i", normals[np.nonzero(there)[0]], normals[near[there]]) < -0.3
        a, b = np.nonzero(there & (np.cumsum(there, axis=1) <= 2))
        return a, near[a, b]

    def way(self, seeds):
        """Metres over the surface from each point to the nearest of `seeds` (which points of the muscle they are); on a
        piece without any, those of the nearest point of another piece and the way there."""
        start = np.unique(self.of[seeds])
        far = dijkstra(self.ways, directed=False, indices=start, min_only=True)
        if (lost := np.isinf(far)).any():
            off, near = cKDTree(self.at[~lost]).query(self.at[lost])
            far[lost] = far[~lost][near] + off
        return far[self.of]

    def evened(self, values, rounds=EVEN, fixed=()):
        """`values` of the muscle's points, each brought halfway to the mean of its neighbours so many times, but for
        the points `fixed`."""
        x, held = np.zeros(len(self.at)), np.zeros(len(self.at), bool)
        x[self.of] = values
        if len(fixed):
            held[self.of[fixed]] = True
        given = x
        for _ in range(rounds):
            x = np.where(held, given, (x + self.mean @ x) / 2)
        return x[self.of]


def _near(V, meshes, bones):
    """Metres from the points V to the surfaces of bones, given by the ids of their structures."""
    parts = [meshops.surface_points(P, F, SAMPLING)[0] for sid in bones for _, P, F in meshes[sid]]
    return skin.apart(V, np.concatenate(parts))


def _along(line, points):
    """Where the points nearest to a polyline lie on it, 0 at its first corner, 1 at its second and so on, and how far
    off it the points are. `line`: its corners (k, 3), or those of a line of its own for every point (n, k, 3); a line
    of one corner is that corner."""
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
    """Weights (n, J) of a strung muscle of the right side, by its entry `spec` of `strung`. `parts`: its meshes
    [(V, F)], whose points come one after the other; `given`: the weights the field gave them, by which the bones of its
    origin share out what they carry; `meshes`: {id: [(key, V, F)]}, for the bones."""

    def riders(names):
        """The joints of riders and where they stand."""
        joints = [skeleton.index(name + "_r") for name in names]
        return joints, skeleton.positions[joints]

    def shared(weight, joints, places):
        """Add a weight of every point, shared between the two riders it lies between; one alone takes it all."""
        for k, rider in enumerate(joints):
            W[:, rider] += weight * (np.clip(1 - np.abs(places - k), 0, 1) if len(joints) > 1 else 1)

    V, shoulder = np.concatenate([P for P, _ in parts]).astype(float), skeleton.positions[skeleton.index("upper_arm_r")]
    off, sheet, W = np.linalg.norm(V - shoulder, axis=1), _Sheet(parts), np.zeros((len(V), len(skeleton.names)))
    to, ends = riders(spec["to"])

    # the two ends, and the place of every point between them by its way over the muscle to either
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

    # the fibre a point lies on, counted across the muscle: the line at its place between the lines from start to end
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
    if "from" in spec:  # what lies on the bones of the origin stays there, as their edges come out of it otherwise
        lying = np.clip((HELD[1] - on_origin) / (HELD[1] - HELD[0]), 0, 1) * np.clip(1.6 - 2 * t, 0, 1)
        to_origin = np.maximum(to_origin, sheet.evened(lying, 6) * (1 - to_bone))
    strung = 1 - to_bone - to_origin
    near, far = strung * (1 - t), strung * t
    if "round" in spec:  # by way of a rider on the way, which carries it round a bone, less towards its far border
        (rider,), (way,) = riders([spec["round"]])
        there = np.median(t[np.linalg.norm(V - way, axis=1) < 0.03])
        much = sheet.evened(np.clip((SIDE[1] - (V[:, 2] - way[2])) / (SIDE[1] - SIDE[0]), 0, 1), 40)
        before, after = np.clip(t / there, 0, 1), np.clip((t - there) / (1 - there), 0, 1)
        near, far = (strung * ((1 - much) * a + much * b) for a, b in ((1 - t, 1 - before), (t, after)))
        W[:, rider] += strung * much * (before - after)

    # the insertion
    shared(far, to, fibre)
    if "joins" in spec:
        W += to_bone[:, None] * given
    else:
        shared(to_bone, [skeleton.parents[rider] for rider in to], fibre)

    # the origin: the riders along it, or its bones
    if "from" in spec:
        shared(near, joints, fibre)
    else:
        to_origin = to_origin + near
    own = np.zeros(len(skeleton.names), bool)
    for sid in spec["origin"]:
        for key, *_ in meshes[sid]:
            own |= bone_weights.get((sid, key), 0) > 0  # a fascia hands it on from bones that are named beside it
    W += to_origin[:, None] * skin.restrict(given, np.flatnonzero(own), V)
    return W / W.sum(axis=1, keepdims=True)

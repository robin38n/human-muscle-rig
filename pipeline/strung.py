"""Muscles strung between the places they attach to (`strung` under `binding` in rig/joints.yaml, ADR 9).

A muscle that crosses the shoulder runs from its origin on trunk, collarbone or blade to the humerus, and straight from
one to the other wherever the arm goes. Handed over between those bones by the field, in stages about the joint, it
swings round the joint with the arm instead. Here every point of it has its place t along its fibre, 0 at the origin and
1 at the insertion. Its weights are 1 - t on a joint that rides on the bone of the origin and t on one that rides on the
humerus. Both keep the same turn (`riders`), and so what lies between them keeps to the straight line between the two
places, however far the bones turn against each other:

    (1 - t) (O' + R (p - O)) + t (I' + R (p - I)) = (1 - t) O' + t I' + R d,    p = (1 - t) O + t I + d

A broad origin has several such riders along it, and a point takes the two its fibre starts between. Both ends are held
by the bones themselves.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import meshops, pose, shape, skin

CONTACT = 0.004  # metres from a bone that count as lying on it, where `reach` does not say otherwise
SAMPLING = 0.002  # metres between the points that stand for a bone's surface
TOUCH = 0.004  # metres between points of two parts of a muscle that hold together
MIDLINE = 0.006  # metres from the body's midline that count as lying on it
EVEN = 30  # rounds of evening out the places along the fibres over the muscle
ACROSS = 20  # rounds of evening out the places across them
HELD = 0.003, 0.009  # metres from the bones of its origin up to which they hold what lies on them, and where that ends
HEAD = 0.045  # metres from the shoulder joint: what `over` gives to the turning head counts whole within 0.7 of it
SIDE = 0.015, 0.115  # metres in front of the rider `round` a bone up to which it carries a muscle whole, and not at all
TRUNK = ("root", "pelvis", "spine", "neck", "head")  # how the names of the trunk's joints begin
APART = 0.008  # metres between the points in which a muscle and what it lies on are compared
LYING = 0.006  # metres up to which a face of it lies on what is beneath it
NEAR, BESIDE = 0.014, 0.006  # metres, off a surface and along it, up to which a point counts as above or below it
SHOWS = 0.0003  # metres that its outside keeps above what is beneath it
EDGE = 0.0025  # and that it may sink by along its edges, where it is no thicker than that
SCAN = 10  # steps from the trunk to the course it is strung in
EASED = 30  # rounds of evening out how far its points go


def muscles(binding):
    """The ids of the muscles whose weights this module gives, by `binding` in rig/joints.yaml."""
    parts = [spec.get("muscles", [name]) for name, spec in binding.get("strung", {}).items()]
    parts += [muscle for entry in binding.get("held", {}).get("on_the_way", ()) for muscle in entry["muscles"]]
    return {sid for part in parts for sid in part}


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

    def under(self, most, fixed, rounds=EASED):
        """Values that run evenly over the muscle and stay under `most`; `fixed` points have theirs whole."""
        x = np.ones(len(self.at))
        np.minimum.at(x, self.of, most)
        most, held = x.copy(), np.zeros(len(self.at), bool)
        held[self.of[fixed]] = True
        for _ in range(rounds):
            x = np.where(held, most, np.minimum(most, (x + self.mean @ x) / 2))
        return x[self.of]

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
    parts = [skin._surface_points(P, F, SAMPLING) for sid in bones for _, P, F in meshes[sid]]
    return cKDTree(np.concatenate(parts)).query(V)[0]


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


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def surface(meshes):
    """Points spread over the faces of meshes [(V, F)] and the faces' outward normals there."""
    points, normals = [], []
    for V, F in meshes:
        a, b, c = np.asarray(V, float)[F].transpose(1, 0, 2)
        normal, steps = _unit(np.cross(b - a, c - a)), _steps(V, F)
        for n in np.unique(steps):
            shares, which = _shares(n), steps == n
            points.append(np.einsum("sk,kfd->fsd", shares, np.stack([a, b, c])[:, which]).reshape(-1, 3))
            normals.append(np.repeat(normal[which], len(shares), axis=0))
    return np.concatenate(points), np.concatenate(normals)


def _steps(V, F):
    """Into how many parts each side of a face is cut for points no further apart than APART."""
    corners = np.asarray(V, float)[F]
    longest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
    return np.maximum(np.ceil(longest / APART).astype(int), 1)


def _shares(n):
    """The shares of its corners in the middles of the upright small triangles of a face cut n times."""
    at = np.array([(i + 1 / 3, j + 1 / 3) for i in range(n) for j in range(n - i)]) / n
    return np.c_[at, 1 - at.sum(axis=1)]


def _above(points, tree, at, normals):
    """Which of `points` have a surface near them, straight before or behind them, and how far above it they are; less
    than none is below. The surface is given by points `at`, their `tree` and the normals there."""
    distance, nearest = tree.query(points, distance_upper_bound=NEAR)
    k = np.flatnonzero(np.isfinite(distance))
    off, normal = points[k] - at[nearest[k]], normals[nearest[k]]
    above = np.einsum("ij,ij->i", off, normal)
    straight = np.linalg.norm(off - above[:, None] * normal, axis=1) < BESIDE
    return k[straight], above[straight]


def held(skeleton, parts, W, spec, under, bones, matrices, free=()):
    """Weights W (n, J) of a muscle held where it lies on something on its way from one bone to another.

    Strung in a straight line, a muscle of the back would run through the ribs, round which it lies. So a point follows
    its line only as far as its outside stays above what is `under` it (a `surface`) in each of the poses `matrices`
    (skin matrices that move the arms alone), and goes for the rest with what carries that, by its entry `spec` of
    `held`. `parts`: its meshes [(V, F)]; `bones`: the `surface` of those that move on the base; what lies on them, and
    the parts with these numbers in `free`, follow the line whole."""
    V, sheet = np.concatenate([P for P, _ in parts]).astype(float), _Sheet(parts)
    at, normals = under
    if spec["base"] == "trunk":
        moves = np.array([not name.startswith(TRUNK) for name in skeleton.names])
        home = skin.restrict(W, np.flatnonzero(~moves), V)
    else:  # seen from the base, which stands still then
        base = skeleton.index(spec["base"] + "_r")
        moves = np.arange(len(skeleton.names)) != base
        home = np.tile(~moves * 1.0, (len(V), 1))
        matrices = [np.linalg.inv(M[base]) @ M for M in matrices]
    # the outside: points of its faces that do not lie on what is under it with their back to it
    faces = meshops.merge(parts)[1]
    steps = _steps(V, faces)
    corner = np.concatenate([np.repeat(faces[steps == n], len(_shares(n)), axis=0) for n in np.unique(steps)])
    share = np.concatenate([np.tile(_shares(n), ((steps == n).sum(), 1)) for n in np.unique(steps)])
    points = np.einsum("pk,pkd->pd", share, V[corner])
    facing = _unit(np.cross(V[corner[:, 1]] - V[corner[:, 0]], V[corner[:, 2]] - V[corner[:, 0]]))
    tree = cKDTree(at)
    distance, nearest = tree.query(points, k=12, distance_upper_bound=LYING)
    lies = np.isfinite(distance)
    lies[lies] = np.einsum("ij,ij->i", facing[np.nonzero(lies)[0]], normals[nearest[lies]]) < -0.2
    out = ~lies.any(axis=1)
    corner, share, points = corner[out], share[out], points[out]
    keeps = np.full(len(points), SHOWS)
    k, above = _above(points, tree, at, normals)
    keeps[k] = np.minimum(above - EDGE, SHOWS)

    may = np.ones(len(V))
    for M in matrices:
        way = pose.skin(V, np.tile(np.arange(W.shape[1]), (len(V), 1)), W, M) - V
        for step in range(1, SCAN + 1):
            goes = np.minimum(step / SCAN, may)
            k, above = _above(np.einsum("pk,pkd->pd", share, (V + goes[:, None] * way)[corner]), tree, at, normals)
            sunk = np.unique(corner[k[above < keeps[k]]])
            sunk = sunk[may[sunk] >= step / SCAN]
            may[sunk] = (step - 1) / SCAN
    whole = (cKDTree(bones[0]).query(V)[0] < CONTACT) & (W[:, moves].sum(axis=1) > 0.5)
    whole |= np.isin(np.repeat(np.arange(len(parts)), [len(P) for P, _ in parts]), free)
    goes = sheet.under(np.where(whole, 1.0, np.maximum(may, spec.get("least", 0.0))), whole)
    return goes[:, None] * W + (1 - goes)[:, None] * home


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
    origin &= _along(ends, V)[1] > spec.get("away", 0.0)
    if not insertion.any() or not origin.any():
        raise ValueError("strung: a muscle that lies on no bone of its origin or its insertion")
    from_origin, from_insertion = sheet.way(np.flatnonzero(origin)), sheet.way(np.flatnonzero(insertion))
    t = sheet.evened(from_origin / np.maximum(from_origin + from_insertion, 1e-9), fixed=origin | insertion)

    # the fibre a point lies on, counted across the muscle: the line at its place between the lines from start to end
    joints, starts = riders(spec.get("from", ()))
    if "starts" in spec:
        trunk = skeleton.positions[skeleton.index("spine_05")]
        starts = np.array([trunk + shape.place(skeleton, "spine_05", at)[0] for at in spec["starts"]])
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
    if "over" in spec:  # over the head of the humerus, about whose centre it turns
        over = strung * np.interp(fibre, np.arange(len(joints)), spec["over"]) * np.clip(1.7 - off / HEAD, 0, 1)
        left = 1 - over / np.maximum(strung, 1e-9)
        near, far = near * left, far * left
        W[:, skeleton.keeps[to[0]]] += over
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

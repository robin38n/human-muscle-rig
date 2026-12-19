"""The cover of the full model: the skin over it and the subcutaneous fat beneath, two layers of their own (ADR 44).

BodyParts3D has the skin of its man (FJ2810), a closed shell about 2 mm thick, which the geometry stage fills to know
the inside of the body. The skin is the boundary of that inside on the lattice: above the chin the head's own form
(generate.head), so that it has no face; the groin opened round the pubic symphysis, so that it has no genitals; parted
where a limb only touches the trunk or the other leg. It is meshed as the lighter model's surface is (lite.surface,
lite.decimate). Its weights follow the structures beneath it and blend along the surface across each joint.

The targets for the skin and fat come from regional and local measurements (rig/subcutis.yaml). The outline rounds
out where the layers need more space. In tight folds the fat thins to what fits over the underlying structures.
The fat is a closed shell for each of its depots (subcutis.depots), cut along the skin's edges between segments; head,
hands and feet have none.

They take no part in the motion: placing the figure, its holds, balance, the carried motion and the checks of the four
layers do not see them.
`uv run python -m pipeline.cover` builds them and writes renders into build/renders/cover/.
"""

import dataclasses
import pickle

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from . import (
    breast,
    catalog,
    generate,
    geometry,
    kept,
    lattice,
    lite,
    meshops,
    model,
    rig,
    shade,
    skin,
    subcutis,
    voxel,
)
from .paths import BODY, BUILD, build_of

THICKEST = max(subcutis.load()["skin"].values()) / 1000  # metres of the thickest skin (the back's)
CLEAR = THICKEST + 0.001  # initial padding over the drawn meshes, except in the hand and the axillary fold
GROIN_OPEN = 0.025  # radius of the ball that the groin is opened with: what is thinner there goes
GROIN_BELOW, GROIN_ABOVE = 0.15, 0.02  # metres below and above the pubic symphysis where it is opened
GROIN_BACK, GROIN_WIDE = 0.05, 0.06  # metres behind the symphysis and to either side of the midline
SKIN_JOINED = {"upper_arm": 0.14, "thigh": 0.16}  # the upper arm gets its own cut below
FOLD_CLEAR = 0.0025  # metres of tissue to keep on each side of the slit under the arm
SKIN_TRIANGLES, SKIN_EXTREMITY = 31_500, 8_000  # the skin after decimation, and of them in both hands and feet
BENEATH = 16  # the skin's weights: the mean of those of the full model's vertices this many nearest to each of its own
UNDER = 0.003  # metres under the skin where a vertex's or face's segment is read on the lattice
MARGIN = 0.0008  # room for the surfaces between vertices, where a triangle can cut across a bulge
FACE_CLEAR = 0.0003  # leave room for both surfaces to round to the compressed GLB's position grid
MIN_FAT = 0.00035  # keep the two faces distinct even where the fat is compressed
PIECE = 40  # faces: a piece of a depot smaller than this goes to the depot round it
SMOOTHING = 4  # rounds of averaging the depots' shares with the neighbouring vertices': how round their borders run


def build(log=print, body=BODY):
    """The cover of a body as build/ holds it: a model.Model with the layers `fat` and `skin` and their structures,
    made anew when something its making used has changed (kept.apart)."""
    folder = build_of(body)
    stored = folder / "cover.pkl"
    kept.apart("cover", "cover._store", [stored], log, body)
    return pickle.loads(stored.read_bytes())


def _store():
    (BUILD / "cover.pkl").write_bytes(pickle.dumps(_assemble(print), protocol=pickle.HIGHEST_PROTOCOL))


# ------------------------------------------------------------------------------------------------- the skin's solid


def _lattice(body):
    """The saved lattice as lattice.Body, which the generators' helpers read."""
    out = lattice.Body(body.grid, body.label, None, body.inside, None)
    out.part, out.parts = body.part, body.parts
    return out


def _distance(occ, h):
    """Distance in metres to the structures as drawn, the left half mirrored in."""
    whole = np.concatenate([occ, occ[::-1][: lite.PAD]], axis=0)
    return ndimage.distance_transform_edt(~whole)[: len(occ)].astype(np.float32) * h


def _groin(body, lat, occ, log):
    """Open `occ` round the pubic symphysis with a ball of radius GROIN_OPEN: what hangs off the groin goes, and the
    thighs part where only that joined them."""
    h, nx = body.grid.h, occ.shape[0]
    symphysis = lat.bone("hip_bone")[-int(round(0.01 / h)) :]  # within a centimetre of the midline
    ys, zs = body.grid.centers(1), body.grid.centers(2)
    j, k = np.flatnonzero(symphysis.any(axis=(0, 2))), np.flatnonzero(symphysis.any(axis=(0, 1)))
    lo = np.array([nx - int(round(GROIN_WIDE / h)), np.searchsorted(ys, ys[j[0]] - GROIN_BELOW),
                   np.searchsorted(zs, zs[k[0]] - GROIN_BACK)])  # fmt: skip
    hi = np.array([nx, np.searchsorted(ys, ys[j[-1]] + GROIN_ABOVE), occ.shape[2]])
    r = GROIN_OPEN / h
    wide_lo, wide_hi = np.maximum(lo - int(np.ceil(r)) - 2, 0), np.minimum(hi + int(np.ceil(r)) + 2, occ.shape)
    wide = tuple(slice(a, b) for a, b in zip(wide_lo, wide_hi))
    region = occ[wide]
    region = np.concatenate([region, region[::-1]], axis=0)  # the block ends at the midline: the left side mirrored
    fits = ndimage.distance_transform_edt(region) > r  # where the ball fits
    opened = (ndimage.distance_transform_edt(~fits) <= r)[: occ[wide].shape[0]]
    inner = tuple(slice(a - w, b - w) for a, b, w in zip(lo, hi, wide_lo))
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    taken = occ[box] & ~opened[inner]
    occ[box] &= opened[inner]
    log(f"groin: {taken.sum() * h**3 * 1e6:.0f} cm3 taken off (half body)")
    return occ


def _drawn(body, m):
    """The structures' voxels and those the meshes of a model pass through (right half): what the skin covers, as it
    is drawn. (Not the meshes' insides by winding number: a mesh not quite closed would stripe the lattice.)"""
    V = np.concatenate([layer.V for layer in m.layers.values()]).astype(np.float64)
    offsets = np.cumsum([0] + [len(layer.V) for layer in m.layers.values()][:-1])
    F = np.concatenate([layer.F.astype(np.int64) + off for layer, off in zip(m.layers.values(), offsets)])
    return voxel.surface(V, F, body.grid) | (body.label > 0)


def _axilla(body, occ, distance, skeleton, structure_limb):
    """Separate the hanging arm from the ribs up to the axillary fold. A one-cell cut can close again during
    meshing, stretching a bridge from the flank all the way up with the arm. Follow the smooth bisector of the
    two sets of structures and stop as soon as either would lose its padding.
    """
    shoulder, elbow = (skeleton.positions[skeleton.index(name)] for name in ("upper_arm_r", "forearm_r"))
    g = body.grid
    x, y = g.centers(0), g.centers(1)
    across = slice(*np.searchsorted(x, shoulder[0] + np.array([-0.07, 0.07])))
    along = slice(*np.searchsorted(y, [elbow[1] - 0.035, shoulder[1] - 0.04]))
    block = (across, along, slice(None))
    labels = body.label[block]
    arm = structure_limb[labels] == 1
    to_arm = ndimage.distance_transform_edt(~arm) * g.h
    to_trunk = ndimage.distance_transform_edt((labels == 0) | arm) * g.h
    delta = np.abs(ndimage.gaussian_filter(to_arm - to_trunk, 0.005 / g.h, mode="nearest"))
    below = (shoulder[1] - y[along]) / (shoulder[1] - elbow[1])
    # Smooth the contact imprint in the source before parting the surfaces.
    raw = occ[block]
    soft = ndimage.gaussian_filter(raw.astype(np.float32), 0.004 / g.h, mode="nearest")
    w = np.clip((0.04 - delta) / 0.02, 0, 1) * np.clip((below[None, :, None] - 0.20) * 12, 0, 1)
    gap = delta < 0.005
    too_close = (gap & (distance[block] < FOLD_CLEAR)).any(axis=(0, 2))
    end = below[too_close].max(initial=0.4)
    occ[block] = ((1 - w) * raw + w * soft > 0.42) & ~(gap & (below[None, :, None] > end))


def skin_solid(body, m, skeleton, structure_limb, regions, log=print):
    """The skin's solid on the lattice (right half), over the full model `m`."""
    h = body.grid.h
    lat = _lattice(body)
    above, _ = generate.above_chin(lat)
    occ = body.inside & ~above  # over the head the head's form, which the clearance below lays round it
    coarse = lite._blocks(occ)[0].mean(axis=(1, 3, 5)) >= 0.5
    carve = lite._up(lite.contacts(body, coarse, skeleton, structure_limb, log, SKIN_JOINED), occ.shape)
    # Above the elbow only the axillary fold parts. A boundary between deltoid and back is continuous skin.
    carve[:, body.grid.centers(1) >= skeleton.positions[skeleton.index("forearm_r"), 1]] = False
    occ &= ~carve
    del carve, coarse
    occ = _groin(body, lat, occ, log)
    distance = _distance(_drawn(body, m), h)
    padding = distance <= CLEAR
    for kind, block, away in regions:
        if kind == "hand":  # the back's padding would join neighbouring fingers
            padding[block] &= (distance[block] <= 0.00225) | (away > 0.015)
    occ |= padding
    _axilla(body, occ, distance, skeleton, structure_limb)
    del distance, padding
    occ = lite._largest(lite._fill_holes(occ))
    log(f"skin: {occ.sum() * h**3 * 1e3:.1f} litres within it (half body)")
    return occ


# ------------------------------------------------------------------------------------------------- the skin's mesh


def _symmetric(V, F):
    """(mirror map, vertex normals alike on both sides, on the midline in its plane) of a mesh its own mirror image."""
    mirror = lite.mirror_map(V)
    N = meshops.vertex_normals(V, F)
    left = np.flatnonzero(V[:, 0] > 0)
    N[left] = N[mirror[left]] * [-1.0, 1.0, 1.0]
    N[mirror == np.arange(len(V)), 0] = 0.0
    return mirror, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def _neighbour_mean(V, F):
    """Average over the edges of a closed surface, giving more weight to closer neighbours."""
    i, j = _edges(F)[0].T
    inverse = 1 / np.maximum(np.linalg.norm(V[i] - V[j], axis=1), 1e-6)
    graph = coo_matrix((inverse, (i, j)), shape=(len(V), len(V))).tocsr()
    return diags(1 / graph.sum(axis=1).A1) @ graph


def _diffuse(V, F, values, width):
    """Blend vertex values along the surface, even where an arm lies against the trunk. One implicit step of
    heat diffusion, with diffusion length `width` in metres. In two dimensions the mean squared travel of a
    random walk in one step is the mean squared edge length.
    """
    i, j = _edges(F)[0].T
    distance2 = np.sum((V[i] - V[j]) ** 2, axis=1)
    rates = (width**2 / np.bincount(i))[i] / np.maximum(distance2, 1e-12)
    graph = coo_matrix((rates, (i, j)), shape=(len(V), len(V))).tocsc()
    return spsolve(diags(1 + graph.sum(axis=1).A1, format="csc") - graph, values)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _tree(V, F):
    """Triangle queries in the same Blender process that decimates the skin."""
    from mathutils.bvhtree import BVHTree

    return BVHTree.FromPolygons(V.tolist(), F.tolist(), all_triangles=True)


def _clear_faces(V, n, dermis, thick, F, mirror, inside, P, faces):
    """A triangle can cut across a muscle even if all three vertices clear it. For each crossing, shift its
    corners by the height of the protruding tissue above the triangle's plane. Take small steps as the plane
    itself turns. Compress the fat first, then move both layers together where it is already very thin.
    """
    for _ in range(8):
        inner = V - n * (dermis + thick + FACE_CLEAR)[:, None]
        pairs = _tree(inner, F).overlap(inside)
        if not pairs:
            return
        over, under = np.asarray(pairs).T
        corners = F[over]
        a, b, c = inner[corners].transpose(1, 0, 2)
        normal = _unit(np.cross(b - a, c - a))
        height = np.einsum("ijk,ik->ij", P[faces[under]] - a[:, None], normal).max(axis=1)
        shift = np.zeros(len(V))
        np.maximum.at(shift, corners, (height + 0.0002)[:, None])
        shift = np.minimum(np.maximum(shift, shift[mirror]), 0.0012)
        compressed = np.minimum(shift, thick - MIN_FAT)
        thick -= compressed
        V += n * (shift - compressed)[:, None]
    if _tree(V - n * (dermis + thick + FACE_CLEAR)[:, None], F).overlap(inside):
        raise RuntimeError("Insufficient clearance beneath the fat after fitting")


def _fit(V, F, segment, covered, m, log):
    """Fit the two layers over the actual triangles of the model, before cutting the depots. Returns the skin,
    outer and inner fat surfaces, each with the topology of the skin.
    """
    from . import rays

    P, _, _, faces = rays.joined(m)
    inside = _tree(P, faces)

    def room(points):
        return np.array([inside.find_nearest(v)[3] for v in points])

    # Relax decimation creases without shrinking narrow fingers and toes.
    mean = _neighbour_mean(V, F)
    for step in (0.55, -0.4, 0.55, -0.4):
        V = V + step * (mean @ V - V)
    mirror, N = _symmetric(V, F)
    area = np.bincount(F.ravel(), weights=np.repeat(meshops.face_areas(V, F) / 3, 3))
    targets = np.column_stack(subcutis.targets(V, N, area, segment, m.skeleton))
    dermis, fat = _diffuse(V, F, targets, subcutis.load()["blend"] / np.sqrt(2)).T

    # Share a local shortage across the neighbouring skin. Two facing surfaces can each take less than half
    # the gap, so growing the fat cannot seal a fold or weld the thighs together.
    shortage = np.maximum(0, dermis + fat + MARGIN - room(V))
    shortage[~covered] = 0
    lift = _diffuse(V, F, shortage, 0.02)
    surface = _tree(V, F)
    directions = _unit(N + mean @ N)
    for k in np.flatnonzero(lift > 0):
        n = directions[k]
        gap = surface.ray_cast(V[k] + 1e-5 * n, n, 5 * lift[k])[3]
        if gap is not None:
            lift[k] = min(lift[k], 0.20 * gap)
    lift = np.minimum(lift, mean @ lift)
    V += directions * lift[:, None]
    V = (V + V[mirror] * [-1, 1, 1]) / 2
    thick = np.clip(room(V) - dermis - MARGIN, MIN_FAT, fat)
    thick = np.minimum(thick, thick[mirror])
    _, N = _symmetric(V, F)
    # Smooth the inset directions over sharp changes of curvature so the inner surface does not turn over.
    n = N
    for _ in range(3):
        n = _unit(n + mean @ n)
    _clear_faces(V, n, dermis, thick, F[covered[F].any(axis=1)], mirror, inside, P, faces)
    _log_room(room(V), dermis, thick, segment, log)
    outer = V - n * dermis[:, None]
    inner = outer - n * thick[:, None]
    return V, outer, inner


def _beneath(V, F, N, mirror, m, extremity):
    """Sample weights inside the skin so the other side of a fold has little influence. Blend along the surface
    over a wider band at the shoulder where the arm has to unfold from the flank, a narrow one on the fingers.
    """
    skeleton = m.skeleton
    layers = list(m.layers.values())
    P = np.concatenate([la.V for la in layers]).astype(np.float64)
    J = np.concatenate([la.joints for la in layers]).astype(np.int64)
    Wt = np.concatenate([la.weights for la in layers]).astype(np.float64)
    right = np.flatnonzero(V[:, 0] <= 0)
    sample = V - N * np.where(extremity, 0.002, 0.007)[:, None]
    distance, nearest = cKDTree(P).query(sample[right], k=BENEATH, workers=-1)
    share = 1 / np.maximum(distance, 1e-4) ** 2
    share /= share.sum(axis=1, keepdims=True)
    W = np.zeros((len(V), len(skeleton.names)))
    np.add.at(W, (np.repeat(right, BENEATH * 4), J[nearest].ravel()), (share[:, :, None] * Wt[nearest]).ravel())
    left = np.flatnonzero(V[:, 0] > 0)
    W[left] = W[mirror[left]][:, skeleton.mirror]
    midline = np.flatnonzero(mirror == np.arange(len(V)))
    W[midline] = (W[midline] + W[midline][:, skeleton.mirror]) / 2
    shoulder = skeleton.positions[skeleton.index("upper_arm_r")]
    both = np.column_stack((-np.abs(V[:, 0]), V[:, 1:]))
    near = np.clip((0.3 - np.linalg.norm(both - shoulder, axis=1)) / 0.1, 0, 1)
    width = np.where(extremity, 0.005, 0.014) * (1 - near) + 0.032 * near
    for _ in range(2):
        W = _diffuse(V, F, W, width / np.sqrt(2))
    return W


def _influences(V, W, skeleton):
    """Keep the same four influences on mirrored points even when several joints have equal weights."""
    mirror = lite.mirror_map(V)
    midline = mirror == np.arange(len(V))
    W[midline] = lite._drop_in_pairs(W[midline], skeleton)
    joints, weights = skin.top_influences(W, skeleton.parents)
    left = (V[:, 0] > 0) & ~midline
    weights[left] = weights[mirror[left]]
    joints[left] = np.where(weights[left] > 0, skeleton.mirror[joints[mirror[left]]], 0)
    return joints, weights


def _under(body, points, normals, field, default=0):
    """Values of a lattice field (right half) UNDER metres beneath points of either side along their normals."""
    p = points - normals * UNDER
    p[:, 0] = -np.abs(p[:, 0])
    idx = np.round(body.grid.index(p)).astype(int)
    idx[:, 0] = np.minimum(idx[:, 0], field.shape[0] - 1)  # the midline: the last column, not beyond it
    ok = np.all((idx >= 0) & (idx < np.array(field.shape)), axis=1)
    out = np.full(len(points), default, field.dtype)
    out[ok] = field[tuple(idx[ok].T)]
    return out


# ------------------------------------------------------------------------------------------------- the fat


def _edges(F):
    """(directed edges (3n, 2) in the faces' order, the face of each)."""
    return np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2), np.repeat(np.arange(len(F)), 3)


def _neighbours(F, n):
    """The three faces across the edges of every face of a closed mesh with `n` vertices: (faces, 3)."""
    E, face = _edges(F)
    key = E[:, 0] * n + E[:, 1]
    order = np.argsort(key)
    across = order[np.searchsorted(key[order], E[:, 1] * n + E[:, 0])]
    return face[across].reshape(-1, 3)


def _face_mirror(F, mirror, n):
    """Index of every face's mirror image."""
    key = lambda faces: (lambda s: (s[:, 0] * n + s[:, 1]) * n + s[:, 2])(np.sort(faces, axis=1))  # noqa: E731
    own = key(F)
    order = np.argsort(own)
    return order[np.searchsorted(own[order], key(mirror[F]))]


def _depot_faces(body, V, F, mirror, seg):
    """The depot (index into subcutis.depots(), -1 none) of every face of the skin's mesh by the segment beneath it,
    with stray faces and pieces smaller than PIECE given to the depot round them, alike on both sides."""
    of_segment = np.full(len(subcutis.SEGMENTS), -1)
    for k, (_, segs) in enumerate(subcutis.depots()):
        of_segment[segs] = k
    centre = V[F].mean(axis=1)
    normal = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    depot = of_segment[_under(body, centre, normal, seg)]
    near = _neighbours(F, len(V))
    for _ in range(3):  # a face whose neighbours agree on another depot takes theirs
        a, b, c = depot[near].T
        two = np.where(a == b, a, np.where(b == c, b, np.where(a == c, a, depot)))
        depot = np.where((two != depot) & ((a == two).astype(int) + (b == two) + (c == two) >= 2), two, depot)
    for _ in range(4):  # pieces too small to stand alone
        changed = False
        for k in np.unique(depot):
            mine = depot == k
            rows = np.repeat(np.flatnonzero(mine), 3)
            cols = near[mine].ravel()
            inside = depot[cols] == k
            graph = coo_matrix((np.ones(inside.sum()), (rows[inside], cols[inside])), shape=(len(F), len(F)))
            _, piece = connected_components(graph, directed=False)
            sizes = np.bincount(piece[mine], minlength=piece.max() + 1)
            for p in np.flatnonzero((sizes > 0) & (sizes < PIECE)):
                faces = np.flatnonzero(mine & (piece == p))
                around = depot[near[faces].ravel()]
                around = around[around != k]
                if len(around):
                    depot[faces] = np.bincount(around + 1).argmax() - 1
                    changed = True
        if not changed:
            break
    twin = _face_mirror(F, mirror, len(V))
    left = V[F].mean(axis=1)[:, 0] > 0
    depot[left] = depot[twin[left]]
    return depot


def _smooth_borders(V, F, depot, mirror):
    """The skin's faces cut along smooth borders between the depots: (B, faces, the depot of each face, -1 none).

    Each depot's share of the faces round a vertex is averaged SMOOTHING times with its neighbours'. A vertex belongs
    to the depot of the largest share, and a face whose corners belong to two or three is cut where their shares are
    equal, so that a border runs across the faces and not along their edges; a depot so meets itself nowhere at a
    point. B (sparse, points by vertices) gives the cut's points from the skin's vertices, the vertices first."""
    n = len(V)
    label = depot + 1
    share = np.zeros((n, len(subcutis.depots()) + 1))
    np.add.at(share, (F.ravel(), np.repeat(label, 3)), 1.0)
    E = np.unique(np.sort(_edges(F)[0], axis=1), axis=0)
    A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    A = diags(1 / np.asarray(A.sum(axis=1)).ravel()) @ A
    share /= share.sum(axis=1, keepdims=True)
    for _ in range(SMOOTHING):
        share = (share + A @ share) / 2
    left = np.flatnonzero(V[:, 0] > 0)
    share[left] = share[mirror[left]]  # alike on both sides
    owner = share.argmax(axis=1)
    cross = E[owner[E[:, 0]] != owner[E[:, 1]]]  # edges between two depots: cut where their shares are equal
    i, j = cross.T
    gap = lambda v: share[v, owner[i]] - share[v, owner[j]]  # noqa: E731
    t = np.clip(gap(i) / np.maximum(gap(i) - gap(j), 1e-12), 0.05, 0.95)
    key = i * n + j
    order = np.argsort(key)

    def point(a, b):
        """The cut's point on the edge (a, b)."""
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        return n + order[np.searchsorted(key[order], lo * n + hi)]

    m = n + len(cross)
    rows = np.r_[np.arange(n), np.arange(n, m), np.arange(n, m)]
    B = coo_matrix((np.r_[np.ones(n), 1 - t, t], (rows, np.r_[np.arange(n), i, j])), shape=(m, n)).tocsr()
    a, b, c = owner[F].T
    one = (a == b) & (b == c)
    faces, labels = [F[one]], [a[one]]
    # two depots: the odd corner first, then (odd, its two points), (point, the other corners), (the other, points)
    two = ~one & ((a == b) | (b == c) | (a == c))
    rotated = np.where((a == b)[:, None], F[:, [2, 0, 1]], np.where((a == c)[:, None], F[:, [1, 2, 0]], F))[two]
    o, p, q = rotated.T
    op, oq = point(o, p), point(o, q)
    faces += [np.stack([o, op, oq], 1), np.stack([op, p, q], 1), np.stack([op, q, oq], 1)]
    labels += [owner[o], owner[p], owner[p]]
    # three depots: each corner's two halves of the triangle up to its middle
    three = ~one & ~two
    a3, b3, c3 = F[three].T
    ab, bc, ca = point(a3, b3), point(b3, c3), point(c3, a3)
    g = m + np.arange(len(a3))  # the middle of the three points
    for corner, first, second in ((a3, ab, ca), (b3, bc, ab), (c3, ca, bc)):
        faces += [np.stack([corner, first, g], 1), np.stack([corner, g, second], 1)]
        labels += [owner[corner], owner[corner]]
    B = vstack([B, (B[ab] + B[bc] + B[ca]) / 3]).tocsr()
    return B, np.concatenate(faces), np.concatenate(labels) - 1


def _shell(outer, inner, F, outside, inside):
    """Join the two fitted surfaces along the depot rim. Returns vertices, normals, faces and source indices."""
    used = np.unique(F)
    local = np.full(len(outer), -1)
    local[used] = np.arange(len(used))
    n = len(used)
    Vs = np.concatenate([outer[used], inner[used]])
    Ns = np.concatenate([outside[used], -inside[used]])
    f = local[F]
    E, _ = _edges(f)
    key = E[:, 0] * n + E[:, 1]
    rim = E[~np.isin(key, E[:, 1] * n + E[:, 0])]
    a, b = rim.T
    # Both depots triangulate their common wall along the same diagonal even when the quad is not planar.
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    wall = np.stack([np.stack([hi, lo, lo + n], axis=1), np.stack([hi, lo + n, hi + n], axis=1)], axis=1)
    wall[a > b] = wall[a > b, :, ::-1]
    walls = wall.reshape(-1, 3)
    return Vs, Ns, np.concatenate([f, f[:, ::-1] + n, walls]), np.concatenate([used, used])


# ------------------------------------------------------------------------------------------------- the layers


def _assemble(log):
    body = lite.Body()
    g = body.grid
    skeleton = rig.build()
    meshes = geometry.load_meshes()
    limb = skin.solve_field(skeleton, rig.bone_weights(skeleton, meshes), log).structure_limb
    regions = lite.extremity_regions(body, skeleton, limb)

    def extremity(points):
        return lite.extremity_distance(body, regions, points)[0]

    m = model.build(log)
    occ = skin_solid(body, m, skeleton, limb, regions, log)
    V, F = lite.decimate(*lite.surface(body, occ, [], log), SKIN_TRIANGLES, extremity, log, own=SKIN_EXTREMITY)
    V, F = V.astype(np.float64), F.astype(np.int64)
    own = breast.spec()
    if own:  # finer faces where she rises into breasts
        V, F = breast.refine(V, F, breast.footprint(V, own, np.ones(len(V), bool))["s"] < 1.15)
        V = (V + V[lite.mirror_map(V)] * [-1, 1, 1]) / 2
    mirror, N = _symmetric(V, F)
    by_id = {s.id: s for s in catalog.load() if s.layer in catalog.COVER}

    def layer(name, V, N, F, joints, weights, cells, occlusion):
        log(f"{name}: {len(F)} triangles, {len(V)} vertices")
        return model.Layer(name, V.astype(np.float32), N.astype(np.float32), model.uv_for(cells, occlusion),
                           joints, weights, F.astype(np.uint32), cells, occlusion)  # fmt: skip

    seg = subcutis.segments(g, body.part, body.parts, body.label, limb, skeleton)
    vertex_seg = _under(body, V, N, seg, np.int8(-1))
    if (vertex_seg < 0).any():
        raise RuntimeError("Cannot assign a thickness outside the body's lattice")
    faces = _depot_faces(body, V, F, mirror, seg)
    if own:  # the breast's fat is the chest's, also below the sternum
        foot = breast.footprint(V, own, np.ones(len(V), bool))
        inside = (foot["s"][F] < 1).all(axis=1) & foot["front"][F].all(axis=1)
        faces[inside] = [sid for sid, _ in subcutis.depots()].index("subcutaneous_fat_chest")
    B, Fc, depot = _smooth_borders(V, F, faces, mirror)
    del seg
    covered = np.isin(np.arange(len(V)), Fc[depot >= 0])
    V, outer, inner = _fit(V, F, vertex_seg, covered, m, log)
    mirror, N = _symmetric(V, F)
    W = _beneath(V, F, N, mirror, m, extremity(V) == 0)
    gland = None
    if own:
        V, outer, W, gland = _breasts(V, F, N, W, outer, inner, mirror, m, own, log)
        mirror, N = _symmetric(V, F)
    joints_c, weights_c = _influences(B @ V, B @ W, skeleton)
    joints, weights = joints_c[: len(V)], weights_c[: len(V)]
    # Use the skin's exposure for both layers. Soften isolated dark samples and the shadow of a resting
    # arm on the flank, which stays baked into the palette when the arm lifts.
    exposure = shade.occlusion(V, N, shade.density(occ), g)
    shading = ((exposure + _neighbour_mean(V, F) @ exposure) / 2).astype(np.float32)
    # Cut the fitted triangles themselves. Offsetting a new point along an interpolated normal can turn a
    # narrow triangle inside out. Compute normals before the cut so they match across depot boundaries.
    outside = _unit(B @ meshops.vertex_normals(outer, F))
    inside = _unit(B @ meshops.vertex_normals(inner, F))
    outer, inner, shading_c = B @ outer, B @ inner, B @ shading

    out = model.Model(skeleton)
    parts = []
    for k, (sid, _) in enumerate(subcutis.depots()):
        if not (depot == k).any():
            raise RuntimeError(f"{sid}: no face of the skin lies over it")
        Vs, Ns, Fs, source = _shell(outer, inner, Fc[depot == k], outside, inside)
        assert meshops.edge_stats(Fs) == (0, 0), sid
        parts.append((by_id[sid], Vs, Ns, Fs, source))
        log(f"{sid}: {meshops.volume(Vs, Fs) * 1e3:.2f} litres, {(depot == k).sum()} faces under the skin")
    if gland is not None:  # its source indices are the skin's vertices, the first rows of B
        top, bottom, faces = gland
        Vs, Ns, Fs, source = _shell(top, bottom, faces, _unit(meshops.vertex_normals(top, F)),
                                    _unit(meshops.vertex_normals(bottom, F)))  # fmt: skip
        assert meshops.edge_stats(Fs) == (0, 0), "mammary_gland"
        parts.append((by_id["mammary_gland"], Vs, Ns, Fs, source))
    offsets = np.cumsum([0] + [len(p[1]) for p in parts[:-1]])
    source = np.concatenate([p[4] for p in parts])
    out.layers["fat"] = layer("fat", np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]),
                              np.concatenate([p[3] + off for p, off in zip(parts, offsets)]), joints_c[source],
                              weights_c[source], np.concatenate([np.full(len(p[1]), p[0].cell, np.uint16)
                                                                 for p in parts]),
                              shading_c[source].astype(np.float32))  # fmt: skip
    out.layers["skin"] = layer("skin", V, N, F, joints, weights, np.full(len(V), by_id["skin"].cell, np.uint16),
                               shading)  # fmt: skip
    log(f"fat: {sum(meshops.volume(p[1], p[3]) for p in parts) * 1e3:.1f} litres in all")
    out.instances = [model.Instance(s.id, s, s.cell, "m", len(Fs)) for s, _, _, Fs, _ in parts]
    out.instances.append(model.Instance("skin", by_id["skin"], by_id["skin"].cell, "m", len(F)))
    out.covered = coverage(m, out)  # an attribute of the cover's model alone (build)
    log(f"the fat hides {len(out.covered)} of the full model's {len(m.instances)} structures at rest")
    if gland is not None:  # inside the breast: the chest's fat hides it
        out.covered["mammary_gland"] = ["subcutaneous_fat_chest"]
    return out


def _breasts(V, F, N, W, outer, inner, mirror, m, own, log):
    """Raise her skin and the fat's outer face into breasts as deep as `own` asks, give what lies over the ribs their
    weights and find the gland inside. Returns (skin, the fat's outer face, weights, (gland's outer face, its inner
    face, its faces))."""
    skeleton = m.skeleton
    arm = [i for i, name in enumerate(skeleton.names) if name.startswith(("upper_arm", "forearm", "hand"))]
    left = np.flatnonzero(V[:, 0] > 0)
    trunk = W[:, arm].sum(axis=1) < 0.5
    trunk[left] = trunk[mirror[left]]  # alike on both sides, where the weights of a vertex at the armpit differ
    foot = breast.footprint(V, own, trunk)
    d = breast.directions(V, F, N, own)
    target = breast.depth_target(own)
    projection = breast.calibrate(V, F, d, foot["s"], foot["b"], foot["front"], trunk, own, target)
    rise = breast.heights(foot["s"], foot["b"], foot["front"], projection)
    before = breast.bust(V, F, trunk, own)
    share = breast.weight_share(foot["s"], foot["front"])
    thorax = breast.thorax_weights(V, m)
    raised = V + d * rise[:, None]
    raised[left] = raised[mirror[left]] * [-1, 1, 1]  # alike on both sides, to the last bit
    outer = outer + (raised - V)  # the fat's face rises with the skin; its inner face stays at the muscles
    W = W * (1 - share)[:, None] + thorax * share[:, None]
    after = breast.bust(raised, F, trunk, own)
    top, bottom, faces, volume, whole = breast.gland(raised, inner, F, foot, own)
    for face in (top, bottom):
        face[left] = face[mirror[left]] * [-1, 1, 1]
    log(f"breasts: projection {projection * 1000:.1f} mm for a bust {target * 1000:.1f} mm deep; bust depth "
        f"{before[0] * 1000:.1f} -> {after[0] * 1000:.1f} mm, tape {before[1] * 1000:.1f} -> {after[1] * 1000:.1f} mm; "
        f"each {whole / 2e-6:.0f} cm3 over the muscles, {(meshops.volume(raised, F) - meshops.volume(V, F)) / 2e-6:.0f}"
        f" raised; each gland {volume / 2e-6:.0f} cm3 ({volume / whole:.0%})")  # fmt: skip
    return raised, outer, W, (top, bottom, faces)


def coverage(m, cover):
    """{structure of the full model: [the fat's structures over it]} for those the fat hides at rest: rays from every
    direction (rays.DIRECTIONS) meet none of their faces before the fat, and over them lie the depots nearest to their
    vertices. Shown, the fat leaves such a structure out while all the depots over it are shown, and the skin every
    structure of the other layers, so that nothing comes through them as the figure moves (INTEGRATION "Skin and
    fat")."""
    inner = list(m.layers.values())
    fat = cover.layers["fat"]
    seen = bare(fat, inner, m.skeleton)
    order = [sid for sid, _ in subcutis.depots()]
    depot_of_cell = {s.cell: s.id for s in catalog.load() if s.id in order}
    depots = np.flatnonzero(np.isin(fat.cell, list(depot_of_cell)))  # not the gland inside the breast
    tree = cKDTree(fat.V[depots].astype(np.float64))
    instance_of_cell = {inst.cell: inst.id for inst in m.instances}
    out, start = {}, 0
    for layer in inner:
        F = layer.F.astype(np.int64)
        cells, shown = layer.cell[F[:, 0]], seen[start : start + len(F)]
        start += len(F)
        for cell in np.unique(cells):
            mine = cells == cell
            if int(cell) not in instance_of_cell or shown[mine].any():  # a patch's cell, or seen past the fat
                continue
            near = tree.query(layer.V[np.unique(F[mine])].astype(np.float64), workers=-1)[1]
            over = {depot_of_cell[int(c)] for c in fat.cell[depots[near]]}
            out[instance_of_cell[int(cell)]] = sorted(over, key=order.index)
    return out


def _log_room(depth, dermis, fat, segment, log):
    """Compare fitted thickness with the target and the clearance to the nearest model triangle."""
    for _, segments in subcutis.depots():
        for k in segments:
            sel = segment == k
            name = subcutis.SEGMENTS[k]
            free = depth[sel] - dermis[sel] - fat[sel]
            log(
                f"{name:9s} skin {np.median(dermis[sel]) * 1e3:.2f} mm, fat {np.median(fat[sel]) * 1e3:5.2f} "
                f"(target {subcutis.literature_fat(name):5.2f}), negative clearance at {(free < 0).mean():.2%}"
            )


# ------------------------------------------------------------------------------------------------- measures


def _posed(layers, matrices):
    """One mesh of the layers posed by skin matrices: (vertices, faces, the layer of each face)."""
    from . import pose

    V = np.concatenate([pose.skin(la.V.astype(np.float64), la.joints, la.weights, matrices) for la in layers])
    offsets = np.cumsum([0] + [len(la.V) for la in layers][:-1])
    F = np.concatenate([la.F.astype(np.int64) + off for la, off in zip(layers, offsets)])
    return V, F, np.concatenate([np.full(len(la.F), k) for k, la in enumerate(layers)])


def through(over, beneath, matrices, bare=None, step=None):
    """(rays whose first face is one of the layers `beneath` or one of `over`'s from behind, rays that meet the figure)
    over the directions an app views from (rays.VIEWED), posed by skin matrices: what shows through or past the layer
    `over`, and where it is folded through itself. Faces of `beneath` in `bare` (a mask over all of theirs) do not
    count: what `over` leaves bare at rest."""
    from . import rays

    V, F, layer = _posed([over, *beneath], matrices)
    counted = layer > 0
    if bare is not None:
        counted[layer > 0] &= ~bare
    shown = hit = 0
    for d in rays.DIRECTIONS[rays.VIEWED]:
        face, behind = rays.first_hits(V, F, d, step or rays.STEP)
        shown += int((counted[face] | (behind & (layer[face] == 0))).sum())
        hit += len(face)
    return shown, hit


def bare(over, beneath, skeleton):
    """Mask of the faces of `beneath` that rays meet before `over` at rest, from every direction (rays.DIRECTIONS):
    what the layer leaves bare, as the fat leaves hands, feet and head."""
    from . import rays

    identity = np.tile(np.eye(4), (len(skeleton.names), 1, 1))
    V, F, layer = _posed([over, *beneath], identity)
    met = np.zeros(len(F), bool)
    for d in rays.DIRECTIONS:
        face, _ = rays.first_hits(V, F, d, rays.SEEN_STEP)
        met[face] = True
    return met[layer > 0]


def drawn_under_fat(m, cover, patches=(), shown=None):
    """The full model's layers as an app draws them with the fat's structures `shown` (default all): without those
    of its structures that the shown ones hide (cover.covered) and the patches cut into them (`patches`: dicts with
    cell and covering)."""
    shown = set(shown if shown is not None else (s for s, _ in subcutis.depots()))
    owner = {inst.cell: inst.id for inst in m.instances} | {p["cell"]: p["covering"] for p in patches}
    hidden = [cell for cell, sid in owner.items() if sid in cover.covered and set(cover.covered[sid]) <= shown]
    out = []
    for layer in m.layers.values():
        F = layer.F[~np.isin(layer.cell[layer.F[:, 0]], hidden)]
        out.append(dataclasses.replace(layer, F=F))
    return out


def measure(m, cover, frames, patches=()):
    """{frame: (share of the rays that meet the skin from behind first, folded through itself, as nothing else is
    drawn under it; the same for the fat, or a structure of the full model it does not hide where it covers it at
    rest)} in frames {name: local rotations}. `patches`: those cut into `m` (drawn_under_fat)."""
    from . import parallel, pose

    inner = drawn_under_fat(m, cover, patches)
    left = bare(cover.layers["fat"], inner, m.skeleton)

    def one(q):
        matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q))
        skin_ = through(cover.layers["skin"], [], matrices)
        fat = through(cover.layers["fat"], inner, matrices, left)
        return tuple(a / max(b, 1) for a, b in (skin_, fat))

    return dict(zip(frames, parallel.tmap(one, list(frames.values()))))


# ------------------------------------------------------------------------------------------------- checking by eye

DEPOT_COLOURS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#d6302a",
)  # by cell of the fat layer, in order: the depots, then her gland


def check(out, poses=(), log=print):
    """Renders of the cover over the full model, at rest and in the poses named (default: a few that bend far)."""
    from PIL import Image, ImageDraw

    from . import blender_ops, pose

    m, cover = model.build(log), build(log)
    sk = m.skeleton
    out.mkdir(parents=True, exist_ok=True)
    motion = pose.Motion.of(m)
    frames = {"rest": np.zeros((len(sk.names), 4)) + [0, 0, 0, 1]}
    frames |= {f"pose {name}": motion.local(name)[0] for name in motion.poses}
    measured = measure(m, cover, frames)
    ranked = sorted(measured, key=lambda k: -measured[k][0])
    (out / "through.txt").write_text("".join(f"{k:40s} skin {measured[k][0]:.3%}  fat {measured[k][1]:.3%}\n"
                                             for k in ranked))  # fmt: skip
    log(f"rest: {measured['rest'][0]:.3%} of the rays see the skin folded, "
        f"{measured['rest'][1]:.3%} the fat folded or a structure it does not hide")  # fmt: skip
    for i, what in enumerate(("skin", "fat")):
        worst = max(measured, key=lambda k: measured[k][i])
        median = np.median([v[i] for v in measured.values()])
        log(f"{what}: at most {measured[worst][i]:.3%} ({worst}), median {median:.3%}")
    every = [sid for sid, _ in subcutis.depots()]
    # the fat's outer face alone: Blender shades by normals of its own, which the walls between depots would bend
    fat = cover.layers["fat"]
    outer = np.zeros(len(fat.V), bool)
    for cell in np.unique(fat.cell):  # cover._shell: each structure's outer vertices first
        mine = np.flatnonzero(fat.cell == cell)
        outer[mine[: len(mine) // 2]] = True
    fat = dataclasses.replace(fat, F=fat.F[outer[fat.F].all(axis=1)])

    def layers(matrices=None, shown=("skin",), depots=every):
        """As an app draws them: the skin alone, or the fat's depots over what they leave drawn, or the model."""
        if "skin" in shown:
            return lite._layers(model.Model(sk, {"skin": cover.layers["skin"]}), matrices)
        if "fat" not in shown:
            return lite._layers(m, matrices)
        under = dict(enumerate(drawn_under_fat(m, cover, shown=depots)))
        cells = [catalog.CELL_RANGES["fat"][0] + every.index(sid) for sid in depots]
        drawn = dataclasses.replace(fat, F=fat.F[np.isin(fat.cell[fat.F[:, 0]], cells)])
        return lite._layers(model.Model(sk, under | {"fat": drawn}), matrices)

    def coloured():
        """The fat alone, coloured by depot."""
        depot = fat.cell.astype(int) - catalog.CELL_RANGES["fat"][0]
        colours = np.array([[int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)] for c in DEPOT_COLOURS])
        return [{"V": fat.V.astype(np.float64), "F": fat.F.astype(np.int64), "color": colours[depot]}]

    def sheet(name, views, size):
        tiles = []
        for label, drawn, az, el, centre, height in views:
            path = out / "tile.png"
            blender_ops.render(drawn, path, az, el, tuple(centre), height, size, samples=16)
            tile = Image.open(path).convert("RGB")
            ImageDraw.Draw(tile).text((6, 4), label, fill=(0, 0, 0))
            tiles.append(tile)
        (out / "tile.png").unlink()
        w, h = tiles[0].size
        image = Image.new("RGB", (w * len(tiles), h), "white")
        for i, tile in enumerate(tiles):
            image.paste(tile, (i * w, 0))
        image.save(out / f"{name}.png")
        log(f"wrote {out / name}.png")

    whole = (0, 0.86, 0.05)
    states = (("skin", ("skin",)), ("fat", ("fat",)), ("muscles", ()))
    sheet("rest", [(f"{label} {az}", layers(None, shown), az, 5, whole, 1.9)
                   for az in (0, 180) for label, shown in states], (360, 640))  # fmt: skip
    deep = [sid for sid in every if sid != "subcutaneous_fat_thin"]
    sheet("depots", [(f"depots {az}", coloured(), az, 5, whole, 1.9) for az in (0, 90, 180)]
          + [(f"depots without the thin {az}", layers(None, ("fat",), deep), az, 5, whole, 1.9)
             for az in (0, 90, 180)], (360, 640))  # fmt: skip
    head = sk.positions[sk.index("head")] + [0, 0.05, 0.03]
    sheet("head", [(f"{label} {az}", layers(None, shown), az, 5, head, 0.36)
                   for az in (0, 90) for label, shown in states[:2]], (360, 400))  # fmt: skip
    groin = sk.positions[sk.index("pelvis")] + [0, -0.1, 0.06]
    sheet("groin", [(f"{label} {az}", layers(None, shown), az, el, groin, 0.36)
                    for az, el in ((0, 0), (30, -30)) for label, shown in states[:2]], (360, 400))  # fmt: skip
    hand = sk.positions[sk.index("hand_r")] + [0, -0.08, 0]
    sheet("hand", [(f"{label} {az}", layers(None, shown), az, 0, hand, 0.26)
                   for az in (0, 90) for label, shown in states[:2]], (300, 420))  # fmt: skip
    foot = sk.positions[sk.index("foot_r")] + [0, -0.03, 0.05]
    sheet("foot", [(f"{label} {az}", layers(None, shown), az, 10, foot, 0.3)
                   for az in (30, 150) for label, shown in states[:2]], (360, 360))  # fmt: skip
    for name in poses or ("deep_lunge", "arms_overhead", "pike", "front_split"):
        q = motion.local(name)[0]
        matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q))
        posed = np.concatenate([d["V"] for d in layers(matrices, ("skin",))])
        lo, hi = posed.min(axis=0), posed.max(axis=0)
        sheet(f"pose_{name}", [(f"{name} {label} {az}", layers(matrices, shown), az, 10, (lo + hi) / 2,
                                (hi - lo).max() * 1.05) for az in (30, 210) for label, shown in states[:2]],
              (420, 520))  # fmt: skip
    own = breast.spec(sk.body)
    if own:
        _breast_sheets(out, m, cover, sheet, layers, own, log)
    q = motion.local("arms_overhead")[0]
    world = pose.world_matrices(sk, q)
    matrices = pose.skin_matrices(sk, world)
    armpit = world[sk.index("upper_arm_r")][:3, 3] + [-0.02, -0.07, 0]
    sheet("armpit", [(f"arms_overhead {label} {az}", layers(matrices, shown), az, -10, armpit, 0.34)
                     for az in (-60, -120) for label, shown in states[:2]], (340, 380))  # fmt: skip


def _breast_sheets(out, m, cover, sheet, layers, own, log):
    """Her breasts by eye: skin, fat and the gland on the muscles from the front and the side, and a section through
    the bust point from the side with every layer's outline."""
    from PIL import Image, ImageDraw

    fat = cover.layers["fat"]
    cell = next(s.cell for s in catalog.load() if s.id == "mammary_gland")
    faces = fat.F[fat.cell[fat.F[:, 0]] == cell].astype(np.int64)
    gland = {"V": fat.V.astype(np.float64), "F": faces, "color": np.tile([0.84, 0.19, 0.16], (len(fat.V), 1))}
    skin = cover.layers["skin"].V
    floor, stature = skin[:, 1].min(), np.ptp(skin[:, 1])
    chest = np.array([0, floor + own["height"] * stature, 0.06])
    views = []
    for az in (25, 90):
        views += [(f"skin {az}", layers(None, ("skin",)), az, 5, chest, 0.5),
                  (f"fat {az}", layers(None, ("fat",)), az, 5, chest, 0.5),
                  (f"gland on the muscles {az}", layers(None, ()) + [gland], az, 5, chest, 0.5)]  # fmt: skip
    sheet("breast", views, (340, 380))
    # a section by the plane through the right bust point, seen from her right, the front to the right
    x = -own["breadth"] * stature / 2
    near = (np.abs(skin[:, 0] - x) < 0.01) & (np.abs(skin[:, 1] - chest[1]) < 0.01)
    centre = np.array([chest[1] + 0.01, skin[near, 2].max() - 0.05])  # (y, z)
    size, px = 0.17, 720
    drawn = [
        ("muscles", m.layers["muscles"], (150, 60, 50), 2),
        ("ribs", m.layers["bones"], (170, 150, 100), 2),
        ("fat", fat, (230, 170, 0), 2),
        ("mammary gland", fat, (214, 48, 38), 3),
        ("skin", cover.layers["skin"], (40, 40, 40), 3),
    ]
    image = Image.new("RGB", (px, px), "white")
    draw = ImageDraw.Draw(image)

    def to(y, z):
        return (z - centre[1]) / size * px + px / 2, px / 2 - (y - centre[0]) / size * px

    for k, (name, layer, colour, width) in enumerate(drawn):
        V, F = layer.V.astype(np.float64), layer.F.astype(np.int64)
        if layer is fat:
            gl = fat.cell[F[:, 0]] == cell
            F = F[gl] if name == "mammary gland" else F[~gl]
        d = V[:, 0] - x
        crossing = (d[F] > 0).sum(axis=1)
        for a, b, c in F[(crossing == 1) | (crossing == 2)]:
            ends = []
            for i, j in ((a, b), (b, c), (c, a)):
                if (d[i] > 0) != (d[j] > 0):
                    t = d[i] / (d[i] - d[j])
                    ends.append((V[i] + t * (V[j] - V[i]))[[1, 2]])
            draw.line([*to(*ends[0]), *to(*ends[1])], fill=colour, width=width)
        draw.rectangle([12, 34 + 22 * k, 30, 48 + 22 * k], fill=colour)
        draw.text((38, 34 + 22 * k), name, fill=(0, 0, 0))
    draw.text((12, 8), f"right breast, section through the bust point (x = {x * 1000:.0f} mm), front to the right",
              fill=(0, 0, 0))  # fmt: skip
    draw.line([px - 130, px - 18, px - 130 + 0.02 / size * px, px - 18], fill=(0, 0, 0), width=3)
    draw.text((px - 130, px - 38), "2 cm", fill=(0, 0, 0))
    image.save(out / "breast_section.png")
    log(f"wrote {out / 'breast_section.png'}")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from . import parallel
    from .paths import CACHE, ROOT

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else BUILD / "renders" / "cover"
    with parallel.one_run_at_a_time(CACHE.resolve() / "pipeline.lock", f"cover in {ROOT}"):
        check(target, sys.argv[2:])

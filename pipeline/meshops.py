"""Triangle-mesh helpers on plain numpy arrays: V is (n, 3) float64, F is (m, 3) int64."""

import math

import numpy as np


def load_obj(data: bytes):
    """Positions and faces of a Wavefront OBJ; polygons are fan-triangulated."""
    verts, faces = [], []
    for line in data.split(b"\n"):
        if line.startswith(b"v "):
            p = line.split()
            verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif line.startswith(b"f "):
            idx = [int(tok.split(b"/")[0]) for tok in line.split()[1:]]
            faces.extend((idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1))
    V = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    F = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(F):
        F = np.where(F < 0, F + len(V), F - 1)
    return V, F


def drop_degenerate(F):
    return F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]


def _numbered(rows):
    """Rows of whole numbers as one number each, in the order of the rows; None where 63 bits do not hold them."""
    low = rows.min(axis=0)
    spans = [int(span) for span in rows.max(axis=0) - low + 1]
    if math.prod(spans) >= 2**63:
        return None
    key = np.zeros(len(rows), np.int64)
    for column, span in zip((rows - low).T, spans):
        key = key * span + column
    return key


def unique_rows(rows):
    """(where each row first stands, in the order of the rows; which of those each row is) as np.unique(rows, axis=0)
    finds them."""
    key = _numbered(rows) if len(rows) else None
    if key is None:
        _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    else:
        _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    return first, inverse.reshape(-1)


def weld(V, F, tol=1e-6):
    """Merge vertices closer than tol (by rounding), drop degenerate faces and unused vertices."""
    first, inverse = unique_rows(np.round(V / tol).astype(np.int64))
    F = drop_degenerate(inverse[F])
    return compact(V[first], F)


def compact(V, F):
    used = np.zeros(len(V), bool)
    used[F.ravel()] = True
    used = np.flatnonzero(used)
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F]


def components(F, n_verts):
    """Connected-component label per face (faces connected through shared vertices)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])), shape=(n_verts, n_verts))
    _, labels = connected_components(graph, directed=False)
    return labels[F[:, 0]]


def face_areas(V, F):
    return np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2


def area(V, F):
    return float(face_areas(V, F).sum())


def volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def triangle_tree(V, F):
    """Triangle queries by Blender, which loads only where they are asked."""
    import bpy  # noqa: F401  (it brings mathutils)
    from mathutils.bvhtree import BVHTree

    return BVHTree.FromPolygons(V.tolist(), F.tolist(), all_triangles=True)


def between(P, outer, inner):
    """The faces between two closed lines of points in the plane (n, 2), one round the other, given by their points in
    order: none crosses a line or another, and all turn counterclockwise."""
    import bpy  # noqa: F401
    from mathutils.geometry import delaunay_2d_cdt

    points = np.concatenate([outer, inner])
    m, n = len(outer), len(inner)
    edges = [(k, (k + 1) % m) for k in range(m)] + [(m + k, m + (k + 1) % n) for k in range(n)]
    placed, _, faces, _, _, _ = delaunay_2d_cdt(P[points].tolist(), edges, [], 0, 1e-9)
    if len(placed) != len(points):
        raise ValueError("The lines cross each other or themselves")
    F = points[np.array(faces)]
    a, b, c = P[F].transpose(1, 0, 2)
    middle = (a + b + c) / 3
    F = F[_within(middle, P[outer]) & ~_within(middle, P[inner])]
    a, b, c = P[F].transpose(1, 0, 2)
    turned = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0] < 0
    F[turned] = F[turned][:, ::-1]
    return F


def _within(P, line):
    """Which points of the plane lie within a closed line."""
    a, b = line, np.roll(line, -1, axis=0)
    x, y = P[:, :1], P[:, 1:]
    rises = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        meets = a[:, 0] + (y - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
    return (rises & (x < meets)).sum(axis=1) % 2 == 1


def crossing(V, F, asked=None):
    """The points of faces that cross another face without sharing a point with it; with `asked` (per face or per
    corner) only of pairs with such a face among them."""
    tree = triangle_tree(V, F)
    pairs = np.asarray(tree.overlap(tree), dtype=np.int64).reshape(-1, 2)
    if asked is not None:
        asked = np.asarray(asked).reshape(len(F), -1).any(axis=1)
        pairs = pairs[asked[pairs].any(axis=1)]
    a, b = F[pairs[:, 0]], F[pairs[:, 1]]
    apart = ~(a[:, :, None] == b[:, None, :]).any(axis=(1, 2))
    return np.unique(np.concatenate([a[apart], b[apart]]))


def edges_of(F):
    """The edges of the faces (k, 2), each once, and which of them the three of every face are, 01, 12 and 20."""
    E = np.sort(np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    first, which = unique_rows(E)
    return E[first], which.reshape(-1, 3)


def refine(V, F, inside, longer=0.0, pairs=False):
    """Split the faces with a corner where `inside` once into four, their neighbours into two or three, so that no
    edge has a point in its middle on one side only; edges not `longer` stay whole. Returns (vertices, faces), with
    `pairs` also the two points that each new one lies between."""
    edges, which = edges_of(F)
    split = np.zeros(len(edges), bool)
    split[which[inside[F].any(axis=1)].ravel()] = True
    split &= np.linalg.norm(V[edges[:, 1]] - V[edges[:, 0]], axis=1) > longer
    out = halved(V, F, edges, which, split)
    return (*out, edges[split]) if pairs else out


def halved(V, F, edges, which, split):
    """(vertices, faces) with those of the edges (`edges_of`) halved that `split` says, a new point in the middle of
    each: a face with all three of its edges halved becomes four, one with two or one of them three or two."""
    index = np.full(len(edges), -1)
    index[split] = len(V) + np.arange(split.sum())
    mid = index[which]  # the middle of edges 01, 12, 20 of each face, -1 where not split
    a, b, c = F.T
    ab, bc, ca = mid.T
    count = (mid >= 0).sum(axis=1)
    faces = [F[count == 0]]
    f = count == 3
    faces += [np.stack(t, 1) for t in ((a[f], ab[f], ca[f]), (ab[f], b[f], bc[f]), (ca[f], bc[f], c[f]),
                                       (ab[f], bc[f], ca[f]))]  # fmt: skip
    for k in range(3):  # one edge split: the edge k's two halves with the opposite corner
        f = (count == 1) & (mid[:, k] >= 0)
        p, q, r = F[f, k], F[f, (k + 1) % 3], F[f, (k + 2) % 3]
        faces += [np.stack([p, mid[f, k], r], 1), np.stack([mid[f, k], q, r], 1)]
    for k in range(3):  # two edges split, all but edge k: the corner between them, the quad by its shorter diagonal
        f = (count == 2) & (mid[:, k] < 0)
        p, q, r = F[f, k], F[f, (k + 1) % 3], F[f, (k + 2) % 3]  # edge pq is whole; qr and rp are split
        m_qr, m_rp = mid[f, (k + 1) % 3], mid[f, (k + 2) % 3]
        faces.append(np.stack([m_rp, m_qr, r], 1))
        to_qr = np.linalg.norm(V[p] - (V[q] + V[r]) / 2, axis=1)
        to_rp = np.linalg.norm(V[q] - (V[r] + V[p]) / 2, axis=1)
        # a tie takes the diagonal through p on the right and through q on the left: the mirror image of a face
        # runs the other way round, so both sides split alike
        first = (to_qr < to_rp) | ((to_qr == to_rp) & (V[p][:, 0] + V[q][:, 0] + V[r][:, 0] <= 0))
        faces += [np.where(first[:, None], np.stack([p, q, m_qr], 1), np.stack([p, q, m_rp], 1)),
                  np.where(first[:, None], np.stack([p, m_qr, m_rp], 1), np.stack([m_rp, q, m_qr], 1))]  # fmt: skip
    i, j = edges[split].T
    return np.concatenate([V, (V[i] + V[j]) / 2]), np.concatenate(faces)


def evened(V, F, inside, rounds=20):
    """The faces with edges turned to the other diagonal of their two faces where the angles opposite to them add up to
    more than two right ones, so that none stays long and thin: edges between points `inside`, on both sides alike of a
    mesh that is its own mirror image. Returns (vertices, faces)."""
    F = F.copy()
    right = inside & (V[:, 0] < -1e-9)

    def angle(tip, a, b):
        p, q = V[a] - V[tip], V[b] - V[tip]
        return np.arctan2(np.linalg.norm(np.cross(p, q), axis=1), (p * q).sum(axis=1))

    for _ in range(rounds):
        edges, faces = adjacent(F)
        here = right[edges].all(axis=1)
        (a, b), faces = edges[here].T, faces[here]
        tips = F[faces].sum(axis=2) - (a + b)[:, None]
        wide = angle(tips[:, 0], a, b) + angle(tips[:, 1], a, b)
        known, taken, turned = set(map(tuple, edges.tolist())), set(), 0
        for k in np.argsort(-wide, kind="stable")[: (wide > np.pi + 0.02).sum()]:
            one, two = faces[k]
            p, q = tips[k].tolist()
            if one in taken or two in taken or p == q or (min(p, q), max(p, q)) in known:
                continue
            i, j = a[k], b[k]
            at = F[one].tolist().index(i)
            if F[one][(at + 1) % 3] != j:
                i, j = j, i
            new = np.array([(p, i, q), (q, j, p)])
            out = np.cross(V[new[:, 1]] - V[new[:, 0]], V[new[:, 2]] - V[new[:, 0]])
            if (out @ np.cross(V[j] - V[i], V[p] - V[i]) <= 0).any():
                continue
            F[one], F[two] = new
            taken |= {one, two}
            known.add((min(p, q), max(p, q)))
            turned += 1
        if not turned:
            break
    return symmetrize_x(V, F)


def rim(F, n):
    """Directed edges without a reverse edge, in a mesh with n vertices."""
    edges = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
    a, b = edges.T
    pair = np.minimum(a, b) * n + np.maximum(a, b)
    both = np.sort(2 * pair + (a > b))  # both directions of a pair of points one after the other
    first = np.flatnonzero(np.diff(both >> 1, prepend=-1))
    last = np.append(first[1:], len(both)) - 1
    alone = both[first[both[first] % 2 == both[last] % 2]] >> 1
    at = np.zeros(n, bool)
    at[alone // max(n, 1)] = at[alone % max(n, 1)] = True
    near = np.flatnonzero(at[a] & at[b])  # few: only these are looked up
    return edges[near[np.isin(pair[near], alone)]]


def adjacent(F):
    """The edges two faces share, as pairs of vertices (k, 2), and the two faces of each (k, 2)."""
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, faces = edges[order], np.tile(np.arange(len(F)), 3)[order]
    same = (edges[1:] == edges[:-1]).all(axis=1)
    return edges[1:][same], np.stack([faces[:-1][same], faces[1:][same]], axis=1)


def neighbour_mean(pairs, n, own=False):
    """The mean over the neighbours of each of n points as a matrix, two being neighbours where one of `pairs` (k, 2)
    names them; with `own` a point counts itself. One without neighbours gets 0."""
    from scipy.sparse import coo_matrix, diags, identity

    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    graph = (graph + graph.T).tocsr()
    if own:
        graph = graph + identity(n, format="csr")
    return diags(1.0 / np.maximum(graph.sum(axis=1).A1, 1)) @ graph


def surface_points(V, F, spacing):
    """Points spread over the faces of a mesh, no further apart than `spacing`, and the face each lies on."""
    corners = np.asarray(V, np.float64)[F]
    longest = np.max(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2), axis=1)
    steps = np.maximum(np.ceil(longest / spacing).astype(int), 1)
    points, faces = [], []
    for n in np.unique(steps):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        inside = i + j <= n
        share = np.stack([i[inside], j[inside], n - i[inside] - j[inside]], axis=1) / n
        points.append(np.einsum("kc,tcx->tkx", share, corners[steps == n]).reshape(-1, 3))
        faces.append(np.repeat(np.flatnonzero(steps == n), len(share)))
    return np.concatenate(points), np.concatenate(faces)


def stretches(V, P, F):
    """How many times its length every face has where it is drawn out most and least when its points go from V to P:
    (faces, 2). A face without an area has 1."""
    a, b = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    along = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    normal = np.cross(a, b)
    across = np.cross(normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12), along)
    flat = np.stack([np.stack([(a * e).sum(axis=1), (b * e).sum(axis=1)], axis=1) for e in (along, across)], axis=1)
    whole = np.linalg.norm(normal, axis=1) > 2e-10
    out = np.ones((len(F), 2))
    moved = np.stack([P[F[whole, 1]] - P[F[whole, 0]], P[F[whole, 2]] - P[F[whole, 0]]], axis=2)
    out[whole] = np.linalg.svd(moved @ np.linalg.inv(flat[whole]), compute_uv=False)
    return out


def shell_faces(F):
    """Source indices and closed faces for two copies of a patch joined along their rim, outer copy first."""
    used, f = np.unique(F, return_inverse=True)
    f = f.reshape(-1, 3)
    n = len(used)
    a, b = rim(f, n).T
    # Adjacent patches split a shared wall along the same diagonal even when the quad is not planar.
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    wall = np.stack([np.stack([hi, lo, lo + n], axis=1), np.stack([hi, lo + n, hi + n], axis=1)], axis=1)
    wall[a > b] = wall[a > b, :, ::-1]
    return used, np.concatenate([f, f[:, ::-1] + n, wall.reshape(-1, 3)])


def drop_debris(V, F, min_area_fraction=0.002):
    """Remove tiny disconnected components (BodyParts3D meshes carry zero-area debris)."""
    labels = components(F, len(V))
    areas = np.bincount(labels, weights=face_areas(V, F))
    keep = areas >= areas.max() * min_area_fraction
    return compact(V, F[keep[labels]])


def orient_outward(V, F):
    """Flip each component whose signed volume is negative."""
    labels = components(F, len(V))
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    signed = np.bincount(labels, weights=np.einsum("ij,ij->i", a, np.cross(b, c)))
    flip = signed[labels] < 0
    F = F.copy()
    F[flip] = F[flip][:, [0, 2, 1]]
    return F


def edge_stats(F):
    a, b = (corners.astype(np.int64).ravel() for corners in (F, np.roll(F, -1, axis=1)))
    edges = np.sort(np.minimum(a, b) * (F.max(initial=0) + 1) + np.maximum(a, b))
    counts = np.diff(np.flatnonzero(np.diff(edges, prepend=-1, append=-1)))
    return int((counts == 1).sum()), int((counts > 2).sum())  # boundary, non-manifold


def vertex_normals(V, F):
    """Area-weighted vertex normals, always unit length."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N, corners = np.zeros_like(V), F.T.ravel()
    if V.dtype == np.float64:
        N = np.stack([np.bincount(corners, np.tile(axis, 3), len(V)) for axis in fn.T], axis=1)
    else:  # added up as finely as they come
        np.add.at(N, corners, np.tile(fn, (3, 1)))
    length = np.linalg.norm(N, axis=1)
    # on a paper-thin edge the face normals can cancel out: fall back to one adjacent face
    lost = length < 1e-12
    if lost.any():
        N[F[:, 0]] = np.where(lost[F[:, 0], None], fn, N[F[:, 0]])
        N[F[:, 1]] = np.where(lost[F[:, 1], None], fn, N[F[:, 1]])
        N[F[:, 2]] = np.where(lost[F[:, 2], None], fn, N[F[:, 2]])
        length = np.linalg.norm(N, axis=1)
    N[length < 1e-12] = (0.0, 1.0, 0.0)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def mirror_x(V, F):
    """Mirror across the sagittal plane x = 0 (keeps outward orientation)."""
    return V * np.array([-1.0, 1.0, 1.0]), F[:, [0, 2, 1]]


def merge(meshes):
    Vs, Fs, offset = [], [], 0
    for V, F in meshes:
        Vs.append(V)
        Fs.append(F + offset)
        offset += len(V)
    return np.concatenate(Vs), np.concatenate(Fs)


def clip_halfspace_x(V, F, keep_negative=True):
    """Cut a mesh at x = 0 and keep one half (open along the cut)."""
    s = V[:, 0] if keep_negative else -V[:, 0]
    inside = s <= 0
    n_in = inside[F].sum(axis=1)
    out_V = [V]
    out_F = [F[n_in == 3]]
    cache = {}

    def cut(i, j):
        key = (min(i, j), max(i, j))
        if key not in cache:
            t = s[i] / (s[i] - s[j])
            p = V[i] + t * (V[j] - V[i])
            p[0] = 0.0
            cache[key] = len(V) + len(cache)
            new_points.append(p)
        return cache[key]

    new_points, new_faces = [], []
    for tri in F[(n_in == 1) | (n_in == 2)]:
        ins = inside[tri]
        k = int(np.argmax(ins)) if ins.sum() == 1 else int(np.argmin(ins))
        a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
        if ins.sum() == 1:  # a inside, b and c outside
            new_faces.append((a, cut(a, b), cut(a, c)))
        else:  # a outside, b and c inside
            ab, ac = cut(b, a), cut(c, a)
            new_faces.extend([(ab, b, c), (ab, c, ac)])
    if new_points:
        out_V.append(np.asarray(new_points))
        out_F.append(np.asarray(new_faces, dtype=np.int64))
    Vc, Fc = np.concatenate(out_V), np.concatenate(out_F)
    return compact(Vc, drop_degenerate(Fc))


def symmetrize_x(V, F, tol=1e-6):
    """Make a midline mesh mirror-symmetric: right half (x <= 0) plus its mirror image, welded at x = 0. A face in that
    plane goes, as it would lie on its own image."""
    Vh, Fh = clip_halfspace_x(V, F, keep_negative=True)
    Vh, Fh = compact(Vh, Fh[(Vh[Fh][:, :, 0] < -tol / 2).any(axis=1)])
    return weld(*merge([(Vh, Fh), mirror_x(Vh, Fh)]), tol=tol)

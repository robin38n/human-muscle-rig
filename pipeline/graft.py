"""The body's skin with the finer skin of head, hands and feet (detail.py) put in, and its decimation.

A part's mesh passes into the body's own skin over the last millimetres before its cut, so that both are the same
surface there, one of triangles half as large. Both are cut across at neck, wrist and ankle, and a strip of faces joins
the cuts. All of it is done on the right half and mirrored, so that the skin stays closed and its own mirror image.
"""

import numpy as np
from scipy.spatial import cKDTree
from skimage import measure

from . import closed, detail, lattice, meshops, parallel, voxel

PAD = 8  # mirrored slices beyond the midline, so that the head's surface runs straight across it
SMOOTH = 0.6  # Gaussian sigma in voxels of a part's distance field
BLEND = {"head": 0.008, "hand": 0.012, "foot": 0.012}  # metres over which a part passes into the body
REACH = {"head": np.inf, "hand": 0.055, "foot": 0.075}  # metres round a limb's bones within which its cut runs
STEP = 0.0012  # metres between the two cuts, closed by the strip
LEFT = 0.008  # metres round places where mending would let the skin cross itself that stay as they are
TURNS, MENDS = 8, 12  # rounds of turning edges after the decimation, and of that and moving points
FACING = 0.906, 0.77  # cosine of the angle up to which a face may look away from the skin it stands for: 25 degrees on
#                       the body, 40 on the finer parts
NEEDLE = 0.4, 0.3  # a triangle's area as a share of an equal-sided one's of its edges under which it is a needle, and
#                    what that costs beside facing away
HAIR, ONE = 0.0012, 5e-5  # metres off the midline, and between two of its points that are one
SHORT, MERGES = 0.2, 3  # share of a face's longest side under which its shortest goes, and rounds of that
SEAM = 0.015  # metres round a part's skin that are thinned with it
MORE = 5  # tries at most, each with more triangles where the skin crosses itself
HOLE = 0.0074  # metres off the lids within which their own mesh takes the place of the thinned skin


def _surface(g, field, mirrored, on_cut):
    """The zero level of a field, open where the lattice ends; of half a head, whose mirror image follows, up to it.
    `on_cut`: a point where its cut runs, so that the volume seen from there tells which way the faces look."""
    wide = np.concatenate([field, field[::-1][:PAD]], axis=0) if mirrored else field
    wide = voxel.smoothed(wide, SMOOTH)
    tiny = 0.01 * g.h
    near = np.abs(wide) < tiny  # a lattice point right on the surface gives triangles that the welding merges
    wide[near] = np.where(wide[near] < 0, -tiny, tiny)
    V, F, _, _ = measure.marching_cubes(wide, level=0.0, allow_degenerate=False)
    V, F = g.world(V), F.astype(np.int64)
    if mirrored:
        V, F = meshops.clip_halfspace_x(V, F)
    label = meshops.components(F, len(V))
    V, F = meshops.compact(V, F[label == np.bincount(label).argmax()])
    return V, F if meshops.volume(V - on_cut, F) > 0 else F[:, ::-1]


def cut(V, F, y, above, near):
    """A mesh cut across at the height y where `near` holds of its faces' centres: (V, F of the side kept, the points
    of the cut in order along its faces' edges, whether they close). What hangs on the other side goes as a whole."""
    V, n = V.copy(), len(V)
    side = 1.0 if above else -1.0
    s = (V[:, 1] - y) * side
    close = np.abs(s) < 1e-5
    s[close] = np.where(s[close] < 0, -1e-5, 1e-5)
    V[close, 1] = y + side * s[close]
    keep = s > 0
    count = keep[F].sum(axis=1)
    crossing = (count % 3 > 0) & near(V[F].mean(axis=1))
    T, count = F[crossing], count[crossing]
    alone = np.where(count == 1, np.argmax(keep[T], axis=1), np.argmin(keep[T], axis=1))
    a, b, c = (T[np.arange(len(T)), (alone + k) % 3] for k in range(3))  # a is alone on its side
    edges = np.sort(np.concatenate([np.stack([a, b], 1), np.stack([a, c], 1)]), axis=1)
    key, inverse = np.unique(edges[:, 0] * n + edges[:, 1], return_inverse=True)
    i, j = key // n, key % n
    points = V[i] + (s[i] / (s[i] - s[j]))[:, None] * (V[j] - V[i])
    points[:, 1] = y
    ab, ac = (n + inverse.reshape(-1)).reshape(2, -1)
    one = count == 1
    fresh = [np.stack([a, ab, ac], 1)[one], np.stack([ab, b, c], 1)[~one], np.stack([ab, c, ac], 1)[~one]]
    whole = F[~crossing]
    label = meshops.components(whole, n)
    gone = np.unique(label[np.isin(whole, T[~keep[T]]).any(axis=1)])
    V, F = np.concatenate([V, points]), np.concatenate([whole[~np.isin(label, gone)], *fresh])
    edge = meshops.rim(F, len(V))
    edge = edge[(edge >= n).all(axis=1)]
    after = dict(edge.tolist())
    starts = sorted(set(after) - set(after.values()))
    line = [starts[0] if starts else int(edge[0, 0])]
    while line[-1] in after and after[line[-1]] != line[0]:
        line.append(after[line[-1]])
    if len(after) != len(edge) or len(line) != len(edge) + len(starts):
        raise RuntimeError(f"The cut at {y:.3f} m does not run once round")
    return V, F, np.array(line), not starts


def _strip(V, one, other, closed):
    """The faces between two lines of points that run the same way, `one` along its faces' edges, `other` against."""
    if closed:
        other = np.roll(other, -int(np.linalg.norm(V[other] - V[one[0]], axis=1).argmin()))
        one, other = np.r_[one, one[0]], np.r_[other, other[0]]
    P, Q = V[one], V[other]
    i, j, out = 0, 0, []
    while i < len(one) - 1 or j < len(other) - 1:
        ahead = np.linalg.norm(P[i + 1] - Q[j]) if i < len(one) - 1 else np.inf
        beside = np.linalg.norm(Q[j + 1] - P[i]) if j < len(other) - 1 else np.inf
        if ahead <= beside:
            out.append((one[i + 1], one[i], other[j]))
            i += 1
        else:
            out.append((other[j], other[j + 1], one[i]))
            j += 1
    return np.array(out)


def _passed(part, g, field, y, side, occ, grid, rough):
    """A part's field that passes towards its cut into the body's own skin: the solid `occ` on the coarser lattice as
    closed.surface smooths it."""
    share = np.clip(((g.centers(1) - y) * side - STEP) / BLEND[part], 0, 1)
    share = share * share * (3 - 2 * share)
    rows = np.flatnonzero(share < 1)
    block = voxel.Grid((g.lo[0], g.lo[1] + rows[0], g.lo[2]), (g.shape[0], len(rows), g.shape[2]), g.h)
    around = voxel.Grid.around(block.origin, block.origin + np.array(block.shape) * g.h, grid.h, pad=10)
    solid = voxel.crop(occ, voxel.Grid(grid.lo, occ.shape, grid.h), around)
    body = voxel.sdf(solid, grid.h, smooth=rough) - (rough - closed.SMOOTH) * grid.h * 0.35 - lattice.SURFACE_OFFSET
    index = np.stack(np.meshgrid(*[np.arange(n) for n in block.shape], indexing="ij"), axis=-1).reshape(-1, 3)
    body = voxel.sample(body, around, block.world(index), outside=0.01).reshape(block.shape)
    w = share[rows][None, :, None].astype(np.float32)
    out = field.copy()
    out[:, rows] = w * field[:, rows] + (1 - w) * body
    return out


_shared = {}  # what the makers of the parts read: the body's solid mapped from disk, its lattice and its smoothing


def _share(folder, extra):
    _shared.clear()
    _shared.update(parallel.attach(folder), **extra)


def _near(part, centre):
    def near(points):
        return np.linalg.norm((points - centre)[:, [0, 2]], axis=1) < REACH[part]

    return near


def _made(item):
    """The skin of a part up to its cut: (V, F, its points along the cut in order)."""
    part, (y, above, centre), covered = item
    side = 1 if above else -1
    g, field = detail.field(part, y, centre)
    field = detail.padded(field, g, covered)
    field = _passed(part, g, field, y, side, _shared["occ"], _shared["grid"], _shared["rough"])
    on_cut = [0 if part == "head" else centre[0], y, centre[2]]
    return cut(*_surface(g, field, part == "head", on_cut), y + side * STEP, above, _near(part, centre))[:3]


def grafted(V, F, occ, grid, rough, drawn, log=print):
    """The body's skin with head, hands and feet put in: `V, F` its mesh (both sides), `occ` its solid on the right half
    of the lattice, `rough` how much its mesh was smoothed, `drawn` {part: [(V, F, metres the skin stays off them)]} the
    meshes it covers there. Returns (V, F, owner), `owner(points)` telling the part a point of the skin belongs to: 0
    the body, else its place in detail.PARTS from 1, 4 the margins of the lids and the lips, 5 the toes."""
    V, F = meshops.compact(V, F[(V[F][:, :, 0] <= 0).all(axis=1)])
    label = np.zeros(len(V), np.int64)
    occ = np.concatenate([occ, occ[::-1][: 2 * PAD]], axis=0)
    cuts = detail.cuts()
    items = [(part, where, drawn[part]) for part, where in cuts.items()]
    with parallel.shared(occ=occ) as folder:
        made = parallel.imap(_made, items, _share, (folder, {"grid": grid, "rough": rough}))
        for number, ((part, (y, above, centre)), (Vp, Fp, other)) in enumerate(zip(cuts.items(), made), start=1):
            V, F, one, closed = cut(V, F, y, not above, _near(part, centre))
            n = len(V)
            V = np.concatenate([V, Vp])
            strip = _strip(V, one, other[::-1] + n, closed)
            F = np.concatenate([F, Fp + n, strip])
            label = np.r_[label, np.zeros(n - len(label), np.int64), np.full(len(Vp), number)]
            sizes = f"{len(strip)} between lines of {len(one)} and {len(other)}"
            log(f"{part}: {len(Fp)} faces put in at {y:.3f} m, {sizes}")
    used = np.unique(F)
    for part, finer, number in (("head", detail.features, 4), ("foot", detail.on_toes, 5)):
        mine = np.flatnonzero(label == detail.PARTS.index(part) + 1)
        label[mine[finer(V[mine])]] = number
    tree, label = cKDTree(V[used]), label[used]

    def owner(points):
        return label[tree.query(np.c_[-np.abs(points[:, 0]), points[:, 1:]], workers=parallel.cores())[1]]

    V, F = meshops.symmetrize_x(V, F)
    if meshops.edge_stats(F) != (0, 0):
        raise RuntimeError(f"The skin does not close over its parts: {meshops.edge_stats(F)}")
    return V, F, owner


def _hole(F, gone, n):
    """The faces left without those `gone`, and the points round the hole in order as the edges of what is left run: a
    hole of one simple rim, for which more faces go where it needs that."""
    open_ = {tuple(e) for e in meshops.rim(F, n).tolist()}
    for _ in range(20):
        left = F[~gone]
        label = meshops.components(left, n)
        lost = label != np.bincount(label).argmax()  # an island in the hole
        edge = [e for e in meshops.rim(left[~lost], n).tolist() if tuple(e) not in open_]
        after = dict(edge)
        pinched = [a for a, count in zip(*np.unique([a for a, _ in edge], return_counts=True)) if count > 1]
        if not lost.any() and not pinched:
            line = [edge[0][0]]
            while after[line[-1]] != line[0]:
                line.append(after[line[-1]])
            if len(line) == len(edge):
                return left, np.array(line)
        island = np.flatnonzero(~gone)[lost]
        gone = gone | np.isin(F, pinched).any(axis=1)
        gone[island] = True
    raise RuntimeError("The skin round the lids has no simple rim")


def lidded(V, F, log=print):
    """The finished skin with lids and eyes as they are made (lids.py), the edges of whose mesh run along their margins,
    in the place of what thinning left of them; on both sides alike."""
    V, F = meshops.compact(V, F[(V[F][:, :, 0] <= 0).all(axis=1)])
    n, before = len(V), len(F)
    F, one = _hole(F, (detail.off_lids(V) < HOLE)[F].any(axis=1), n)
    P, faces, rim = detail.lid_mesh()
    V = np.concatenate([V, P])
    seam = meshops.between(detail.by_eye(V)[:, :2], one, rim + n)[:, ::-1]  # that view is a mirror image
    F = np.concatenate([F, faces + n, seam])
    log(f"lids: {len(F) - before:+d} faces of a side")
    V, F = meshops.symmetrize_x(V, F)
    if meshops.edge_stats(F) != (0, 0):
        raise RuntimeError(f"The skin does not close round the lids: {meshops.edge_stats(F)}")
    return V, F


class _Dense:
    """The skin before its decimation, asked near points of the right side: the way it faces and its nearest place."""

    def __init__(self, V, F):
        N = meshops.vertex_normals(V, F)
        near = V[:, 0] <= 0.002
        self.points, self.normals = V[near], N[near]
        self.tree = cKDTree(self.points)

    def normal(self, P):
        return self.normals[self.tree.query(P, workers=parallel.cores())[1]]

    def onto(self, P):
        k = self.tree.query(P, workers=parallel.cores())[1]
        q, n = self.points[k], self.normals[k]
        return P - np.einsum("ij,ij->i", P - q, n)[:, None] * n


def _facing(V, faces, dense):
    """(the cosine between faces and the dense surface under their middles, twice their areas)."""
    a, b, c = V[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    size = np.linalg.norm(cross, axis=1)
    return np.einsum("ij,ij->i", cross, dense.normal((a + b + c) / 3)) / np.maximum(size, 1e-15), size


def _turned(V, F, dense, still):
    """Faces of the right side with edges turned to the other diagonal of their two faces wherever these then lie
    closer to the dense surface or are no longer needles, which turn over as soon as a pose moves their points a little
    apart; but none at the points `still`. Returns (faces, how many edges)."""
    F, n, total = F.copy(), len(V), 0

    def off(faces):
        cosine, size = _facing(V, faces, dense)
        a, b, c = V[faces].transpose(1, 0, 2)
        square = ((b - a) ** 2 + (c - b) ** 2 + (a - c) ** 2).sum(axis=1)
        needle = np.maximum(NEEDLE[0] - 2 * np.sqrt(3) * size / np.maximum(square, 1e-15), 0) ** 2 * square
        return np.where(size > 1e-9, 1 - cosine, 2.0) ** 2 * size + NEEDLE[1] * needle

    for _ in range(TURNS):
        E = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
        face, corner = np.repeat(np.arange(len(F)), 3), np.roll(F, 1, axis=1).ravel()
        key, back = E[:, 0] * n + E[:, 1], E[:, 1] * n + E[:, 0]
        order = np.argsort(key)
        at = np.minimum(np.searchsorted(key[order], back), len(key) - 1)
        twin = np.where(key[order][at] == back, order[at], -1)
        e = np.flatnonzero((twin >= 0) & (E[:, 0] < E[:, 1]))
        i, j, k, m = E[e, 0], E[e, 1], corner[e], corner[twin[e]]
        one, two = np.stack([k, m, j], 1), np.stack([m, k, i], 1)
        cost = off(F)
        gain = cost[face[e]] + cost[face[twin[e]]] - off(one) - off(two)
        gain[(V[k, 0] == 0) & (V[m, 0] == 0)] = 0  # an edge along the midline is there already
        gain[still[i] | still[j] | still[k] | still[m]] = 0
        known, taken, changed = set(np.minimum(key, back).tolist()), np.zeros(len(F), bool), 0
        for q in np.argsort(-gain):
            if gain[q] < 1e-10:
                break
            f, g = face[e[q]], face[twin[e[q]]]
            edge = int(min(k[q], m[q]) * n + max(k[q], m[q]))
            if taken[f] or taken[g] or edge in known:
                continue
            F[f], F[g] = one[q], two[q]
            taken[[f, g]] = True
            known.add(edge)
            changed += 1
        total += changed
        if not changed:
            break
    return F, total


def _merged(V, F, may):
    """The right side without the short sides of its needles, the two ends of each taken together, where both `may` go:
    as soon as a pose moved them a little apart the needle's long sides passed each other, and it showed its inside."""
    V, F, midline = V.copy(), F.copy(), V[:, 0] == 0
    sides = np.linalg.norm(V[F] - V[np.roll(F, -1, axis=1)], axis=2)
    face, side = np.nonzero(sides < SHORT * sides.max(axis=1, keepdims=True))
    ends = np.stack([F[face, side], F[face, (side + 1) % 3]], axis=1)[np.argsort(sides[face, side])]
    ends = ends[may[ends].all(axis=1) & ~midline[ends].all(axis=1)]
    order = np.argsort(F.ravel(), kind="stable")
    first = np.searchsorted(F.ravel()[order], np.arange(len(V) + 1))
    gone, taken = np.zeros(len(F), bool), np.zeros(len(V), bool)
    for i, j in ends:
        around = np.unique(order[np.r_[first[i] : first[i + 1], first[j] : first[j + 1]]] // 3)
        ring = np.unique(F[around])
        both = around[(F[around] == i).any(axis=1) & (F[around] == j).any(axis=1)]
        beside = [np.setdiff1d(F[order[first[k] : first[k + 1]] // 3], (i, j)) for k in (i, j)]
        if taken[ring].any() or len(both) != 2 or len(np.intersect1d(*beside)) != 2:
            continue
        rest = around[~np.isin(around, both)]
        place = V[i] if midline[i] else V[j] if midline[j] else (V[i] + V[j]) / 2
        corners = V[F[rest]]
        moved = np.where(np.isin(F[rest], (i, j))[..., None], place, corners)
        was, now = (np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]) for c in (corners, moved))
        size = np.linalg.norm(was, axis=1) * np.linalg.norm(now, axis=1)
        if (np.einsum("ij,ij->i", was, now) < 0.8 * size).any():
            continue
        V[i], midline[i] = place, midline[i] | midline[j]
        F[rest] = np.where(F[rest] == j, i, F[rest])
        gone[both], taken[ring] = True, True
    return meshops.compact(V, F[~gone])


def _onto_midline(V, F):
    """The right side with the points that lie within HAIR of the midline beside one of its edges on it: between them
    and their mirror images a sliver stood on either side, which showed as a dot; and two points of the midline that lie
    within ONE of each other taken together."""
    on = V[:, 0] == 0
    beside = np.flatnonzero(on[F].sum(axis=1) == 2)
    third = F[beside][~on[F[beside]]]
    near = V[third, 0] > -HAIR
    V = V.copy()
    V[third[near], 0] = 0.0
    F = np.delete(F, beside[near], axis=0)
    # two of them in one place, as at the tip of the nose, left faces without a size
    a, b = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2).T
    short = (V[a, 0] == 0) & (V[b, 0] == 0) & (np.linalg.norm(V[a] - V[b], axis=1) < ONE)
    for i, j in zip(a[short], b[short]):
        beside = [np.setdiff1d(F[(F == k).any(axis=1)], (i, j)) for k in (i, j)]
        if len(np.intersect1d(*beside)) == 1:  # the corner of the one face between them on this side
            F = np.where(F == j, i, F)
            F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    return meshops.compact(V, F)


def mended(V, F, dense, owner, left, log=print, plain=(0,)):
    """A decimated skin without the notches that decimation leaves, whose faces look another way than the surface they
    stand for: the short sides of needles go, edges are turned, and points whose faces still look away go to the middle
    of their neighbours, on the surface. Both sides alike. The ears stay as they are, as near them the nearest place may
    be their other side's, and so does what lies within LEFT metres of the points `left`. `plain`: the numbers
    `owner` gives the body, whose needles go."""
    V, F = _onto_midline(*meshops.compact(V, F[(V[F][:, :, 0] <= 0).all(axis=1)]))
    count = len(V)
    for _ in range(MERGES):
        may = np.isin(owner(V), plain)
        if len(left):
            may &= cKDTree(left).query(V)[0] > LEFT
        V, F = _merged(V, F, may)
    log(f"{count - len(V)} short sides of needles gone")
    midline, still, edges = V[:, 0] == 0, detail.on_ear(V), 0
    if len(left):
        still |= cKDTree(left).query(V)[0] < LEFT
    body = owner(V) == 0
    for _ in range(MENDS):
        F, more = _turned(V, F, dense, still)
        edges += more
        limit = np.where(body[F].all(axis=1), FACING[0], FACING[1])
        away = (_facing(V, F, dense)[0] < limit) & ~still[F].any(axis=1)
        if not away.any():
            break
        moved = np.unique(F[away])
        E = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
        E = np.concatenate([E, E[:, ::-1]])
        E = E[meshops.unique_rows(E)[0]]
        E = E[~midline[E[:, 0]] | midline[E[:, 1]]]  # the midline's points follow the midline
        count = np.bincount(E[:, 0], minlength=len(V))
        middle = np.stack([np.bincount(E[:, 0], V[E[:, 1], a], len(V)) for a in range(3)], axis=1)
        moved = moved[count[moved] > 0]
        P = dense.onto((V[moved] + middle[moved] / count[moved, None]) / 2)
        P[midline[moved], 0] = 0.0
        P[~midline[moved], 0] = np.minimum(P[~midline[moved], 0], -1e-5)
        V[moved] = P
    log(f"{edges} edges turned; {away.sum()} faces of a side still look another way than the skin they stand for")
    return meshops.symmetrize_x(V, F)


def thinned(V, F, owner, targets, log=print):
    """The skin decimated to `targets`, the triangles of the body, of each part, of lids and lips and of the toes, on
    both sides together. The body keeps its triangles next to a part, which are thinned with it: both sides of a seam
    alike. Where triangles are so long that two folds of the skin, as two toes, reach into each other, the parts there
    keep more of them."""
    dense, targets = _Dense(V, F), list(targets)
    for _ in range(MORE):
        thin, G = _decimated(V, F, owner, targets)
        thin, G, near = _apart(thin, G, dense, owner, log, (0, len(targets) - 1))
        if not len(near):
            break
        there = np.unique(owner(thin[near])).tolist()
        more = 1.3 if len(meshops.crossing(thin, G)) else 1.02  # two folds that share an edge part with any other cut
        for number in there:
            targets[number] = int(targets[number] * more)
        log(f"skin crosses itself at {(thin[near[0]] * 1000).round().tolist()} mm: parts {there} keep more triangles")
    if len(near):
        raise RuntimeError(f"The thinned skin crosses itself at {(thin[near[:5]] * 1000).round(1).tolist()} mm")
    if meshops.edge_stats(G) != (0, 0):
        raise RuntimeError(f"The thinned skin does not close: {meshops.edge_stats(G)}")
    log(f"decimated to {len(G)} triangles, {len(thin)} vertices")
    return thin, G


def _zones(V, owner, count):
    """The region of the skin, of `count`, that each point is thinned with: its own, but a strip of the body SEAM wide
    goes with what it borders on, detail.PARTS and the last region; those between lie within the parts."""
    zone = owner(V)
    body = np.flatnonzero(zone == 0)
    nearest, beside = np.full(len(body), SEAM), np.zeros(len(body), zone.dtype)
    for number in (*range(1, len(detail.PARTS) + 1), count - 1):
        if (zone == number).any():
            off = cKDTree(V[zone == number]).query(V[body], distance_upper_bound=SEAM, workers=parallel.cores())[0]
            beside[off < nearest] = number
            nearest = np.minimum(nearest, off)
    zone[body] = beside
    return zone


def _decimated(V, F, owner, targets):
    """The skin with `targets` triangles in its regions, by the numbers `owner` gives points: the body, detail.PARTS,
    what lies within them, and last a part of the body itself. A face between two regions counts with the one that has
    two of its corners: it goes as the edge between them does."""
    for number, target in enumerate(targets):
        zone = _zones(V, owner, len(targets)) == number
        mine = zone[F].sum(axis=1) >= 2
        V, F = closed.collapse(V, F, (len(F) - mine.sum() + target) / len(F), zone)
    return closed.repaired(V, F)


def _met(V, F):
    """The points where a skin reaches into itself or two folds of it have come to share an edge."""
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    first, which = meshops.unique_rows(edges)
    return np.union1d(meshops.crossing(V, F), edges[first[np.bincount(which) != 2]])


def _apart(V, F, dense, owner, log, plain):
    """A decimated skin mended, its folds kept from reaching into each other: (V, F, the points where they still do)."""
    before, left = (V, F), np.zeros((0, 3))
    for _ in range(3):  # where mending lets two folds of the skin reach into each other it is left out
        V, F = mended(*before, dense, owner, left, log, plain)
        near = _met(V, F)
        if not len(near):
            return V, F, near
        left = np.concatenate([left, np.c_[-np.abs(V[near, 0]), V[near, 1:]]])
    for _ in range(20):  # and where the decimation itself did they draw back from each other
        mirror = closed.mirror_map(V)
        near = np.unique(np.r_[near, mirror[near]])
        V[near] -= 0.0002 * meshops.vertex_normals(V, F)[near]
        V = (V + V[mirror] * [-1, 1, 1]) / 2
        near = meshops.crossing(V, F)
        if not len(near):
            break
    return V, F, _met(V, F)

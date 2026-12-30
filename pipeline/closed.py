import numpy as np
from scipy.spatial import cKDTree
from skimage import measure

from . import lattice, meshops, voxel

RELAX = 6
SMOOTH = 0.8
PAD = 16


def fill_holes(occ):
    return voxel.filled(np.pad(occ, ((0, 1), (0, 0), (0, 0)), constant_values=True), levels=False)[:-1]


def largest(occ):
    labels, n = voxel.labelled(occ)
    if n <= 1:
        return occ
    return labels == np.bincount(labels[occ]).argmax()


def surface(grid, occ, smoothing, log=print):
    h = grid.h
    padded = np.concatenate([occ, occ[::-1][:PAD]], axis=0)
    far = voxel.felt(max([SMOOTH, *(sigma for *_, sigma in smoothing)]))
    field = voxel.sdf(padded, h, smooth=0, reach=far, depth=far)
    smooth = voxel.smoothed(field, SMOOTH)
    for block, weight, sigma in smoothing:
        stop = block[0].stop + (PAD if block[0].stop == occ.shape[0] else 0)
        wide = (slice(block[0].start, stop), *block[1:])
        w = np.zeros([s.stop - s.start for s in wide], np.float32)
        w[: weight.shape[0]] = weight
        if stop > block[0].stop:
            w[weight.shape[0] :] = weight[::-1][:PAD]
        strong = voxel.smoothed(field[wide], sigma, "nearest")
        strong -= (sigma - SMOOTH) * h * 0.35
        smooth[wide] = (1 - w) * smooth[wide] + w * strong
    del field
    g = voxel.Grid(grid.lo, padded.shape, h)
    level, tiny = lattice.SURFACE_OFFSET, 0.01 * h
    near = np.abs(smooth - level) < tiny
    smooth[near] = level + np.where(smooth[near] < level, -tiny, tiny)
    del near
    V, F, _, _ = measure.marching_cubes(smooth, level=level, allow_degenerate=False)
    del smooth
    V = g.world(V)
    F = F.astype(np.int64)
    V, F = meshops.symmetrize_x(V, F)
    labels = meshops.components(F, len(V))
    F = F[labels == np.bincount(labels).argmax()]
    V, F = meshops.compact(V, F)
    if meshops.volume(V, F) < 0:
        F = F[:, [0, 2, 1]]
    log(f"surface {len(F)} triangles, {meshops.area(V, F):.2f} m2, open and non-manifold edges {meshops.edge_stats(F)}")
    return V, F


def collapse(V, F, ratio, part):
    from . import blender_ops

    return blender_ops.collapsed(V, F, ratio, part)


def unpinned(V, F, apart=0.0002):
    for _ in range(20):
        E = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
        edges, which, count = np.unique(np.sort(E, axis=1), axis=0, return_inverse=True, return_counts=True)
        if (count <= 2).all():
            break
        beside = count[which.reshape(-1, 3)]
        loose = (beside != 2).all(axis=1) & (beside == 1).any(axis=1) & (beside > 2).any(axis=1)
        if loose.any():
            F = F[~loose]
            continue
        V, F, which = list(V), F.copy(), which.reshape(-1, 3)
        more, changed = [], np.zeros(len(F), bool)
        for e in np.flatnonzero(count > 2):
            a, b = edges[e]
            faces, corner = np.nonzero(which == e)
            if changed[faces].any():
                continue
            changed[faces] = True
            middle, axis = (V[a] + V[b]) / 2, (V[b] - V[a]) / np.linalg.norm(V[b] - V[a])
            side = np.cross(axis, np.eye(3)[np.abs(axis).argmin()])
            side /= np.linalg.norm(side)
            out = np.array([V[c] for c in F[faces, (corner + 2) % 3]]) - middle
            angle = np.arctan2(out @ np.cross(axis, side), out @ side)
            along = F[faces, corner] == a
            against = np.flatnonzero(~along).tolist()
            if 2 * len(against) != len(along):
                continue
            for i in np.flatnonzero(along)[np.argsort(angle[along])]:
                j = min(against, key=lambda j: (angle[i] - angle[j]) % (2 * np.pi))
                against.remove(j)
                half = angle[i] - (angle[i] - angle[j]) % (2 * np.pi) / 2
                V.append(middle + apart * (np.cos(half) * side + np.sin(half) * np.cross(axis, side)))
                for f, c in ((faces[i], corner[i]), (faces[j], corner[j])):
                    p, q, r = F[f, c], F[f, (c + 1) % 3], F[f, (c + 2) % 3]
                    F[f] = p, len(V) - 1, r
                    more.append((len(V) - 1, q, r))
        V, F = np.array(V), np.concatenate([F, np.array(more, F.dtype).reshape(-1, 3)])
    return V, F


def capped(V, F):
    from . import blender_ops

    F = blender_ops.filled(V, F)
    lid = (V[F][:, :, 0] == 0).all(axis=1)
    turned = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 0] < 0
    F[lid & turned] = F[lid & turned][:, ::-1]
    if meshops.edge_stats(F)[0]:
        raise RuntimeError(f"half a surface is left open at {meshops.edge_stats(F)[0]} edges")
    return V, F


def repaired(V, F):
    key = np.sort(F, axis=1)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    F = F[count[inverse.ravel()] == 1]
    V, F = meshops.symmetrize_x(*meshops.compact(V, F))
    if meshops.edge_stats(F)[1]:
        V, F = unpinned(V, F)
        V[np.abs(V[:, 0]) < 1e-9, 0] = 0.0
        V, F = meshops.symmetrize_x(V, F)
    boundary, non_manifold = meshops.edge_stats(F)
    if boundary or non_manifold:
        raise RuntimeError(f"decimated surface not closed: {boundary} open, {non_manifold} non-manifold edges")
    return V, F


def folds(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    edges, faces = meshops.adjacent(F)
    return edges[np.einsum("ij,ij->i", n[faces[:, 0]], n[faces[:, 1]]) < 0]


def relaxed(V, F, mirror, movable, rounds=RELAX):
    V = V.copy()
    edges = meshops.adjacent(F)[0]
    mean = meshops.neighbour_mean(edges, len(V))
    left, midline = V[:, 0] > 0, mirror == np.arange(len(V))
    for _ in range(rounds):
        bad = np.unique(folds(V, F))
        if not len(bad):
            break
        moved = np.unique(np.concatenate([bad, mean[bad].indices]))
        moved = moved[movable[moved]]
        V[moved] = (mean @ V)[moved]
        V[left] = V[mirror[left]] * [-1.0, 1.0, 1.0]
        V[midline, 0] = 0.0
    return V


def mirror_map(V):
    distance, partner = cKDTree(V).query(V * [-1.0, 1.0, 1.0])
    if distance.max() > 1e-7 or (partner[partner] != np.arange(len(V))).any():
        raise RuntimeError("lighter surface is not its own mirror image")
    return partner

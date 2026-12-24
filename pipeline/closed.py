"""One closed surface that is its own mirror image, from a solid on the right half of the lattice: what the lighter
model (lite.py) and the skin (cover.py) are made of. Solids filled and joined, their surface, its decimation on both
sides alike and the repair of what that folds.
"""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

from . import lattice, meshops, voxel

SLIT_ROUND = 0.004  # metres: how round the edges are along which a slit opens
RELAX = 6  # rounds of relaxing the notches that decimation folds into narrow grooves
SMOOTH = 0.8  # Gaussian sigma in voxels of the surface's distance field, as the geometry stage
PAD = 16  # mirrored slices beyond the midline, so the smoothing sees the left side


def fill_holes(occ):
    """Fill what the solid encloses; open to the midline counts as enclosed, since the left side closes it."""
    padded = np.pad(occ, ((0, 1), (0, 0), (0, 0)), constant_values=True)
    labels, _ = ndimage.label(~padded)
    border = np.unique(np.concatenate([labels[0].ravel(), labels[:, [0, -1]].ravel(), labels[:, :, [0, -1]].ravel()]))
    outside = np.isin(labels[:-1], border[border > 0])
    return ~outside


def largest(occ):
    labels, n = ndimage.label(occ)
    if n <= 1:
        return occ
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def either(a, b, blend):
    """The larger of two fields, rounded where they are less than `blend` apart: of two solids negative inside what lies
    in both, with a round edge."""
    near = np.maximum(blend - np.abs(a - b), 0)
    return np.maximum(a, b) + near * near / (4 * blend)


def surface(grid, occ, smoothing, log=print, slits=(), off=None):
    """Closed triangle mesh of the solid at the lattice's resolution, both body sides. `slits`: [(a block of the
    lattice, metres into a slit at its cells, negative beside it)] to cut from the solid, their edges round. `off`:
    metres outside of a surface that the solid was made from, which its own then follows between the cells, where it
    still does."""
    h = grid.h
    padded = np.concatenate([occ, occ[::-1][:PAD]], axis=0)
    far = voxel.felt(max([SMOOTH, *(sigma for *_, sigma in smoothing)]))
    field = voxel.sdf(padded, h, smooth=0, reach=far, depth=far)
    if off is not None:
        exact = np.concatenate([off, off[::-1][:PAD]], axis=0)
        same = ~voxel.grown((exact <= 0) != padded, 2)
        same &= (np.abs(exact) < 2 * h) & (np.abs(exact - field) < 1.5 * h)
        field[same] = exact[same]
        del exact, same
    smooth = voxel.smoothed(field, SMOOTH)
    for block, weight, sigma in smoothing:
        stop = block[0].stop + (PAD if block[0].stop == occ.shape[0] else 0)
        wide = (slice(block[0].start, stop), *block[1:])
        w = np.zeros([s.stop - s.start for s in wide], np.float32)
        w[: weight.shape[0]] = weight
        if stop > block[0].stop:
            w[weight.shape[0] :] = weight[::-1][:PAD]
        strong = voxel.smoothed(field[wide], sigma, "nearest")
        # stronger smoothing thins the solid, so its surface is taken a little further out (geometry stage)
        strong -= (sigma - SMOOTH) * h * 0.35
        smooth[wide] = (1 - w) * smooth[wide] + w * strong
    del field
    for block, into in slits:
        smooth[block] = either(smooth[block], into, SLIT_ROUND)
    g = voxel.Grid(grid.lo, padded.shape, h)
    # a lattice point right on the surface would give the triangles round it vertices that the welding merges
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
    """Quadric decimation to a share of the triangles that collapses only edges within `part` (of the vertices) and
    treats the two body sides alike."""
    from . import blender_ops  # here, not above: Blender loads only where meshes are simplified

    return blender_ops.collapsed(V, F, ratio, part)


def _unpinned(V, F, apart=0.0002):
    """The surface without edges that more than two faces share, where a collapse let two folds of it meet: at every
    such edge the two faces round one piece of the solid get a middle of their own, drawn `apart` metres into it."""
    for _ in range(20):
        E = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
        edges, which, count = np.unique(np.sort(E, axis=1), axis=0, return_inverse=True, return_counts=True)
        if (count <= 2).all():
            break
        V, F, which = list(V), F.copy(), which.reshape(-1, 3)
        more, changed = [], np.zeros(len(F), bool)
        for e in np.flatnonzero(count > 2):
            a, b = edges[e]
            faces, corner = np.nonzero(which == e)
            if changed[faces].any():  # a face lies at two such edges: the other one in the next round
                continue
            changed[faces] = True
            middle, axis = (V[a] + V[b]) / 2, (V[b] - V[a]) / np.linalg.norm(V[b] - V[a])
            side = np.cross(axis, np.eye(3)[np.abs(axis).argmin()])
            side /= np.linalg.norm(side)
            out = np.array([V[c] for c in F[faces, (corner + 2) % 3]]) - middle
            angle = np.arctan2(out @ np.cross(axis, side), out @ side)
            along = F[faces, corner] == a  # these have the solid behind them, up to the face before them round the edge
            against = np.flatnonzero(~along).tolist()
            if 2 * len(against) != len(along):  # faces that do not run round it one way: nothing to pair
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


def repaired(V, F):
    """A decimated surface made exact and closed again: its right side and that side's mirror image."""
    # a collapse can leave a fin, a face and its reverse on the same three vertices: neither is surface
    key = np.sort(F, axis=1)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    F = F[count[inverse.ravel()] == 1]
    V, F = meshops.symmetrize_x(*meshops.compact(V, F))
    if meshops.edge_stats(F)[1]:
        V, F = _unpinned(V, F)
        V[np.abs(V[:, 0]) < 1e-9, 0] = 0.0
        V, F = meshops.symmetrize_x(V, F)
    boundary, non_manifold = meshops.edge_stats(F)
    if boundary or non_manifold:
        raise RuntimeError(f"decimated surface not closed: {boundary} open, {non_manifold} non-manifold edges")
    return V, F


def folds(V, F):
    """Edges whose two faces turn by more than a right angle against each other: notches in the surface."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    edges, faces = meshops.adjacent(F)
    return edges[np.einsum("ij,ij->i", n[faces[:, 0]], n[faces[:, 1]]) < 0]


def relaxed(V, F, mirror, movable, rounds=RELAX):
    """Move the ends of folded edges and their neighbours towards the middle of their neighbours.

    Decimation folds a groove narrower than its triangles into a notch; relaxing flattens it.
    """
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
    """Index of every vertex's mirror image (itself on the midline)."""
    distance, partner = cKDTree(V).query(V * [-1.0, 1.0, 1.0])
    if distance.max() > 1e-7 or (partner[partner] != np.arange(len(V))).any():
        raise RuntimeError("lighter surface is not its own mirror image")
    return partner

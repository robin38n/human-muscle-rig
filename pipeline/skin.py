"""Skin weights for soft tissue: harmonic interpolation of the bone weights through the body.

Every rigid bone part has a fixed weight vector. Solving Laplace's equation in the body volume with
those bones as boundary values spreads the weights smoothly through all soft tissue: tissue next to a
bone follows it, tissue between bones blends them, and the weights always sum to one. Because all
structures sample the same field, neighbouring muscles move together.
"""

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg

from . import geometry

FACTOR = 3  # the field is solved on a lattice this many times coarser than the geometry
MAX_INFLUENCES = 4


def _block_mean(a, pads):
    f = FACTOR
    a = np.pad(a, pads)
    nx, ny, nz = (n // f for n in a.shape)
    return a.reshape(nx, f, ny, f, nz, f).mean(axis=(1, 3, 5))


def solve_field(skeleton, bone_weights, log=print):
    """Weight field on the coarse lattice. Returns (field (nx, ny, nz, J), origin, spacing)."""
    grid, label, inside, part, parts, _ = geometry.load_body()
    f = FACTOR
    # pad so coarse cells end exactly at the midline (the mirror plane) and cover the whole grid
    pads = [((-n) % f, 0) if axis == 0 else (0, (-n) % f) for axis, n in enumerate(label.shape)]
    table = np.zeros((len(parts) + 1, len(skeleton.names)), np.float32)
    for i, key in enumerate(parts, start=1):
        table[i] = bone_weights[key]
    bone_fraction = _block_mean((part > 0).astype(np.float32), pads)
    is_bone = bone_fraction >= 4 / 27
    domain = (_block_mean(inside.astype(np.float32), pads) > 0.5) | is_bone
    free = domain & ~is_bone
    shape = domain.shape
    joints = [j for j in range(len(skeleton.names)) if table[:, j].any()]
    dirichlet = np.zeros(shape + (len(joints),), np.float32)
    for k, j in enumerate(joints):
        dirichlet[..., k] = _block_mean(table[part, j], pads) / np.maximum(bone_fraction, 1e-6)

    index = np.full(shape, -1, np.int64)
    index[free] = np.arange(free.sum())
    n = int(free.sum())
    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    rhs = np.zeros((n, len(joints)))
    for axis in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[axis], b[axis] = slice(0, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        both = domain[a] & domain[b]
        for near, far in ((a, b), (b, a)):
            i = index[near][both]
            j = index[far][both]
            known = dirichlet[far][both]
            unknown_i = i >= 0
            diag += np.bincount(i[unknown_i], minlength=n)
            link = unknown_i & (j >= 0)
            rows.append(i[link])
            cols.append(j[link])
            vals.append(-np.ones(link.sum()))
            fixed = unknown_i & (j < 0)
            np.add.at(rhs, i[fixed], known[fixed])
    rows.append(np.arange(n))
    cols.append(np.arange(n))
    vals.append(diag)
    A = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    precondition = sparse.diags(1.0 / np.maximum(diag, 1))
    field = dirichlet.copy()
    for k in range(len(joints)):
        x, info = cg(A, rhs[:, k], M=precondition, rtol=1e-5, maxiter=5000)
        if info != 0:
            raise RuntimeError(f"weight solve for {skeleton.names[joints[k]]} did not converge ({info})")
        field[..., k][free] = x
    log(f"weight field {shape}, {n / 1e3:.0f}k unknowns, {len(joints)} joints")
    # extend the field beyond the body so vertices just outside still get sensible weights
    nearest = ndimage.distance_transform_edt(~domain, return_distances=False, return_indices=True)
    field = field[tuple(nearest)]
    full = np.zeros(shape + (len(skeleton.names),), np.float32)
    full[..., joints] = field
    origin = (np.array(grid.lo) - [p[0] for p in pads]) * grid.h
    return full, origin, grid.h * f


def sample(field, origin, spacing, points):
    """Weights (n, J) at world points. Points on the left are mirrored: all joints here are midline."""
    p = np.array(points, dtype=np.float64)
    p[:, 0] = -np.abs(p[:, 0])
    idx = ((p - origin) / spacing - 0.5).T
    W = np.stack(
        [ndimage.map_coordinates(field[..., j], idx, order=1, mode="nearest") for j in range(field.shape[-1])], axis=1
    )
    return W / W.sum(axis=1, keepdims=True)


def _neighbours(parents):
    """For every joint: other joints ordered by distance along the skeleton tree, with that distance."""
    n = len(parents)
    adjacency = [[] for _ in range(n)]
    for j, p in enumerate(parents):
        if p >= 0:
            adjacency[j].append(p)
            adjacency[p].append(j)
    out = []
    for start in range(n):
        hops, queue = {start: 0}, [start]
        for j in queue:
            for other in adjacency[j]:
                if other not in hops:
                    hops[other] = hops[j] + 1
                    queue.append(other)
        out.append(sorted(((h, j) for j, h in hops.items() if j != start)))
    return out


def top_influences(W, parents, k=MAX_INFLUENCES):
    """Reduce every vertex to its k strongest joints. Returns (joint indices (n, k), weights (n, k)).

    The weight of a dropped joint moves to the kept joints nearest to it in the skeleton, closer ones
    receiving more. Neighbouring joints have similar transforms, so the vertex barely moves, and two
    adjacent vertices that drop different joints still end up almost in the same place. Plain
    renormalisation instead tears the mesh wherever many joints contribute (the abdominal wall).
    """
    W = np.array(W, dtype=np.float64)
    W[W < 1e-4] = 0
    near = _neighbours(parents)
    for v in np.flatnonzero((W > 0).sum(axis=1) > k):
        w = W[v]
        while (w > 0).sum() > k:
            drop = int(np.argmin(np.where(w > 0, w, np.inf)))
            share, w[drop] = w[drop], 0.0
            kept = [(h, j) for h, j in near[drop] if w[j] > 0]
            closest = kept[0][0]
            # the nearest kept joints on each side share the weight, inversely to their distance
            targets = [(h, j) for h, j in kept if h <= closest + 1][:2]
            inverse = np.array([1.0 / h for h, _ in targets])
            for (_, j), part in zip(targets, inverse / inverse.sum()):
                w[j] += share * part
    order = np.argsort(-W, axis=1)[:, :k]
    top = np.take_along_axis(W, order, axis=1)
    order[top == 0] = 0
    return order.astype(np.uint16), (top / top.sum(axis=1, keepdims=True)).astype(np.float32)

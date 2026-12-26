"""Skin weights for soft tissue: harmonic interpolation of the bone weights through the body.

Every rigid bone part has a fixed weight vector. Solving Laplace's equation in the body volume with
those bones as boundary values spreads the weights smoothly through all soft tissue: tissue next to a
bone follows it, tissue between bones blends them, and the weights always sum to one. Because all
structures sample the same field, neighbouring muscles move together.

Only the right half of the body is solved. A midline joint has a field that is its own mirror image,
which a half-body ending in a no-flux wall gives directly. A joint of the right side also reaches a
little across the midline (the right thigh pulls on the left groin), and its left twin reaches back.
Their sum is again its own mirror image; their difference changes sign across the midline and is
therefore zero on it. Solving the half-body once with each wall condition yields both fields.
"""

import functools
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from . import geometry, kept, parallel, rig
from .paths import BODY, BUILD, build_of

FACTOR = 3  # the field is solved on a lattice this many times coarser than the geometry
MAX_INFLUENCES = 4


def _blocks(a, pads):
    f = FACTOR
    a = np.pad(a, pads)
    nx, ny, nz = (n // f for n in a.shape)
    return a.reshape(nx, f, ny, f, nz, f)


def _block_mean(mask, pads):
    """How much of each coarse cell a mask of the fine lattice fills, 0 to 1."""
    blocks, f = _blocks(mask, pads), FACTOR
    filled = sum(blocks[:, i, :, j, :, k].astype(np.uint8) for i, j, k in np.ndindex(f, f, f))
    return filled / np.float32(f**3)


def _of_bones(part, table, fraction, pads):
    """The weights (nx, ny, nz, joints) that its bones give every coarse cell: the mean over its voxels of what `table`
    has for the `part` of each, beside its share of bone, `fraction`. Read only where a cell has any."""
    at = np.nonzero(fraction)
    own = _blocks(part, pads).transpose(0, 2, 4, 1, 3, 5)[at]
    out = np.zeros((*fraction.shape, table.shape[1]), np.float32)
    for k, given in enumerate(table.T):
        rows = given[own].sum(axis=-1).reshape(len(own), -1)
        out[(*at, k)] = rows.cumsum(axis=1)[:, -1] / FACTOR**3 / fraction[at]  # one by one: `sum` adds in pairs
    return out


def _limbs(skeleton):
    """For every joint the limb it belongs to: 0 is the trunk, k the k-th entry of `limbs` in joints.yaml.

    A limb starts at the named joint and takes everything hanging on it, on either body side.
    """
    roots = list(skeleton.config.get("limbs", []))
    limb = np.zeros(len(skeleton.names), int)
    for j, name in enumerate(skeleton.names):  # parents come before their children
        base = name[:-2] if name.endswith(("_r", "_l")) else name
        if base in roots:
            limb[j] = roots.index(base) + 1
        elif skeleton.parents[j] >= 0:
            limb[j] = limb[skeleton.parents[j]]
    for joint, between in skeleton.eases.items():
        limb[between] = limb[joint]
    return limb


def _one_piece(skeleton, shape, origin, spacing):
    """Cells close to the joint a limb starts at: there trunk and limb are one piece of tissue.

    The muscles of shoulder and hip run from one to the other. `joined` in joints.yaml gives the
    distance from the joint up to which the weights spread freely between the two.
    """
    limbs = skeleton.config.get("limbs", [])
    out = np.zeros(shape, bool)
    if not isinstance(limbs, dict):
        return out
    centres = [origin[a] + (np.arange(shape[a]) + 0.5) * spacing for a in range(3)]
    x, y, z = np.meshgrid(*centres, indexing="ij", sparse=True)
    for name, spec in limbs.items():
        joint = name if name in skeleton.names else name + "_r"  # the lattice holds the right half-body
        px, py, pz = skeleton.positions[skeleton.index(joint)]
        out |= (x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2 < (spec or {}).get("joined", 0.0) ** 2
    return out


def _assemble(domain, index, dirichlet, limb=None, one_piece=None):
    """Links of the Laplacian between unknown cells, its diagonal, and the right-hand sides from bone cells.

    With `limb` (a limb number per cell), cells of different limbs are not linked: weight passes
    between limbs through the bones only. Cells marked in `one_piece` are linked whatever their limb.
    """
    n = int(index.max()) + 1
    rows, cols = [], []
    diag = np.zeros(n)
    rhs = np.zeros((n, dirichlet.shape[-1]))
    for axis in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[axis], b[axis] = slice(0, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        both = domain[a] & domain[b]
        for near, far in ((a, b), (b, a)):
            i = index[near][both]
            j = index[far][both]
            joined = i >= 0
            if limb is not None:
                same = limb[near][both] == limb[far][both]
                if one_piece is not None:
                    same |= one_piece[near][both] & one_piece[far][both]
                joined &= same | (j < 0)  # a bone conducts to every limb
            diag += np.bincount(i[joined], minlength=n)
            link = joined & (j >= 0)
            rows.append(i[link])
            cols.append(j[link])
            fixed = joined & (j < 0)
            np.add.at(rhs, i[fixed], dirichlet[far][both][fixed])
    return np.concatenate(rows), np.concatenate(cols), diag, rhs


def _system(rows, cols, diagonal):
    """The Laplacian with the given diagonal, and its Jacobi preconditioner."""
    n = len(diagonal)
    own = np.arange(n)
    entries = np.concatenate([-np.ones(len(rows)), diagonal])
    matrix = sparse.csr_matrix((entries, (np.concatenate([rows, own]), np.concatenate([cols, own]))), shape=(n, n))
    return matrix, sparse.diags(1.0 / np.maximum(diagonal, 1))


def _solve(system, b, name):
    x, info = cg(system[0], b, M=system[1], rtol=1e-5, maxiter=5000)
    if info != 0:
        raise RuntimeError(f"weight solve for {name} did not converge ({info})")
    return x


def _cell_limbs(skeleton, joints, domain, free, index, dirichlet, label, structures):
    """Limb of every cell: that of the structure owning it, or for unowned tissue the limb whose bones dominate; and of
    every structure by its lattice label, up to `structures` of them.

    Where the hanging arm touches the flank, or one thigh the other, tissue of two limbs lies side by
    side although only skin would be between them. Left alone, weights leak across such contacts and
    the flank follows the arm.
    """
    limb_of_joint = _limbs(skeleton)[joints]
    count = int(limb_of_joint.max()) + 1
    rows, cols, diag, rhs = _assemble(domain, index, dirichlet)
    even = _system(rows, cols, diag)
    share = np.zeros(domain.shape + (count,), np.float32)

    def solved(k):
        mine = limb_of_joint == k
        share[..., k] = dirichlet[..., mine].sum(-1)
        share[..., k][free] = _solve(even, rhs[:, mine].sum(1), f"limb {k}")

    parallel.tmap(solved, range(1, count))
    share[..., 0] = 1 - share[..., 1:].sum(-1)
    owner = np.zeros((structures + 1, count))
    np.add.at(owner, label[domain], share[domain])
    of_structure = owner.argmax(1)
    return np.where(label > 0, of_structure[label], share.argmax(-1)), of_structure


@dataclass
class Field:
    """Weight field of the right half-body on the coarse lattice."""

    values: np.ndarray  # (nx, ny, nz, J)
    origin: np.ndarray  # world position of the corner of cell (0, 0, 0)
    spacing: float
    limb: np.ndarray  # (nx, ny, nz) limb of every cell with weights; -1 for bone and for cells without
    structure_limb: np.ndarray  # limb of every structure, indexed by its lattice label
    one_piece: np.ndarray | None = None  # (nx, ny, nz) cells where trunk and limb are one piece of tissue
    # those with weights by their place in the flat lattice, a fifth of it: the rest of `values` is memory never touched
    cells: np.ndarray | None = None
    _nearest: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.cells is None:
            self.cells = np.flatnonzero(self.values.any(axis=-1))

    def joined(self, points):
        """Whether points lie where the weights spread freely between trunk and limb (either body side)."""
        if self.one_piece is None:
            return np.zeros(len(points), bool)
        p = np.array(points, dtype=np.float64)
        p[:, 0] = -np.abs(p[:, 0])
        cell = np.floor((p - self.origin) / self.spacing).astype(int)
        inside = ((cell >= 0) & (cell < self.one_piece.shape)).all(axis=1)
        cell = np.clip(cell, 0, np.array(self.one_piece.shape) - 1)
        return inside & self.one_piece[cell[:, 0], cell[:, 1], cell[:, 2]]

    def _cells(self, limb):
        """For every cell the nearest cell that belongs to `limb` or is bone."""
        if limb not in self._nearest:
            usable, bone = self.limb == limb, self.cells[self.limb.reshape(-1)[self.cells] == -1]
            usable.reshape(-1)[bone] = self.values.reshape(-1, self.values.shape[-1])[bone].sum(-1) > 0.5
            self._nearest[limb] = ndimage.distance_transform_edt(
                ~usable, return_distances=False, return_indices=True
            ).astype(np.int32)
        return self._nearest[limb]

    def sample(self, points, mirror, limb=0):
        """Weights (n, J) at world points, for tissue of the given limb.

        The field jumps where two limbs touch, so a point reads only cells of its own limb (and bone).
        A point on the left reads its mirror image with the twins swapped.
        """
        p = np.array(points, dtype=np.float64)
        left = p[:, 0] > 0
        p[:, 0] = -np.abs(p[:, 0])
        at = (p - self.origin) / self.spacing - 0.5
        shape = np.array(self.values.shape[:3])
        base = np.clip(np.floor(at).astype(int), 0, shape - 2)
        t = np.clip(at - base, 0, 1)
        cells = self._cells(limb)
        W = np.zeros((len(p), self.values.shape[-1]))
        for corner in np.ndindex(2, 2, 2):
            i, j, k = (base + corner).T
            share = np.prod(np.where(np.array(corner) == 1, t, 1 - t), axis=1)
            W += share[:, None] * self.values[cells[0, i, j, k], cells[1, i, j, k], cells[2, i, j, k]]
        W[left] = W[left][:, mirror]
        on_midline = np.abs(np.asarray(points)[:, 0]) < 1e-9
        W[on_midline] = (W[on_midline] + W[on_midline][:, mirror]) / 2
        W = np.maximum(W, 0)
        return W / W.sum(axis=1, keepdims=True)

    def save(self, path):
        """Write the field to a file, of its weights those of the cells and the joints that have any."""
        weights = self.values.reshape(-1, self.values.shape[-1])[self.cells]
        joints = np.flatnonzero(weights.any(axis=0))
        weights = weights[:, joints]
        found = {"shape": np.array(self.values.shape), "cells": self.cells, "joints": joints, "weights": weights}
        rest = ("origin", "spacing", "limb", "structure_limb", "one_piece")
        geometry.savez(path, found | {name: np.asarray(getattr(self, name)) for name in rest})

    @classmethod
    def load(cls, path):
        """The field that `save` wrote."""
        with np.load(path) as data:
            values, cells = np.zeros(data["shape"], np.float32), data["cells"]
            values.reshape(-1, values.shape[-1])[np.ix_(cells, data["joints"])] = data["weights"]
            rest = (data[name] for name in ("limb", "structure_limb", "one_piece"))
            return cls(values, data["origin"], float(data["spacing"]), *rest, cells)


def body_field(log=print, body=BODY):
    """The weight field of a body, as build/ holds it: solved anew when something its solving used has changed
    (kept.apart). Both models of a body take their weights from it, and another body's tissue is carried by the male
    one's (shape.py)."""
    rig.frame(log, body)
    stored = build_of(body) / "field.npz"
    kept.apart("field", "skin._store", [stored], log, body)
    return Field.load(stored)


def _store():
    skeleton = rig.frame()
    solve_field(skeleton, rig.bone_weights(skeleton, geometry.load_meshes())).save(BUILD / "field.npz")


def structure_limb(skeleton):
    """The limb of every structure, by its lattice label, as the weight field has it but long before that is solved."""
    return _coarse(skeleton, rig.bone_weights(skeleton, geometry.load_meshes()), geometry.load_body())[-1]


def _coarse(skeleton, bone_weights, lattice):
    """The coarse lattice before the solves: how the fine one (geometry.load_body) is padded for it, the cells with
    tissue, those of bone, the joints that bones hang on, the weights bone cells have of them, and the limb of every
    cell and of every structure."""
    _, label, inside, part, parts, ids = lattice
    f = FACTOR
    # pad so coarse cells end exactly at the midline (the mirror plane) and cover the whole grid
    pads = [((-n) % f, 0) if axis == 0 else (0, (-n) % f) for axis, n in enumerate(label.shape)]
    table = np.zeros((len(parts) + 1, len(skeleton.names)), np.float32)
    for i, key in enumerate(parts, start=1):
        table[i] = bone_weights[key]
    bone_fraction = _block_mean(part > 0, pads)
    is_bone = bone_fraction >= 4 / 27
    domain = (_block_mean(inside, pads) > 0.5) | is_bone
    joints = [j for j in range(len(skeleton.names)) if table[:, j].any()]
    dirichlet = _of_bones(part, table[:, joints], bone_fraction, pads)
    free = domain & ~is_bone
    index = np.full(domain.shape, -1, np.int64)
    index[free] = np.arange(free.sum())
    owner = np.pad(label, pads)[f // 2 :: f, f // 2 :: f, f // 2 :: f]  # the structure at the centre of each cell
    limbs = _cell_limbs(skeleton, joints, domain, free, index, dirichlet, owner, len(ids))
    return pads, domain, is_bone, joints, dirichlet, *limbs


def solve_field(skeleton, bone_weights, log=print):
    """Solve the weight field of the right half-body on the coarse lattice."""
    lattice = geometry.load_body()
    pads, domain, is_bone, joints, dirichlet, limb, structure_limb = _coarse(skeleton, bone_weights, lattice)
    grid, _, _, part, parts, _ = lattice
    del lattice
    f, shape, free = FACTOR, domain.shape, domain & ~is_bone
    for sid, metres in skeleton.config["binding"].get("reach", {}).items():
        # trunk tissue lying on this bone is fixed to it like the bone itself, unless another bone is nearer:
        # what lies on the ribs under the shoulder blade stays with the ribs
        own = np.isin(part, [i for i, key in enumerate(parts, start=1) if key[0] == sid])
        bone = _block_mean(own, pads) >= 4 / 27
        distance, nearest = ndimage.distance_transform_edt(~bone, return_indices=True)
        others = ndimage.distance_transform_edt(~(is_bone & ~bone))
        grown = free & (limb == 0) & (distance * grid.h * f <= metres) & (distance < others)
        dirichlet[grown] = dirichlet[tuple(n[grown] for n in nearest)]
        free &= ~grown
    n = int(free.sum())
    index = np.full(shape, -1, np.int64)
    index[free] = np.arange(n)
    origin = (np.array(grid.lo) - [p[0] for p in pads]) * grid.h
    one_piece = _one_piece(skeleton, shape, origin, grid.h * f)
    rows, cols, diag, rhs = _assemble(domain, index, dirichlet, limb, one_piece)
    even = _system(rows, cols, diag)
    # a field that changes sign across the midline is zero on it: the mirrored neighbour holds minus the
    # value. That only holds for the trunk; a thigh ends at its own skin there, not at the other thigh.
    wall = np.zeros(shape, bool)
    wall[-1] = limb[-1] == 0
    odd = _system(rows, cols, diag + 2.0 * wall[free])
    tasks = []  # the solves are independent: threads run them, results come back in this order
    for k, j in enumerate(joints):
        tasks += [(system, k, j) for system in ((even,) if int(skeleton.mirror[j]) == j else (even, odd))]
    solved = iter(parallel.tmap(lambda task: _solve(task[0], rhs[:, task[1]], skeleton.names[task[2]]), tasks))
    given = np.flatnonzero(free | dirichlet.any(axis=-1))  # the cells that get weights: no other is touched
    unknown, fixed = free.reshape(-1)[given], dirichlet.reshape(-1, len(joints))[given]
    own = np.zeros((len(given), len(skeleton.names)), np.float32)
    for k, j in enumerate(joints):
        twin = int(skeleton.mirror[j])
        sum_field = fixed[:, k].copy()
        sum_field[unknown] = next(solved)
        if twin == j:
            own[:, j] = sum_field
            continue
        difference = fixed[:, k].copy()
        difference[unknown] = next(solved)
        own[:, j] = (sum_field + difference) / 2
        own[:, twin] = (sum_field - difference) / 2
    log(f"weight field {shape}, {n / 1e3:.0f}k unknowns, {len(joints)} joints")
    # pockets cut off from every bone have no weights: they count as outside
    held = np.zeros(shape, bool)
    held.reshape(-1)[given] = unknown & (own.sum(-1) > 0.5)
    full = np.zeros(shape + (len(skeleton.names),), np.float32)
    full.reshape(-1, full.shape[-1])[given] = own
    limb, cells = np.where(held, limb, -1), given[own.any(axis=-1)]
    return Field(full, origin, grid.h * f, limb, structure_limb, one_piece, cells)


def allowed(skeleton, structure):
    """Joints a structure may follow: the bones it attaches to, with their in-between joints."""
    joints = [skeleton.index(j) for name in structure.joints for j in skeleton.joints(name)]
    return joints + [helper for j in joints for helper in skeleton.eases.get(j, ())]


def restrict(W, allowed, V):
    """Keep only the weights of the allowed joints.

    A vertex that has next to none of them (it lies on another bone) takes the weights of the nearest
    vertex that has.
    """
    kept = np.zeros_like(W)
    kept[:, allowed] = W[:, allowed]
    total = kept.sum(axis=1)
    valid = total > 0.02
    if not valid.any():
        raise ValueError("no vertex has weight on the allowed joints")
    if not valid.all():
        nearest = np.flatnonzero(valid)[cKDTree(V[valid]).query(V[~valid])[1]]
        kept[~valid], total[~valid] = kept[nearest], total[nearest]
    return kept / total[:, None]


def _surface_points(V, F, spacing):
    """Points spread over a triangle mesh, no further apart than `spacing`."""
    corners = np.asarray(V, np.float64)[F]
    longest = np.max(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2), axis=1)
    steps = np.maximum(np.ceil(longest / spacing).astype(int), 1)
    points = []
    for n in np.unique(steps):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        inside = i + j <= n
        share = np.stack([i[inside], j[inside], n - i[inside] - j[inside]], axis=1) / n
        points.append(np.einsum("kc,tcx->tkx", share, corners[steps == n]).reshape(-1, 3))
    return np.concatenate(points)


def apart(points, others, reach=np.inf):
    """Metres from each of `points` to the nearest of `others`, infinite beyond `reach`. The tree of `others` is split
    in the middle of its boxes: over the millions of points of the bones a balanced one takes four times as long to
    build and is asked no faster."""
    tree = cKDTree(others, balanced_tree=False, compact_nodes=False)
    return tree.query(points, distance_upper_bound=reach, workers=parallel.cores())[0]


def held(points, bones, mirror, full=0.002, reach=0.006):
    """How firmly bones hold the tissue lying on them: (hold (n,), weights (n, J)) for soft-tissue points.

    bones: [(V, F, w, paired, holds)] rigid parts of the right side and the midline with their one weight
           vector, and whether the bone holds tissue
    Within `full` metres of a holding bone's surface the hold is 1, and it fades to 0 at `reach`. Tissue
    that has another bone nearer is left to that one: between two bones the hold falls from 1 to 0 around
    the middle. The weights are those of the holding bones within reach, the nearer the stronger.
    """
    points = np.asarray(points, np.float64)
    hold, W = np.zeros(len(points)), np.zeros((len(points), len(mirror)))
    vectors, samples, owner = [], {True: [], False: []}, []
    for V, F, w, paired, holds in bones:
        on_surface = _surface_points(V, F, full / 2)
        for image, weights in ((on_surface, w), (on_surface * [-1.0, 1.0, 1.0], w[mirror]))[: 2 if paired else 1]:
            samples[bool(holds)].append(image)
            if holds:
                owner.append(np.full(len(image), len(vectors)))
                vectors.append(weights)
    if not vectors:
        return hold, W
    on_bone = cKDTree(np.concatenate(samples[True]))
    near = cKDTree(points).sparse_distance_matrix(on_bone, reach, output_type="coo_matrix")
    if not near.nnz:
        return hold, W
    nearest = np.full(len(points), np.inf)
    np.minimum.at(nearest, near.row, near.data)
    pull = sparse.coo_matrix(
        ((reach - near.data) ** 2, (near.row, np.concatenate(owner)[near.col])), shape=(len(points), len(vectors))
    ).tocsr()
    lying = np.flatnonzero(nearest < reach)
    W[lying] = (pull[lying] @ np.array(vectors)) / pull[lying].sum(axis=1).A
    hold[lying] = np.clip((reach - nearest[lying]) / (reach - full), 0.0, 1.0)
    if samples[False]:
        other = apart(points[lying], np.concatenate(samples[False]), 4 * reach)
        hold[lying] /= 1 + (nearest[lying] / np.maximum(other, 1e-9)) ** 4
    return hold, W


def smooth_together(soft, bones, mirror, rounds, reach=0.006, unheld=()):
    """Even out the weights over the surfaces of all soft structures at once.

    soft:  [(V, F, W, limb, joined, paired)] per mesh of the right side or the midline: weights (n, J), the
           structure's limb, per vertex whether trunk and limb are one piece there, and whether a left twin exists
    bones: [(V, F, w, paired, holds)] rigid parts with their one weight vector, and whether the bone holds
           the tissue lying on it
    Each round moves a vertex halfway to the mean of its neighbours: those along its own mesh and the
    vertices of other structures and bones within `reach`. The field is sampled per vertex on a lattice
    coarser than the mesh, so the rim of a thin muscle frays in a deep bend if it is left as it is; and
    evening out every structure by itself gives neighbours different weights where they touch, so that
    one sinks into the other. Bones keep their weights and pull the tissue lying on them. A bone that
    holds its tissue (see `held`) gives it its own weights first, and the more firmly a vertex is held
    the less it moves; not that of the soft meshes listed in `unheld` (by index).
    Limbs that merely touch stay apart, as in the field. Returns the new weights per soft mesh.
    """
    P, W, owner, limb, joined, movable, source = [], [], [], [], [], [], []
    edges, start = [], 0

    def add(V, weights, own, lim, zone, moves, paired, first):
        P.append(V), W.append(weights), owner.append(np.full(len(V), own)), limb.append(np.full(len(V), lim))
        joined.append(zone), movable.append(moves), source.append(np.full(len(V), -1))
        if paired:  # the left twin, as neighbours only: the mirror image, which follows its source
            P.append(V * [-1.0, 1.0, 1.0]), W.append(weights[:, mirror]), owner.append(np.full(len(V), -own - 1))
            limb.append(np.full(len(V), lim)), joined.append(zone), movable.append(np.zeros(len(V)))
            source.append(first + np.arange(len(V)))
        return len(V) * (2 if paired else 1)

    spans, first = [], 0
    hold, on_bone = held(np.concatenate([mesh[0] for mesh in soft]), bones, mirror, reach=reach)
    for k, (V, F, weights, lim, zone, paired) in enumerate(soft):
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]) + start
        edges.append(np.unique(np.sort(e, axis=1), axis=0))
        spans.append((start, len(V)))
        h = hold[first : first + len(V), None] * (k not in unheld)
        weights = (1 - h) * np.asarray(weights, np.float64) + h * on_bone[first : first + len(V)]
        first += len(V)
        start += add(V, weights, k + 1, lim, zone, 1 - h[:, 0], paired, start)
    for k, (V, _, w, paired, _) in enumerate(bones):
        everywhere = np.ones(len(V), bool)  # a bone conducts to every limb
        start += add(V, np.tile(w, (len(V), 1)), len(soft) + k + 1, -1, everywhere, np.zeros(len(V)), paired, start)
    P, W = np.concatenate(P), np.concatenate(W)
    owner, limb, joined = np.concatenate(owner), np.concatenate(limb), np.concatenate(joined)
    movable, source = np.concatenate(movable), np.concatenate(source)

    near = cKDTree(P).query_pairs(reach, output_type="ndarray")
    a, b = near[:, 0], near[:, 1]
    keep = (owner[a] != owner[b]) & ((limb[a] == limb[b]) | (limb[a] < 0) | (limb[b] < 0) | (joined[a] & joined[b]))
    links = np.concatenate([np.concatenate(edges), near[keep]])
    n = len(P)
    graph = sparse.coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(n, n))
    graph = (graph + graph.T).tocsr()
    mean = sparse.diags(1.0 / np.maximum(graph.sum(axis=1).A1, 1)) @ graph
    ghost = source >= 0
    for _ in range(rounds):
        W += (movable / 2)[:, None] * (mean @ W - W)
        W[ghost] = W[source[ghost]][:, mirror]
    return [W[first : first + count] for first, count in spans]


@functools.cache
def _children_of(parents):
    children = {}
    for j, p in enumerate(parents):
        children.setdefault(p, []).append(j)
    return children


def twist(W, points, skeleton):
    """Hand weights from a twisting joint's parent to the joint by where a point lies along the joint's bone.

    Two bones that turn about each other lie side by side, so the field blends them across the limb and
    the tissue between them is crushed when one comes round the other. The weight a point has on the
    parent, the joint and everything hanging on the joint is divided anew: all on the parent up to `from`
    of the way to the joint's first child, all on the joint's side beyond `to`, in proportion between.
    """
    W = np.array(W, dtype=np.float64)
    points = np.asarray(points, np.float64)
    children = _children_of(tuple(skeleton.parents))
    helpers = {h for between in skeleton.eases.values() for h in between}
    for joint, (start, end) in skeleton.twists.items():
        parent = skeleton.parents[joint]
        below, queue = [], [joint]
        for j in queue:
            below.append(j)
            queue += children.get(j, [])
        child = next(j for j in children[joint] if j not in helpers)
        bone = skeleton.positions[child] - skeleton.positions[joint]
        along = (points - skeleton.positions[joint]) @ bone / (bone @ bone)
        turned = np.clip((along - start) / (end - start), 0.0, 1.0)
        hanging = W[:, below].sum(axis=1)
        share = W[:, parent] + hanging
        none = hanging <= 1e-9
        split = W[:, below] / np.where(none, 1.0, hanging)[:, None]
        split[none] = np.eye(len(below))[0]  # nothing hangs on the joint there: the joint itself takes it
        W[:, below] = (share * turned)[:, None] * split
        W[:, parent] = share * (1 - turned)
    return W


def along(points, skeleton, joint, start, end):
    """Weights (n, J) handing a structure from a joint's parent to the joint by where its points lie along it.

    t runs along the structure's long axis (its principal axis, pointing the way the joint's bone points) from 0
    at one end to 1 at the other. Up to `start` a point follows the parent alone; beyond it the joint's share grows
    evenly to `end` at t = 1. A muscle that passes beside a ball joint shortens by most of its length when the
    joint bends; handed over evenly it shortens evenly, where a short hand-over would fold it.
    """
    points = np.asarray(points, np.float64)
    centre = points.mean(axis=0)
    axis = np.linalg.svd(points - centre, full_matrices=False)[2][0]
    helpers = {h for between in skeleton.eases.values() for h in between}
    child = next(j for j, p in enumerate(skeleton.parents) if p == joint and j not in helpers)
    if axis @ (skeleton.positions[child] - skeleton.positions[joint]) < 0:
        axis = -axis
    s = (points - centre) @ axis
    t = (s - s.min()) / (s.max() - s.min())
    share = end * np.clip((t - start) / (1 - start), 0.0, 1.0)
    W = np.zeros((len(points), len(skeleton.names)))
    W[:, skeleton.parents[joint]] = 1 - share
    W[:, joint] = share
    return W


def outward(W, points, skeleton, joint, start, end, blend=1.0):
    """Hand weights from a joint's parent side to the joint by a point's distance from the joint.

    t runs from 0 at the structure's point nearest the joint to 1 at its farthest. By distance, the joint and everything
    hanging on it take nothing at `start` and all at `end`, evenly between and constant beyond (all near the joint where
    `end` < `start`); their share moves `blend` of the way from the field's to that one, and the other joints share the
    rest as the field gave it. A turn about the joint moves
    every point square to its distance from the joint, so tissue handed over outward is sheared and keeps its volume.
    Handed over along the path of a deep bend, as in front of the hip, it is driven into itself.
    """
    W = np.array(W, dtype=np.float64)
    children = _children_of(tuple(skeleton.parents))
    below, queue = [], [joint]
    for j in queue:
        below.append(j)
        queue += children.get(j, [])
    r = np.linalg.norm(np.asarray(points, np.float64) - skeleton.positions[joint], axis=1)
    t = (r - r.min()) / max(r.max() - r.min(), 1e-12)
    below = np.array(below)
    share = W[:, below].sum(axis=1)
    share += blend * (np.clip((t - start) / (end - start), 0.0, 1.0) - share)
    rest = np.setdiff1d(np.arange(W.shape[1]), below)
    for columns, own, fallback in ((below, share, joint), (rest, 1 - share, skeleton.parents[joint])):
        part = W[:, columns]
        total = part.sum(axis=1, keepdims=True)
        part = np.divide(part, total, out=np.zeros_like(part), where=total > 1e-9)
        part[total[:, 0] <= 1e-9] = columns == fallback  # none there: the joint, or its parent, takes it all
        W[:, columns] = own[:, None] * part
    return W


def _hand(W, skeleton, joint, share):
    """W with the share of a joint and everything hanging on it set to `share` (n,), each side split as before."""
    below = np.array(skeleton.below(joint))
    rest = np.setdiff1d(np.arange(W.shape[1]), below)
    for columns, own, fallback in ((below, share, joint), (rest, 1 - share, skeleton.parents[joint])):
        part = W[:, columns]
        total = part.sum(axis=1, keepdims=True)
        part = np.divide(part, total, out=np.zeros_like(part), where=total > 1e-9)
        part[total[:, 0] <= 1e-9] = columns == fallback  # none there: the joint, or its parent, takes it all
        W[:, columns] = own[:, None] * part
    return W


def _bone(skeleton, joint):
    """Unit vector from a joint to its first child that is not an in-between joint."""
    helpers = {h for between in skeleton.eases.values() for h in between}
    child = next(j for j, p in enumerate(skeleton.parents) if p == joint and j not in helpers)
    bone = skeleton.positions[child] - skeleton.positions[joint]
    return bone / np.linalg.norm(bone)


def cut(W, points, skeleton, joint, start, end):
    """Hand weights to a hinge's joint by a point's place along the joint's bone, in metres from the joint: all on the
    parent's side up to `start`, all on the joint's beyond `end`, evenly between.

    For a structure that lies on the joint's bone and reaches across the joint only with its attachment, as the calf
    muscles at the knee: blended by the field near the joint, its body is crushed between the bones in a deep bend.
    """
    W = np.array(W, dtype=np.float64)
    place = (np.asarray(points, np.float64) - skeleton.positions[joint]) @ _bone(skeleton, joint)
    return _hand(W, skeleton, joint, np.clip((place - start) / (end - start), 0.0, 1.0))


def folded(W, points, skeleton, joint, near, far):
    """Hand weights to a hinge's joint by the angle round its axis on the inner side of the bend.

    A point the share t of a bend θ carries round the axis moves along the circle about it; where t changes faster than
    1/θ per radian of that circle the surface is driven over itself and folds (the 1 − θ r ∂t/∂s of ADR 25, with s
    along the circle). On the inner side the joint's share therefore runs evenly with the angle, from 1 along the
    joint's bone to 0 along the parent's, which folds no bend short of a half turn. It holds within `near` metres of
    the joint and fades back to the given weights by `far`; the outer side keeps them.
    """
    W = np.array(W, dtype=np.float64)
    axis = next(iter(skeleton.axes[skeleton.names[joint]].values()))
    bone = _bone(skeleton, joint)
    bone -= (bone @ axis) * axis
    bone /= np.linalg.norm(bone)
    inner = np.cross(axis, bone)  # where the joint's bone goes as the bend starts
    v = np.asarray(points, np.float64) - skeleton.positions[joint]
    angle = np.arctan2(v @ inner, v @ bone)
    share = W[:, skeleton.below(joint)].sum(axis=1)
    reach = np.clip((far - np.linalg.norm(v, axis=1)) / (far - near), 0.0, 1.0) * (angle > 0)
    return _hand(W, skeleton, joint, share + reach * (np.clip(1 - angle / np.pi, 0.0, 1.0) - share))


def ease(W, skeleton, joints=None):
    """Hand weights from a joint's parent side to the joint through its in-between joints.

    For a vertex, t is the share of weight on the joint and everything hanging on it. As t goes from 0
    to 1 the tissue passes from the parent side to the first in-between joint, on to the next, and
    finally to the joint itself; at any t at most two of these stages are active. `joints` limits this
    to some of the joints that have in-between joints.
    """
    W = np.array(W, dtype=np.float64)
    children = _children_of(tuple(skeleton.parents))
    for joint, between in skeleton.eases.items():
        if joints is not None and joint not in joints:
            continue
        below, queue = [], [joint]
        for j in queue:
            below.append(j)
            queue += children.get(j, [])
        t = W[:, below].sum(axis=1)
        stages = len(between) + 1
        position = t * stages  # 0 = parent side, 1 .. = in-between joints, `stages` = the joint
        hat = [np.clip(1 - np.abs(position - k), 0, 1) for k in range(stages + 1)]
        W[:, below] *= (np.divide(hat[stages], t, out=np.zeros_like(t), where=t > 1e-9))[:, None]
        rest = np.ones(W.shape[1], bool)
        rest[below] = False
        rest[between] = False
        W[:, rest] *= (np.divide(hat[0], 1 - t, out=np.zeros_like(t), where=t < 1 - 1e-9))[:, None]
        for k, helper in enumerate(between, start=1):
            W[:, helper] = hat[k]
    return W / W.sum(axis=1, keepdims=True)


@functools.cache
def _hops(parents):
    """(joint, k-th nearest other joint): its number and how far it is along the skeleton tree, as `_neighbours`."""
    near = np.array(_neighbours_cached(parents))
    return near[..., 1], near[..., 0]


@functools.cache
def _neighbours_cached(parents):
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
        out.append(tuple(sorted(((h, j) for j, h in hops.items() if j != start))))
    return tuple(out)


def _neighbours(parents):
    """For every joint: other joints ordered by distance along the skeleton tree, with that distance."""
    return _neighbours_cached(tuple(parents))


def top_influences(W, parents):
    """Reduce every vertex to its k = MAX_INFLUENCES strongest joints. Returns (joint indices (n, k), weights (n, k)).

    The weight of a dropped joint moves to the kept joints nearest to it in the skeleton, closer ones
    receiving more. Neighbouring joints have similar transforms, so the vertex barely moves, and two
    adjacent vertices that drop different joints still end up almost in the same place. Plain
    renormalisation instead tears the mesh wherever many joints contribute (the abdominal wall).
    """
    W = np.array(W, dtype=np.float64)
    W[W < 1e-4] = 0
    near, hops = _hops(tuple(parents))
    many = np.flatnonzero((W > 0).sum(axis=1) > MAX_INFLUENCES)
    while len(many):  # the weakest joint of every such vertex at once
        w, row = W[many], np.arange(len(many))
        drop = np.where(w > 0, w, np.inf).argmin(axis=1)
        share, w[row, drop] = w[row, drop], 0.0
        kept = np.take_along_axis(w, near[drop], axis=1) > 0
        first = kept.argmax(axis=1)
        kept[row, first] = False
        second = kept.argmax(axis=1)
        # the nearest kept joints on each side share the weight, inversely to their distance
        one, two = 1.0 / hops[drop, first], 1.0 / hops[drop, second]
        two = np.where(kept[row, second] & (hops[drop, second] <= hops[drop, first] + 1), two, 0.0)
        w[row, near[drop, first]] += share * (one / (one + two))
        w[row, near[drop, second]] += share * (two / (one + two))
        W[many] = w
        many = many[(w > 0).sum(axis=1) > MAX_INFLUENCES]
    order = np.argsort(-W, axis=1)[:, :MAX_INFLUENCES]
    top = np.take_along_axis(W, order, axis=1)
    order[top == 0] = 0
    return order.astype(np.uint16), (top / top.sum(axis=1, keepdims=True)).astype(np.float32)

import functools
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

from . import conjugate, kept, lattice, meshops, parallel, rig
from .paths import BODY, BUILD, build_of

FACTOR = 3
MAX_INFLUENCES = 4


def block_mean(a):
    if a.dtype == bool:
        return lattice.filled(a, FACTOR) / np.float32(FACTOR**3)
    return lattice.blocks(a, FACTOR)[0].mean(axis=(1, 3, 5))


def _added_in_order(rows):
    return rows.cumsum(axis=1)[:, -1]


def _of_bones(part, table, fraction):
    at = np.nonzero(fraction)
    own = lattice.blocks(part, FACTOR)[0].transpose(0, 2, 4, 1, 3, 5)[at]
    out = np.zeros((*fraction.shape, table.shape[1]), np.float32)
    for k, given in enumerate(table.T):
        rows = given[own].sum(axis=-1).reshape(len(own), -1)
        out[(*at, k)] = _added_in_order(rows) / FACTOR**3 / fraction[at]
    return out


def _limbs(skeleton):
    roots = list(skeleton.config.get("limbs", []))
    limb = np.zeros(len(skeleton.names), int)
    for j, name in enumerate(skeleton.names):
        base = name[:-2] if name.endswith(("_r", "_l")) else name
        if base in roots:
            limb[j] = roots.index(base) + 1
        elif skeleton.parents[j] >= 0:
            limb[j] = limb[skeleton.parents[j]]
    for joint, between in skeleton.eases.items():
        limb[between] = limb[joint]
    return limb


def _one_piece(skeleton, shape, origin, spacing):
    limbs = skeleton.config.get("limbs", [])
    out = np.zeros(shape, bool)
    if not isinstance(limbs, dict):
        return out
    centres = [origin[a] + (np.arange(shape[a]) + 0.5) * spacing for a in range(3)]
    x, y, z = np.meshgrid(*centres, indexing="ij", sparse=True)
    for name, spec in limbs.items():
        joint = name if name in skeleton.names else name + "_r"
        px, py, pz = skeleton.positions[skeleton.index(joint)]
        out |= (x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2 < (spec or {}).get("joined", 0.0) ** 2
    return out


def _assemble(domain, index, dirichlet, limb=None, one_piece=None):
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
                joined &= same | (j < 0)
            diag += np.bincount(i[joined], minlength=n)
            link = joined & (j >= 0)
            rows.append(i[link])
            cols.append(j[link])
            fixed = joined & (j < 0)
            np.add.at(rhs, i[fixed], dirichlet[far][both][fixed])
    return np.concatenate(rows), np.concatenate(cols), diag, rhs


def _system(rows, cols, diagonal):
    n = len(diagonal)
    own = np.arange(n)
    entries = np.concatenate([-np.ones(len(rows)), diagonal])
    matrix = sparse.csr_matrix((entries, (np.concatenate([rows, own]), np.concatenate([cols, own]))), shape=(n, n))
    return conjugate.System(matrix, 1.0 / np.maximum(diagonal, 1))


def _solve(system, b, name):
    x, info = system.solve(b, rtol=1e-5, maxiter=5000)
    if info != 0:
        raise RuntimeError(f"weight solve for {name} did not converge ({info})")
    return x


def _cell_limbs(skeleton, joints, domain, free, index, dirichlet, label, structures):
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
    values: np.ndarray
    origin: np.ndarray
    spacing: float
    limb: np.ndarray
    structure_limb: np.ndarray
    one_piece: np.ndarray | None = None
    bone: np.ndarray | None = None
    owner: np.ndarray | None = None
    cells: np.ndarray | None = None
    _nearest: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.cells is None:
            self.cells = np.flatnonzero(self.values.any(axis=-1))

    def joined(self, points):
        if self.one_piece is None:
            return np.zeros(len(points), bool)
        p = np.array(points, dtype=np.float64)
        p[:, 0] = -np.abs(p[:, 0])
        cell = np.floor((p - self.origin) / self.spacing).astype(int)
        inside = ((cell >= 0) & (cell < self.one_piece.shape)).all(axis=1)
        cell = np.clip(cell, 0, np.array(self.one_piece.shape) - 1)
        return inside & self.one_piece[cell[:, 0], cell[:, 1], cell[:, 2]]

    def _cells(self, limb):
        if limb not in self._nearest:
            usable, bone = self.limb == limb, self.cells[self.limb.reshape(-1)[self.cells] == -1]
            usable.reshape(-1)[bone] = self.values.reshape(-1, self.values.shape[-1])[bone].sum(-1) > 0.5
            self._nearest[limb] = ndimage.distance_transform_edt(
                ~usable, return_distances=False, return_indices=True
            ).astype(np.int32)
        return self._nearest[limb]

    def sample(self, points, mirror, limb=0):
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
        weights = self.values.reshape(-1, self.values.shape[-1])[self.cells]
        joints = np.flatnonzero(weights.any(axis=0))
        weights = weights[:, joints]
        found = {"shape": np.array(self.values.shape), "cells": self.cells, "joints": joints, "weights": weights}
        rest = ("origin", "spacing", "limb", "structure_limb", "one_piece", "bone", "owner")
        lattice.savez(path, found | {name: np.asarray(getattr(self, name)) for name in rest})

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            values, cells = np.zeros(data["shape"], np.float32), data["cells"]
            values.reshape(-1, values.shape[-1])[np.ix_(cells, data["joints"])] = data["weights"]
            rest = (data[name] for name in ("limb", "structure_limb", "one_piece", "bone", "owner"))
            return cls(values, data["origin"], float(data["spacing"]), *rest, cells)


def body_field(log=print, body=BODY):
    rig.frame(log, body)
    stored = build_of(body) / "field.npz"
    kept.apart("field", "skin._store", [stored], log, body, tight=True)
    return Field.load(stored)


def _store():
    skeleton = rig.frame()
    solve_field(skeleton, rig.bone_weights(skeleton, lattice.load_meshes())).save(BUILD / "field.npz")


def structure_limb(skeleton):
    return _coarse(skeleton, rig.bone_weights(skeleton, lattice.load_meshes()), lattice.load())[-1]


def _coarse(skeleton, bone_weights, body):
    part, parts = body.part, body.parts
    f = FACTOR
    labels, pads = lattice.blocks(body.label, f)
    table = np.zeros((len(parts) + 1, len(skeleton.names)), np.float32)
    for i, key in enumerate(parts, start=1):
        table[i] = bone_weights[key]
    bone_fraction = block_mean(part > 0)
    is_bone = bone_fraction >= 4 / 27
    domain = (block_mean(body.inside) > 0.5) | is_bone
    joints = [j for j in range(len(skeleton.names)) if table[:, j].any()]
    dirichlet = _of_bones(part, table[:, joints], bone_fraction)
    free = domain & ~is_bone
    index = np.full(domain.shape, -1, np.int64)
    index[free] = np.arange(free.sum())
    owner = labels[:, f // 2, :, f // 2, :, f // 2].copy()
    limbs = _cell_limbs(skeleton, joints, domain, free, index, dirichlet, owner, len(body.index))
    return pads, domain, is_bone, owner, joints, dirichlet, *limbs


def solve_field(skeleton, bone_weights, log=print):
    body = lattice.load()
    pads, domain, is_bone, owner, joints, dirichlet, limb, structure_limb = _coarse(skeleton, bone_weights, body)
    grid, part, parts = body.grid, body.part, body.parts
    del body
    f, shape, free = FACTOR, domain.shape, domain & ~is_bone
    for sid, metres in skeleton.config["binding"].get("reach", {}).items():
        own = np.isin(part, [i for i, key in enumerate(parts, start=1) if key[0] == sid])
        bone = block_mean(own) >= 4 / 27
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
    wall = np.zeros(shape, bool)
    wall[-1] = limb[-1] == 0
    odd = _system(rows, cols, diag + 2.0 * wall[free])
    tasks = []
    for k, j in enumerate(joints):
        tasks += [(system, k, j) for system in ((even,) if int(skeleton.mirror[j]) == j else (even, odd))]
    solved = iter(parallel.tmap(lambda task: _solve(task[0], rhs[:, task[1]], skeleton.names[task[2]]), tasks))
    given = np.flatnonzero(free | dirichlet.any(axis=-1))
    unknown, fixed = free.reshape(-1)[given], dirichlet.reshape(-1, len(joints))[given]
    del dirichlet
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
    held = np.zeros(shape, bool)
    held.reshape(-1)[given] = unknown & (own.sum(-1) > 0.5)
    full = np.zeros(shape + (len(skeleton.names),), np.float32)
    full.reshape(-1, full.shape[-1])[given] = own
    limb, cells = np.where(held, limb, -1), given[own.any(axis=-1)]
    return Field(full, origin, grid.h * f, limb, structure_limb, one_piece, is_bone, owner, cells)


def allowed(skeleton, structure):
    joints = [skeleton.index(j) for name in structure.joints for j in skeleton.joints(name)]
    return joints + [helper for j in joints for helper in skeleton.eases.get(j, ())]


def restrict(W, allowed, V):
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


def apart(points, others, reach=np.inf):
    tree = cKDTree(others, balanced_tree=False, compact_nodes=False)
    return tree.query(points, distance_upper_bound=reach, workers=parallel.cores())[0]


def held(points, bones, mirror, full=0.002, reach=0.006):
    points = np.asarray(points, np.float64)
    hold, W = np.zeros(len(points)), np.zeros((len(points), len(mirror)))
    vectors, samples, owner = [], {True: [], False: []}, []
    for V, F, w, paired, holds in bones:
        on_surface = meshops.surface_points(V, F, full / 2)[0]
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
    P, W, owner, limb, joined, movable, source = [], [], [], [], [], [], []
    edges, start = [], 0

    def add(V, weights, own, lim, zone, moves, paired, first):
        P.append(V), W.append(weights), owner.append(np.full(len(V), own)), limb.append(np.full(len(V), lim))
        joined.append(zone), movable.append(moves), source.append(np.full(len(V), -1))
        if paired:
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
        everywhere = np.ones(len(V), bool)
        start += add(V, np.tile(w, (len(V), 1)), len(soft) + k + 1, -1, everywhere, np.zeros(len(V)), paired, start)
    P, W = np.concatenate(P), np.concatenate(W)
    owner, limb, joined = np.concatenate(owner), np.concatenate(limb), np.concatenate(joined)
    movable, source = np.concatenate(movable), np.concatenate(source)

    near = cKDTree(P).query_pairs(reach, output_type="ndarray")
    a, b = near[:, 0], near[:, 1]
    keep = (owner[a] != owner[b]) & ((limb[a] == limb[b]) | (limb[a] < 0) | (limb[b] < 0) | (joined[a] & joined[b]))
    links = np.concatenate([np.concatenate(edges), near[keep]])
    n = len(P)
    mean = meshops.neighbour_mean(links, n)
    ghost = source >= 0
    for _ in range(rounds):
        W += (movable / 2)[:, None] * (mean @ W - W)
        W[ghost] = W[source[ghost]][:, mirror]
    return [W[first : first + count] for first, count in spans]


def twist(W, points, skeleton):
    W = np.array(W, dtype=np.float64)
    points = np.asarray(points, np.float64)
    for joint, (start, end) in skeleton.twists.items():
        parent, below = skeleton.parents[joint], skeleton.below(joint)
        bone = skeleton.positions[skeleton.child(joint)] - skeleton.positions[joint]
        along = (points - skeleton.positions[joint]) @ bone / (bone @ bone)
        turned = np.clip((along - start) / (end - start), 0.0, 1.0)
        hanging = W[:, below].sum(axis=1)
        share = W[:, parent] + hanging
        none = hanging <= 1e-9
        split = W[:, below] / np.where(none, 1.0, hanging)[:, None]
        split[none] = np.eye(len(below))[0]
        W[:, below] = (share * turned)[:, None] * split
        W[:, parent] = share * (1 - turned)
    return W


def outward(W, points, skeleton, joint, start, end, blend=1.0):
    W = np.array(W, dtype=np.float64)
    r = np.linalg.norm(np.asarray(points, np.float64) - skeleton.positions[joint], axis=1)
    t = (r - r.min()) / max(r.max() - r.min(), 1e-12)
    share = W[:, skeleton.below(joint)].sum(axis=1)
    return _hand(W, skeleton, joint, share + blend * (np.clip((t - start) / (end - start), 0.0, 1.0) - share))


def _hand(W, skeleton, joint, share):
    below = np.array(skeleton.below(joint))
    rest = np.setdiff1d(np.arange(W.shape[1]), below)
    for columns, own, fallback in ((below, share, joint), (rest, 1 - share, skeleton.parents[joint])):
        part = W[:, columns]
        total = part.sum(axis=1, keepdims=True)
        part = np.divide(part, total, out=np.zeros_like(part), where=total > 1e-9)
        part[total[:, 0] <= 1e-9] = columns == fallback
        W[:, columns] = own[:, None] * part
    return W


def cut(W, points, skeleton, joint, start, end):
    W = np.array(W, dtype=np.float64)
    place = (np.asarray(points, np.float64) - skeleton.positions[joint]) @ skeleton.bone(joint)
    return _hand(W, skeleton, joint, np.clip((place - start) / (end - start), 0.0, 1.0))


def folded(W, points, skeleton, joint, near, far, half=90):
    W = np.array(W, dtype=np.float64)
    axis = next(iter(skeleton.axes[skeleton.names[joint]].values()))
    bone = skeleton.bone(joint)
    bone -= (bone @ axis) * axis
    bone /= np.linalg.norm(bone)
    inner = np.cross(axis, bone)
    v = np.asarray(points, np.float64) - skeleton.positions[joint]
    angle = np.arctan2(v @ inner, v @ bone)
    share = W[:, skeleton.below(joint)].sum(axis=1)
    reach = np.clip((far - np.linalg.norm(v, axis=1)) / (far - near), 0.0, 1.0) * (angle > 0)
    turned = np.clip(0.5 + (np.pi / 2 - angle) / (2 * np.radians(half)), 0.0, 1.0)
    return _hand(W, skeleton, joint, share + reach * (turned - share))


def ease(W, skeleton, joints=None):
    W = np.array(W, dtype=np.float64)
    for joint, between in skeleton.eases.items():
        if joints is not None and joint not in joints:
            continue
        below = skeleton.below(joint)
        t = W[:, below].sum(axis=1)
        stages = len(between) + 1
        position = t * stages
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
    return _neighbours_cached(tuple(parents))


def _pass_on(w, share, near):
    kept = [(hops, j) for hops, j in near if w[j] > 0]
    targets = [(hops, j) for hops, j in kept if hops <= kept[0][0] + 1][:2]
    inverse = np.array([1.0 / hops for hops, _ in targets])
    for (_, j), part in zip(targets, inverse / inverse.sum()):
        w[j] += share * part


def drop_in_pairs(W, skeleton, k=MAX_INFLUENCES):
    W = np.array(W)
    W[W < 1e-4] = 0
    near = _neighbours(skeleton.parents)
    for w in W:
        while (w > 0).sum() > k:
            smallest = int(np.argmin(np.where(w > 0, w, np.inf)))
            pair = {smallest, int(skeleton.mirror[smallest])}
            shares = {j: w[j] for j in pair}
            w[list(pair)] = 0.0
            for j, share in shares.items():
                _pass_on(w, share, near[j])
        w[:] = (w + w[skeleton.mirror]) / 2
    return W


def mirrored_influences(W, mirror, left, midline, skeleton):
    W[midline] = drop_in_pairs(W[midline], skeleton)
    joints, weights = top_influences(W, skeleton.parents)
    weights[left] = weights[mirror[left]]
    joints[left] = np.where(weights[left] > 0, skeleton.mirror[joints[mirror[left]]], 0)
    return joints, weights


def top_influences(W, parents):
    W = np.array(W, dtype=np.float64)
    W[W < 1e-4] = 0
    near, hops = _hops(tuple(parents))
    many = np.flatnonzero((W > 0).sum(axis=1) > MAX_INFLUENCES)
    while len(many):
        w, row = W[many], np.arange(len(many))
        drop = np.where(w > 0, w, np.inf).argmin(axis=1)
        share, w[row, drop] = w[row, drop], 0.0
        kept = np.take_along_axis(w, near[drop], axis=1) > 0
        first = kept.argmax(axis=1)
        kept[row, first] = False
        second = kept.argmax(axis=1)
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

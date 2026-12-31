import functools
from dataclasses import dataclass, field

import numpy as np

from . import conjugate, graph, kept, lattice, meshops, native, rig, tree, voxel
from .paths import BODY, BUILD, build_of

FACTOR = 3
BONE = 4
MAX_INFLUENCES = 4


def _of_bones(part, table, held):
    out = np.zeros((*held.shape, table.shape[1]), np.float32)
    native.compiled("blocks", "mean_of_bones")(part, part.shape, FACTOR, table, held, out)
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


def _numbered(domain, free):
    number = np.full(domain.shape, conjugate.OUTSIDE, np.int64)
    number[domain] = conjugate.FIXED
    number[free] = np.arange(free.sum())
    return number


def _solved(domain, free, fixed, wall, tasks, limb, joined):
    system, right = conjugate.System.of_cells(_numbered(domain, free), limb, joined, fixed, wall[free])
    return system.solve(right, tasks, rtol=1e-5)


def _cell_limbs(skeleton, joints, domain, free, dirichlet, label, structures):
    limb_of_joint = _limbs(skeleton)[joints]
    count = int(limb_of_joint.max()) + 1
    share = np.zeros(domain.shape + (count,), np.float32)
    weighted = domain | (dirichlet.max(axis=-1) > 0)
    known = dirichlet[weighted]
    for k in range(1, count):
        share[..., k][weighted] = known[:, limb_of_joint == k].sum(-1)
    given, tasks, alike = share[..., 1:].copy(), [(k, 0) for k in range(count - 1)], np.zeros(domain.shape)
    share[free, 1:] = _solved(domain, free, given, alike, tasks, alike.astype(np.int64), alike > 0).T
    share[..., 0] = 1 - share[..., 1:].sum(-1)
    held, of = share[domain], label[domain]
    owner = np.stack([np.bincount(of, held[:, k], structures + 1) for k in range(count)], axis=1)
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
            self._nearest[limb] = voxel.nearest(usable)
        return self._nearest[limb]

    def sample(self, points, mirror, limb=0):
        p = np.array(points, dtype=np.float64)
        left = p[:, 0] > 0
        p[:, 0] = -np.abs(p[:, 0])
        at = (p - self.origin) / self.spacing - 0.5
        shape = np.array(self.values.shape[:3])
        base = np.clip(np.floor(at).astype(int), 0, shape - 2)
        t = np.clip(at - base, 0, 1)
        values, cells = self.values.reshape(-1, self.values.shape[-1]), self._cells(limb)
        W = np.zeros((len(p), self.values.shape[-1]))
        for corner in np.ndindex(2, 2, 2):
            i, j, k = (base + corner).T
            share = np.prod(np.where(np.array(corner) == 1, t, 1 - t), axis=1)
            W += share[:, None] * values[cells[i, j, k]]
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
    solve_field(skeleton, rig.bone_weights(skeleton, lattice.load_meshes(), gliding=False)).save(BUILD / "field.npz")


def structure_limb(skeleton, body):
    return _coarse(skeleton, rig.bone_weights(skeleton, lattice.load_meshes(), gliding=False), body)[-1]


def _coarse(skeleton, bone_weights, body):
    part, parts = body.part, body.parts
    f = FACTOR
    labels, pads = lattice.blocks(body.label, f)
    table = np.zeros((len(parts) + 1, len(skeleton.names)), np.float32)
    for i, key in enumerate(parts, start=1):
        table[i] = bone_weights[key]
    of_bone = lattice.filled(part > 0, f)
    is_bone = of_bone >= BONE
    domain = (2 * lattice.filled(body.inside, f) > f**3) | is_bone
    joints = np.flatnonzero(table.any(axis=0))
    dirichlet = _of_bones(part, np.ascontiguousarray(table[:, joints]), of_bone)
    owner = labels[:, f // 2, :, f // 2, :, f // 2].copy()
    limbs = _cell_limbs(skeleton, joints, domain, domain & ~is_bone, dirichlet, owner, len(body.index))
    return pads, domain, is_bone, owner, joints, dirichlet, *limbs


def solve_field(skeleton, bone_weights, log=print):
    body = lattice.load()
    pads, domain, is_bone, owner, joints, dirichlet, limb, structure_limb = _coarse(skeleton, bone_weights, body)
    grid, part, parts = body.grid, body.part, body.parts
    del body
    f, shape, free = FACTOR, domain.shape, domain & ~is_bone
    for sid, metres in skeleton.config["binding"].get("reach", {}).items():
        own = np.isin(part, [i for i, key in enumerate(parts, start=1) if key[0] == sid])
        bone = lattice.filled(own, f) >= BONE
        distance, others = voxel.distance(bone), voxel.distance(is_bone & ~bone)
        grown = free & (limb == 0) & (distance * grid.h * f <= metres) & (distance < others)
        dirichlet[grown] = dirichlet.reshape(-1, dirichlet.shape[-1])[voxel.nearest(bone)[grown]]
        free &= ~grown
    origin = (np.array(grid.lo) - [p[0] for p in pads]) * grid.h
    one_piece = _one_piece(skeleton, shape, origin, grid.h * f)
    wall = np.zeros(shape)
    wall[-1] = 2.0 * (limb[-1] == 0)
    tasks = [(k, odd) for k, j in enumerate(joints) for odd in ((0,) if int(skeleton.mirror[j]) == j else (0, 1))]
    solved = iter(_solved(domain, free, dirichlet, wall, tasks, limb, one_piece))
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
    log(f"weight field {shape}, {free.sum() / 1e3:.0f}k unknowns, {len(joints)} joints")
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
        nearest = np.flatnonzero(valid)[tree.Tree(V[valid]).query(V[~valid])[1]]
        kept[~valid], total[~valid] = kept[nearest], total[nearest]
    return kept / total[:, None]


def apart(points, others, reach=np.inf):
    return tree.Tree(others).query(points, reach=reach)[0]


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
    on_bone, nearest = np.concatenate(samples[True]), np.full(len(points), np.inf)
    first, col = tree.Tree(on_bone).within(points, reach)
    row = np.repeat(np.arange(len(points)), np.diff(first))
    far = np.linalg.norm(points[row] - on_bone[col], axis=1)
    np.minimum.at(nearest, row, far)
    lying = np.flatnonzero(nearest < reach)
    if not len(lying):
        return hold, W
    pull = graph.Rows.summed(row, np.concatenate(owner)[col], (reach - far) ** 2, len(points), len(vectors))
    W[lying] = (pull @ np.array(vectors))[lying] / (pull @ np.ones(len(vectors)))[lying, None]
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

    near = tree.pairs(P, reach)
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


def folded(W, points, skeleton, joint, near, far, half=90, begins=0):
    W = np.array(W, dtype=np.float64)
    axis = next(iter(skeleton.axes[skeleton.names[joint]].values()))
    bone = skeleton.bone(joint)
    bone -= (bone @ axis) * axis
    bone /= np.linalg.norm(bone)
    inner = np.cross(axis, bone)
    v = np.asarray(points, np.float64) - skeleton.positions[joint]
    along, across = v @ bone, v @ inner
    distance = np.linalg.norm(v, axis=1)
    angle = np.arctan2(across, along)
    inside = angle > 0
    if begins:
        phase = np.clip(angle / np.radians(begins), 0.0, 1.0)
        inside = phase**2 * (3 - 2 * phase)
    elif half < 90:
        margin = distance * np.cos(np.radians(half))
        radius = np.hypot(along, across)
        covered = np.minimum(radius, margin) + np.clip(across, -margin, margin)
        inside = np.divide(covered, 2 * margin, out=np.zeros_like(margin), where=margin > 0)
        angle = np.abs(angle)
    share = W[:, skeleton.below(joint)].sum(axis=1)
    reach = np.clip((far - distance) / (far - near), 0.0, 1.0) * inside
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

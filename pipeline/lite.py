import pickle

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import ConvexHull, cKDTree

from . import catalog, closed, kept, lattice, meshops, model, native, parallel, rig, shade, skin, strung, voxel
from .paths import BODY, BUILD, build_of

TRIANGLES = 36_750
EXTREMITY_TRIANGLES = 5_000
COARSE = 2
CAVITY = 0.025
SIGHT_RAYS, SIGHT_STEPS = 64, 40
SIGHT_SHARE = 0.1
GAP = 0.005
SWAY = 2
CLOSE = {"hand": 0.004, "foot": 0.0075}
LIMB = {"hand": "upper_arm", "foot": "thigh"}
BLEND = 0.025
TIP_PERCENTILE = 90
FINGER_SOFT = 0.002
TOE_SOFT = 0.004
TOE_GROOVE = 0.004
TOE_NOTCH = 0.008
TOE_ROUND = 0.004
NECK = 0.3
NECK_LAYER = 0.015
CREVICE = 0.0035
SMOOTH_HEAD = 4.5
SMOOTH_EXTREMITY = 1.4
CELL_DEPTH = 0.008
MIN_REGION = 6
UNSEEN = frozenset({"intercostals", "costal_cartilage"})
MAJORITY = 2
SEEN_DIRECTIONS, SEEN_STEP = 100, 0.002
WEIGHT_ROUNDS = 4
TAKEN = 3
BORDER_REACH = 0.004


def build(log=print, body=BODY):
    folder = build_of(body)
    stored = folder / "lite.pkl"
    kept.apart("lite", "lite._store", [stored], log, body, tight=True)
    return pickle.loads(stored.read_bytes())


def _store():
    (BUILD / "lite.pkl").write_bytes(pickle.dumps(_assemble(print), protocol=pickle.HIGHEST_PROTOCOL))


def surfaced(log=print, body=BODY):
    rig.frame(log, body)
    stored = build_of(body) / "surface.pkl"
    kept.apart("surface", "lite._store_surface", [stored], log, body, tight=True)
    return pickle.loads(stored.read_bytes())


def _store_surface():
    (BUILD / "surface.pkl").write_bytes(pickle.dumps(_surfaced(print), protocol=pickle.HIGHEST_PROTOCOL))


class Body:
    def __init__(self, body):
        self.grid, self.label, self.inside = body.grid, body.label, body.inside
        self.part, self.parts = body.part, body.parts
        self.structures = {s.id: s for s in catalog.load()}
        self.ids, self.number, self.solids = body.ids, body.index, body.solid
        layer = [self.structures[sid].layer if sid else "" for sid in self.ids]
        self.is_bone = np.array([name == "bones" for name in layer])
        group = [self.structures[sid].group if sid else "" for sid in self.ids]
        self.extremity = {kind: np.array([g == kind for g in group]) & self.is_bone for kind in ("hand", "foot")}
        self.shown = np.array(
            [not sid or ("lite" in self.structures[sid].variants and sid not in UNSEEN) for sid in self.ids]
        )
        self._smooth_forms()

    def _smooth_forms(self):
        apart = np.array([bool(sid) and "lite" not in self.structures[sid].variants for sid in self.ids])
        self.label = np.where(apart[self.label], 0, self.label).astype(self.label.dtype)
        for sid, (grid, mask) in self.solids.items():
            at = tuple(np.argwhere(mask).T + np.subtract(grid.lo, self.grid.lo)[:, None])
            at = tuple(i[self.inside[at] & (self.label[at] == 0)] for i in at)
            self.label[at] = self.number[sid]

    def at(self, points):
        return self.grid.read(self.label, lattice.on_right(points)).astype(np.int64)

    def window(self, mask_or_box, margin):
        if isinstance(mask_or_box, tuple):
            lo, hi = mask_or_box
        else:
            lo, hi = lattice.bounds(mask_or_box)
        pad = int(np.ceil(margin / self.grid.h))
        lo, hi = np.maximum(np.asarray(lo) - pad, 0), np.minimum(np.asarray(hi) + pad, self.label.shape)
        return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))

    def sub(self, block):
        return voxel.Grid(tuple(int(g + s.start) for g, s in zip(self.grid.lo, block)),
                          tuple(s.stop - s.start for s in block), self.grid.h)  # fmt: skip


def _head(body, occ):
    grid, mask = body.solids["head"]
    lo = np.subtract(grid.lo, body.grid.lo)
    block = body.window((lo, lo + mask.shape), 0.02)
    head = voxel.crop(mask, grid, body.sub(block))
    label = body.label[block]
    jaw = label == body.number["mandible"]
    other = (label > 0) & (label != body.number["head"]) & ~jaw
    h = body.grid.h
    on_other = voxel.distance(other) * h
    on_jaw = voxel.distance(jaw) * h
    soft = other & ~body.is_bone[label]
    above = voxel.distance(soft & ~head) * h
    outer = voxel.distance(~head, NECK_LAYER / h + 1) * h < NECK_LAYER
    kept = head & ~(outer & (on_other < on_jaw) & (on_other > NECK * above))
    region = occ[block]
    region[(label == body.number["head"]) & ~kept] = False
    region |= kept
    weight = np.clip(above / 0.02, 0, 1) * np.clip(3 - voxel.distance(kept, 0.012 / h + 1) * h / 0.004, 0, 1)
    return block, voxel.smoothed(weight.astype(np.float32), 2.0)


def extremity_regions(body, skeleton, structure_limb):
    limbs = list(skeleton.config["limbs"])

    def region(of_kind):
        kind, radius = of_kind
        bones = body.extremity[kind][body.label]
        block = body.window(bones, BLEND + 2 * radius + 0.01)
        label, part = body.label[block], body.part[block]
        nearest = ndimage.distance_transform_edt(part == 0, return_distances=False, return_indices=True)
        own = body.extremity[kind][label[tuple(nearest)]]
        nearest = ndimage.distance_transform_edt(label == 0, return_distances=False, return_indices=True)
        own &= structure_limb[label[tuple(nearest)]] == limbs.index(LIMB[kind]) + 1
        del nearest
        return kind, block, (voxel.distance(own) * body.grid.h).astype(np.float32)

    return parallel.tmap(region, CLOSE.items())


def _extremities(body, occ, skeleton, structure_limb):
    h = body.grid.h
    out = []
    for kind, block, distance in extremity_regions(body, skeleton, structure_limb):
        r = CLOSE[kind] * np.clip(1 - distance / BLEND, 0, 1)
        tissue = occ[block]
        if kind == "foot":
            _toe_box(body, tissue, block, skeleton.positions[skeleton.index("foot_r")])
        reach = CLOSE[kind] / h + 1
        grown = voxel.distance(tissue, reach) * h <= r
        tissue |= grown & (voxel.distance(~grown, reach) * h > r)
        if kind == "hand":
            fingers = (block, _fingers(body, block, skeleton.positions[skeleton.index("hand_r")]))
        out.append((kind, block, distance, np.clip(1 - distance / BLEND, 0, 1)))
    return out, fingers


def _phalanges(body, block, bones, root):
    h, g, part = body.grid.h, body.sub(block), body.part[block]
    out = {}
    for k, (sid, key) in enumerate(body.parts, start=1):
        if sid != bones or key[:2] not in ("PP", "MP", "DP"):
            continue
        P = g.world(np.argwhere(part == k))
        c = P.mean(axis=0)
        a = np.linalg.svd(P - c, full_matrices=False)[2][0]
        t = (P - c) @ a
        if np.linalg.norm(c + a * t.max() - root) < np.linalg.norm(c + a * t.min() - root):
            a, t = -a, -t
        across = np.linalg.norm(P - c - t[:, None] * a, axis=1)
        near = t < np.median(t)
        widths = [np.percentile(across[sel], TIP_PERCENTILE) + h / 2 for sel in (near, ~near)]
        out[key] = (c + a * t.min(), c + a * t.max(), *widths)
    return out


def _round_cone(g, shape, start, end, r0, r1):
    reach = max(r0, r1) + g.h
    lo = np.maximum(np.floor(g.index(np.minimum(start, end) - reach)).astype(int), 0)
    hi = np.minimum(np.ceil(g.index(np.maximum(start, end) + reach)).astype(int) + 1, shape)
    window = tuple(slice(i, j) for i, j in zip(lo, hi))
    X = g.world(np.stack(np.meshgrid(*[np.arange(i, j) for i, j in zip(lo, hi)], indexing="ij"), axis=-1))
    d = end - start
    s = np.clip((X - start) @ d / max(d @ d, 1e-12), 0, 1)
    return window, np.linalg.norm(X - start - s[..., None] * d, axis=-1) <= r0 + (r1 - r0) * s


def _fingers(body, block, wrist):
    g = body.sub(block)
    bones = _phalanges(body, block, "hand_bones", wrist)
    out = np.zeros(body.part[block].shape, bool)
    for digit in sorted({key[2] for key in bones}):
        chain = [bones[key + digit] for key in ("PP", "MP", "DP") if key + digit in bones]
        pieces = [(a[0], b[0], a[2] + FINGER_SOFT, b[2] + FINGER_SOFT) for a, b in zip(chain, chain[1:])]
        base, tip, r, _ = chain[-1]
        r += FINGER_SOFT
        pieces.append((base, tip - r * (tip - base) / np.linalg.norm(tip - base), r, r))
        for start, end, r0, r1 in pieces:
            window, inside = _round_cone(g, out.shape, start, end, r0, r1)
            out[window] |= inside
    return out


def _in_hull(X, points):
    inside = ((X >= points.min(axis=0)) & (X <= points.max(axis=0))).all(axis=-1)
    planes = ConvexHull(points).equations
    inside[inside] = (X[inside] @ planes[:, :3].T + planes[:, 3] <= 0).all(axis=1)
    return inside


def _toe_box(body, tissue, block, ankle):
    g, h = body.sub(block), body.grid.h
    bones = _phalanges(body, block, "foot_bones", ankle)
    spheres = []
    for key, (base, tip, r0, r1) in bones.items():
        r0, r1 = r0 + TOE_SOFT, r1 + TOE_SOFT
        a = (tip - base) / np.linalg.norm(tip - base)
        back = -a * [1, 0, 1] / np.hypot(a[0], a[2])
        last = key.startswith("DP")
        spheres += [(key[2], base, r0, 0 * back), (key[2], tip - r1 * a if last else tip, r1, back * last)]
    D = _directions(200)
    reach = np.concatenate([c + r * D for _, c, r, _ in spheres])
    lo = np.maximum(np.floor(g.index(reach.min(axis=0) - TOE_ROUND)).astype(int), 0)
    hi = np.minimum(np.ceil(g.index(reach.max(axis=0) + TOE_ROUND)).astype(int) + 1, tissue.shape)
    window = tuple(slice(i, j) for i, j in zip(lo, hi))
    X = g.world(np.stack(np.meshgrid(*[np.arange(i, j) for i, j in zip(lo, hi)], indexing="ij"), axis=-1))
    T = X[tissue[window]]
    floors = [T[np.hypot(T[:, 0] - c[0], T[:, 2] - c[2]) < r, 1].min(initial=c[1]) for _, c, r, _ in spheres]

    def toe(digit, lower=0.0, shorter=0.0):
        out = []
        for (d, c, r, back), floor in zip(spheres, floors):
            if d != digit:
                continue
            p = c + shorter * back + (r - lower) * D
            p[D[:, 1] < 0, 1] = c[1] + r * D[D[:, 1] < 0, 1] * min(max(c[1] - floor, 0.0) / r, 1)
            out.append(p)
        return np.concatenate(out)

    digits = sorted({d for d, *_ in spheres})
    inside = np.zeros(X.shape[:3], bool)
    for d in digits:
        inside |= _in_hull(X, toe(d))
    for d, e in zip(digits, digits[1:]):
        inside |= _in_hull(X, np.concatenate([toe(d, TOE_GROOVE, TOE_NOTCH), toe(e, TOE_GROOVE, TOE_NOTCH)]))
    core = ~voxel.within(~inside, TOE_ROUND, h)
    inside = voxel.within(core, TOE_ROUND, h)
    first = bones["PP1"][0]
    front = np.cross(bones["PP5"][0] - first, [0.0, 1.0, 0.0])
    front *= np.sign(front @ (bones["DP1"][1] - first))
    region = tissue[window]
    region &= (X - first) @ front <= 0
    region |= inside


def _closed(occ, radius, h):
    pad = int(np.ceil(2 * radius / h)) + 1
    grown = voxel.within(np.concatenate([occ, occ[::-1][:pad]], axis=0), radius, h)
    return occ | ~voxel.within(~grown, radius, h)[: occ.shape[0]]


def _near_middle(ahead, where, label, spacing, f=COARSE):
    even = voxel.smoothed(ahead.astype(np.float32), 1.0)
    near = where & lattice.whole(np.abs(even) < GAP / spacing + SWAY, where.shape, f)
    at = np.argwhere(near) + [(-where.shape[0]) % f, 0, 0]
    even = ndimage.map_coordinates(even, (at.T + 0.5) / f - 0.5, order=1, mode="nearest")
    near[near] = np.abs(even) < np.where(label[near] > 0, GAP / 2, GAP) / spacing
    return near


def _cavities_and_contacts(body, occ, skeleton, limbs, log):
    f = COARSE
    tissue, skin_in = (2 * lattice.filled(a, f) >= f**3 for a in (occ, body.inside))
    head = lattice.filled(body.label == body.number["head"], f) > 0
    depth = voxel.distance(~skin_in) * body.grid.h * f
    cavity = skin_in & (depth > CAVITY) & ~tissue & ~head
    held = [lattice.filled(a, f) for a in (tissue, skin_in, cavity)]
    sight = _skin_in_sight(held[0] > 0, held[1] == f**3, held[2] > 0)
    cavity &= lattice.whole(sight <= SIGHT_SHARE, cavity.shape, f)
    log(f"body cavities {cavity.sum() * (body.grid.h * f) ** 3 * 1e3:.1f} litres (half body)")
    limb, limbs = limbs
    solid = occ | lattice.whole(cavity, occ.shape, COARSE)
    carve = np.zeros_like(solid)

    def beside(limb_of):
        k, (name, joined) = limb_of
        mine, rest = (np.maximum(voxel.distance(tissue & part) - 0.5, 0) for part in (limb == k, limb != k))
        where = solid & ~lattice.whole(joined, occ.shape, f)
        return name, _near_middle(rest - mine, where, body.label, body.grid.h * f)

    for name, gap in parallel.tmap(beside, enumerate(limbs, start=1)):
        carve |= gap
        log(f"limb {name}: {gap.sum()} voxels carved")
    legs = np.zeros_like(tissue)
    legs[-1] = (tissue | cavity)[-1] & (limb[-1] == list(skeleton.config["limbs"]).index(LIMB["foot"]) + 1)
    return lattice.whole(cavity, occ.shape, COARSE), carve | lattice.whole(legs, occ.shape, COARSE)


def limbs_of(body, skeleton, structure_limb):
    f = COARSE
    blocks, pads = lattice.blocks(body.label, COARSE)
    label = blocks[:, f // 2, :, f // 2, :, f // 2]
    limb = np.where(label > 0, structure_limb[label], -1)
    nearest = ndimage.distance_transform_edt(limb < 0, return_distances=False, return_indices=True)
    limb = limb[tuple(nearest)]
    origin = (np.array(body.grid.lo) - [p[0] for p in pads]) * body.grid.h
    centres = [origin[a] + (np.arange(limb.shape[a]) + 0.5) * body.grid.h * f for a in range(3)]
    x, y, z = np.meshgrid(*centres, indexing="ij", sparse=True)
    limbs = []
    for name, spec in skeleton.config["limbs"].items():
        p, r = skeleton.positions[skeleton.index(name + "_r")], spec["joined"]
        limbs.append((name, (x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2 < r**2))
    return limb, limbs


def _directions(n):
    i = np.arange(n) + 0.5
    z, phi = 1 - 2 * i / n, i * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def _sight():
    truths = np.ctypeslib.ndpointer(bool, flags="C_CONTIGUOUS")
    whole, wholes, reals = native.WHOLE, native.WHOLES, native.REALS
    return native.compiled("sight", "sight", whole, reals, reals, whole, wholes, truths, truths, reals)


def _skin_in_sight(tissue, inside, candidates, reach=SIGHT_STEPS, rays=SIGHT_RAYS):
    at = np.argwhere(candidates).astype(np.float64, order="C")
    shape, in_c = np.array(tissue.shape), _sight()

    def along(d):
        seen, todo, p = np.zeros(len(at)), np.arange(len(at)), at.copy()
        if in_c:
            in_c(len(at), at, d, reach, shape, tissue, inside, seen)
            return seen
        for _ in range(reach):
            p += d
            i = np.round(p).astype(int)
            i[:, 0] = np.where(i[:, 0] >= shape[0], 2 * shape[0] - 1 - i[:, 0], i[:, 0])
            out = (i < 0).any(axis=1) | (i >= shape).any(axis=1)
            i = np.clip(i, 0, shape - 1)
            reached = out | ~inside[tuple(i.T)]
            seen[todo[reached]] += 1
            keep = ~reached & ~tissue[tuple(i.T)]
            todo, p = todo[keep], p[keep]
            if not len(todo):
                break
        seen[todo] += 1
        return seen

    share = np.zeros(candidates.shape)
    share[tuple(at.astype(int).T)] = sum(parallel.tmap(along, _directions(rays))) / rays
    return share


def solid(body, skeleton, structure_limb, log=print):
    occ = body.label > 0
    with parallel.threads(1) as pool:
        limbs = pool.submit(limbs_of, body, skeleton, structure_limb)
        head_block, head_weight = _head(body, occ)
        extremities, (block, fingers) = _extremities(body, occ, skeleton, structure_limb)
        occ = _closed(occ, CREVICE, body.grid.h)
        occ[block] |= fingers
        cavity, carve = _cavities_and_contacts(body, occ, skeleton, limbs.result(), log)
    occ |= cavity
    occ &= ~carve
    del cavity, carve
    occ = closed.largest(closed.fill_holes(occ))
    log(f"solid {occ.sum() * body.grid.h**3 * 1e3:.1f} litres (half body)")
    smoothing = [(head_block, head_weight, SMOOTH_HEAD)]
    smoothing += [(block, weight, SMOOTH_EXTREMITY) for _, block, _, weight in extremities]
    return occ, smoothing, [(kind, block, distance) for kind, block, distance, _ in extremities]


def decimate(V, F, target, extremity, log=print, own=EXTREMITY_TRIANGLES):
    hands = extremity(V) == 0
    V, F = closed.collapse(V, F, (target - own + hands[F].all(axis=1).sum()) / len(F), ~hands)
    V, F = closed.collapse(V, F, target / len(F), extremity(V) < 0.02)
    V, F = closed.repaired(V, F)
    before = len(closed.folds(V, F))
    V = closed.relaxed(V, F, closed.mirror_map(V), extremity(V) > 0.01)
    log(f"decimated to {len(F)} triangles, {len(V)} vertices; edges folded beyond a right angle {before}, "
        f"after relaxing {len(closed.folds(V, F))}")  # fmt: skip
    return V, F


def extremity_distance(body, extremities, points):
    p = lattice.on_right(points)
    out, which = np.full(len(p), np.inf), np.zeros(len(p), np.int64)
    for k, (_, block, distance) in enumerate(extremities, start=1):
        d = body.sub(block).read(distance, p, np.inf)
        nearer = d < out
        which[nearer], out[nearer] = k, d[nearer]
    return out, which


def face_structures(body, V, F, extremities):
    C = V[F].mean(axis=1)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    found = np.zeros(len(F), np.int64)
    for depth in np.arange(-0.0015, 0.03, 0.0005):
        label = body.at(C - n * depth)
        take = (found == 0) & (label > 0) & body.shown[label]
        found[take] = label[take]
        if depth > CELL_DEPTH and (found > 0).all():
            break
    if (found == 0).any():
        has = np.flatnonzero(found > 0)
        found[found == 0] = found[has[cKDTree(C[has]).query(C[found == 0])[1]]]
    distance, which = extremity_distance(body, extremities, C - n * 0.002)
    on_bone = (found > 0) & body.is_bone[np.maximum(found, 0)]
    wrist = np.array([0.0] + [BLEND if kind == "hand" else 0.0 for kind, _, _ in extremities])[which]
    mine = (distance == 0) | (on_bone & (distance < wrist))
    found[mine] = -which[mine]
    return found


def seen_at_rest(V, F, mirror):
    directions = _directions(SEEN_DIRECTIONS)
    all_dirs = np.concatenate([directions, directions * [-1.0, 1.0, 1.0]])

    def cast(d):
        ((face, behind),) = native.looks(V, F, [d], SEEN_STEP)
        return face[~behind]

    seen = np.zeros(len(F), bool)
    for hit in parallel.tmap(cast, all_dirs):
        seen[hit] = True
    n = len(mirror)

    def code(T):
        T = np.sort(T, axis=1)
        return (T[:, 0] * n + T[:, 1]) * n + T[:, 2]

    own, twin = code(F), code(mirror[F])
    order = np.argsort(own)
    at = np.minimum(np.searchsorted(own[order], twin), len(F) - 1)
    found = own[order[at]] == twin
    return seen | np.where(found, seen[order[at]], seen)


def seen_structures(V, F, found, seen):
    lost = np.flatnonzero(~np.isin(found, found[seen]))
    if not len(lost) or not seen.any():
        return found
    C = V[F].mean(axis=1)
    out = found.copy()
    out[lost] = found[np.flatnonzero(seen)[cKDTree(C[seen]).query(C[lost])[1]]]
    return out


def face_cells(body, V, F, extremities, structures_of_kind, seen):
    found = face_structures(body, V, F, extremities)
    right = V[F].mean(axis=1)[:, 0] <= 0
    by_number = {k: body.structures[sid] for k, sid in enumerate(body.ids) if sid}
    by_number.update({-k: structures_of_kind[kind] for k, (kind, _, _) in enumerate(extremities, start=1)})

    def cells(found):
        out = np.empty(len(found), np.int64)
        for k in np.unique(found):
            s, sel = by_number[int(k)], found == k
            out[sel] = s.cell + (s.paired & ~right[sel])
        return out

    pairs = meshops.adjacent(F)[1]
    a, b = np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]])
    across = b[np.argsort(a, kind="stable")].reshape(-1, 3)
    for _ in range(MAJORITY):
        cell = cells(found)
        n = cell[across]
        pick = np.where(n[:, 0] == n[:, 1], 0, np.where(n[:, 0] == n[:, 2], 0, np.where(n[:, 1] == n[:, 2], 1, -1)))
        rows = np.flatnonzero((pick >= 0) & (n[np.arange(len(F)), np.maximum(pick, 0)] != cell))
        found[rows] = found[across[rows, pick[rows]]]
    graph_all = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(F), len(F)))
    graph_all = (graph_all + graph_all.T).tocsr()
    for _ in range(10):
        cell = cells(found)
        same = cell[pairs[:, 0]] == cell[pairs[:, 1]]
        graph = sparse.coo_matrix((np.ones(same.sum()), (pairs[same, 0], pairs[same, 1])), shape=(len(F), len(F)))
        _, region = sparse.csgraph.connected_components(graph, directed=False)
        size = np.bincount(region)
        small = np.flatnonzero(size[region] < MIN_REGION)
        if not len(small):
            break
        changed = False
        for r in np.unique(region[small]):
            faces = np.flatnonzero(region == r)
            around = np.setdiff1d(graph_all[faces].indices, faces)
            if not len(around):
                continue
            numbers, counts = np.unique(found[around], return_counts=True)
            found[faces] = numbers[np.lexsort((numbers, -counts))[0]]
            changed = True
        if not changed:
            break
    return cells(seen_structures(V, F, found, seen)), found


def split(F, face_cell, mirror):
    key = np.stack([F.ravel(), np.repeat(face_cell, 3)], axis=1)
    unique, inverse = np.unique(key, axis=0, return_inverse=True)
    source, cell = unique[:, 0], unique[:, 1]
    order = np.lexsort((np.minimum(source, mirror[source]), cell))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return source[order], cell[order], rank[inverse.ravel()].reshape(-1, 3)


def shading(body, occ, V, F, N, face_cell):
    ao = shade.occlusion(V, N, shade.density(occ), body.grid) ** model.AO_GAMMA
    edges, faces = meshops.adjacent(F)
    border = edges[face_cell[faces[:, 0]] != face_cell[faces[:, 1]]]
    t = np.linspace(0, 1, 9)[:, None, None]
    points = (V[border[:, 0]] * (1 - t) + V[border[:, 1]] * t).reshape(-1, 3)
    distance = cKDTree(points).query(V, distance_upper_bound=BORDER_REACH)[0]
    near = np.clip(1 - distance / BORDER_REACH, 0, 1)
    return (ao * (1 - model.BORDER_STRENGTH * near)).astype(np.float32)


def _vertex_structures(F, found, n):
    corner = np.stack([F.ravel(), np.repeat(found, 3)], axis=1)
    pairs, counts = np.unique(corner, axis=0, return_counts=True)
    order = np.lexsort((pairs[:, 1], -counts, pairs[:, 0]))
    pairs = pairs[order]
    first = np.r_[True, pairs[1:, 0] != pairs[:-1, 0]]
    out = np.zeros(n, np.int64)
    out[pairs[first, 0]] = pairs[first, 1]
    return out


def _bone_parts(body, V, N):
    p = np.array(V, np.float64)
    n = np.array(N, np.float64)
    n[p[:, 0] > 0, 0] *= -1
    p[:, 0] = -np.abs(p[:, 0])
    out = np.zeros(len(p), np.int64)
    for depth in np.arange(-0.002, 0.02, 0.0005):
        out = np.where(out == 0, body.grid.read(body.part, p - n * depth), out)
    return out


def _strung(full):
    out, joints = {}, len(full.skeleton.names)
    for instance in full.instances:
        if instance.side == "r" and instance.structure.id in strung.muscles(full.skeleton.config["binding"]):
            layer = full.layers[instance.structure.layer]
            mine = np.flatnonzero(layer.cell == instance.cell)
            own = layer.V[mine], layer.joints[mine], layer.weights[mine]
            points, by, share = full.not_ridden.get(instance.structure.id, own)
            W = np.zeros((len(points), joints))
            np.add.at(W, (np.arange(len(points))[:, None], by), share)
            out[instance.structure.id] = points.astype(np.float64), W
    return out


def weights(body, skeleton, field_, bone_weights, meshes, V, F, N, found, mirror, kinds, full):
    hinges = skeleton.hinges
    others = [j for j in skeleton.eases if j not in hinges]
    limbs = list(skeleton.config["limbs"])

    def structure(k):
        return kinds[-k - 1] if k < 0 else body.structures[body.ids[k]]

    number = _vertex_structures(F, found, len(V))
    folds = {skeleton.index(skeleton.joints(n)[0]): s for n, s in skeleton.config["binding"].get("fold", {}).items()}
    limb_of = skin._limbs(skeleton)
    right = np.flatnonzero(V[:, 0] <= 0)
    W = np.zeros((len(V), len(skeleton.names)))
    fixed = np.zeros(len(V), bool)
    parts = _bone_parts(body, V[right], N[right])
    taken = _strung(full)
    feet = [i for i, (sid, _) in enumerate(body.parts, start=1) if sid == "foot_bones"]
    toes = [i for i in feet if body.parts[i - 1][1][:2] in ("PP", "MP", "DP")]
    for k in np.unique(number[right]):
        mine = number[right] == k
        sel, s = right[mine], structure(k)
        limb = limbs.index(LIMB[s.id]) + 1 if k < 0 else field_.structure_limb[k]
        if s.layer == "bones" and (parts[mine] > 0).all():
            W[sel] = np.array([bone_weights[body.parts[i - 1]] for i in parts[mine]])
            fixed[sel] = True
            continue
        if s.id in taken:
            points, given = taken[s.id]
            distance, near = cKDTree(points).query(V[sel], k=TAKEN)
            share = 1 / np.maximum(distance, 1e-4) ** 2
            W[sel] = np.einsum("nk,nkj->nj", share / share.sum(axis=1, keepdims=True), given[near])
            continue
        w = field_.sample(V[sel], skeleton.mirror, limb)
        if s.id == "foot":
            bone = np.isin(body.part, feet)
            nearest = body.part[bone][cKDTree(body.grid.world(np.argwhere(bone))).query(V[sel])[1]]
            ahead = np.isin(nearest, toes)
            w[ahead] = [bone_weights[body.parts[i - 1]] for i in nearest[ahead]]
            fixed[sel[ahead]] = True
        if s.joints:
            w = skin.restrict(w, skin.allowed(skeleton, s), V[sel])
        for joint, spec in folds.items():
            if limb == limb_of[joint]:
                w = skin.folded(w, V[sel], skeleton, joint, spec["near"], spec["far"])
        W[sel] = skin.ease(skin.twist(w, V[sel], skeleton), skeleton, others)
    left = np.flatnonzero(V[:, 0] > 0)
    midline = np.flatnonzero(mirror == np.arange(len(V)))

    def mirrored(W):
        W[left] = W[mirror[left]][:, skeleton.mirror]
        W[midline] = (W[midline] + W[midline][:, skeleton.mirror]) / 2
        return W

    W = mirrored(W)
    fixed[left] = fixed[mirror[left]]
    edges = meshops.adjacent(F)[0]
    mean = meshops.neighbour_mean(edges, len(V), own=True)
    for _ in range(WEIGHT_ROUNDS):
        W = mirrored(np.where(fixed[:, None], W, mean @ W))
    W = skin.ease(W, skeleton, hinges)
    for k in np.unique(number):
        s = structure(k)
        if s.joints and s.id not in taken:
            sel = np.flatnonzero(number == k)
            W[sel] = skin.restrict(W[sel], skin.allowed(skeleton, s), V[sel])
    W = mirrored(W)
    return skin.mirrored_influences(W, mirror, left, midline, skeleton)


def _surfaced(log):
    skeleton = rig.frame(log)
    held = lattice.load()
    limbs, body = skin.structure_limb(skeleton, held), Body(held)
    del held
    occ, smoothing, extremities = solid(body, skeleton, limbs, log)
    body.inside = body.part = None

    def extremity(points):
        return extremity_distance(body, extremities, points)[0]

    V, F = decimate(*closed.surface(body.grid, occ, smoothing, log), TRIANGLES, extremity, log)
    mirror = closed.mirror_map(V)
    kinds = [body.structures[kind] for kind, _, _ in extremities]
    seen = seen_at_rest(V, F, mirror)
    log(f"faces no ray meets at rest: {(~seen).sum()}")
    face_cell, found = face_cells(body, V, F, extremities, {s.id: s for s in kinds}, seen)
    N = meshops.vertex_normals(V, F)
    return V, F, N, mirror, [s.id for s in kinds], face_cell, found, shading(body, occ, V, F, N, face_cell)


def _assemble(log):
    V, F, N, mirror, kinds, face_cell, found, occlusion = surfaced(log)
    body, skeleton, meshes = Body(lattice.load()), rig.build(), lattice.load_meshes()
    kinds, bone_weights = [body.structures[kind] for kind in kinds], rig.bone_weights(skeleton, meshes)
    full, field_ = model.build(log), skin.body_field(log)
    joints, w = weights(body, skeleton, field_, bone_weights, meshes, V, F, N, found, mirror, kinds, full)
    source, cell, faces = split(F, face_cell, mirror)
    layer = model.Layer(
        "body",
        V[source].astype(np.float32),
        N[source].astype(np.float32),
        model.uv_for(cell, occlusion[source]),
        joints[source],
        w[source],
        faces.astype(np.uint32),
        cell.astype(np.uint16),
        occlusion[source],
    )
    lite = model.Model(skeleton, {"body": layer})
    count = np.bincount(face_cell, minlength=catalog.PALETTE_CELLS)
    for s in catalog.load():
        for instance_id, c, side in s.instances:
            if count[c]:
                lite.instances.append(model.Instance(instance_id, s, c, side, int(count[c])))
    log(f"lighter model: {len(faces)} triangles, {len(source)} vertices after the split, {(count > 0).sum()} cells")
    return lite

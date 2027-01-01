import functools
import pickle

import numpy as np

from . import (
    bp3d,
    catalog,
    closed,
    ear,
    evened,
    eyes,
    generate,
    holes,
    kept,
    meshops,
    older,
    parallel,
    shaping,
    sheets,
    tree,
    voxel,
)
from .lattice import SKIN, SURFACE_OFFSET, Body, H, bounds, grow_inward, part_mesh, savez, source_mesh
from .paths import BODIES, BODY, BUILD, build_of

SMOOTH = 0.8
GROW = {"muscles": 0.0010, "connective": 0.0005, "shell": 0.0}
TRI_AREA = {"muscles": 45e-6, "bones": 45e-6, "connective": 45e-6, "shell": 60e-6}
MIN_TRIS = {"muscles": 96, "bones": 40, "connective": 64, "shell": 96}
MIN_VOXELS = 3
EYE = ("FJ1368", "right sclera")
MARGIN = 0.03
PAD = 6
SEAM = 0.0025
BEFORE_SPLITS = 0.95
HOLE = 0.0075


def _body_grid(structures):
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for part in (part for s in structures for part in s.parts if not part.older):
        V, _ = part_mesh(part)
        lo, hi = np.minimum(lo, V.min(0)), np.maximum(hi, V.max(0))
    skin, _ = bp3d.load(*SKIN)
    band = skin[(skin[:, 1] > lo[1] - MARGIN) & (skin[:, 1] < hi[1] + MARGIN)]
    lo = np.array([band[:, 0].min(), lo[1] - MARGIN, band[:, 2].min()])
    hi = np.array([0.0, hi[1] + MARGIN, band[:, 2].max()])
    g = voxel.Grid.around(lo, hi, H)
    return voxel.Grid(g.lo, (-g.lo[0], g.shape[1], g.shape[2]), H)


def _within(grid, structures):
    for part in (part for s in structures for part in s.parts if part.older):
        y = part_mesh(part)[0][:, 1] / H - grid.lo[1]
        if y.min() < 0 or y.max() > grid.shape[1]:
            raise RuntimeError(f"{part.name} reaches beyond the lattice, which is laid around the other meshes")


def _inside_skin(grid):
    full = voxel.Grid((grid.lo[0], grid.lo[1], grid.lo[2]), (2 * grid.shape[0], grid.shape[1], grid.shape[2]), H)
    V, F = bp3d.load(*SKIN)
    shell = voxel.grown(voxel.voxelize(V, F, full))
    for eye in (bp3d.load(*EYE), meshops.mirror_x(*bp3d.load(*EYE))):
        g = _local(full, eye[0])
        shell[g.slices_in(full)] |= voxel.grown(voxel.voxelize(*eye, g), 2)
    return ~voxel.grown(~voxel.filled(shell))[: grid.shape[0]]


def _local(grid, V):
    g = voxel.Grid.around(V.min(0), V.max(0), H, pad=8)
    lo = np.maximum(g.lo, grid.lo)
    hi = np.minimum(np.add(g.lo, g.shape), np.add(grid.lo, grid.shape))
    return voxel.Grid(tuple(int(v) for v in lo), tuple(int(v) for v in np.maximum(hi - lo, 0)), H)


def claim_bones(body, structures):
    body.part = np.zeros(body.grid.shape, np.uint16)
    for s in (s for s in structures if s.layer == "bones"):
        number = body.number(s.id)
        for part in s.parts:
            body.parts.append((s.id, part.key or s.id))
            V, F = part_mesh(part)
            g = _local(body.grid, V)
            if min(g.shape) == 0:
                continue
            occ = voxel.voxelize(V, F, g)
            sl = g.slices_in(body.grid)
            body.label[sl][occ] = number
            body.dist[sl][occ] = -np.inf
            body.part[sl][occ] = len(body.parts)


def build_body(structures, log=print):
    grid = _body_grid(structures)
    log(f"lattice {grid.shape} at {H * 1000:.2f} mm, {np.prod(grid.shape) / 1e6:.1f} M voxels")
    inside = _inside_skin(grid)
    depth = (voxel.distance(~inside) * H).astype(np.float32)
    body = Body(grid, np.zeros(grid.shape, np.uint16), np.full(grid.shape, np.inf, np.float32), inside, depth)

    claim_bones(body, structures)
    soft = [s for s in structures if s.layer != "bones" and s.parts and not s.own_mesh]
    numbers = [body.number(s.id) for s in soft]
    of_older = {s.id for s in soft if s.beside or any(part.older for part in s.parts)}
    found = {}

    def look(some):
        found.update(zip((s.id for s in some), parallel.tmap(lambda s: _candidates(body, s), some)))

    look([s for s in soft if s.id not in of_older])
    _within(grid, structures)
    (rectus,) = (p for s in structures if s.id == "rectus_abdominis" for p in s.parts)
    body.edge = generate.edges(body, part_mesh(rectus)[0])
    look([s for s in soft if s.id in of_older])
    cover = np.zeros(len(body.index) + 1, np.float32)
    continuous = []
    for s, number in zip(soft, numbers):
        g, at, d, raw = found.pop(s.id)
        sl = g.slices_in(grid)
        cover[number] = s.cover_mm / 1000
        if s.continuous:
            continuous.append((s.id, number, g, sl, at, d))
        if raw is not None:
            body.raw[s.id] = np.zeros(grid.shape, bool)
            body.raw[s.id][sl] = raw
        body.compete(number, sl, np.unravel_index(at, g.shape), d)
    for name, number, g, sl, at, d in continuous:
        solid, kept = _restore(body.label[sl], body.dist[sl], cover, number, at, d)
        if kept:
            body.solid[name] = g, solid
        log(f"{name}: {kept} cells kept on its course")
    for s in soft:
        if s.grow_mm:
            _spread(body, s)

    generated = {s.generate: s for s in structures if s.generate and s.generate not in MADE}
    unknown = set(generated) - {name for name, _ in generate.ORDER}
    if unknown:
        raise ValueError(f"no generator order for {sorted(unknown)}")
    windows = {}
    for name, region in generate.ORDER:
        if name not in generated:
            continue
        if region not in windows:
            windows[region] = body.window(*shaping.window(body, *generate.REGIONS[region]))
        claimed = getattr(generate, name)(windows[region], generated[name])
        log(f"generated {generated[name].id}: {claimed.sum() * H**3 * 1e6:.0f} cm3")
    for asked, shape in (("clings", shaping.cling), ("flush", shaping.flush), ("hem", shaping.hemmed)):
        for s in (s for s in soft if getattr(s, asked)):
            shape(body, s)
    return body


MADE = ("sheet", "eye", "ear")


def _goes_on_as_sheet(s):
    return s.generate == "sheet" and s.parts and not s.own_mesh


def _has_own_mesh(s):
    return (s.generate in MADE and not _goes_on_as_sheet(s)) or (s.own_mesh and s.layer != "bones")


def _made(log):
    stored = build_of(BODIES[0]) / "made.pkl"
    kept.apart("made", "geometry._store_made", [stored], log, BODIES[0])
    return pickle.loads(stored.read_bytes())


def _store_made():
    (BUILD / "made.pkl").write_bytes(pickle.dumps(made_meshes(catalog.load()), protocol=pickle.HIGHEST_PROTOCOL))


def made_meshes(structures, log=print):
    out = sheets.lay(structures, log)
    eye = eyes.meshes()
    for s in structures:
        if s.generate == "eye":
            V, F = eye[s.id]
            out[s.id] = (V, F) if s.paired else meshops.merge([(V, F), meshops.mirror_x(V, F)])
        elif s.generate == "ear":
            out[s.id] = simplify(s, *ear.cartilage())
        elif s.own_mesh and s.layer != "bones":
            parts = [part_mesh(p) for p in s.parts]
            parts = [_right(*mesh) if s.paired else meshops.symmetrize_x(*mesh) for mesh in parts]
            V, F = simplify(s, *meshops.merge(parts))
            V = eyes.drawn_in(V) if s.id in eyes.AROUND else V
            V = sheets.region("head").under(V, s.under_skin_mm / 1000) if s.under_skin_mm else V
            V = eyes.out_of(V) if s.id in eyes.AROUND else V
            out[s.id] = meshops.merge([(V, F), *([out[s.id]] if s.id in out else [])])
    return out


def _right(V, F):
    return meshops.compact(V, F[V[F].mean(axis=1)[:, 0] < 0])


def claim_made(body, meshes):
    for sid, (V, F) in meshes.items():
        g = _local(body.grid, V)
        number = body.number(sid)
        if min(g.shape) == 0:
            continue
        occ = voxel.voxelize(V, F, g) | voxel.surface(V, F, g)
        block = tuple(g.slices_in(body.grid))
        free = occ & (body.label[block] == 0) & body.inside[block]
        body.label[block][free] = number


def _candidates(body, s):
    grid = body.grid
    meshes = [part_mesh(p) for p in s.parts]
    if s.lies:
        under = [part_mesh(p) for other in catalog.load() if other.id in s.lies["over"] for p in other.parts]
        meshes = [shaping.laid(*mesh, under, s.lies["between"]) for mesh in meshes]
    g = _local(grid, np.concatenate([V for V, _ in meshes]))
    sl = g.slices_in(grid)
    inside, depth = body.inside[sl], body.depth[sl]
    occ = np.zeros(g.shape, bool)
    for V, F in meshes:
        solid = voxel.voxelize(V, F, g)
        if s.min_thickness_mm:
            solid |= voxel.surface(V, F, g)
        if s.join_mm and occ.any():
            _join(occ, solid, s.join_mm / 1000)
        occ |= solid
    if s.min_thickness_mm and (occ & ~inside).any():
        occ.reshape(-1)[voxel.nearest(inside)[occ & ~inside]] = True
    occ &= inside
    if s.min_thickness_mm:
        thin = occ & ~voxel.grown(voxel.opened(occ, voxel.ball(s.min_thickness_mm / 2000 / H)), 2)
        occ |= grow_inward(thin, depth, s.min_thickness_mm / 1000 - 2 * H) & inside
        occ = shaping.sealed(occ) & inside
    if s.down_to:
        occ &= (g.centers(1) > s.down_to / 1000)[:, None]
    if s.generate and not _goes_on_as_sheet(s):
        return g, np.empty(0, np.int64), np.empty(0), occ
    raw = occ if s.id in generate.RAW else None
    if s.beside:
        occ = occ & (g.centers(0)[:, None, None] < -body.edge[s.beside][sl[1]][:, None])
    cover = s.cover_mm / 1000
    d = voxel.sdf(occ, H, smooth=0, reach=GROW[s.layer] / H + 1) - cover
    at = np.flatnonzero((d < GROW[s.layer] - cover) & inside)
    return g, at, d.ravel()[at], raw


def _restore(label, dist, cover, number, at, d):
    source = d + cover[number]
    lost = (source < 0) & (label.flat[at] != number)
    where = np.unravel_index(at[lost], label.shape)
    available = np.zeros(label.shape, bool)
    rim = np.maximum(source[lost], -H)
    available[where] = rim - cover[label[where]] <= dist[where]
    owned = label == number
    strand = _strand(owned, available)
    return owned | strand, np.count_nonzero(strand)


def _strand(owned, source):
    part, count = voxel.labelled(owned)
    if count < 2:
        return np.zeros_like(owned)
    a, b = np.argsort(-np.bincount(part.ravel())[1:], kind="stable")[:2] + 1
    lost = source & ~owned
    coords = np.nonzero(lost)
    if not len(coords[0]):
        return lost
    near = tuple(slice(max(0, v.min() - 1), v.max() + 2) for v in coords)
    part = part[near]
    islands, n = voxel.labelled(lost[near])
    left, right = np.zeros((2, n + 1), bool)
    left[islands[voxel.grown(part == a)]] = True
    right[islands[voxel.grown(part == b)]] = True
    left[0] = False
    lost[near] = (left & right)[islands]
    return lost


def _spread(body, s):
    reach = s.grow_mm / 1000 / H
    near = body.window(*shaping.window(body, (s.id,), (reach + 2) * H))
    own = near.mask(s.id)
    free = (near.label == 0) & near.inside & (voxel.distance(own, reach + 1) < reach)
    filled, room = own, own | free
    for _ in range(round(1.5 * reach)):
        filled = filled | (voxel.grown(filled) & room)
    near.claim(s.id, voxel.opened(filled, voxel.ball(1)))


def _join(occ, part, reach):
    lo, hi = bounds(part)
    pad = int(np.ceil(reach / H))
    block = tuple(slice(max(a - pad, 0), b + pad) for a, b in zip(lo, hi))
    solids = [m[block] for m in (occ, part)]
    if not solids[0].any():
        return
    off = sum(voxel.distance(solid) for solid in solids)
    near, far = (np.stack(np.unravel_index(voxel.nearest(solid), solid.shape)) for solid in solids)
    apart = np.linalg.norm(near - far, axis=0)
    occ[block] |= (off <= apart + 1) & (apart * H <= reach)


def _thicken(occ, depth, need):
    thin = occ & ~voxel.grown(voxel.opened(occ, voxel.ball(need / 2)), 2)
    return occ | grow_inward(thin, depth, (need - 1) * H)


def _field(body, s, box):
    grid, label, solid = body.grid, body.label, body.solid
    shape = label.shape
    if s.id in solid:
        solid_grid, mask = solid[s.id]
        if not mask.any():
            raise RuntimeError(f"{s.id} owns no voxels")
        offset = np.subtract(solid_grid.lo, grid.lo)
        lo, hi = (corner + offset for corner in bounds(mask))
    else:
        if box is None:
            raise RuntimeError(f"{s.id} owns no voxels")
        lo, hi = np.array([b.start for b in box]), np.array([b.stop for b in box])
    pad = PAD
    lo = np.maximum(lo - pad, 0)
    hi = np.minimum(hi + pad, shape)
    joined = not s.paired or s.meets
    if joined:
        hi[0] = shape[0]
    block = tuple(slice(a, b) for a, b in zip(lo, hi))
    g = voxel.Grid(tuple(int(v) for v in np.add(grid.lo, lo)), tuple(int(v) for v in hi - lo), H)
    if s.id in solid:
        region = voxel.crop(mask, solid_grid, g)
    else:
        region = label[block] == body.index[s.id]
    if s.laps:
        region = shaping.lapped(region, label[block] == body.index[s.laps["under"]], s.laps["mm"] / 1000 / H)
    occ = _thicken(region, body.depth[block], MIN_VOXELS + 2 * (max(s.smooth, SMOOTH) - SMOOTH))
    if not joined:
        if hi[0] == shape[0]:
            occ[-1] = False
        occ = np.pad(occ, pad, constant_values=False)
        g = voxel.Grid(tuple(v - pad for v in g.lo), occ.shape, H)
    else:
        occ = np.concatenate([occ, occ[::-1]], axis=0)
        occ = np.pad(occ, ((0, 0), (pad, pad), (pad, pad)), constant_values=False)
        occ = shaping.bridged(occ) if s.meets else occ
        g = voxel.Grid((g.lo[0], g.lo[1] - pad, g.lo[2] - pad), occ.shape, H)
    extra = max(s.smooth - SMOOTH, 0) * H * 0.35
    smooth = max(s.smooth, SMOOTH)
    return voxel.sdf(occ, H, smooth, *2 * [voxel.felt(smooth)]), g, SURFACE_OFFSET + extra


def _dense(field, grid, level):
    return meshops.drop_debris(*voxel.mesh(field, grid, level=level), min_area_fraction=0.03)


def _surface(s, field, grid, level, bends):
    field = holes.mended(field, level, grid.h, s.hole_mm / 1000 or HOLE, s.torn_mm / 1000)
    dense = _dense(field, grid, level)
    V, F = _even_surface(s, field, grid, level, bends, dense)
    if (found := holes.through(V, F)) and found > (before := holes.through(*dense)):
        raise RuntimeError(f"{s.id} has {found} holes, {before} in the lattice")
    return V, F


def _even_surface(s, field, grid, level, bends, dense):
    even = evened.along_rims(field, grid, level, *dense)
    rough = _dense(evened.rippled(even, grid, level), grid, level)
    V, F = simplify(s, *rough, BEFORE_SPLITS * meshops.area(*dense))
    if meshops.edge_stats(F)[1]:
        V, F = closed.unpinned(V, F)
    surface = evened.Surface(even, grid, level)
    V = V + evened.ripple(*V.T)[:, None] * surface.normals(V)
    V, F = evened.short(V, F, surface, s.edge_mm / 1000 or evened.SPLIT)
    if not s.meets:
        return evened.finer(*evened.settled(V, F, surface, np.zeros(len(V), bool)), surface, bends)
    V, F = evened.lined(*evened.half(V, F), -SEAM)
    return closed.capped(*evened.settled(V, F, surface, V[:, 0] > -1.01 * SEAM))


def simplify(s, V, F, area=None):
    from . import blender_ops

    target = max(MIN_TRIS[s.layer], int((area or meshops.area(V, F)) / (s.triangle_mm2 * 1e-6 or TRI_AREA[s.layer])))
    return blender_ops.decimate(V, F, target)


_attached = functools.cache(parallel.attach)


def _meshed(item):
    s, *voxels = item
    if not voxels:
        return [(p.key or s.id, *bone_mesh(s, p)) for p in s.parts]
    folder, grid, index, solid, box, bends = voxels
    body = Body(grid, dist=None, inside=None, index=index, solid=solid, **_attached(folder))
    V, F = _surface(s, *_field(body, s, box), bends)
    if meshops.edge_stats(F) != (0, 0):
        raise RuntimeError(f"{s.id} is not a closed surface: open and pinched edges {meshops.edge_stats(F)}")
    return [(s.id, V, F)]


def bone_mesh(s, part):
    V, F = part_mesh(part)
    if not s.paired:
        V, F = meshops.symmetrize_x(V, F)
    return simplify(s, V, F)


def run(log=print):
    from . import rig

    with parallel.threads(2) as pool:
        beside = [pool.submit(work, log) for work in (older.made, _made)]
        rig.frame(log, BODIES[0])
        for body in dict.fromkeys((BODIES[0], BODY)):
            folder, names, maker = build_of(body), ["meshes.npz", "body.npz"], "geometry._build"
            if body != BODIES[0]:
                names, maker = [*names, "bones.npz", "shape.npz"], "shape._build"
            kept.apart("geometry", maker, [folder / name for name in names], log, body, tight=True)
        for work in beside:
            work.result()


def _places(skeleton):
    return dict(zip(skeleton.names, skeleton.positions)) | {"forearm_r": skeleton.end(skeleton.index("upper_arm_r"))}


def _bends(s, at):
    places = [np.array([at[name + "_r"] for name in bend["joints"]]) for bend in s.bends]
    return [(at, bend["within_mm"] / 1000, bend["edge_mm"] / 1000) for at, bend in zip(places, s.bends)]


def _build(log=print):
    from . import parting, rig

    structures = catalog.load()
    at = _places(rig.frame(log))
    shown = [s for s in structures if "full" in s.variants]
    with parallel.Pool() as pool, parallel.threads(2 * pool.workers) as waiting:

        def meshed(items):
            return {item[0].id: waiting.submit(pool.call, _meshed, item) for item in items}

        meshes = meshed((s,) for s in shown if s.layer == "bones")
        body = build_body(structures, log)
        boxes = dict(zip(body.index, voxel.boxes(body.label, len(body.index))))
        soft = [s for s in shown if s.layer != "bones" and s.id in body.index and not _has_own_mesh(s)]
        with parallel.shared(label=body.label, depth=body.depth) as folder:
            known = {s.id: {i: body.index[i] for i in (s.id, *([s.laps["under"]] if s.laps else []))} for s in soft}
            own = {s.id: (known[s.id], {k: v for k, v in body.solid.items() if k == s.id}) for s in soft}
            meshes |= meshed((s, folder, body.grid, *own[s.id], boxes[s.id], _bends(s, at)) for s in soft)
            body.dist, body.depth, body.raw = None, None, {}
            made = _made(log)
            claim_made(body, made)
            parted = parting.Parted(body, at["upper_arm_r"], at["forearm_r"])
            meshes = {sid: parts.result() for sid, parts in meshes.items()}
    for sid, mesh in made.items():
        meshes[sid] = [(sid, *meshops.merge([*(part[1:] for part in meshes.get(sid, ())), mesh]))]
    out = {}
    for s in shown:
        if s.id not in body.index:
            log(f"{s.id:32s} SKIPPED (no voxels)")
            continue
        out[s.id] = meshes[s.id]
        if s.tucks:
            ((key, V, F),), ((_, over, _),) = meshes[s.id], meshes[s.tucks["under"]]
            out[s.id] = [(key, shaping.tucked(V, over, s.tucks["mm"] / 1000), F)]
        log(f"{s.id:32s} {len(out[s.id]):2d} part(s) {sum(len(F) for _, _, F in out[s.id]):6d} tris")
    save(body, parted.moved(out, log))


def _unfold(s, V, F, meshes, ratio):
    from .stretch import CONTACT

    bones = [part[1:] for bone in s.unfold["hold"] for part in meshes[bone]]
    support = tree.Surface(*meshops.merge(bones))
    fixed = support.nearest(V)[2] < CONTACT
    (part,) = s.parts
    volume = ratio * meshops.volume(*source_mesh(part))
    while True:
        W = shaping.unfolded(V, F, fixed, volume, s.unfold["reach_mm"] / 1000, s.unfold["fair"])
        gained = (support.nearest(W)[2] < CONTACT) & ~fixed
        if not gained.any():
            return W
        fixed |= gained


def save(body, meshes, ratios=None):
    BUILD.mkdir(exist_ok=True, parents=True)
    by_id = {s.id: s for s in catalog.load()}
    arrays = {}
    for sid, parts in meshes.items():
        for key, V, F in parts:
            if by_id[sid].unfold:
                arrays[f"{sid}|{key}|before"] = V
                V = _unfold(by_id[sid], V, F, meshes, 1.0 if ratios is None else ratios[sid])
            arrays[f"{sid}|{key}|V"] = V
            arrays[f"{sid}|{key}|F"] = F
    savez(BUILD / "meshes.npz", arrays)
    solids = {}
    for sid, (grid, mask) in body.solid.items():
        lo, hi = bounds(mask)
        solids[f"solid|{sid}|lo"] = np.add(grid.lo, lo)
        solids[f"solid|{sid}|mask"] = mask[tuple(slice(a, b) for a, b in zip(lo, hi))]
    whole = {
        "label": body.label,
        "inside": body.inside,
        "part": body.part,
        "parts": np.array(["|".join(p) for p in body.parts]),
        "lo": np.array(body.grid.lo),
        "h": H,
        "ids": np.array(sorted(body.index, key=body.index.get)),
    }
    savez(BUILD / "body.npz", whole | solids, compressed=True)

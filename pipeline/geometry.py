"""Geometry stage: every structure of the right half-body on one voxel lattice, then meshed.

Soft tissue is re-meshed from the lattice, where each voxel belongs to at most one structure:
neighbours tile without gaps or overlaps, and what the source lacks or has otherwise is made as
plain voxel regions (generate.py). Bones keep their original surfaces and are only simplified, as do the parts the
lattice is too coarse for (`own_mesh` in the catalog); the muscles of face and jaw and the eyes are made as meshes
(sheets.py, eyes.py). These take the voxels the rest leaves free.
The left side is the mirror image and is created when the model is assembled.
Another body than the source's is the male one's lattice and meshes, carried to its shape (shape.py).
"""

import functools
import io
import os
import pickle
import zipfile

import numpy as np
from scipy import ndimage

from . import bp3d, catalog, ear, eyes, generate, kept, meshops, older, parallel, sheets, voxel
from .lattice import Body, H, grow_inward
from .paths import BODIES, BODY, BUILD, CARRIED, build_of

SMOOTH = 0.8  # Gaussian sigma in voxels applied to each structure's distance field
SURFACE_OFFSET = 0.0003  # structures are meshed slightly inflated so neighbours close up
GROW = {"muscles": 0.0010, "connective": 0.0005, "shell": 0.0}  # how far a solid may expand into free space
TRI_AREA = {"muscles": 45e-6, "bones": 45e-6, "connective": 45e-6, "shell": 60e-6}  # m2 per triangle
MIN_TRIS = {"muscles": 96, "bones": 40, "connective": 64, "shell": 96}
MIN_VOXELS = 3  # thickness a structure needs to survive the default smoothing
SKIN = ("FJ2810", "skin")
EYE = ("FJ1368", "right sclera")  # behind the opening of the lids, which the skin leaves open
MARGIN = 0.03  # extra lattice above and below the catalogued structures


def source_mesh(part):
    """A part as BodyParts3D has it, one of release 3.0 on the skeleton of 4.0: the male body's."""
    return (older.carried if part.older else bp3d.load)(part.element, part.name)


def part_mesh(part):
    """A part of the body at work: the source's, or a bone of it as carried to this body."""
    V, F = source_mesh(part)
    return (_carried_bones()[part.element], F) if CARRIED else (V, F)


@functools.cache
def _carried_bones():
    return dict(np.load(BUILD / "bones.npz"))


def _body_grid(structures):
    """Lattice block covering the catalogued structures and the skin around them, right half only."""
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for s in structures:
        for part in s.parts:
            V, _ = part_mesh(part)
            lo, hi = np.minimum(lo, V.min(0)), np.maximum(hi, V.max(0))
    skin, _ = bp3d.load(*SKIN)
    band = skin[(skin[:, 1] > lo[1] - MARGIN) & (skin[:, 1] < hi[1] + MARGIN)]
    lo = np.array([band[:, 0].min(), lo[1] - MARGIN, band[:, 2].min()])
    hi = np.array([0.0, hi[1] + MARGIN, band[:, 2].max()])
    g = voxel.Grid.around(lo, hi, H)
    return voxel.Grid(g.lo, (-g.lo[0], g.shape[1], g.shape[2]), H)  # ends exactly at the midline


def _inside_skin(grid):
    """Body interior on the right-half grid.

    The skin is a thin double-walled shell, so it is filled slice by slice on a full-width grid.
    """
    full = voxel.Grid((grid.lo[0], grid.lo[1], grid.lo[2]), (2 * grid.shape[0], grid.shape[1], grid.shape[2]), H)
    V, F = bp3d.load(*SKIN)
    shell = voxel.grown(voxel.voxelize(V, F, full))
    for eye in (bp3d.load(*EYE), meshops.mirror_x(*bp3d.load(*EYE))):
        g = _local(full, eye[0])
        shell[g.slices_in(full)] |= voxel.grown(voxel.voxelize(*eye, g), 2)
    return ~voxel.grown(~voxel.filled(shell))[: grid.shape[0]]


def _local(grid, V):
    """Sub-grid around a mesh, clipped to the body grid."""
    g = voxel.Grid.around(V.min(0), V.max(0), H, pad=8)
    lo = np.maximum(g.lo, grid.lo)
    hi = np.minimum(np.add(g.lo, g.shape), np.add(grid.lo, grid.shape))
    return voxel.Grid(tuple(int(v) for v in lo), tuple(int(v) for v in np.maximum(hi - lo, 0)), H)


def claim_bones(body, structures):
    """Bones own their voxels outright; each rigid part is remembered for skinning."""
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
    (rectus,) = (p for s in structures if s.id == "rectus_abdominis" for p in s.parts)
    body.edge = generate.edges(body, part_mesh(rectus)[0])

    # soft tissue from BodyParts3D competes: a voxel goes to the structure it lies deepest in. What each
    # structure could claim is worked out in parallel; the competition runs here, in catalog order.
    soft = [s for s in structures if s.layer != "bones" and s.parts and not s.own_mesh]
    numbers = [body.number(s.id) for s in soft]
    for s, number, (g, at, d, raw) in zip(soft, numbers, parallel.tmap(lambda s: _candidates(body, s), soft)):
        sl = g.slices_in(grid)
        if raw is not None:
            body.raw[s.id] = np.zeros(grid.shape, bool)
            body.raw[s.id][sl] = raw
        at = np.unravel_index(at, g.shape)
        win = d < body.dist[sl][at]
        at = tuple(a[win] for a in at)
        body.label[sl][at] = number
        body.dist[sl][at] = d[win]

    generated = {s.generate: s for s in structures if s.generate and s.generate not in MADE}
    unknown = set(generated) - {name for name, _ in generate.ORDER}
    if unknown:
        raise ValueError(f"no generator order for {sorted(unknown)}")
    windows = {}
    for name, region in generate.ORDER:
        if name not in generated:
            continue
        if region not in windows:
            windows[region] = body.window(*_window(body, *generate.REGIONS[region]))
        claimed = getattr(generate, name)(windows[region], generated[name])
        log(f"generated {generated[name].id}: {claimed.sum() * H**3 * 1e6:.0f} cm3")
    return body


MADE = ("sheet", "eye", "ear")  # generators that make a mesh, not a region of the lattice


def _made(log):
    """`made_meshes`, kept by themselves (kept.apart): they ask nothing of the lattice and are made beside it."""
    stored = BUILD / "made.pkl"
    kept.apart("made", "geometry._store_made", [stored], log)
    return pickle.loads(stored.read_bytes())


def _store_made():
    (BUILD / "made.pkl").write_bytes(pickle.dumps(made_meshes(_structures()), protocol=pickle.HIGHEST_PROTOCOL))


def made_meshes(structures, log=print):
    """{structure id: (V, F)} of the soft structures that are not meshed from the lattice (right side, or whole on the
    midline): the sheets, the eyes, and the parts that keep the source's surface."""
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
            V = eyes.out_of(V) if s.id in eyes.AROUND else V  # into which the source lets them reach
            out[s.id] = meshops.merge([(V, F), *([out[s.id]] if s.id in out else [])])  # with what is laid of it
    return out


def _right(V, F):
    """The pieces of a mesh on the right side: some parts of the source hold both (the ears)."""
    return meshops.compact(V, F[V[F].mean(axis=1)[:, 0] < 0])


def claim_made(body, meshes):
    """The made meshes take the free voxels they fill or pass through."""
    for sid, (V, F) in meshes.items():
        g = _local(body.grid, V)
        number = body.number(sid)
        if min(g.shape) == 0:
            continue
        occ = voxel.voxelize(V, F, g) | voxel.surface(V, F, g)
        block = tuple(g.slices_in(body.grid))
        free = occ & (body.label[block] == 0) & body.inside[block]
        body.label[block][free] = number
        body.dist[block][free] = -H


def _candidates(body, s):
    """Voxels a soft structure from BodyParts3D may claim, and its signed distance there.

    Returns (local grid, flat indices into it, distances, source occupancy or None). Independent of the other
    structures, so it runs beside them; `build_body` settles the competition.
    """
    grid = body.grid
    meshes = [part_mesh(p) for p in s.parts]
    g = _local(grid, np.concatenate([V for V, _ in meshes]))
    sl = g.slices_in(grid)
    inside, depth = body.inside[sl], body.depth[sl]
    occ = np.zeros(g.shape, bool)
    for V, F in meshes:
        solid = voxel.voxelize(V, F, g)
        if s.min_thickness_mm:  # a sheet thinner than a voxel has no voxel centre inside it in places
            solid |= voxel.surface(V, F, g)
        if s.join_mm and occ.any():
            _join(occ, solid, s.join_mm / 1000)
        occ |= solid
    if s.min_thickness_mm and (occ & ~inside).any():
        # the source lets this sheet leave the skin in places: lay it against the skin there
        nearest = ndimage.distance_transform_edt(~inside, return_indices=True)[1]
        occ[tuple(n[occ & ~inside] for n in nearest)] = True
    occ &= inside
    if s.min_thickness_mm:
        thin = occ & ~voxel.grown(voxel.opened(occ, voxel.ball(s.min_thickness_mm / 2000 / H)), 2)
        occ |= grow_inward(thin, depth, s.min_thickness_mm / 1000 - 2 * H) & inside
    if s.generate:  # its generator makes it from them
        return g, np.empty(0, np.int64), np.empty(0), occ
    raw = occ if s.id in generate.RAW else None
    if s.beside:
        occ = occ & (g.centers(0)[:, None, None] < -body.edge[s.beside][sl[1]][:, None])
    cover = s.cover_mm / 1000  # a covering sheet counts as lying that much deeper than it does
    d = voxel.sdf(occ, H, smooth=0, reach=GROW[s.layer] / H + 1) - cover
    at = np.flatnonzero((d < GROW[s.layer] - cover) & inside)
    return g, at, d.ravel()[at], raw


def _join(occ, part, reach):
    """Add to `occ` what lies on the straight way between it and `part` where they are at most `reach` metres apart."""
    lo, hi = _bbox(part)
    pad = int(np.ceil(reach / H))
    block = tuple(slice(max(a - pad, 0), b + pad) for a, b in zip(lo, hi))
    ends = [ndimage.distance_transform_edt(~m[block], return_indices=True) for m in (occ, part)]
    apart = np.linalg.norm(ends[0][1] - ends[1][1], axis=0)
    occ[block] |= (ends[0][0] + ends[1][0] <= apart + 1) & (apart * H <= reach)


def _window(body, ids, margin):
    """Index corners of the lattice block around some structures, widened by `margin` metres."""
    lo, hi = _bbox(body.mask(*ids))
    pad = int(round(margin / H))
    return np.maximum(lo - pad, 0), np.minimum(hi + pad, body.label.shape)


def _bbox(mask):
    idx = np.nonzero(mask)
    return np.array([i.min() for i in idx]), np.array([i.max() + 1 for i in idx])


def _thicken(occ, depth, need):
    """Grow the parts of a solid thinner than `need` voxels towards the inside of the body.

    Smoothing erases anything thinner, which would leave holes in a sheet. The added voxels overlap the
    structure beneath, where nobody sees them.
    """
    thin = occ & ~voxel.grown(voxel.opened(occ, voxel.ball(need / 2)), 2)
    return occ | grow_inward(thin, depth, (need - 1) * H)


def _surface(body, s, box):
    """Closed surface of one soft-tissue structure (right side, or the whole midline structure), not yet simplified.
    `box`: the slices of the lattice round its voxels. Reads of the lattice only the block round the structure."""
    grid, label, solid = body.grid, body.label, body.solid
    shape = label.shape
    if s.id in solid:
        solid_grid, mask = solid[s.id]
        if not mask.any():
            raise RuntimeError(f"{s.id} owns no voxels")
        offset = np.subtract(solid_grid.lo, grid.lo)
        lo, hi = (corner + offset for corner in _bbox(mask))
    else:
        if box is None:
            raise RuntimeError(f"{s.id} owns no voxels")
        lo, hi = np.array([b.start for b in box]), np.array([b.stop for b in box])
    pad = 6
    lo = np.maximum(lo - pad, 0)
    hi = np.minimum(hi + pad, shape)
    if not s.paired:
        hi[0] = shape[0]  # run up to the midline so the mirror image joins seamlessly
    block = tuple(slice(a, b) for a, b in zip(lo, hi))
    g = voxel.Grid(tuple(int(v) for v in np.add(grid.lo, lo)), tuple(int(v) for v in hi - lo), H)
    if s.id in solid:
        region = voxel.crop(mask, solid_grid, g)
    else:
        region = label[block] == body.index[s.id]
    occ = _thicken(region, body.depth[block], MIN_VOXELS + 2 * (max(s.smooth, SMOOTH) - SMOOTH))
    if s.paired:
        if hi[0] == shape[0]:
            occ[-1] = False  # keep a one-voxel gap to the mirrored twin
        occ = np.pad(occ, pad, constant_values=False)
        g = voxel.Grid(tuple(v - pad for v in g.lo), occ.shape, H)
    else:
        occ = np.concatenate([occ, occ[::-1]], axis=0)
        occ = np.pad(occ, ((0, 0), (pad, pad), (pad, pad)), constant_values=False)
        g = voxel.Grid((g.lo[0], g.lo[1] - pad, g.lo[2] - pad), occ.shape, H)
    # stronger smoothing thins a sheet, so it is meshed a little further out
    extra = max(s.smooth - SMOOTH, 0) * H * 0.35
    smooth = max(s.smooth, SMOOTH)
    V, F = voxel.mesh(voxel.sdf(occ, H, smooth, *2 * [voxel.felt(smooth)]), g, level=SURFACE_OFFSET + extra)
    return meshops.drop_debris(V, F, min_area_fraction=0.02)


def simplify(s, V, F):
    from . import blender_ops  # imported here: Blender loads only where meshes are simplified

    target = max(MIN_TRIS[s.layer], int(meshops.area(V, F) / (s.triangle_mm2 * 1e-6 or TRI_AREA[s.layer])))
    return blender_ops.decimate(V, F, target)


_body = {}  # in a worker of `_build`: the lattice whose structures it meshes


def _take(folder, grid, index, solid):
    _body["it"] = Body(grid, dist=None, inside=None, index=index, solid=solid, **parallel.attach(folder))


def _meshed(item):
    """[(part key, V, F)] of a structure as the full model has it, simplified."""
    s, box = item
    if s.layer == "bones":
        return [(p.key or s.id, *bone_mesh(s, p)) for p in s.parts]
    return [(s.id, *simplify(s, *_surface(_body["it"], s, box)))]


def bone_mesh(s, part):
    V, F = part_mesh(part)
    if not s.paired:
        V, F = meshops.symmetrize_x(V, F)
    return simplify(s, V, F)


def run(log=print):
    """All meshes built into build/, anew when something building them used has changed (kept.apart); those of another
    body than the source's after the male ones, which they are carried from."""
    from . import rig  # which needs this module

    rig.frame(log, BODIES[0])
    for body in dict.fromkeys((BODIES[0], BODY)):
        folder, names = build_of(body), ["meshes.npz", "body.npz"]
        names += [] if body == BODIES[0] else ["bones.npz", "shape.npz"]
        kept.apart("geometry", "geometry._build", [folder / name for name in names], log, body)


def _structures():
    return [s for s in catalog.load() if s.layer not in catalog.COVER]  # those are made over the body by cover.py


def _build(log=print):
    structures = _structures()
    if CARRIED:
        from . import shape  # it needs this module

        save(*shape.carry_over(structures, log))
        return
    with parallel.threads(1) as pool:
        made = pool.submit(_made, log)
        body = build_body(structures, log)
        made = made.result()
    claim_made(body, made)
    boxes = ndimage.find_objects(body.label, max_label=len(body.index))
    todo = [(s, boxes[body.index[s.id] - 1]) for s in structures
            if s.id in body.index and s.id not in made and "full" in s.variants]  # fmt: skip
    out = {}
    os.environ["MallocLargeCache"] = "0"  # the workers give back at once what they free (`tight` of kept.apart)
    with parallel.shared(label=body.label, depth=body.depth) as folder:
        meshed = parallel.imap(_meshed, todo, _take, (folder, body.grid, body.index, body.solid))
        for s in structures:
            if "full" not in s.variants:  # made on the lighter model only, whose own forms are meshed with it
                continue
            if s.id not in body.index:
                log(f"{s.id:32s} SKIPPED (no voxels)")
                continue
            out[s.id] = [(s.id, *made[s.id])] if s.id in made else next(meshed)
            tris = sum(len(F) for _, _, F in out[s.id])
            log(f"{s.id:32s} {len(out[s.id]):2d} part(s) {tris:6d} tris")
    from . import parting, rig  # which needs this module

    skeleton = rig.frame(log)
    ends = (skeleton.positions[skeleton.index(name)] for name in ("upper_arm_r", "forearm_r"))
    save(body, parting.part(body, out, *ends, log))


def savez(path, arrays, compressed=False):
    """An .npz of these arrays that holds the same bytes whenever they hold the same values (np.savez stamps each
    with the time it was written): what is made from it stands when the geometry is built again to the same."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED) as archive:
        for name, array in arrays.items():
            data = io.BytesIO()
            np.lib.format.write_array(data, np.asanyarray(array), allow_pickle=False)
            entry = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = archive.compression
            archive.writestr(entry, data.getvalue())


def save(body, meshes):
    BUILD.mkdir(exist_ok=True)
    arrays = {}
    for sid, parts in meshes.items():
        for key, V, F in parts:
            arrays[f"{sid}|{key}|V"] = V
            arrays[f"{sid}|{key}|F"] = F
    savez(BUILD / "meshes.npz", arrays)
    solids = {}  # each solid in the block around it, which the lighter model unites with the rest
    for sid, (grid, mask) in body.solid.items():
        lo, hi = _bbox(mask)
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


def load_body(folder=BUILD):
    """The saved lattice: (grid, label, inside, bone part ids, [(structure, part key)], [structure ids])."""
    data = np.load(folder / "body.npz")
    label = data["label"]  # unpacked each time it is asked for
    grid = voxel.Grid(tuple(int(v) for v in data["lo"]), label.shape, float(data["h"]))
    parts = [tuple(p.split("|")) for p in data["parts"]]
    return grid, label, data["inside"], data["part"], parts, list(data["ids"])


def load_ids(folder=BUILD):
    """The structures by their label on the saved lattice, from 1 on."""
    return list(np.load(folder / "body.npz")["ids"])


def load_solids(folder=BUILD):
    """Structures meshed whole on the saved lattice (the head): {structure id: (grid of its block, mask)}."""
    data = np.load(folder / "body.npz")
    h = float(data["h"])
    return {
        name.split("|")[1]: (
            voxel.Grid(tuple(int(v) for v in data[name]), data[name[:-2] + "mask"].shape, h),
            data[name[:-2] + "mask"],
        )
        for name in data.files
        if name.startswith("solid|") and name.endswith("|lo")
    }


def load_meshes(folder=BUILD):
    data = np.load(folder / "meshes.npz")
    out = {}
    for name in data.files:
        sid, key, kind = name.split("|")
        if kind == "V":
            out.setdefault(sid, []).append((key, data[name], data[f"{sid}|{key}|F"]))
    return out

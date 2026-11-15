"""Geometry stage: every structure of the right half-body on one voxel lattice, then meshed.

Soft tissue is re-meshed from the lattice, where each voxel belongs to at most one structure:
neighbours tile without gaps or overlaps, and missing structures can be generated as plain
voxel regions. Bones keep their original surfaces and are only simplified.
The left side is the mirror image and is created when the model is assembled.
"""

import numpy as np
from scipy import ndimage

from . import blender_ops, bp3d, catalog, generate, meshops, voxel
from .lattice import Body, H, grow_inward
from .paths import BUILD

SMOOTH = 0.8  # Gaussian sigma in voxels applied to each structure's distance field
SURFACE_OFFSET = 0.0003  # structures are meshed slightly inflated so neighbours close up
GROW = {"muscles": 0.0010, "connective": 0.0005, "shell": 0.0}  # how far a solid may expand into free space
TRI_AREA = {"muscles": 45e-6, "bones": 45e-6, "connective": 45e-6, "shell": 60e-6}  # m2 per triangle
MIN_TRIS = {"muscles": 96, "bones": 40, "connective": 64, "shell": 96}
MIN_VOXELS = 3  # thickness a structure needs to survive the default smoothing
SKIN = ("FJ2810", "skin")
MARGIN = 0.03  # extra lattice above and below the catalogued structures


def part_mesh(part):
    return bp3d.load(part.element, part.name)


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
    shell = ndimage.binary_dilation(voxel.voxelize(V, F, full), iterations=1)
    filled = np.empty_like(shell)
    for j in range(shell.shape[1]):
        filled[:, j, :] = ndimage.binary_fill_holes(shell[:, j, :])
    filled = ndimage.binary_erosion(filled, iterations=1, border_value=1)
    return filled[: grid.shape[0]]


def _local(grid, V):
    """Sub-grid around a mesh, clipped to the body grid."""
    g = voxel.Grid.around(V.min(0), V.max(0), H, pad=8)
    lo = np.maximum(g.lo, grid.lo)
    hi = np.minimum(np.add(g.lo, g.shape), np.add(grid.lo, grid.shape))
    return voxel.Grid(tuple(int(v) for v in lo), tuple(int(v) for v in np.maximum(hi - lo, 0)), H)


def build_body(structures, log=print):
    grid = _body_grid(structures)
    log(f"lattice {grid.shape} at {H * 1000:.2f} mm, {np.prod(grid.shape) / 1e6:.1f} M voxels")
    inside = _inside_skin(grid)
    depth = (ndimage.distance_transform_edt(inside) * H).astype(np.float32)
    body = Body(grid, np.zeros(grid.shape, np.uint16), np.full(grid.shape, np.inf, np.float32), inside, depth)

    # bones own their voxels outright; each rigid part is remembered for skinning
    body.part = np.zeros(grid.shape, np.uint16)
    for s in (s for s in structures if s.layer == "bones"):
        number = body.number(s.id)
        for part in s.parts:
            body.parts.append((s.id, part.key or s.id))
            V, F = part_mesh(part)
            g = _local(grid, V)
            if min(g.shape) == 0:
                continue
            occ = voxel.voxelize(V, F, g)
            sl = g.slices_in(grid)
            body.label[sl][occ] = number
            body.dist[sl][occ] = -np.inf
            body.part[sl][occ] = len(body.parts)

    # soft tissue from BodyParts3D competes: a voxel goes to the structure it lies deepest in
    for s in (s for s in structures if s.layer != "bones" and s.parts):
        number = body.number(s.id)
        meshes = [part_mesh(p) for p in s.parts]
        g = _local(grid, np.concatenate([V for V, _ in meshes]))
        occ = np.zeros(g.shape, bool)
        for V, F in meshes:
            occ |= voxel.voxelize(V, F, g)
            if s.min_thickness_mm:  # a sheet thinner than a voxel has no voxel centre inside it in places
                occ |= voxel.surface(V, F, g)
        sl = g.slices_in(grid)
        if s.min_thickness_mm and (occ & ~inside[sl]).any():
            # the source lets this sheet leave the skin in places: lay it against the skin there
            nearest = ndimage.distance_transform_edt(~inside[sl], return_indices=True)[1]
            occ[tuple(n[occ & ~inside[sl]] for n in nearest)] = True
        occ &= inside[sl]
        if s.min_thickness_mm:
            thin = occ & ~ndimage.binary_dilation(
                ndimage.binary_opening(occ, voxel.ball(s.min_thickness_mm / 2000 / H)), iterations=2
            )
            occ |= grow_inward(thin, depth[sl], s.min_thickness_mm / 1000 - 2 * H) & inside[sl]
        if s.id in generate.RAW:
            body.raw[s.id] = np.zeros(grid.shape, bool)
            body.raw[s.id][sl] = occ
        cover = s.cover_mm / 1000  # a covering sheet counts as lying that much deeper than it does
        d = voxel.sdf(occ, H, smooth=0) - cover
        win = (d < GROW[s.layer] - cover) & (d < body.dist[sl]) & inside[sl]
        body.label[sl][win] = number
        body.dist[sl][win] = d[win]

    generated = {s.generate: s for s in structures if s.generate}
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
    core = ndimage.binary_opening(occ, voxel.ball(need / 2))
    thin = occ & ~ndimage.binary_dilation(core, iterations=2)
    return occ | grow_inward(thin, depth, (need - 1) * H)


def extract(body, s):
    """Closed surface of one soft-tissue structure (right side, or the whole midline structure)."""
    if s.id in body.solid:
        grid, mask = body.solid[s.id]
        region = np.zeros(body.label.shape, bool)
        region[grid.slices_in(body.grid)] = mask
    else:
        region = body.label == body.index[s.id]
    if not region.any():
        raise RuntimeError(f"{s.id} owns no voxels")
    lo, hi = _bbox(region)
    pad = 6
    lo = np.maximum(lo - pad, 0)
    hi = np.minimum(hi + pad, region.shape)
    if not s.paired:
        hi[0] = region.shape[0]  # run up to the midline so the mirror image joins seamlessly
    block = tuple(slice(a, b) for a, b in zip(lo, hi))
    occ = _thicken(region[block], body.depth[block], MIN_VOXELS + 2 * (max(s.smooth, SMOOTH) - SMOOTH))
    g = voxel.Grid(tuple(int(v) for v in np.add(body.grid.lo, lo)), occ.shape, H)
    if s.paired:
        if hi[0] == region.shape[0]:
            occ[-1] = False  # keep a one-voxel gap to the mirrored twin
        occ = np.pad(occ, pad, constant_values=False)
        g = voxel.Grid(tuple(v - pad for v in g.lo), occ.shape, H)
    else:
        occ = np.concatenate([occ, occ[::-1]], axis=0)
        occ = np.pad(occ, ((0, 0), (pad, pad), (pad, pad)), constant_values=False)
        g = voxel.Grid((g.lo[0], g.lo[1] - pad, g.lo[2] - pad), occ.shape, H)
    # stronger smoothing thins a sheet, so it is meshed a little further out
    extra = max(s.smooth - SMOOTH, 0) * H * 0.35
    V, F = voxel.mesh(voxel.sdf(occ, H, max(s.smooth, SMOOTH)), g, level=SURFACE_OFFSET + extra)
    V, F = meshops.drop_debris(V, F, min_area_fraction=0.02)
    target = max(MIN_TRIS[s.layer], int(meshops.area(V, F) / TRI_AREA[s.layer]))
    return blender_ops.decimate(V, F, target)


def bone_mesh(s, part):
    V, F = part_mesh(part)
    if not s.paired:
        V, F = meshops.symmetrize_x(V, F)
    target = max(MIN_TRIS["bones"], int(meshops.area(V, F) / TRI_AREA["bones"]))
    return blender_ops.decimate(V, F, target)


def run(log=print):
    """Build all meshes. Returns {structure id: [(part key, V, F)]} for the right side / midline."""
    structures = catalog.load()
    body = build_body(structures, log)
    out = {}
    for s in structures:
        if s.layer == "bones":
            out[s.id] = [(p.key or s.id, *bone_mesh(s, p)) for p in s.parts]
        elif s.id not in body.index:
            log(f"{s.id:32s} SKIPPED (no voxels)")
            continue
        else:
            out[s.id] = [(s.id, *extract(body, s))]
        tris = sum(len(F) for _, _, F in out[s.id])
        log(f"{s.id:32s} {len(out[s.id]):2d} part(s) {tris:6d} tris")
    save(body, out)
    return body, out


def save(body, meshes):
    BUILD.mkdir(exist_ok=True)
    arrays = {}
    for sid, parts in meshes.items():
        for key, V, F in parts:
            arrays[f"{sid}|{key}|V"] = V
            arrays[f"{sid}|{key}|F"] = F
    np.savez(BUILD / "meshes.npz", **arrays)
    np.savez_compressed(
        BUILD / "body.npz",
        label=body.label,
        inside=body.inside,
        part=body.part,
        parts=np.array(["|".join(p) for p in body.parts]),
        lo=np.array(body.grid.lo),
        h=H,
        ids=np.array(sorted(body.index, key=body.index.get)),
    )


def load_body():
    """The saved lattice: (grid, label, inside, bone part ids, [(structure, part key)], [structure ids])."""
    data = np.load(BUILD / "body.npz")
    grid = voxel.Grid(tuple(int(v) for v in data["lo"]), data["label"].shape, float(data["h"]))
    parts = [tuple(p.split("|")) for p in data["parts"]]
    return grid, data["label"], data["inside"], data["part"], parts, list(data["ids"])


def load_meshes():
    data = np.load(BUILD / "meshes.npz")
    out = {}
    for name in data.files:
        sid, key, kind = name.split("|")
        if kind == "V":
            out.setdefault(sid, []).append((key, data[name], data[f"{sid}|{key}|F"]))
    return out

"""The cover of the full model: the skin over it and the subcutaneous fat beneath, two layers of their own (ADR 44).

BodyParts3D has the skin of its man (FJ2810), a closed shell about 2 mm thick, which the geometry stage fills to know
the inside of the body. The skin is the boundary of that inside on the lattice, the groin opened round the pubic
symphysis, so that it has no genitals, and parted where a limb only touches the trunk or the other leg. It is meshed as
the lighter model's surface is (lite.surface); head, hands and feet are put in from a lattice twice as fine (graft.py,
detail.py). Its weights follow the structures beneath it and blend along the surface across each joint. Its faces are
cut along the borders of eyes, lips, brows and nails, which have cells of their own.

The targets for the skin and fat come from measurements at some eighty points (rig/subcutis.yaml). The outline rounds
out where the layers need more space, on head, hands and feet only as far as the skin itself needs. In tight folds the
fat thins to what fits over the underlying structures. It is a closed shell for each of its depots (subcutis.depots),
cut along smooth borders between segments; eyes, lips, ears, nails and the tip of the nose have none beneath.

They take no part in the motion: placing the figure, its holds, balance, the carried motion and the checks of the four
layers do not see them.
`uv run python -m pipeline.cover` builds them and writes renders into build/renders/cover/.
"""

import dataclasses
import pickle
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, diags, identity, vstack
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from . import (
    breast,
    catalog,
    detail,
    drape,
    form,
    generate,
    graft,
    kept,
    lattice,
    lite,
    meshops,
    model,
    parallel,
    plain,
    shade,
    skin,
    subcutis,
    unfold,
    voxel,
)
from .paths import BODY, BUILD, build_of

THICKEST = max(subcutis.load()["skin"].values()) / 1000  # metres of the thickest skin (the back's)
CLEAR = THICKEST + 0.001  # initial padding over the drawn meshes, except in the hand and the axillary fold
TERRACES = 2.6  # Gaussian sigma in voxels of the distance to the skin of a carried body
WAVES = 0.018  # metres over which the skin of a carried body is evened out
# shares of her stature between which her waist lies and over which it begins and ends, and the metres over which the
# skin is evened out there up and down the body
WAIST, WAIST_EVEN = (0.55, 0.70, 0.04), 0.04
CUFF = 0.06  # metres before the finer skin of head, hands and feet over which that padding thins
GROIN_OPEN = 0.025  # radius of the ball that the groin is opened with: what is thinner there goes
GROIN_BELOW, GROIN_ABOVE = 0.15, 0.02  # metres below and above the pubic symphysis where it is opened
GROIN_BACK, GROIN_WIDE = 0.05, 0.06  # metres behind the symphysis and to either side of the midline
SKIN_JOINED = {"upper_arm": 0.14, "thigh": 0.16}  # the upper arm gets its own cut below
# the slit under the arm: metres to the nearer structure that it needs on each side, how far below where it has less it
# ends, how fast it rises from there to the front (metres per metre), the highest it goes, down the way from shoulder to
# elbow (106 mm under the acromion: men's armpits lie at 0.762 of their stature, ANSUR), and how round its edges are
FOLD_ROOM, FOLD_UNDER, FOLD_RISE, FOLD_END, FOLD_ROUND = 0.0035, 0.010, 0.7, 0.28, 0.004
FOLD_SKIN = 0.0028  # metres left beside it to the structures of either side, for thin skin, a trace of fat and a margin
FOLD_EVEN = 0.006  # metres over which its course and its width are evened out
# where it comes out of the body the source's skin ran straight across the furrow between arm and trunk: more than the
# first many metres of it over the structures of either side are cut away with the slit, up to the second many a side,
# the third many below its end; from there up it narrows, so that the furrow ends in a crease
FOLD_FILLED, FOLD_OPEN, FOLD_NARROWS = 0.0075, 0.012, 0.07
# metres from its end within which the skin is thinned apart from the body's: a raised arm unfolds it, and the two sides
# of the slit lie close together
FOLD_WIDE = 0.07
FOLD_TIGHT = 0.008  # metres: where the fold leaves less to the nearer structure, the skin of its sides may be thinner
# the skin after decimation: the body, the head without lids and lips, both hands, both feet without the toes, what lies
# round the lids and the lips, all toes, what lies round the ends of the two folds
TRIANGLES = (25_000, 10_500, 6_500, 4_500, 3_300, 5_700, 7_000)
BENEATH = 16  # the skin's weights: the mean of those of the full model's vertices this many nearest to each of its own
UNDER = 0.003  # metres under the skin where a vertex's or face's segment is read on the lattice
MARGIN = 0.0008  # room for the surfaces between vertices, where a triangle can cut across a bulge
FINE_EDGE = 0.0015  # metres: longer edges are halved along the borders of the lips, twice that of brows and nails
COARSE = 0.006  # metres: longer edges are halved where she rises into breasts
FINE_MARGIN, FINE_BLEND = 0.0004, 0.004  # the same on the smaller triangles of head, hands and feet; metres over which
#                                          thicknesses and lifts blend there
FACE_CLEAR = 0.0003  # leave room for both surfaces to round to the compressed GLB's position grid
MIN_FAT = 0.00035  # keep the two faces distinct even where the fat is compressed
UNCROSS = 40  # rounds of thinning layers that cross
THIN_BODY = 0.0012  # and the skin of the body where two folds of it lie close together
SLIM = 0.05  # metres from the end of the armpit's fold within which the skin of the body gives way as well
THIN_SKIN = 0.0006  # what the skin of head, hands, feet and armpit keeps where there is little room over a muscle
FAIR = {"eyebrows": 20, "lips": 8}  # rounds of evening out a border's points along it, 6 for the others
EVEN = {"eyebrows": 0.0025, "lips": 0.0012}  # metres over which they are evened out before, with their single hairs
RISE = 0.002  # metres by which the finer skin rises at most over a muscle that its fat's faces would cut
FEATHER = 0.5  # the fat's thickness over the distance from its edge
BARE_ROUND = 0.012  # metres round eyes, lips and nose where the fat ends rather than that the skin rises over it
FAR_SHADE = 0.06  # metres over which what stands over the skin still shades it
OWN = 0.93  # share of its depth that a point of a layer keeps from the nearest place of the skin
LIGHT = 0.4  # how bright the darkest place of skin and fat is, of the palette's range
SOFT_SHADE = 1.2  # edge lengths over which the skin's shading is softened
PIECE = 40  # faces: a piece of a depot smaller than this goes to the depot round it
BORDER = 0.015  # metres of the skin over which the depots' shares are evened out: how round their borders run


def build(log=print, body=BODY):
    """The cover of a body as build/ holds it: a model.Model with the layers `fat` and `skin` and their structures,
    made anew when something its making used has changed (kept.apart)."""
    folder = build_of(body)
    stored = folder / "cover.pkl"
    kept.apart("cover", "cover._store", [stored, folder / "head.pkl"], log, body)
    return pickle.loads(stored.read_bytes())


def head(log=print, body=BODY):
    """The head without a face of a body (plain.py), made and kept with the cover."""
    build(log, body)
    return pickle.loads((build_of(body) / "head.pkl").read_bytes())


def _store():
    for name, made in zip(("cover.pkl", "head.pkl"), _assemble(print)):
        (BUILD / name).write_bytes(pickle.dumps(made, protocol=pickle.HIGHEST_PROTOCOL))


# ------------------------------------------------------------------------------------------------- the skin's solid


def _lattice(body):
    """The saved lattice as lattice.Body, which the generators' helpers read."""
    out = lattice.Body(body.grid, body.label, None, body.inside, None)
    out.part, out.parts = body.part, body.parts
    return out


def _distance(occ, h, reach):
    """Distance in metres to the structures as drawn, the left half mirrored in; past `reach` metres only that it is
    more."""
    whole = np.concatenate([occ, occ[::-1][: lite.PAD]], axis=0)
    return voxel.distance(whole, reach / h + 1)[: len(occ)].astype(np.float32) * h


def _groin(body, lat, occ, log):
    """Open `occ` round the pubic symphysis with a ball of radius GROIN_OPEN: what hangs off the groin goes, and the
    thighs part where only that joined them."""
    h, nx = body.grid.h, occ.shape[0]
    symphysis = lat.bone("hip_bone")[-int(round(0.01 / h)) :]  # within a centimetre of the midline
    ys, zs = body.grid.centers(1), body.grid.centers(2)
    j, k = np.flatnonzero(symphysis.any(axis=(0, 2))), np.flatnonzero(symphysis.any(axis=(0, 1)))
    lo = np.array([nx - int(round(GROIN_WIDE / h)), np.searchsorted(ys, ys[j[0]] - GROIN_BELOW),
                   np.searchsorted(zs, zs[k[0]] - GROIN_BACK)])  # fmt: skip
    hi = np.array([nx, np.searchsorted(ys, ys[j[-1]] + GROIN_ABOVE), occ.shape[2]])
    r = GROIN_OPEN / h
    wide_lo, wide_hi = np.maximum(lo - int(np.ceil(r)) - 2, 0), np.minimum(hi + int(np.ceil(r)) + 2, occ.shape)
    wide = tuple(slice(a, b) for a, b in zip(wide_lo, wide_hi))
    region = occ[wide]
    region = np.concatenate([region, region[::-1]], axis=0)  # the block ends at the midline: the left side mirrored
    fits = voxel.distance(~region, r + 1) > r  # where the ball fits
    opened = (voxel.distance(fits, r + 1) <= r)[: occ[wide].shape[0]]
    inner = tuple(slice(a - w, b - w) for a, b, w in zip(lo, hi, wide_lo))
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    taken = occ[box] & ~opened[inner]
    occ[box] &= opened[inner]
    log(f"groin: {taken.sum() * h**3 * 1e6:.0f} cm3 taken off (half body)")
    return occ


def _drawn(body, m):
    """The structures' voxels and those the meshes of a model pass through (right half): what the skin covers, as it
    is drawn. (Not the meshes' insides by winding number: a mesh not quite closed would stripe the lattice.)"""
    V = np.concatenate([layer.V for layer in m.layers.values()]).astype(np.float64)
    offsets = np.cumsum([0] + [len(layer.V) for layer in m.layers.values()][:-1])
    F = np.concatenate([layer.F.astype(np.int64) + off for layer, off in zip(m.layers.values(), offsets)])
    return voxel.surface(V, F, body.grid) | (body.label > 0)


def drawn_parts(body, m):
    """{part of detail.PARTS: [(V, F, metres the skin stays off them)]} of the structures the finer skin covers."""
    by_cell = {inst.cell: inst.structure for inst in m.instances}
    clear = detail.spec()["clear"]
    parts = list(detail.cuts().items())  # of the trunk, the arm and the leg, as `structure_limb` counts them
    out = {part: [] for part in detail.PARTS}
    for layer in m.layers.values():
        F, points = layer.F.astype(np.int64), layer.V.astype(np.float64)
        cells = layer.cell[F[:, 0]]
        for cell in np.unique(cells):
            s = by_cell.get(int(cell))
            if s is None or s.generate == "eye":  # a patch lies in its structure; the eyes shape the skin themselves
                continue
            part, (y, above, _) = parts[m.structure_limb[body.number[s.id]]]
            distance = clear[part].get(s.id, clear[part]["rest"])
            if distance is None:
                continue
            own = F[cells == cell]
            heights = points[own, 1]
            if heights.max() > y - 0.03 if above else heights.min() < y + 0.03:
                out[part].append((*meshops.compact(points, own), distance / 1000))
    return out


def _axilla(body, occ, skeleton, structure_limb, log=print):
    """The slit that parts the hanging arm from the trunk up to the fold of the armpit, midway between the structures of
    the two and as wide as they leave room for the skin of both. It ends where latissimus dorsi and the long head of
    triceps touch; ahead of that it rises to the lower border of pectoralis major. Returns (the block of the lattice
    round it, metres into the slit at its cells, points along its upper end), for lite.surface to cut: cut out of the
    lattice it had steps that showed as wrinkles once a raised arm opened it. Evens out in place what the arm's contact
    left on the skin of the source. Also points all over the slit where it is tight (FOLD_TIGHT)."""
    shoulder, elbow = (skeleton.positions[skeleton.index(name)] for name in ("upper_arm_r", "forearm_r"))
    g = body.grid
    x, y, z = (g.centers(a) for a in range(3))
    across = slice(*np.searchsorted(x, shoulder[0] + np.array([-0.07, 0.09])))
    along = slice(*np.searchsorted(y, [elbow[1] - 0.035, shoulder[1] - 0.04]))
    block = (across, along, slice(0, len(z)))
    labels = body.label[block]
    arm = structure_limb[labels] == 1
    to_arm = voxel.distance(arm) * g.h
    to_trunk = voxel.distance((labels != 0) & ~arm) * g.h
    aside = voxel.smoothed((to_arm - to_trunk) / 2, FOLD_EVEN / g.h, "nearest")
    away = np.abs(aside)
    below = (shoulder[1] - y[along]) / (shoulder[1] - elbow[1])
    raw = occ[block]
    soft = voxel.smoothed(raw.astype(np.float32), 0.004 / g.h, "nearest")
    w = np.clip((0.02 - away) / 0.01, 0, 1) * np.clip((below[None, :, None] - 0.20) * 12, 0, 1)
    occ[block] = (1 - w) * raw + w * soft > 0.42
    # the room from midway to the nearer of the two, by height and depth
    midway = away < 0.0008
    room = np.where(midway, np.minimum(to_arm, to_trunk), 0).max(axis=0)
    touch = midway.any(axis=0) & (room < FOLD_ROOM) & (below[:, None] < 0.75)
    touch = ndimage.binary_opening(touch, np.ones((3, 3)))  # a single spot is no fold
    heights = np.append(y[along], np.inf)
    end = heights[np.where(touch.any(axis=0), touch.argmax(axis=0), len(heights) - 1)] - FOLD_UNDER
    end = np.minimum(end, shoulder[1] - FOLD_END * (shoulder[1] - elbow[1]))
    end = (end[:, None] + FOLD_RISE * np.maximum(z[None] - z[:, None], 0)).min(axis=0)
    end = ndimage.gaussian_filter1d(end, 0.004 / g.h, mode="nearest")
    deeper = np.clip((end[None] - y[along][:, None]) / FOLD_NARROWS, 0, 1)
    half = np.clip(room - FOLD_SKIN, 0.0013, 0.0025) + np.clip(room - FOLD_FILLED, 0, FOLD_OPEN) * deeper**1.5
    half = ndimage.gaussian_filter(half, FOLD_EVEN / g.h)
    slit = -lite.either(away - half, y[along][None, :, None] - end, FOLD_ROUND)
    deep = np.flatnonzero(room[np.searchsorted(-below, -0.6)] < 0.012)
    row = np.clip(np.searchsorted(y[along], end) - 1, 0, len(below) - 1)
    apex = np.column_stack([x[across][away[:, row, np.arange(len(z))].argmin(axis=0)], end, z])[deep]
    row, col = np.argwhere(midway.any(axis=0) & (room < FOLD_TIGHT) & (y[along][:, None] < end))[::8].T
    narrow = np.column_stack([x[across][away[:, row, col].argmin(axis=0)], y[along][row], z[col]])
    log(f"armpit: its fold ends {(shoulder[1] - apex[:, 1].max()) * 1000:.0f} mm under the shoulder's centre in front, "
        f"{(shoulder[1] - apex[:, 1].min()) * 1000:.0f} behind")  # fmt: skip
    return block, slit.astype(np.float32), apex, narrow


def _parted(body, solid, skeleton, structure_limb, log):
    """The gaps to carve, on the coarse lattice, where the limbs of `solid` (coarse) only touch the trunk or the other
    leg away from their joints; the legs part at the midline."""
    limb, limbs = lite.limbs_of(body, skeleton, structure_limb, SKIN_JOINED)
    solid = solid.copy()
    carve = np.zeros_like(solid)
    for k, (name, joined) in enumerate(limbs, start=1):
        gap = solid & (limb == k) & voxel.grown(solid & (limb != k)) & ~joined
        carve |= gap
        solid &= ~gap
        log(f"limb {name}: {gap.sum()} voxels carved")
    legs = list(skeleton.config["limbs"]).index(lite.LIMB["foot"]) + 1
    carve[-1] |= solid[-1] & (limb[-1] == legs)  # each meets only its mirror image there
    return carve


def skin_solid(body, m, skeleton, structure_limb, regions, log=print):
    """The skin's solid on the lattice (right half), over the full model `m`, and the fold under its arm (_axilla)."""
    h = body.grid.h
    lat = _lattice(body)
    occ = body.inside.copy()
    coarse = 2 * lite._filled(occ) >= lite.COARSE**3
    carve = lite._up(_parted(body, coarse, skeleton, structure_limb, log), occ.shape)
    # Above the elbow only the axillary fold parts. A boundary between deltoid and back is continuous skin.
    carve[:, body.grid.centers(1) >= skeleton.positions[skeleton.index("forearm_r"), 1]] = False
    occ &= ~carve
    del carve, coarse
    occ = _groin(body, lat, occ, log)
    distance = _distance(_drawn(body, m), h, CLEAR)
    padding = distance <= CLEAR
    x, y, z = (body.grid.centers(a) for a in range(3))
    for part, (cut, above, centre) in detail.cuts().items():  # towards the finer skin only as much as that keeps off
        own = detail.spec()["clear"][part]["rest"] / 1000
        rows = np.flatnonzero(np.abs(y - cut) < CUFF)
        clear = own + np.clip((cut - y[rows] if above else y[rows] - cut) / CUFF, 0, 1) * (CLEAR - own)
        round_ = np.hypot(x[:, None] - centre[0], z[None] - centre[2]) < graft.REACH[part]
        padding[:, rows] &= (distance[:, rows] <= clear[None, :, None]) | ~round_[:, None]
    for kind, block, away in regions:
        if kind == "hand":  # the back's padding would join neighbouring fingers
            padding[block] &= (distance[block] <= 0.00225) | (away > 0.015)
    occ |= padding
    fold = _axilla(body, occ, skeleton, structure_limb, log)
    del distance, padding
    occ = lite._largest(lite._fill_holes(occ))
    log(f"skin: {occ.sum() * h**3 * 1e3:.1f} litres within it (half body)")
    return occ, fold


# ------------------------------------------------------------------------------------------------- the skin's mesh


def _symmetric(V, F):
    """(mirror map, vertex normals alike on both sides, on the midline in its plane) of a mesh its own mirror image."""
    mirror = lite.mirror_map(V)
    N = meshops.vertex_normals(V, F)
    left = np.flatnonzero(V[:, 0] > 0)
    N[left] = N[mirror[left]] * [-1.0, 1.0, 1.0]
    N[mirror == np.arange(len(V)), 0] = 0.0
    return mirror, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def _neighbour_mean(V, F):
    """Average over the edges of a closed surface, giving more weight to closer neighbours."""
    i, j = _edges(F)[0].T
    inverse = 1 / np.maximum(np.linalg.norm(V[i] - V[j], axis=1), 1e-6)
    graph = coo_matrix((inverse, (i, j)), shape=(len(V), len(V))).tocsr()
    return diags(1 / graph.sum(axis=1).A1) @ graph


def _diffuse(V, F, values, width, upright=False):
    """Blend vertex values along the surface, even where an arm lies against the trunk. One implicit step of
    heat diffusion, with diffusion length `width` in metres. In two dimensions the mean squared travel of a
    random walk in one step is the mean squared edge length. `upright`: only up and down the body.
    """
    i, j = _edges(F)[0].T
    distance2 = np.sum((V[i] - V[j]) ** 2, axis=1)
    rates = (width**2 / np.bincount(i))[i] / np.maximum(distance2, 1e-12)
    if upright:
        rates *= 2 * (V[i, 1] - V[j, 1]) ** 2 / np.maximum(distance2, 1e-12)
    graph = coo_matrix((rates, (i, j)), shape=(len(V), len(V))).tocsc()
    return spsolve(diags(1 + graph.sum(axis=1).A1, format="csc") - graph, values)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _clear_faces(V, n, dermis, thick, thinnest, fine, still, F, covered, mirror, beneath, mean):
    """A triangle can cut across a muscle even if all three vertices clear it. For each crossing, shift its
    corners by the height of the protruding tissue above the triangle's plane. Take small steps as the plane
    itself turns. Compress the fat first, then the skin down to its `thinnest`, then move both layers together where
    they are already very thin, but not the vertices `still`. Returns (the skin, the vertices of faces that still
    cross)."""
    faces, was = F[covered[F].any(axis=1)], V
    i, j = _edges(F)[0].T
    # near the features the finer skin gives way less and less
    most = np.where(fine, RISE * np.clip(cKDTree(V[still]).query(V)[0] / 0.012, 0, 1), np.inf)
    moved = np.zeros(len(V))
    for _ in range(9):
        inner = V - n * (dermis + thick + FACE_CLEAR)[:, None]
        pairs = np.asarray(meshops.triangle_tree(inner, faces).overlap(beneath.tree), dtype=np.int64).reshape(-1, 2)
        over, under = faces[pairs[:, 0]], beneath.faces[pairs[:, 1]]
        if not len(pairs):
            break
        a, b, c = inner[over].transpose(1, 0, 2)
        normal = _unit(np.cross(b - a, c - a))
        height = np.einsum("ijk,ik->ij", beneath.points[under] - a[:, None], normal).max(axis=1)
        shift = np.zeros(len(V))
        np.maximum.at(shift, over, (height + 0.0002)[:, None])
        shift = np.minimum(np.maximum(shift, shift[mirror]), 0.0012)
        for layer, least in ((thick, MIN_FAT), (dermis, np.minimum(thinnest, dermis))):
            taken = np.minimum(shift, layer - least)
            layer -= taken
            shift -= taken
        for _ in range(4):  # a rise of the finer skin runs out over a centimetre or two
            round_ = np.zeros(len(V))
            np.maximum.at(round_, i, shift[j])
            shift = np.where(fine, np.maximum(shift, 0.7 * round_), shift)
        moved = moved + np.where(fine, (shift + mean @ shift) / 2, shift)
        moved = np.minimum(np.maximum(moved, moved[mirror]), most)
        V = was + n * moved[:, None]
    stuck = np.zeros(len(V), bool)
    stuck[over] = True
    if (~(still | fine)[over]).all(axis=1).any():
        raise RuntimeError("Insufficient clearance beneath the fat after fitting")
    for _ in range(UNCROSS):  # and where the skin has now grown into itself it goes back
        crossing = meshops.crossing(V, F)
        if not len(crossing):
            break
        stuck[crossing] = stuck[mirror[crossing]] = True
        V = np.where(stuck[:, None], was, V)
    return (V + V[mirror] * [-1, 1, 1]) / 2, stuck | stuck[mirror]


def _wanted(V, F, segment, fine, skeleton):
    """(skin, fat): the thickness of the two layers under every vertex as measured, blended between segments."""
    area = np.bincount(F.ravel(), weights=np.repeat(meshops.face_areas(V, F) / 3, 3))
    targets = np.column_stack(subcutis.targets(V, area, segment, skeleton))
    return _diffuse(V, F, targets, np.where(fine, FINE_BLEND, subcutis.load()["blend"]) / np.sqrt(2)).T


class _Beneath:
    """What the cover lies on: all drawn meshes of the full model."""

    def __init__(self, m):
        from . import rays

        self.points, _, _, self.faces = rays.joined(m)
        self.tree = meshops.triangle_tree(self.points, self.faces)

    def room(self, V):
        """Metres from points to the nearest triangle."""
        return np.array([self.tree.find_nearest(v)[3] for v in V])


def _keep_apart(V, F, n, dermis, thick, fine, covered, mirror):
    """Thin both layers, in place, where a finger or a toe is too slim for them, so that what is laid in from its sides
    and its tip does not meet: no point of a layer may lie nearer to any other place of the skin than to its own."""
    skin = meshops.triangle_tree(V, F)
    for k in np.flatnonzero(fine & covered & (V[:, 0] <= 0)):
        for least, layer, over in ((THIN_SKIN, dermis, 0.0), (MIN_FAT, thick, None)):
            above = dermis[k] if over is None else over
            for _ in range(16):
                depth = above + layer[k]
                near = skin.find_nearest(V[k] - n[k] * depth)[3]
                if near > OWN * depth or layer[k] <= least:
                    break
                layer[k] = max((near + depth) / 2 - above - 1e-5, least)
    left = V[:, 0] > 0
    for layer in (dermis, thick):
        layer[left] = layer[mirror[left]]
    faces = F[covered[F].all(axis=1)]
    a, b, c = V[faces].transpose(1, 0, 2)
    out = _unit(np.cross(b - a, c - a))
    for _ in range(40):  # and no face may turn over where the skin bends more sharply than a layer is thick
        turned = np.zeros(0, int)
        for layer, least, depth in ((dermis, THIN_SKIN, dermis), (thick, MIN_FAT, dermis + thick)):
            a, b, c = (V - n * depth[:, None])[faces].transpose(1, 0, 2)
            bent = np.unique(faces[np.einsum("ij,ij->i", _unit(np.cross(b - a, c - a)), out) < 0.35])
            bent = bent[fine[bent] & (layer[bent] > least)]
            layer[bent] = np.maximum(layer[bent] * 0.85, least)
            turned = np.r_[turned, bent]
        if not len(turned):
            break


def _raised(V, F, N, lift, mean, mirror):
    """The skin raised by `lift` along its smoothed normals, nowhere by more than a fifth of the way to the skin across
    a gap, and not so far that two toes grow into each other."""
    surface = meshops.triangle_tree(V, F)
    directions = _unit(N + mean @ N)
    for k in np.flatnonzero(lift > 0):
        n = directions[k]
        gap = surface.ray_cast(V[k] + 1e-5 * n, n, 5 * lift[k])[3]
        if gap is not None:
            lift[k] = min(lift[k], 0.20 * gap)
    lift = np.minimum(lift, mean @ lift)
    lift = np.minimum(lift, lift[mirror])
    for _ in range(UNCROSS):
        raised = V + directions * lift[:, None]
        raised = (raised + raised[mirror] * [-1, 1, 1]) / 2
        crossing = meshops.crossing(raised, F)
        if not len(crossing):
            return raised
        lift[crossing] = np.where(lift[crossing] > 1e-4, 0.4 * lift[crossing], 0)
        lift = np.minimum(lift, lift[mirror])
    raise RuntimeError(f"The skin crosses itself at {(raised[crossing[:5]] * 1000).round(1).tolist()} mm")


def _fit(V, F, wanted, covered, fine, still, slim, beneath):
    """Fit the two layers over the actual triangles of the model, before cutting the depots. `slim`: 0 to 1, how far the
    skin of the body may give way to what is beneath, as it does at the end of the armpit's fold, where the source's
    muscles leave little between them. Returns the skin, the way in from every vertex, the thickness there of the skin
    and of the fat under it, and where there is no room for it."""
    mean = _neighbour_mean(V, F)
    mirror, N = _symmetric(V, F)
    dermis, fat = wanted
    thinnest = np.where(fine, THIN_SKIN, dermis - slim * np.maximum(dermis - THIN_SKIN, 0))
    gives = fine | (slim > 0)
    if not covered.all():  # it runs out thin towards its edges
        fat = np.minimum(fat, MIN_FAT + FEATHER * cKDTree(V[~covered]).query(V)[0])
    margin = np.where(fine, FINE_MARGIN, MARGIN - slim * (MARGIN - FINE_MARGIN))

    # Share a local shortage across the neighbouring skin. Two facing surfaces can each take less than half
    # the gap, so growing the fat cannot seal a fold or weld the thighs together. The form of head, hands and feet is
    # the source's own: there the skin rises only as far as the thinnest layers need, until they have it.
    # So does that of a body with an outline of its own, which was made to hold its fat.
    asked = MIN_FAT if form.spec() else np.maximum(fat - slim * (fat - MIN_FAT), MIN_FAT)
    least = thinnest + np.where(fine, MIN_FAT, asked) + margin
    room = beneath.room(V)
    for turn in range(5):
        shortage = np.maximum(0, least - np.minimum(room, room[mirror]))
        shortage[~covered] = 0
        if turn:
            shortage[~fine] = 0
        if shortage.max() < 5e-5:
            break
        V = _raised(V, F, N, _diffuse(V, F, shortage, np.where(fine, 0.008, 0.02)), mean, mirror)
        room = beneath.room(V)
    room = np.minimum(room, room[mirror])
    thinned = np.clip(room - MIN_FAT - margin, thinnest, dermis)
    dermis = np.where(gives, np.minimum(thinned, _diffuse(V, F, thinned, FINE_BLEND)), dermis)
    thick = np.clip(room - dermis - margin, MIN_FAT, np.maximum(fat, MIN_FAT))
    _, N = _symmetric(V, F)
    # Smooth the inset directions over sharp changes of curvature so the inner surface does not turn over.
    n = N
    for _ in range(3):
        n = _unit(n + mean @ n)
    _keep_apart(V, F, n, dermis, thick, fine, covered, mirror)
    V, stuck = _clear_faces(V, n, dermis, thick, thinnest, fine, still, F, covered, mirror, beneath, mean)
    return V, n, dermis, thick, stuck


def _beneath(V, F, N, mirror, m, extremity):
    """Sample weights inside the skin so the other side of a fold has little influence. Blend along the surface
    over a wider band at the shoulder where the arm has to unfold from the flank, a narrow one on the fingers.
    """
    skeleton = m.skeleton
    layers = list(m.layers.values())
    P = np.concatenate([la.V for la in layers]).astype(np.float64)
    J = np.concatenate([la.joints for la in layers]).astype(np.int64)
    Wt = np.concatenate([la.weights for la in layers]).astype(np.float64)
    right = np.flatnonzero(V[:, 0] <= 0)
    sample = V - N * np.where(extremity, 0.002, 0.007)[:, None]
    distance, nearest = cKDTree(P).query(sample[right], k=BENEATH, workers=parallel.cores())
    share = 1 / np.maximum(distance, 1e-4) ** 2
    share /= share.sum(axis=1, keepdims=True)
    W = np.zeros((len(V), len(skeleton.names)))
    np.add.at(W, (np.repeat(right, BENEATH * 4), J[nearest].ravel()), (share[:, :, None] * Wt[nearest]).ravel())
    left = np.flatnonzero(V[:, 0] > 0)
    W[left] = W[mirror[left]][:, skeleton.mirror]
    midline = np.flatnonzero(mirror == np.arange(len(V)))
    W[midline] = (W[midline] + W[midline][:, skeleton.mirror]) / 2
    shoulder = skeleton.positions[skeleton.index("upper_arm_r")]
    both = np.column_stack((-np.abs(V[:, 0]), V[:, 1:]))
    near = np.clip((0.3 - np.linalg.norm(both - shoulder, axis=1)) / 0.1, 0, 1)
    width = np.where(extremity, 0.005, 0.014) * (1 - near) + 0.032 * near
    for _ in range(2):
        W = _diffuse(V, F, W, width / np.sqrt(2))
    return W


def _influences(V, W, skeleton):
    """Keep the same four influences on mirrored points even when several joints have equal weights."""
    mirror = lite.mirror_map(V)
    midline = mirror == np.arange(len(V))
    W[midline] = lite._drop_in_pairs(W[midline], skeleton)
    joints, weights = skin.top_influences(W, skeleton.parents)
    left = (V[:, 0] > 0) & ~midline
    weights[left] = weights[mirror[left]]
    joints[left] = np.where(weights[left] > 0, skeleton.mirror[joints[mirror[left]]], 0)
    return joints, weights


def _under(body, points, normals, segments, default=0):
    """The segments (subcutis.segments) UNDER metres beneath points of either side along their normals."""
    p, shape = points - normals * UNDER, body.label.shape
    p[:, 0] = -np.abs(p[:, 0])
    idx = np.round(body.grid.index(p)).astype(int)
    idx[:, 0] = np.minimum(idx[:, 0], shape[0] - 1)  # the midline: the last column, not beyond it
    ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
    out = np.full(len(points), default, np.int8)
    out[ok] = segments(idx[ok])
    return out


# ------------------------------------------------------------------------------------------------- the fat


def _edges(F):
    """(directed edges (3n, 2) in the faces' order, the face of each)."""
    return np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2), np.repeat(np.arange(len(F)), 3)


def _neighbours(F, n):
    """The three faces across the edges of every face of a closed mesh with `n` vertices: (faces, 3)."""
    E, face = _edges(F)
    key = E[:, 0] * n + E[:, 1]
    order = np.argsort(key)
    across = order[np.searchsorted(key[order], E[:, 1] * n + E[:, 0])]
    return face[across].reshape(-1, 3)


def _face_mirror(F, mirror, n):
    """Index of every face's mirror image."""
    key = lambda faces: (lambda s: (s[:, 0] * n + s[:, 1]) * n + s[:, 2])(np.sort(faces, axis=1))  # noqa: E731
    own = key(F)
    order = np.argsort(own)
    return order[np.searchsorted(own[order], key(mirror[F]))]


def _depot_faces(body, V, F, mirror, seg, tight, bare):
    """The depot (index into subcutis.depots(), -1 none) of every face of the skin's mesh by the segment beneath it,
    with stray faces and pieces smaller than PIECE given to the depot round them, alike on both sides. No fat lies under
    the vertices `bare` nor, where that is more than a small piece, under the `tight` ones, which leave it no room."""
    of_segment = np.full(len(subcutis.SEGMENTS), -1)
    for k, (_, segs) in enumerate(subcutis.depots()):
        of_segment[segs] = k
    centre = V[F].mean(axis=1)
    normal = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    depot = of_segment[_under(body, centre, normal, seg)]
    depot[tight[F].any(axis=1)] = -1
    near = _neighbours(F, len(V))
    for _ in range(3):  # a face whose neighbours agree on another depot takes theirs
        a, b, c = depot[near].T
        depot = np.where(a == b, a, np.where(b == c, b, np.where(a == c, a, depot)))
    for _ in range(4):  # pieces too small to stand alone
        changed = False
        for k in np.unique(depot):
            mine = depot == k
            rows = np.repeat(np.flatnonzero(mine), 3)
            cols = near[mine].ravel()
            inside = depot[cols] == k
            graph = coo_matrix((np.ones(inside.sum()), (rows[inside], cols[inside])), shape=(len(F), len(F)))
            _, piece = connected_components(graph, directed=False)
            sizes = np.bincount(piece[mine], minlength=piece.max() + 1)
            for p in np.flatnonzero((sizes > 0) & (sizes < PIECE)):
                faces = np.flatnonzero(mine & (piece == p))
                around = depot[near[faces].ravel()]
                around = around[around != k]
                if len(around):
                    depot[faces] = np.bincount(around + 1).argmax() - 1
                    changed = True
        if not changed:
            break
    depot[bare[F].any(axis=1)] = -1
    twin = _face_mirror(F, mirror, len(V))
    left = V[F].mean(axis=1)[:, 0] > 0
    depot[left] = depot[twin[left]]
    return depot


def _cut_faces(V, F, share):
    """Faces cut where the largest shares of their corners are equal: (B, faces, the owner of each, the face it comes
    from). `share` (vertices by owners): a vertex belongs to the owner of its largest share, and a face whose corners
    belong to two or three is cut between them, so that a border runs across the faces and not along their edges; an
    owner so meets itself nowhere at a point. B (sparse, points by vertices) gives the cut's points from the vertices,
    the vertices first. Mirror images are cut alike, so that a further cut finds them alike too."""
    n = len(share)
    E = np.sort(_edges(F)[0], axis=1)
    E = E[meshops.unique_rows(E)[0]]
    owner = share.argmax(axis=1)
    cross = E[owner[E[:, 0]] != owner[E[:, 1]]]  # edges between two owners: cut where their shares are equal
    i, j = cross.T
    gap = lambda v: share[v, owner[i]] - share[v, owner[j]]  # noqa: E731
    t = np.clip(gap(i) / np.maximum(gap(i) - gap(j), 1e-12), 0.05, 0.95)
    key = i * n + j
    order = np.argsort(key)

    def point(a, b):
        """The cut's point on the edge (a, b)."""
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        return n + order[np.searchsorted(key[order], lo * n + hi)]

    m = n + len(cross)
    rows = np.r_[np.arange(n), np.arange(n, m), np.arange(n, m)]
    B = coo_matrix((np.r_[np.ones(n), 1 - t, t], (rows, np.r_[np.arange(n), i, j])), shape=(m, n)).tocsr()
    a, b, c = owner[F].T
    number = np.arange(len(F))
    one = (a == b) & (b == c)
    faces, labels, source = [F[one]], [a[one]], [number[one]]
    # two owners: the odd corner with its two points, and what is left of the face divided along the shorter diagonal
    two = ~one & ((a == b) | (b == c) | (a == c))
    rotated = np.where((a == b)[:, None], F[:, [2, 0, 1]], np.where((a == c)[:, None], F[:, [1, 2, 0]], F))[two]
    o, p, q = rotated.T
    op, oq = point(o, p), point(o, q)
    P = B @ V
    to_q, to_p = np.linalg.norm(P[op] - V[q], axis=1), np.linalg.norm(P[oq] - V[p], axis=1)
    right = V[o, 0] + V[p, 0] + V[q, 0] <= 0  # a mirror image runs the other way round: so does the choice in a tie
    first = np.where(np.abs(to_q - to_p) < 1e-9, right, to_q < to_p)[:, None]
    faces += [np.stack([o, op, oq], 1), np.where(first, np.stack([op, p, q], 1), np.stack([op, p, oq], 1)),
              np.where(first, np.stack([op, q, oq], 1), np.stack([p, q, oq], 1))]  # fmt: skip
    labels += [owner[o], owner[p], owner[p]]
    source += [number[two]] * 3
    # three owners: each corner's two halves of the triangle up to its middle
    three = ~one & ~two
    a3, b3, c3 = F[three].T
    ab, bc, ca = point(a3, b3), point(b3, c3), point(c3, a3)
    g = m + np.arange(len(a3))  # the middle of the three points
    for corner, first, second in ((a3, ab, ca), (b3, bc, ab), (c3, ca, bc)):
        faces += [np.stack([corner, first, g], 1), np.stack([corner, g, second], 1)]
        labels += [owner[corner], owner[corner]]
        source += [number[three]] * 2
    B = vstack([B, (B[ab] + B[bc] + B[ca]) / 3]).tocsr()
    return B, np.concatenate(faces), np.concatenate(labels), np.concatenate(source)


def _smooth_borders(V, F, depot, mirror, never=None):
    """The skin's faces cut along smooth borders between the depots: (B, faces, the depot of each face, -1 none), as
    `_cut_faces`. Each depot's share of the faces round a vertex is evened out over BORDER metres of the skin; no depot
    reaches the vertices `never`."""
    n = len(V)
    share = np.zeros((n, len(subcutis.depots()) + 1))
    np.add.at(share, (F.ravel(), np.repeat(depot + 1, 3)), 1.0)
    share = _diffuse(V, F, share / share.sum(axis=1, keepdims=True), BORDER)
    left = np.flatnonzero(V[:, 0] > 0)
    share[left] = share[mirror[left]]  # alike on both sides
    if never is not None:
        share[never] = np.eye(share.shape[1])[0]
    B, faces, labels, _ = _cut_faces(V, F, share)
    return B, faces, labels - 1


def _uncrossed(V, F, n, dermis, thick, fine, depot, stuck, mirror, log):
    """Thin both layers, in place, wherever the shells of the depots cross each other, themselves or the skin; under
    vertices where they do so at their thinnest there is no fat, as under those `stuck` before. Returns the skin cut
    between depots (`_smooth_borders`)."""
    count, least = len(V), np.where(fine, THIN_SKIN, THIN_BODY)

    def between():
        return _smooth_borders(V, F, np.where(stuck[F].any(axis=1), -1, depot), mirror, stuck)

    cut = between()
    for _ in range(UNCROSS):
        B, faces, owner = cut
        outer, inner = B @ (V - n * dermis[:, None]), B @ (V - n * (dermis + thick)[:, None])
        points, shells, source = [V], [F], [np.arange(count)]
        for k in np.unique(owner[owner >= 0]):
            used, walls = meshops.shell_faces(faces[owner == k])
            shells.append(walls + sum(map(len, points)))
            points.append(np.concatenate([outer[used], inner[used]]))
            source.append(np.r_[used, used])
        points, shells, source = np.concatenate(points), np.concatenate(shells), np.concatenate(source)
        _, first, same = np.unique(points, axis=0, return_index=True, return_inverse=True)  # depots share their walls
        crossing = meshops.crossing(points[first], same.reshape(-1)[shells], np.arange(len(shells)) >= len(F))
        if not len(crossing):
            if stuck.any():
                log(f"no fat under {stuck.sum()} vertices more, where it has no place")
            return cut
        near = np.unique(B[source[np.isin(same.reshape(-1), crossing)]].indices)
        near = np.unique(np.r_[near, mirror[near]])
        lost = near[(thick[near] <= MIN_FAT) & (dermis[near] <= least[near]) & ~stuck[near]]
        thick[near] = np.maximum(thick[near] * 0.6, MIN_FAT)
        dermis[near] = np.maximum(dermis[near] * 0.85, least[near])
        if len(lost):
            stuck[lost] = True
            cut = between()
    raise RuntimeError(f"The fat still crosses at {(points[first][crossing[:5]] * 1000).round(1).tolist()} mm")


def _shell(outer, inner, F, outside, inside):
    """Join the two fitted surfaces along the depot rim. Returns vertices, normals, faces and source indices."""
    used, faces = meshops.shell_faces(F)
    Vs = np.concatenate([outer[used], inner[used]])
    Ns = np.concatenate([outside[used], -inside[used]])
    return Vs, Ns, faces, np.concatenate([used, used])


# ------------------------------------------------------------------------------------------------- the layers


def _right(V):
    """Points of either side as those of the right one."""
    return np.c_[-np.abs(V[:, 0]), V[:, 1:]]


def _refined(V, F, log):
    """Finer faces where the skin changes its colour."""
    before = len(F)
    for name in ("lips", "eyebrows", "nails"):
        for _ in range(2):  # halve what is too long of the faces on a border
            inside = detail.marks(_right(V))[name][F] > 0
            long = np.linalg.norm(V[F] - V[np.roll(F, 1, axis=1)], axis=2).max(axis=1)
            long = long > (FINE_EDGE if name == "lips" else 2 * FINE_EDGE)
            V, F = meshops.refine(V, F, np.isin(np.arange(len(V)), F[inside.any(1) & ~inside.all(1) & long]))
            V = (V + V[lite.mirror_map(V)] * [-1, 1, 1]) / 2
    log(f"{len(F) - before} triangles more round lips, brows and nails")
    return V, F


def _outlined(V, F, N, mirror, part, beneath, segment, fold, skeleton, log):
    """The skin of a carried body moved to its own outline (form.shaped). `fold`: how near every point is to the end of
    an armpit's fold, 1 there: evening out would draw it together."""
    mean, n = _neighbour_mean(V, F), N
    for _ in range(12):
        n = _unit(n + mean @ n)
    beside = np.clip(cKDTree(V[part > 0]).query(V)[0] / CUFF, 0, 1)
    moves = beside**2 * (3 - 2 * beside)
    skin = np.array([subcutis.load()["skin"].get(name, 2.0) for name in subcutis.SEGMENTS])[segment] / 1000
    room = beneath.room(V)
    room = np.minimum(room, room[mirror]) - skin - 2 * MARGIN
    even = lambda values, width: _diffuse(V, F, values, width)  # noqa: E731
    # The carried lattice leaves waves a centimetre or two long; what evening out takes off longer forms comes back.
    smooth = even(V, WAVES)
    for _ in range(2):
        smooth = smooth + even(V - smooth, WAVES)
    # The carried trunk steps out over the hip bone all round, which her fat covers: a line ran round her waist. Evened
    # out up and down the body alone, the furrow of her spine stays.
    trunk = np.isin(segment, [subcutis.SEGMENTS.index(name) for name in ("abdomen", "back", "buttocks")])
    low, high, over = WAIST
    height = (V[:, 1] - V[:, 1].min()) / np.ptp(V[:, 1])
    waist = np.clip(np.minimum(height - low, high - height) / over, 0, 1)
    waist = even(trunk * waist**2 * (3 - 2 * waist), WAVES)
    step = np.einsum("nd,nd->n", _diffuse(V, F, smooth, WAIST_EVEN, upright=True) - smooth, n)
    smooth = smooth + n * (waist * step)[:, None]
    V = V + (moves * (1 - form.cleft(V, N)) * (1 - fold))[:, None] * (smooth - V)
    V = (V + V[mirror] * [-1, 1, 1]) / 2
    return form.shaped(V, F, n, mirror, moves, room, MIN_FAT, segment, skeleton, even, log)


def _marked(V, F, by_id):
    """The skin cut along the borders of what has a colour of its own (detail.marks): (B, faces, the cell of each)."""
    B, cell = identity(len(V), format="csr"), np.full(len(F), by_id["skin"].cell)
    for name, on in (("skin_head", "skin"), ("lips", "skin_head"), ("eyebrows", "skin_head"), ("nails", "skin"),
                     ("eye_front", "skin_head"), ("iris_front", "eye_front"),
                     ("pupil_front", "iris_front")):  # fmt: skip
        P = B @ V
        inside = P[:, 1] - plain.seam() if name == "skin_head" else detail.marks(_right(P))[name]
        if name in EVEN:  # hairs and creases of the source's meshes
            inside = _diffuse(P, F, inside, EVEN[name])
            inside = (inside + inside[lite.mirror_map(P)]) / 2
        inside = np.round(inside, 8)  # so that twins on a border fall on the same side of it
        more, F, owner, source = _cut_faces(P, F, np.column_stack([np.zeros(len(inside)), inside]))
        own = (owner == 1) & (cell[source] == by_id[on].cell)
        B, cell = more @ B, np.where(own, by_id[name].cell, cell[source])
        if name != "skin_head":  # its border is level as it is
            B = _faired(B @ V, F, own, len(P), FAIR.get(name, 6)) @ B
    return B, F, cell


def _faired(P, F, own, before, rounds):
    """Points by points: the points of a new border, those of `P` from `before` on, evened out along it as far as no
    face turns over. `own`: the faces on its inner side."""
    count = len(P)
    E, face = _edges(F)
    inner = np.unique(np.sort(E[own[face]], axis=1) @ [count, 1])
    outer = np.unique(np.sort(E[~own[face]], axis=1) @ [count, 1])
    i, j = divmod(np.intersect1d(inner, outer), count)
    new = (i >= before) & (j >= before)
    i, j = np.r_[i[new], j[new]], np.r_[j[new], i[new]]
    beside = coo_matrix((np.ones(len(i)), (i, j)), shape=(count, count)).tocsr()
    degree = np.asarray(beside.sum(axis=1)).ravel()
    line = degree == 2  # not where borders meet or end
    step = diags(np.where(line, 0.5, 1.0)) + diags(np.where(line, 0.25, 0.0)) @ beside
    even = identity(count, format="csr")
    for _ in range(rounds):
        even = step @ even
    share, Q = np.ones(count), even @ P
    normal = lambda A: _unit(np.cross(A[F[:, 1]] - A[F[:, 0]], A[F[:, 2]] - A[F[:, 0]]))  # noqa: E731
    was = normal(P)
    for _ in range(12):
        moved = P + share[:, None] * (Q - P)
        bad = np.einsum("ij,ij->i", normal(moved), was) < 0.6
        if not bad.any():
            break
        share[np.unique(F[bad])] *= 0.5
    else:
        share[np.unique(F[bad])] = 0
    return diags(share) @ even + diags(1 - share)


def _assemble(log):
    body = lite.Body()
    g = body.grid
    m = model.build(log)
    skeleton, limb = m.skeleton, m.structure_limb
    regions = lite.extremity_regions(body, skeleton, limb)
    occ, (*slit, apex, narrow) = skin_solid(body, m, skeleton, limb, regions, log)
    del regions
    # a carried lattice has steps where neighbouring cells come from the same one of the source's
    rough = TERRACES if form.spec() else lite.SMOOTH
    everywhere = [(tuple(slice(0, n) for n in occ.shape), np.ones(occ.shape, np.float32), rough)] if form.spec() else []
    V, F = lite.surface(body, occ, everywhere, log, slit)
    V, F, owner = graft.grafted(V, F, occ, g, rough, drawn_parts(body, m), log)
    del occ, slit, everywhere
    fold = cKDTree(apex)

    def region(P):
        """As `owner`, but that the skin round the end of a fold is a part of its own, the last."""
        part = owner(P)
        part[(part == 0) & (fold.query(_right(P), workers=parallel.cores())[0] < FOLD_WIDE)] = len(TRIANGLES) - 1
        return part

    V, F = _refined(*graft.lidded(*graft.thinned(V, F, region, TRIANGLES, log), log), log)
    own = breast.spec()
    if own:  # finer faces where she rises into breasts
        V, F = meshops.refine(V, F, breast.footprint(V, own, np.ones(len(V), bool))["s"] < 1.15, COARSE)
        V = (V + V[lite.mirror_map(V)] * [-1, 1, 1]) / 2
    part = owner(V)
    fine, limb_end = part > 0, np.isin(part, (2, 3, 5))
    fine |= cKDTree(V[fine]).query(V)[0] < CUFF / 2  # and what leads up to them: no step where they begin
    mirror, N = _symmetric(V, F)
    by_id = {s.id: s for s in catalog.load() if s.layer in catalog.COVER}

    def layer(name, V, N, F, joints, weights, cells, occlusion):
        log(f"{name}: {len(F)} triangles, {len(V)} vertices")
        return model.Layer(name, V.astype(np.float32), N.astype(np.float32), model.uv_for(cells, occlusion),
                           joints, weights, F.astype(np.uint32), cells, occlusion)  # fmt: skip

    seg = subcutis.segments(g, body.part, body.parts, body.label, limb, skeleton)
    vertex_seg = _under(body, V, N, seg, -1)
    if (vertex_seg < 0).any():
        raise RuntimeError("Cannot assign a thickness outside the body's lattice")
    if form.spec():  # as carried it has his shape
        near = np.clip(1 - fold.query(_right(V))[0] / SLIM, 0, 1)
        near = near**2 * (3 - 2 * near)
        V = _outlined(V, F, N, mirror, part, _Beneath(m), vertex_seg, near, skeleton, log)
        mirror, N = _symmetric(V, F)
    beneath, middle = (
        _Beneath(m),
        np.mean([skeleton.positions[skeleton.index(name), 1] for name in ("neck_02", "head")]),
    )
    free = ~limb_end & ((part == 0) | (V[:, 1] < middle))  # over it hardly anything follows the shoulders
    W = _beneath(V, F, N, mirror, m, limb_end)
    W = drape.fitted(V, F, W, _diffuse(V, F, W, drape.REACH), mirror, m, free, log)
    V = unfold.evened(V, F, W, mirror, m, beneath.room, THIN_SKIN + MIN_FAT + FINE_MARGIN, log)
    mirror, N = _symmetric(V, F)
    bare, round_ = detail.bare(_right(V)), detail.bare(_right(V), BARE_ROUND)
    wanted = _wanted(V, F, vertex_seg, fine, skeleton)
    room = beneath.room(V)
    tight = round_ & (np.minimum(room, room[mirror]) < THIN_SKIN + MIN_FAT + FINE_MARGIN)
    faces = _depot_faces(body, V, F, mirror, seg, tight, bare)
    # the head's fat ends where the head without a face does, which can take its place (plain.py)
    head, neck = ([sid for sid, _ in subcutis.depots()].index(f"subcutaneous_fat_{part}") for part in ("head", "neck"))
    either = np.isin(faces, (head, neck))
    faces[either] = np.where(generate.over_chin(_lattice(body), V[F[either]].mean(axis=1)), head, neck)
    if own:  # the breast's fat is the chest's, also below the sternum
        foot = breast.footprint(V, own, np.ones(len(V), bool))
        inside = (foot["s"][F] < 1).all(axis=1) & foot["front"][F].all(axis=1)
        faces[inside] = [sid for sid, _ in subcutis.depots()].index("subcutaneous_fat_chest")
    B, Fc, depot = _smooth_borders(V, F, faces, mirror)
    del seg
    covered = np.isin(np.arange(len(V)), Fc[depot >= 0])
    slim = np.where(fine, 0, np.clip(1 - cKDTree(np.concatenate([apex, narrow])).query(_right(V))[0] / SLIM, 0, 1))
    V, n, dermis, thick, stuck = _fit(V, F, wanted, covered, fine, round_ | (part == 5), slim, beneath)
    B, Fc, depot = _uncrossed(V, F, n, dermis, thick, fine, faces, stuck, mirror, log)
    covered = np.isin(np.arange(len(V)), Fc[depot >= 0])
    outer = V - n * dermis[:, None]
    inner = outer - n * thick[:, None]
    _log_room(beneath.room(V), dermis, thick, vertex_seg, covered, log)
    mirror, N = _symmetric(V, F)
    gland = None
    if own:
        V, outer, W, gland, ribs = _breasts(V, F, N, W, outer, inner, mirror, m, own, log)
        mirror, N = _symmetric(V, F)
    if own:
        free &= ribs < 1  # what goes wholly with the ribs; at its border the skin gives way evenly
    W = drape.fitted(V, F, W, _diffuse(V, F, W, drape.REACH), mirror, m, free, log, drape.AGAIN)
    # Use the skin's exposure for both layers. Soften isolated dark samples and the shadow of a resting
    # arm on the flank, which stays baked into the palette when the arm lifts.
    right = V[:, 0] <= 0
    exposure = np.zeros(len(V))
    views = [(V, N)]
    for spec in (drape.load()["open"][0], unfold.poses()[0]):  # what a pose opens, no resting limb darkens
        opened = np.einsum("nj,jab,nb->na", W, drape.matrices(skeleton, spec)[:, :3], np.c_[V, np.ones(len(V))])
        views.append((opened, meshops.vertex_normals(opened, F)))
    seen = [shade.among(P[right], n[right], meshops.triangle_tree(P, F), FAR_SHADE, 96) for P, n in views]
    exposure[right] = seen[0]
    lit = unfold.lit(V, F, N, W, exposure, skeleton)
    lit[~right] = lit[mirror[~right]] * [-1.0, 1.0, 1.0]
    exposure[right] = np.max(seen, axis=0)
    exposure[~right] = exposure[mirror[~right]]
    E = _edges(F)[0]
    count = np.bincount(E[:, 0])
    round_ = np.bincount(E[:, 0], exposure[E[:, 1]]) / count
    exposure = np.maximum(exposure, round_ - 0.05)  # a single dark sample is none
    length = np.bincount(E[:, 0], np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)) / count
    shading = _diffuse(V, F, exposure, np.maximum(SOFT_SHADE * length, 0.0015))
    shading = (LIGHT + (1 - LIGHT) * shading).astype(np.float32)

    out = model.Model(skeleton)
    turned = (lit != N).any(axis=1)
    parts = _fat_shells(V, F, B, Fc, depot, outer, inner, by_id, gland, log, (B @ lit, B @ turned > 0))
    fat = np.concatenate([p[3] + off for p, off in zip(parts, np.cumsum([0] + [len(p[1]) for p in parts[:-1]]))])
    source = np.concatenate([p[4] for p in parts])  # points of the cut skin; the gland's are its first, the vertices
    joints, weights = _influences(B @ V, B @ W, skeleton)
    out.layers["fat"] = layer("fat", np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]),
                              fat, joints[source], weights[source],
                              np.concatenate([np.full(len(p[1]), p[0].cell, np.uint16) for p in parts]),
                              (B @ shading)[source].astype(np.float32))  # fmt: skip
    marks, faces, cell = _marked(V, F, by_id)
    cut = marks @ V, faces, cell, marks @ W, marks @ shading
    out.layers["skin"], shown = _skin_layer(*cut, by_id, skeleton, layer, (marks @ lit, marks @ turned > 0))
    log(f"fat: {sum(meshops.volume(p[1], p[3]) for p in parts) * 1e3:.1f} litres in all")
    out.instances = [model.Instance(s.id, s, s.cell, "m", len(Fs)) for s, _, _, Fs, _ in parts]
    out.instances += [model.Instance(s.id, s, s.cell, "m", count) for s, count in shown]
    out.covered = coverage(m, out)  # an attribute of the cover's model alone (build)
    log(f"the fat hides {len(out.covered)} of the full model's {len(m.instances)} structures at rest")
    if gland is not None:  # inside the breast: the chest's fat hides it
        out.covered["mammary_gland"] = ["subcutaneous_fat_chest"]

    def beneath_(V, F, N):
        return _beneath(V, F, N, lite.mirror_map(V), m, np.zeros(len(V), bool))

    def light(P, n, V, F):
        return LIGHT + (1 - LIGHT) * shade.among(P, n, meshops.triangle_tree(V, F), FAR_SHADE, 96)

    def influences(V, W):
        return _influences(V, W, skeleton)

    tools = SimpleNamespace(layer=layer, beneath=beneath_, influences=influences, light=light)
    return out, plain.build(body, _lattice(body), m, *cut, by_id, tools)


def _fat_shells(V, F, B, Fc, depot, outer, inner, by_id, gland, log, lit):
    """[(structure, vertices, normals, faces, the points of the cut skin they lie under)] of the fat's structures.
    `lit`: normals of the cut skin's points, and which of them take these (unfold.lit)."""
    # Cut the fitted triangles themselves. Offsetting a new point along an interpolated normal can turn a
    # narrow triangle inside out. Compute normals before the cut so they match across depot boundaries.
    outside, inside = (_relit(_unit(B @ meshops.vertex_normals(surface, F)), *lit) for surface in (outer, inner))
    outer, inner = B @ outer, B @ inner
    parts = []
    for k, (sid, _) in enumerate(subcutis.depots()):
        if not (depot == k).any():
            raise RuntimeError(f"{sid}: no face of the skin lies over it")
        Vs, Ns, Fs, source = _shell(outer, inner, Fc[depot == k], outside, inside)
        assert meshops.edge_stats(Fs) == (0, 0), sid
        parts.append((by_id[sid], Vs, Ns, Fs, source))
        log(f"{sid}: {meshops.volume(Vs, Fs) * 1e3:.2f} litres, {(depot == k).sum()} faces under the skin")
    if gland is not None:
        top, bottom, faces = gland
        Vs, Ns, Fs, source = _shell(top, bottom, faces, _unit(meshops.vertex_normals(top, F)),
                                    _unit(meshops.vertex_normals(bottom, F)))  # fmt: skip
        assert meshops.edge_stats(Fs) == (0, 0), "mammary_gland"
        parts.append((by_id["mammary_gland"], Vs, Ns, Fs, source))
    return parts


def _relit(normals, lit, turned):
    """Normals of which those of the points `turned` are `lit`'s."""
    return np.where(turned[:, None], _unit(lit), normals)


def _skin_layer(P, faces, cell, W, shading, by_id, skeleton, layer, lit=None):
    """The skin's layer from its faces as cut by colour (_marked), and [(structure, its triangles)]. Along a border of
    two colours the points are there twice; the eye's face meets the lids at an edge, so that each side keeps its own
    normals. `lit` as `_fat_shells` takes it."""
    joints, weights = _influences(P, W, skeleton)
    normals = np.zeros((2, len(P), 3))
    eye = np.isin(cell, [by_id[sid].cell for sid in ("eye_front", "iris_front", "pupil_front")])
    for side, mine in enumerate((~eye, eye)):
        n = np.cross(P[faces[mine, 1]] - P[faces[mine, 0]], P[faces[mine, 2]] - P[faces[mine, 0]])
        for corner in range(3):
            np.add.at(normals[side], faces[mine, corner], n)
    key, corners = np.unique(faces.ravel() * 1000 + np.repeat(cell, 3), return_inverse=True)
    point, cells = key // 1000, (key % 1000).astype(np.uint16)
    on_eye = np.isin(cells, cell[eye])
    N = _unit(np.where(on_eye[:, None], normals[1][point], normals[0][point]))
    if lit is not None:
        N = _relit(N, lit[0][point], lit[1][point])
    made = layer("skin", P[point], N, corners.reshape(-1, 3), joints[point], weights[point], cells,
                 shading[point].astype(np.float32))  # fmt: skip
    return made, [(s, int((cell == s.cell).sum())) for s in by_id.values() if s.layer == "skin"]


def _breasts(V, F, N, W, outer, inner, mirror, m, own, log):
    """Raise her skin and the fat's outer face into breasts as deep as `own` asks, give what lies over the ribs their
    weights and find the gland inside. Returns (skin, the fat's outer face, weights, (gland's outer face, its inner
    face, its faces), how much of its weights every point has from the ribs so)."""
    skeleton = m.skeleton
    arm = np.flatnonzero(skin._limbs(skeleton) == 1 + list(skeleton.config["limbs"]).index("upper_arm"))
    left = np.flatnonzero(V[:, 0] > 0)
    trunk = W[:, arm].sum(axis=1) < 0.5
    trunk[left] = trunk[mirror[left]]  # alike on both sides, where the weights of a vertex at the armpit differ
    foot = breast.footprint(V, own, trunk)
    d = breast.directions(V, F, N, own)
    target = breast.depth_target(own)
    projection = breast.calibrate(V, F, d, foot["s"], foot["b"], foot["front"], trunk, own, target)
    rise = breast.heights(foot["s"], foot["b"], foot["front"], projection)
    before = breast.bust(V, F, trunk, own)
    share = breast.weight_share(foot["s"], foot["front"])
    thorax = breast.thorax_weights(V, m)
    raised = V + d * rise[:, None]
    raised[left] = raised[mirror[left]] * [-1, 1, 1]  # alike on both sides, to the last bit
    outer = outer + (raised - V)  # the fat's face rises with the skin; its inner face stays at the muscles
    W = W * (1 - share)[:, None] + thorax * share[:, None]
    after = breast.bust(raised, F, trunk, own)
    top, bottom, faces, volume, whole = breast.gland(raised, inner, F, foot, own)
    for face in (top, bottom):
        face[left] = face[mirror[left]] * [-1, 1, 1]
    log(f"breasts: projection {projection * 1000:.1f} mm for a bust {target * 1000:.1f} mm deep; bust depth "
        f"{before[0] * 1000:.1f} -> {after[0] * 1000:.1f} mm, tape {before[1] * 1000:.1f} -> {after[1] * 1000:.1f} mm; "
        f"each {whole / 2e-6:.0f} cm3 over the muscles, {(meshops.volume(raised, F) - meshops.volume(V, F)) / 2e-6:.0f}"
        f" raised; each gland {volume / 2e-6:.0f} cm3 ({volume / whole:.0%})")  # fmt: skip
    return raised, outer, W, (top, bottom, faces), share


def _depots(cover):
    """The fat drawn in solid view. The gland stays inside the chest depot."""
    fat = cover.layers["fat"]
    ids = {sid for sid, _ in subcutis.depots()}
    cells = [s.cell for s in cover.instances if s.id in ids]
    return dataclasses.replace(fat, F=fat.F[np.isin(fat.cell[fat.F[:, 0]], cells)])


def coverage(m, cover):
    """{structure of the full model: [the fat's structures over it]} for those the fat hides at rest: rays from every
    direction (rays.DIRECTIONS) meet none of their faces before the fat, and every vertex has fat between it and
    the nearest skin. In solid view omit a structure while all its depots are shown (INTEGRATION "Skin and fat")."""
    inner = list(m.layers.values())
    fat = _depots(cover)
    seen = bare(fat, inner, m.skeleton)
    order = [sid for sid, _ in subcutis.depots()]
    depot_of_cell = {s.cell: s.id for s in cover.instances if s.id in order}
    skin = cover.layers["skin"]
    surface, depots = meshops.triangle_tree(skin.V, skin.F), meshops.triangle_tree(fat.V, fat.F)
    instance_of_cell = {inst.cell: inst.id for inst in m.instances}
    out, start = {}, 0
    for layer in inner:
        F = layer.F.astype(np.int64)
        cells, shown = layer.cell[F[:, 0]], seen[start : start + len(F)]
        start += len(F)
        for cell in np.unique(cells):
            mine = cells == cell
            if int(cell) not in instance_of_cell or shown[mine].any():  # a patch's cell, or seen past the fat
                continue
            # A different layer can hide a bare structure, e.g. the head hides the skull. Trace only the
            # local path out to the skin so a depot across a gap cannot take credit for covering it.
            over = set()
            for v in layer.V[np.unique(F[mine])]:
                point, _, _, distance = surface.find_nearest(v)
                face = depots.ray_cast(v, np.asarray(point) - v, distance)[2]
                if face is None:
                    break
                over.add(depot_of_cell[fat.cell[fat.F[face, 0]]])
            else:
                out[instance_of_cell[int(cell)]] = sorted(over, key=order.index)
    return out


def _log_room(depth, dermis, fat, segment, covered, log):
    """Compare fitted thickness with the target and the clearance to the nearest model triangle."""
    for _, segments in subcutis.depots():
        for k in segments:
            sel = (segment == k) & covered
            name = subcutis.SEGMENTS[k]
            free = depth[sel] - dermis[sel] - fat[sel]
            wanted = subcutis.literature_fat(name)
            log(
                f"{name:9s} skin {np.median(dermis[sel]) * 1e3:.2f} mm, fat {np.mean(fat[sel]) * 1e3:5.2f} "
                f"({np.percentile(fat[sel], 5) * 1e3:.1f} to {np.percentile(fat[sel], 95) * 1e3:.1f}"
                f"{f', target {wanted:.2f}' if wanted else ''}), negative clearance at {(free < 0).mean():.2%}"
            )


# ------------------------------------------------------------------------------------------------- measures


def _posed(layers, matrices):
    """One mesh of the layers posed by skin matrices: (vertices, faces, the layer of each face)."""
    from . import pose

    V = np.concatenate([pose.skin(la.V.astype(np.float64), la.joints, la.weights, matrices) for la in layers])
    offsets = np.cumsum([0] + [len(la.V) for la in layers][:-1])
    F = np.concatenate([la.F.astype(np.int64) + off for la, off in zip(layers, offsets)])
    return V, F, np.concatenate([np.full(len(la.F), k) for k, la in enumerate(layers)])


def through(over, beneath, matrices, bare=None, step=None):
    """(rays whose first face is one of the layers `beneath` or one of `over`'s from behind, rays that meet the figure)
    over the directions an app views from (rays.VIEWED), posed by skin matrices: what shows through or past the layer
    `over`, and where it is folded through itself. Faces of `beneath` in `bare` (a mask over all of theirs) do not
    count: what `over` leaves bare at rest."""
    from . import rays

    V, F, layer = _posed([over, *beneath], matrices)
    counted = layer > 0
    if bare is not None:
        counted[layer > 0] &= ~bare
    shown = hit = 0
    for d in rays.DIRECTIONS[rays.VIEWED]:
        face, behind = rays.first_hits(V, F, d, step or rays.STEP)
        shown += int((counted[face] | (behind & (layer[face] == 0))).sum())
        hit += len(face)
    return shown, hit


def bare(over, beneath, skeleton):
    """Mask of the faces of `beneath` that rays meet before `over` at rest, from every direction (rays.DIRECTIONS):
    what the layer leaves bare, as the fat leaves hands, feet and head."""
    from . import rays

    identity = np.tile(np.eye(4), (len(skeleton.names), 1, 1))
    V, F, layer = _posed([over, *beneath], identity)
    met = np.zeros(len(F), bool)
    for d in rays.DIRECTIONS:
        face, _ = rays.first_hits(V, F, d, rays.SEEN_STEP)
        met[face] = True
    return met[layer > 0]


def drawn_under_fat(m, cover, patches=(), shown=None):
    """The full model's layers as an app draws them with the fat's structures `shown` (default all): without those
    of its structures that the shown ones hide (cover.covered) and the patches cut into them (`patches`: dicts with
    cell and covering)."""
    shown = set(shown if shown is not None else (s for s, _ in subcutis.depots()))
    owner = {inst.cell: inst.id for inst in m.instances} | {p["cell"]: p["covering"] for p in patches}
    hidden = [cell for cell, sid in owner.items() if sid in cover.covered and set(cover.covered[sid]) <= shown]
    out = []
    for layer in m.layers.values():
        F = layer.F[~np.isin(layer.cell[layer.F[:, 0]], hidden)]
        out.append(dataclasses.replace(layer, F=F))
    return out


def measure(m, cover, frames, patches=()):
    """{frame: (share of the rays that meet the skin from behind first, folded through itself, as nothing else is
    drawn under it; the same for the fat, or a structure of the full model it does not hide where it covers it at
    rest)} in frames {name: local rotations}. `patches`: those cut into `m` (drawn_under_fat)."""
    from . import pose

    inner = drawn_under_fat(m, cover, patches)
    fat = _depots(cover)
    left = bare(fat, inner, m.skeleton)

    def one(q):
        matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q))
        skin_ = through(cover.layers["skin"], [], matrices)
        fat_ = through(fat, inner, matrices, left)
        return tuple(a / max(b, 1) for a, b in (skin_, fat_))

    return dict(zip(frames, parallel.tmap(one, list(frames.values()))))


# ------------------------------------------------------------------------------------------------- checking by eye

DEPOT_COLOURS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#d6302a",
)  # by cell of the fat layer, in order: the depots, then her gland


def _layers(m, matrices=None):
    """Layers of a model for blender_ops.render, posed by skin matrices, in the default palette."""
    from . import pose

    palette = model.palette_image()
    out = []
    for layer in m.layers.values():
        row = np.clip(np.round(layer.occlusion * (model.PALETTE_ROWS - 1)).astype(int), 0, model.PALETTE_ROWS - 1)
        V = layer.V.astype(np.float64)
        if matrices is not None:
            V = pose.skin(V, layer.joints, layer.weights, matrices)
        out.append({"V": V, "F": layer.F, "color": palette[row, layer.cell.astype(int) * model.CELL_PX, :3] / 255})
    return out


def check(out, poses=(), log=print):
    """Renders of the cover over the full model, at rest and in the poses named (default: a few that bend far)."""
    from PIL import Image, ImageDraw

    from . import blender_ops, pose

    m, cover = model.build(log), build(log)
    sk = m.skeleton
    out.mkdir(parents=True, exist_ok=True)
    motion = pose.Motion.of(m)
    frames = {"rest": np.zeros((len(sk.names), 4)) + [0, 0, 0, 1]}
    frames |= {f"pose {name}": motion.local(name)[0] for name in motion.poses}
    measured = measure(m, cover, frames)
    ranked = sorted(measured, key=lambda k: -measured[k][0])
    (out / "through.txt").write_text("".join(f"{k:40s} skin {measured[k][0]:.3%}  fat {measured[k][1]:.3%}\n"
                                             for k in ranked))  # fmt: skip
    log(f"rest: {measured['rest'][0]:.3%} of the rays see the skin folded, "
        f"{measured['rest'][1]:.3%} the fat folded or a structure it does not hide")  # fmt: skip
    for i, what in enumerate(("skin", "fat")):
        worst = max(measured, key=lambda k: measured[k][i])
        median = np.median([v[i] for v in measured.values()])
        log(f"{what}: at most {measured[worst][i]:.3%} ({worst}), median {median:.3%}")
    every = [sid for sid, _ in subcutis.depots()]
    cell_of = {s.id: s.cell for s in cover.instances}
    # the fat's outer face alone: Blender shades by normals of its own, which the walls between depots would bend
    fat = cover.layers["fat"]
    outer = np.zeros(len(fat.V), bool)
    for cell in np.unique(fat.cell):  # cover._shell: each structure's outer vertices first
        mine = np.flatnonzero(fat.cell == cell)
        outer[mine[: len(mine) // 2]] = True
    fat = dataclasses.replace(fat, F=fat.F[outer[fat.F].all(axis=1)])

    def layers(matrices=None, shown=("skin",), depots=every):
        """As an app draws them: the skin alone, or the fat's depots over what they leave drawn, or the model."""
        if "skin" in shown:
            return _layers(model.Model(sk, {"skin": cover.layers["skin"]}), matrices)
        if "fat" not in shown:
            return _layers(m, matrices)
        under = dict(enumerate(drawn_under_fat(m, cover, shown=depots)))
        cells = [cell_of[sid] for sid in depots]
        drawn = dataclasses.replace(fat, F=fat.F[np.isin(fat.cell[fat.F[:, 0]], cells)])
        return _layers(model.Model(sk, under | {"fat": drawn}), matrices)

    def coloured():
        """The fat alone, coloured by depot."""
        colours = {cell: [int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)]
                   for cell, c in zip(np.unique(fat.cell).tolist(), DEPOT_COLOURS)}  # fmt: skip
        shown = np.array([colours[cell] for cell in fat.cell.tolist()])
        return [{"V": fat.V.astype(np.float64), "F": fat.F.astype(np.int64), "color": shown}]

    def sheet(name, views, size):
        tiles = []
        for label, drawn, az, el, centre, height in views:
            path = out / "tile.png"
            blender_ops.render(drawn, path, az, el, tuple(centre), height, size, samples=16)
            tile = Image.open(path).convert("RGB")
            ImageDraw.Draw(tile).text((6, 4), label, fill=(0, 0, 0))
            tiles.append(tile)
        (out / "tile.png").unlink()
        w, h = tiles[0].size
        image = Image.new("RGB", (w * len(tiles), h), "white")
        for i, tile in enumerate(tiles):
            image.paste(tile, (i * w, 0))
        image.save(out / f"{name}.png")
        log(f"wrote {out / name}.png")

    whole = (0, 0.86, 0.05)
    states = (("skin", ("skin",)), ("fat", ("fat",)), ("muscles", ()))
    sheet("rest", [(f"{label} {az}", layers(None, shown), az, 5, whole, 1.9)
                   for az in (0, 180) for label, shown in states], (360, 640))  # fmt: skip
    deep = [sid for sid in every if sid != "subcutaneous_fat_thin"]
    sheet("depots", [(f"depots {az}", coloured(), az, 5, whole, 1.9) for az in (0, 90, 180)]
          + [(f"depots without the thin {az}", layers(None, ("fat",), deep), az, 5, whole, 1.9)
             for az in (0, 90, 180)], (360, 640))  # fmt: skip
    head = sk.positions[sk.index("head")] + [0, 0.05, 0.03]
    sheet("head", [(f"{label} {az}", layers(None, shown), az, 5, head, 0.36)
                   for az in (0, 90) for label, shown in states[:2]], (360, 400))  # fmt: skip
    groin = sk.positions[sk.index("pelvis")] + [0, -0.1, 0.06]
    sheet("groin", [(f"{label} {az}", layers(None, shown), az, el, groin, 0.36)
                    for az, el in ((0, 0), (30, -30)) for label, shown in states[:2]], (360, 400))  # fmt: skip
    hand = sk.positions[sk.index("hand_r")] + [0, -0.08, 0]
    sheet("hand", [(f"{label} {az}", layers(None, shown), az, 0, hand, 0.26)
                   for az in (0, 90) for label, shown in states[:2]], (300, 420))  # fmt: skip
    foot = sk.positions[sk.index("foot_r")] + [0, -0.03, 0.05]
    sheet("foot", [(f"{label} {az}", layers(None, shown), az, 10, foot, 0.3)
                   for az in (30, 150) for label, shown in states[:2]], (360, 360))  # fmt: skip
    for name in poses or ("deep_lunge", "arms_overhead", "pike", "front_split"):
        q = motion.local(name)[0]
        matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q))
        posed = np.concatenate([d["V"] for d in layers(matrices, ("skin",))])
        lo, hi = posed.min(axis=0), posed.max(axis=0)
        sheet(f"pose_{name}", [(f"{name} {label} {az}", layers(matrices, shown), az, 10, (lo + hi) / 2,
                                (hi - lo).max() * 1.05) for az in (30, 210) for label, shown in states[:2]],
              (420, 520))  # fmt: skip
    own = breast.spec(sk.body)
    if own:
        _breast_sheets(out, m, cover, sheet, layers, own, log)
    q = motion.local("arms_overhead")[0]
    world = pose.world_matrices(sk, q)
    matrices = pose.skin_matrices(sk, world)
    armpit = world[sk.index("upper_arm_r")][:3, 3] + [-0.02, -0.07, 0]
    sheet("armpit", [(f"arms_overhead {label} {az}", layers(matrices, shown), az, -10, armpit, 0.34)
                     for az in (-60, -120) for label, shown in states[:2]], (340, 380))  # fmt: skip


def _breast_sheets(out, m, cover, sheet, layers, own, log):
    """Her breasts by eye: skin, fat and the gland on the muscles from the front and the side, and a section through
    the bust point from the side with every layer's outline."""
    from PIL import Image, ImageDraw

    fat = cover.layers["fat"]
    cell = next(s.cell for s in catalog.load() if s.id == "mammary_gland")
    faces = fat.F[fat.cell[fat.F[:, 0]] == cell].astype(np.int64)
    gland = {"V": fat.V.astype(np.float64), "F": faces, "color": np.tile([0.84, 0.19, 0.16], (len(fat.V), 1))}
    skin = cover.layers["skin"].V
    floor, stature = skin[:, 1].min(), np.ptp(skin[:, 1])
    chest = np.array([0, floor + own["height"] * stature, 0.06])
    views = []
    for az in (25, 90):
        views += [(f"skin {az}", layers(None, ("skin",)), az, 5, chest, 0.5),
                  (f"fat {az}", layers(None, ("fat",)), az, 5, chest, 0.5),
                  (f"gland on the muscles {az}", layers(None, ()) + [gland], az, 5, chest, 0.5)]  # fmt: skip
    sheet("breast", views, (340, 380))
    # a section by the plane through the right bust point, seen from her right, the front to the right
    x = -own["breadth"] * stature / 2
    near = (np.abs(skin[:, 0] - x) < 0.01) & (np.abs(skin[:, 1] - chest[1]) < 0.01)
    centre = np.array([chest[1] + 0.01, skin[near, 2].max() - 0.05])  # (y, z)
    size, px = 0.17, 720
    drawn = [
        ("muscles", m.layers["muscles"], (150, 60, 50), 2),
        ("ribs", m.layers["bones"], (170, 150, 100), 2),
        ("fat", fat, (230, 170, 0), 2),
        ("mammary gland", fat, (214, 48, 38), 3),
        ("skin", cover.layers["skin"], (40, 40, 40), 3),
    ]
    image = Image.new("RGB", (px, px), "white")
    draw = ImageDraw.Draw(image)

    def to(y, z):
        return (z - centre[1]) / size * px + px / 2, px / 2 - (y - centre[0]) / size * px

    for k, (name, layer, colour, width) in enumerate(drawn):
        V, F = layer.V.astype(np.float64), layer.F.astype(np.int64)
        if layer is fat:
            gl = fat.cell[F[:, 0]] == cell
            F = F[gl] if name == "mammary gland" else F[~gl]
        d = V[:, 0] - x
        crossing = (d[F] > 0).sum(axis=1)
        for a, b, c in F[(crossing == 1) | (crossing == 2)]:
            ends = []
            for i, j in ((a, b), (b, c), (c, a)):
                if (d[i] > 0) != (d[j] > 0):
                    t = d[i] / (d[i] - d[j])
                    ends.append((V[i] + t * (V[j] - V[i]))[[1, 2]])
            draw.line([*to(*ends[0]), *to(*ends[1])], fill=colour, width=width)
        draw.rectangle([12, 34 + 22 * k, 30, 48 + 22 * k], fill=colour)
        draw.text((38, 34 + 22 * k), name, fill=(0, 0, 0))
    draw.text((12, 8), f"right breast, section through the bust point (x = {x * 1000:.0f} mm), front to the right",
              fill=(0, 0, 0))  # fmt: skip
    draw.line([px - 130, px - 18, px - 130 + 0.02 / size * px, px - 18], fill=(0, 0, 0), width=3)
    draw.text((px - 130, px - 38), "2 cm", fill=(0, 0, 0))
    image.save(out / "breast_section.png")
    log(f"wrote {out / 'breast_section.png'}")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from .paths import CACHE, ROOT

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else BUILD / "renders" / "cover"
    with parallel.one_run_at_a_time(CACHE.resolve() / "pipeline.lock", f"cover in {ROOT}"):
        check(target, sys.argv[2:])

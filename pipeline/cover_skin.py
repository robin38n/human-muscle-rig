"""The first step of the cover (cover_steps.py): the skin's surface over the full model, before it is fitted (ADR 44).

BodyParts3D has the skin of its man (FJ2810), a closed shell about 2 mm thick, which the geometry stage fills to know
the inside of the body. The skin is the boundary of that inside on the lattice, the groin opened round the pubic
symphysis, so that it has no genitals, and parted where a limb only touches the trunk or the other leg. It is meshed as
the lighter model's surface is (closed.surface); head, hands and feet are put in from a lattice twice as fine (graft.py,
detail.py). Also what the later steps ask of a skin: its normals, what lies beneath it and how values run along it.
"""

import dataclasses
import functools
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from . import (
    breast,
    closed,
    cover_steps,
    detail,
    form,
    graft,
    lattice,
    lite,
    meshops,
    model,
    outline,
    parallel,
    relief,
    subcutis,
    voxel,
)

THICKEST = max(subcutis.load()["skin"].values()) / 1000  # metres of the thickest skin (the back's)
CLEAR = THICKEST + 0.001  # initial padding over the drawn meshes, except in the hand and the axillary fold
LAID = 0.0025  # and over them where the skin is laid on them at its thickness (outline.py)
SOURCE = 0.06  # metres off the source's skin up to which it is known how far: more than the laid skin lies within it
# shares of the stature between which the buttocks part, and metres under the pubic symphysis at which the thighs do
CLEFT, CROTCH = (0.440, 0.535), 0.012
THIGHS_APART = 0.0008  # metres that each of them keeps from the midline from there down
THIGHS_ROUND = 0.02  # metres round where they part within which the skin takes no relief: they would meet
TERRACES = 2.6  # Gaussian sigma in voxels of the distance to the skin of a carried body
WAVES = 0.018  # metres over which the skin of a carried body is evened out
# shares of her stature between which her waist lies and over which it begins and ends, and the metres over which the
# skin is evened out there up and down the body
WAIST, WAIST_EVEN = (0.55, 0.70, 0.04), 0.04
LEVEL = 0.02  # and the metres over which it is before, where it is laid on what is beneath
BESIDE_ARM = 0.008  # and over which that ends towards the arm
CUFF = 0.06  # metres before the finer skin of head, hands and feet over which that padding thins
GROIN_OPEN = 0.025  # radius of the ball that the groin is opened with: what is thinner there goes
GROIN_BELOW, GROIN_ABOVE = 0.15, 0.02  # metres below and above the pubic symphysis where it is opened
GROIN_BACK, GROIN_WIDE = 0.05, 0.06  # metres behind the symphysis and to either side of the midline
# metres below the symphysis between which the front of the inner thighs goes back in a straight line, as the root of
# what hung there stands before them, and the metres from the midline that it reaches
GROIN_ROOT, ROOT_WIDE = (0.09, 0.01), 0.03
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
# the top of the shoulder: its middle from the shoulder's centre, the metres round it and those of an edge halved there
CROWN = (0.055, 0.05, -0.03), 0.07, 0.006
HALVED = 0.005, 0.1  # metres of an edge, and how far the relief leans otherwise over it, from which on it is halved
UNDER = 0.003  # metres under the skin where a vertex's or face's segment is read on the lattice
THICK_COARSE = 4  # voxels between the points at which the thickness is asked before there is a skin
MARGIN = 0.0008  # room for the surfaces between vertices, where a triangle can cut across a bulge
FINE_EDGE = 0.0015  # metres: longer edges are halved along the borders of the lips, twice that of brows and nails
FINE_MARGIN, FINE_BLEND = 0.0004, 0.004  # the same on the smaller triangles of head, hands and feet; metres over which
#                                          thicknesses and lifts blend there
MIN_FAT = 0.00035  # keep the two faces distinct even where the fat is compressed
UNCROSS = 40  # rounds of thinning layers that cross
SLIM = 0.05  # metres from the end of the armpit's fold within which the skin of the body gives way as well
FOLD_PLAIN = 0.02, 0.055  # and up to which it takes no relief, and from which on all: uneven it left the fat no place
WIDE = 0.005, 0.008  # metres of a point's longest edge from which on its normal is evened out, and from which on wholly


def _store():
    cover_steps.leave("skin", _made(print))


# ------------------------------------------------------------------------------------------------- the skin's solid


def _lattice(body):
    """The lattice as the lighter model has it, for the generators' helpers."""
    return lattice.Body(body.grid, body.label, None, body.inside, None, part=body.part, parts=body.parts)


def _distance(occ, h, reach):
    """Distance in metres to the structures as drawn, the left half mirrored in; past `reach` metres only that it is
    more."""
    whole = np.concatenate([occ, occ[::-1][: closed.PAD]], axis=0)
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
    foot, top = (np.searchsorted(ys, ys[j[0]] - below) for below in GROIN_ROOT)
    outward = np.arange(hi[0] - lo[0])[::-1] * h
    root = _straight_front(occ[lo[0] : hi[0]], foot, top, np.maximum(outward - ROOT_WIDE, 0) / 2 / h)
    log(f"groin: {taken.sum() * h**3 * 1e6:.0f} cm3 taken off and {root * h**3 * 1e6:.0f} of its root (half body)")
    return occ


def _straight_front(solid, foot, top, spare):
    """Cut off what stands before the straight way from the front of row `foot` of a solid (x, y, z; in place) to that
    of row `top`, by more than `spare` (x) cells; a column empty there takes the next one's. Returns how many."""
    fronts = []
    for row in (foot, top):
        there = np.flatnonzero(solid[:, row].any(axis=1))
        last = solid.shape[2] - 1 - np.argmax(solid[there, row, ::-1], axis=1)
        fronts.append(np.interp(np.arange(len(solid)), there, last))
    way = np.linspace(*fronts, top - foot + 1, axis=1)
    before = solid[:, foot : top + 1] & (np.arange(solid.shape[2]) > (way + spare[:, None])[:, :, None])
    solid[:, foot : top + 1] &= ~before
    return before.sum()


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
    round it, metres into the slit at its cells, points along its upper end), for closed.surface to cut: cut out of the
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
    slit = -closed.either(away - half, y[along][None, :, None] - end, FOLD_ROUND)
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
    carve[-1] |= limb[-1] == legs  # each meets only its mirror image there, or comes too near to it
    return carve


def _carved(body, occ, skeleton, structure_limb, log):
    """A solid of the skin with its limbs parted where they only touch the trunk or the other leg."""
    coarse = 2 * lattice.filled(occ, lite.COARSE) >= lite.COARSE**3
    carve = lattice.whole(_parted(body, coarse, skeleton, structure_limb, log), occ.shape, lite.COARSE)
    # Above the elbow only the axillary fold parts. A boundary between deltoid and back is continuous skin.
    carve[:, body.grid.centers(1) >= skeleton.positions[skeleton.index("forearm_r"), 1]] = False
    return occ & ~carve


def _crotch(body):
    """The height at which the thighs part."""
    symphysis = _lattice(body).bone("hip_bone")[-int(round(0.01 / body.grid.h)) :]
    return body.grid.centers(1)[np.flatnonzero(symphysis.any(axis=(0, 2)))[0]] - CROTCH


def _between_thighs(body):
    """A slit along the midline below the crotch, as closed.surface takes it: where her thighs come near each other the
    smoothing of the surface joined them, a tunnel."""
    g = body.grid
    x, y, z = (g.centers(a) for a in range(3))
    across = slice(len(x) - int(round(0.015 / g.h)), len(x))
    into = THIGHS_APART + x[across, None] - 0.1 * np.maximum(y - (_crotch(body) - 0.03), 0)
    return (across, slice(0, len(y)), slice(0, len(z))), np.repeat(into[..., None], len(z), axis=2).astype(np.float32)


def _laid(body, m, skeleton, structure_limb, occ, seg, close, log):
    """(metres outside of the skin that goes the share `close` of the way from its solid `occ` as the source has it to
    where it lies on what is beneath it, how much of that way each cell of the lattice goes (outline.share), and the
    relief of the source's skin (relief.Source))."""
    ys = body.grid.centers(1)
    shoulder, elbow, hip = (skeleton.positions[skeleton.index(n)] for n in ("upper_arm_r", "forearm_r", "thigh_r"))
    rows = ys[np.flatnonzero(body.inside.any(axis=(0, 2)))]
    crotch = _crotch(body)
    low, high = rows[0] + np.array(CLEFT) * np.ptp(rows)
    fold = shoulder[1] - FOLD_END * (shoulder[1] - elbow[1])
    out = outline.laid(body, m, _thickness(body, seg, skeleton), fold, crotch, (low, high, hip[2]), log)
    limb = lattice.whole(lite.limbs_of(body, skeleton, structure_limb)[0].astype(np.int8), occ.shape, lite.COARSE)
    way = close * outline.share(body.grid, limb, detail.cuts(), skeleton, (crotch, high, hip[2]))
    far = SOURCE / body.grid.h
    source = voxel.sdf(np.concatenate([occ, occ[::-1][: closed.PAD]], axis=0), body.grid.h, 0, far, far)[: len(occ)]
    fine = relief.CARRIED if form.spec() else relief.FINE
    stands = relief.Source(source, way / close, body.grid, fine)
    out *= way
    source *= 1 - way
    out += source
    if form.spec():
        _upright(out, limb == 0, (ys - rows[0]) / np.ptp(rows), body.grid.h)
    return out, way, stands


def _upright(field, trunk, height, h):
    """The metres outside of a carried body's skin evened out, in place, up and down its waist: the muscles over its hip
    bones end at one level all round, as its measures do, and that showed as a line. `trunk`: the cells it is about;
    `height`: share of the stature of each row."""
    low, high, over = WAIST
    rows, reach = np.flatnonzero((height > low) & (height < high)), int(4 * LEVEL / h)
    own = slice(rows[0], rows[-1] + 1)
    even = ndimage.gaussian_filter1d(field[:, own.start - reach : own.stop + reach], LEVEL / h, axis=1)
    share = ndimage.gaussian_filter(trunk[:, own].astype(np.float32), BESIDE_ARM / h)
    share *= outline._step(np.minimum(height[own] - low, high - height[own]) / over)[:, None]
    field[:, own] += share * (even[:, reach:-reach] - field[:, own])


def skin_solid(body, m, skeleton, structure_limb, regions, seg, log=print):
    """The skin's solid on the lattice (right half), over the full model `m`, the fold under its arm (_axilla), and as
    `_laid` gives them the metres outside of the skin it was made from, how far that went and its relief (None where it
    stayed)."""
    h, close = body.grid.h, subcutis.load()["close"][skeleton.body]
    lat = _lattice(body)
    occ = _groin(body, lat, _carved(body, body.inside, skeleton, structure_limb, log), log)
    off = way = stands = None
    if close:
        off, way, stands = _laid(body, m, skeleton, structure_limb, occ, seg, close, log)
        occ = _carved(body, off <= 0, skeleton, structure_limb, log)
    most = CLEAR + close * (LAID - CLEAR)
    distance = _distance(_drawn(body, m), h, most)
    padding = distance <= most
    x, y, z = (body.grid.centers(a) for a in range(3))
    for part, (cut, above, centre) in detail.cuts().items():  # towards the finer skin only as much as that keeps off
        own = detail.spec()["clear"][part]["rest"] / 1000
        rows = np.flatnonzero(np.abs(y - cut) < CUFF)
        clear = own + np.clip((cut - y[rows] if above else y[rows] - cut) / CUFF, 0, 1) * (most - own)
        round_ = np.hypot(x[:, None] - centre[0], z[None] - centre[2]) < graft.REACH[part]
        padding[:, rows] &= (distance[:, rows] <= clear[None, :, None]) | ~round_[:, None]
    for kind, block, away in regions:
        if kind == "hand":  # the back's padding would join neighbouring fingers
            padding[block] &= (distance[block] <= 0.00225) | (away > 0.015)
    occ |= padding
    fold = _axilla(body, occ, skeleton, structure_limb, log)
    del distance, padding
    occ = closed.largest(closed.fill_holes(occ))
    log(f"skin: {occ.sum() * h**3 * 1e3:.1f} litres within it (half body)")
    return occ, fold, off, way, stands


# ------------------------------------------------------------------------------------------------- the skin's mesh


def _symmetric(V, F):
    """(mirror map, vertex normals alike on both sides, on the midline in its plane) of a mesh its own mirror image.
    Its points on the midline are set right onto it, off which a move along smoothed normals takes them by a rounding:
    they would count as one of the sides."""
    mirror = closed.mirror_map(V)
    middle = mirror == np.arange(len(V))
    V[middle, 0] = 0.0
    N = meshops.vertex_normals(V, F)
    left = np.flatnonzero(V[:, 0] > 0)
    N[left] = N[mirror[left]] * [-1.0, 1.0, 1.0]
    N[middle, 0] = 0.0
    return mirror, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def _edges(F):
    """(directed edges (3n, 2) in the faces' order, the face of each)."""
    return np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2), np.repeat(np.arange(len(F)), 3)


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


def _following(V, F, lean):
    """The skin with every edge halved over whose middle its relief, by which normals N at points V lose
    `lean(V, N)`, leans otherwise than between its ends, and none long and thin: across a furrow such faces made the
    light ragged."""
    for _ in range(2):
        N = _symmetric(V, F)[1]
        edges, which = meshops.edges_of(F)
        (i, j), at = edges.T, lean(V, N)
        missed = lean((V[i] + V[j]) / 2, _unit(N[i] + N[j])) - (at[i] + at[j]) / 2
        split = (np.linalg.norm(V[i] - V[j], axis=1) > HALVED[0]) & (np.linalg.norm(missed, axis=1) > HALVED[1])
        V, F = meshops.halved(V, F, edges, which, split)
        V, F = meshops.evened(V, F, lean(V, meshops.vertex_normals(V, F)).any(axis=1))
        V = (V + V[closed.mirror_map(V)] * [-1, 1, 1]) / 2
    return V, F


def _apart(V, F, N, out, mirror):
    """The metres `out` that points of the skin go along their normals N, or less where two folds of it would come to
    cross, with what lies round them."""
    for _ in range(UNCROSS):
        moved = V + out[:, None] * N
        crossing = meshops.crossing(moved, F)
        if not len(crossing):
            return out
        there = np.zeros(len(V))
        there[crossing] = there[mirror[crossing]] = 1
        out = out * (1 - 0.5 * np.maximum(np.clip(3 * _diffuse(V, F, there, WIDE[1]), 0, 1), there))
    raise RuntimeError(f"The skin crosses itself at {(moved[crossing[:5]] * 1000).round(1).tolist()} mm")


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _right(V):
    """Points of either side as those of the right one."""
    return np.c_[-np.abs(V[:, 0]), V[:, 1:]]


def _wanted(V, F, segment, fine, skeleton):
    """(skin, fat): the thickness of the two layers under every vertex as measured, blended between segments."""
    area = np.bincount(F.ravel(), weights=np.repeat(meshops.face_areas(V, F) / 3, 3))
    targets = np.column_stack(subcutis.targets(V, area, segment, skeleton))
    return _diffuse(V, F, targets, np.where(fine, FINE_BLEND, subcutis.load()["blend"]) / np.sqrt(2)).T


def _thickness(body, seg, skeleton):
    """(V, F, metres of skin and fat as measured at every vertex, which of them are the arm's) round the source's skin,
    coarse: what outline.laid lays. `seg`: the segment of every voxel (subcutis.segments)."""
    inside = lattice.blocks(body.inside, THICK_COARSE)[0].mean(axis=(1, 3, 5)) >= 0.5
    pads = lattice.blocks(body.inside, THICK_COARSE)[1]
    lo = tuple((low - pad[0]) / THICK_COARSE for low, pad in zip(body.grid.lo, pads))
    V, F = closed.surface(voxel.Grid(lo, inside.shape, body.grid.h * THICK_COARSE), inside, [], lambda *_: None)
    segment = _under(body, V, meshops.vertex_normals(V, F), seg, -1)
    known = segment >= 0
    segment[~known] = segment[known][cKDTree(V[known]).query(V[~known])[1]]
    on_arm = np.isin(segment, [subcutis.SEGMENTS.index(name) for name in ("upper_arm", "forearm", "hand")])
    return V, F, _wanted(V, F, segment, np.zeros(len(V), bool), skeleton).sum(axis=0), on_arm


class _Beneath:
    """What the cover lies on: all drawn meshes of the full model."""

    def __init__(self, m):
        from . import rays

        self.points, _, _, self.faces = rays.joined(m)
        self.tree = meshops.triangle_tree(self.points, self.faces)

    def room(self, V):
        """Metres from points to the nearest triangle."""
        return np.array([self.tree.find_nearest(v)[3] for v in V])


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


def _refined(V, F, log):
    """Finer faces where the skin changes its colour."""
    before = len(F)
    for name in ("lips", "eyebrows", "nails"):
        for _ in range(2):  # halve what is too long of the faces on a border
            inside = detail.marks(_right(V))[name][F] > 0
            long = np.linalg.norm(V[F] - V[np.roll(F, 1, axis=1)], axis=2).max(axis=1)
            long = long > (FINE_EDGE if name == "lips" else 2 * FINE_EDGE)
            V, F = meshops.refine(V, F, np.isin(np.arange(len(V)), F[inside.any(1) & ~inside.all(1) & long]))
            V = (V + V[closed.mirror_map(V)] * [-1, 1, 1]) / 2
    log(f"{len(F) - before} triangles more round lips, brows and nails")
    return V, F


def _outlined(V, F, N, mirror, part, beneath, segment, fold, went, skeleton, log):
    """The skin of a carried body moved to its own outline (form.shaped). `fold`: how near every point is to the end of
    an armpit's fold, 1 there: evening out would draw it together. `went`: how much of the way it went from the
    carried skin to where it lies on what is beneath."""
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
    smooth = went[:, None] * V + (1 - went)[:, None] * smooth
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
    return form.shaped(V, F, n, mirror, moves, went, room, MIN_FAT, segment, skeleton, even, log)


@dataclasses.dataclass
class _Forms:
    """The short forms of the source's skin, but round the end of the fold where its arm lay against its trunk, and
    those of the muscle beneath the belly, neither where the thighs part: what points rise and what normals lose."""

    source: relief.Source | None
    belly: relief.Beneath | None
    apex: np.ndarray  # points along the end of the fold
    crotch: float  # the height at which the thighs part

    def __call__(self, V, N):
        if self.source is None:
            return [(np.zeros(len(V)), np.zeros(V.shape))] * 2
        off = cKDTree(self.apex).query(_right(V), workers=parallel.cores())[0]
        arm = (off - FOLD_PLAIN[0]) / (FOLD_PLAIN[1] - FOLD_PLAIN[0])
        thighs = np.maximum(np.abs(V[:, 0]), V[:, 1] - self.crotch) / THIGHS_ROUND
        arm, thighs = (t**2 * (3 - 2 * t) for t in np.clip([arm, thighs], 0, 1))
        return [(rise * far, tilt * far[:, None])
                for (rise, tilt), far in ((self.source(V, N), arm * thighs), (self.belly(V, N), thighs))]  # fmt: skip


def _made(log):
    """The skin (V, F) and by its points: the `part` of detail.PARTS each is of, whether it is `fine`, at a `limb_end`,
    `free` to take other weights, its `segment` (subcutis.SEGMENTS). Beside them the `forms` of its relief and points
    along the end of the armpit's fold (`apex`) and where that is `narrow`."""
    body = lite.Body()
    g = body.grid
    m = model.build(log)
    skeleton, limb = m.skeleton, m.structure_limb
    regions = lite.extremity_regions(body, skeleton, limb)
    seg = subcutis.segments(g, body.part, body.parts, body.label, limb, skeleton)
    occ, (*slit, apex, narrow), off, way, stands = skin_solid(body, m, skeleton, limb, regions, seg, log)
    del regions
    # a carried lattice has steps where neighbouring cells come from the same one of the source's
    rough, everywhere = closed.SMOOTH, []
    if form.spec():
        rough = TERRACES
        carried = np.ones(occ.shape, np.float32) if way is None else 1 - way
        everywhere = [(tuple(slice(0, n) for n in occ.shape), carried, rough)]
    V, F = closed.surface(body.grid, occ, everywhere, log, [tuple(slit), _between_thighs(body)], off)
    V, F, owner = graft.grafted(V, F, occ, g, rough, drawn_parts(body, m), log)
    del occ, slit, everywhere, off
    fold = cKDTree(apex)

    def region(P):
        """As `owner`, but that the skin round the end of a fold is a part of its own, the last."""
        part = owner(P)
        part[(part == 0) & (fold.query(_right(P), workers=parallel.cores())[0] < FOLD_WIDE)] = len(TRIANGLES) - 1
        return part

    beneath, belly, shown = _Beneath(m), None, subcutis.load()["relief"][skeleton.body]
    if stands:
        on = _under(body, V, meshops.vertex_normals(V, F), seg, -1) == subcutis.SEGMENTS.index("abdomen")
        belly = relief.Beneath(beneath.points, beneath.faces, V[on])
    forms = _Forms(stands, belly, apex, _crotch(body))

    def roughly(V, N):
        """The metres of relief that it is thinned with, so that its edges come to lie along the furrows, and what
        normals lose by it."""
        short, muscle = forms(V, N)
        return tuple(shown["others"]["short"] * a + shown["abdomen"]["beneath"] * b for a, b in zip(short, muscle))

    N = meshops.vertex_normals(V, F)
    N[np.abs(V[:, 0]) < 1e-9, 0] = 0.0  # what lies on the midline stays there, or the two sides do not close
    V = V + roughly(V, N)[0][:, None] * N
    V, F = _refined(*graft.lidded(*graft.thinned(V, F, region, TRIANGLES, log), log), log)
    own = breast.spec()
    if own:  # finer faces where she rises into breasts
        V, F = breast.finer(V, F, own)
    for _ in range(3):  # and at the navel
        for finer in (functools.partial(meshops.refine, longer=detail.spec()["navel"]["edge"] / 1000), meshops.evened):
            V, F = finer(V, F, detail.navel(V, meshops.vertex_normals(V, F))[1])
    # and where a raised arm draws the shoulder's top together between itself and the neck: its outline ran in steps
    beside, within, edge = CROWN
    crown = skeleton.positions[skeleton.index("upper_arm_r")] + beside
    V, F = meshops.refine(V, F, np.linalg.norm(_right(V) - crown, axis=1) < within, edge)
    V = (V + V[closed.mirror_map(V)] * [-1, 1, 1]) / 2
    V, F = _following(V, F, lambda V, N: roughly(V, N)[1])
    part = owner(V)
    fine, limb_end = part > 0, np.isin(part, (2, 3, 5))
    fine |= cKDTree(V[fine]).query(V)[0] < CUFF / 2  # and what leads up to them: no step where they begin
    mirror, N = _symmetric(V, F)
    # the relief waits until the skin has its place and is lit
    V = V + _apart(V, F, N, -roughly(V, N)[0], mirror)[:, None] * N
    mirror, N = _symmetric(V, F)
    vertex_seg = _under(body, V, N, seg, -1)
    if (vertex_seg < 0).any():
        raise RuntimeError("Cannot assign a thickness outside the body's lattice")
    near = np.clip(1 - fold.query(_right(V))[0] / SLIM, 0, 1)
    near = near**2 * (3 - 2 * near)  # evened out, the end of the armpit's fold is drawn together
    went = np.zeros(len(V)) if way is None else g.read(way, _right(V), 0.0)
    del way
    if went.any():
        moves, thick = went * (1 - near), _wanted(V, F, vertex_seg, fine, skeleton).sum(axis=0)
        V = outline.softened(V, thick * moves, moves, mirror, skeleton, functools.partial(_diffuse, V, F))
        mirror, N = _symmetric(V, F)
    if form.spec():  # as carried it has his shape
        V = _outlined(V, F, N, mirror, part, beneath, vertex_seg, near, went, skeleton, log)
        mirror, N = _symmetric(V, F)
    middle = np.mean([skeleton.positions[skeleton.index(name), 1] for name in ("neck_02", "head")])
    free = ~limb_end & ((part == 0) | (V[:, 1] < middle))  # over it hardly anything follows the shoulders
    return SimpleNamespace(V=V, F=F, part=part, fine=fine, limb_end=limb_end, free=free, segment=vertex_seg,
                           forms=forms, apex=apex, narrow=narrow)  # fmt: skip

"""The cover of the full model: the skin over it, the subcutaneous fat beneath, the hair, layers of their own (ADR 44).

BodyParts3D has the skin of its man (FJ2810), a closed shell about 2 mm thick, which the geometry stage fills to know
the inside of the body. The skin is the boundary of that inside on the lattice, the groin opened round the pubic
symphysis, so that it has no genitals, and parted where a limb only touches the trunk or the other leg. It is meshed as
the lighter model's surface is (closed.surface); head, hands and feet are put in from a lattice twice as fine (graft.py,
detail.py). Its weights follow the structures beneath it and blend along the surface across each joint. Its faces are
cut along the borders of eyes, lips, brows, nails and scalp, which have cells of their own. The hair is a third layer
that stands on it (hair.py).

The targets for the skin and fat come from measurements at some eighty points (rig/subcutis.yaml). The outline rounds
out where the layers need more space, on head, hands and feet only as far as the skin itself needs. In tight folds the
fat thins to what fits over the underlying structures. It is a closed shell for each of its depots (subcutis.depots),
cut along smooth borders between segments; eyes, lips, ears, nails and the tip of the nose have none beneath.

They take no part in the motion: placing the figure, its holds, balance, the carried motion and the checks of the four
layers do not see them.
"""

import dataclasses
import functools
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
    closed,
    detail,
    drape,
    form,
    generate,
    graft,
    hair,
    kept,
    lattice,
    lite,
    meshops,
    model,
    morphs,
    outline,
    parallel,
    plain,
    relief,
    shade,
    skin,
    subcutis,
    unfold,
    voxel,
)
from .paths import BODY, BUILD, build_of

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
FURROWS = 0.006  # metres over which it is evened out how deep a furrow may go
HALVED = 0.005, 0.1  # metres of an edge, and how far the relief leans otherwise over it, from which on it is halved
# metres along the skin over which the relief of one segment passes into the next one's, and over which the chest's ends
# below its lower border: that lies where the abdomen begins
PASSES, CHEST = 0.02, 0.03
BENEATH = 16  # the skin's weights: the mean of those of the full model's vertices this many nearest to each of its own
UNDER = 0.003  # metres under the skin where a vertex's or face's segment is read on the lattice
THICK_COARSE = 4  # voxels between the points at which the thickness is asked before there is a skin
MARGIN = 0.0008  # room for the surfaces between vertices, where a triangle can cut across a bulge
FINE_EDGE = 0.0015  # metres: longer edges are halved along the borders of the lips, twice that of brows and nails
FINE_MARGIN, FINE_BLEND = 0.0004, 0.004  # the same on the smaller triangles of head, hands and feet; metres over which
#                                          thicknesses and lifts blend there
FACE_CLEAR = 0.0003  # leave room for both surfaces to round to the compressed GLB's position grid
MIN_FAT = 0.00035  # keep the two faces distinct even where the fat is compressed
UNCROSS = 40  # rounds of thinning layers that cross
THIN_BODY = 0.0012  # and the skin of the body where two folds of it lie close together
SLIM = 0.05  # metres from the end of the armpit's fold within which the skin of the body gives way as well
FOLD_PLAIN = 0.02, 0.055  # and up to which it takes no relief, and from which on all: uneven it left the fat no place
THIN_SKIN = 0.0006  # what the skin of head, hands, feet and armpit keeps where there is little room over a muscle
FAIR = {"eyebrows": 20, "lips": 8}  # rounds of evening out a border's points along it, 6 for the others
FADES = (0.0, 0.5, 1.0)  # shares of the way over which the hair thins out at which lines run round it
HAIR_EDGE = 0.006  # metres: longer edges are halved there
EVEN = {"eyebrows": 0.0025, "lips": 0.0012}  # metres over which they are evened out before, with their single hairs
RISE = 0.002  # metres by which the finer skin rises at most over a muscle that its fat's faces would cut
FEATHER = 0.5  # the fat's thickness over the distance from its edge
BARE_ROUND = 0.012  # metres round eyes, lips and nose where the fat ends rather than that the skin rises over it
FAR_SHADE = 0.06  # metres over which what stands over the skin still shades it
OWN = 0.93  # share of its depth that a point of a layer keeps from the nearest place of the skin
# share of her fat that her outline makes room for wherever it goes by her measures: with none, a trace of it lay over
# the hip bones and beside the sacrum, where it is to be 6 to 8 mm thick; for all of it her waist would grow by 3 cm
OWN_ROOM = 0.64
# radii of a breast up to which the fat is the chest's, before the border is evened out, which brings it 0.15 nearer:
# the gland reaches to its edge and crossed the wall between chest and abdomen
OWNS = 1.3
LIGHT = 0.4  # how bright the darkest place of skin and fat is, of the palette's range
SOFT_SHADE = 1.2  # edge lengths over which the skin's shading is softened
WIDE = 0.005, 0.008  # metres of a point's longest edge from which on its normal is evened out, and from which on wholly
# metres that a point goes at most so that the faces themselves lie in that light: creases stay; and what going there
# costs beside a face that lies off it: a metre as much as one in so many metres
BUMP, STAYS = 0.001, 0.04
PIECE = 40  # faces: a piece of a depot smaller than this goes to the depot round it
BORDER = 0.015  # metres of the skin over which the depots' shares are evened out: how round their borders run


@dataclasses.dataclass
class Cover(model.Model):
    covered: dict = dataclasses.field(default_factory=dict)  # {structure the fat hides at rest: the depots over it}


def build(log=print, body=BODY):
    """The cover of a body as build/ holds it: a `Cover` with the layers `fat` and `skin` and their structures,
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


def _wide(V, F, fine):
    """How far a point of the skin lies among wide faces, 0 to 1; what is `fine` does not."""
    i, j = _edges(F)[0].T
    longest = np.zeros(len(V))
    np.maximum.at(longest, i, np.linalg.norm(V[i] - V[j], axis=1))
    wide = np.clip((longest - WIDE[0]) / (WIDE[1] - WIDE[0]), 0, 1) * ~fine
    return _diffuse(V, F, wide, WIDE[1]) * ~fine


def _calmed(V, F, N, fine, width):
    """The normals N evened over `width` metres of the surface where its faces are wide, or the light shows them and not
    the body's form: more and smaller faces only show more of its small bumps."""
    return _unit(_diffuse(V, F, N, np.sqrt(2) * width * _wide(V, F, fine)))


def _calm(V, F, N, mirror, fine, width):
    """The skin with its points moved along their normals N, by up to BUMP, so that its faces lie as `_calmed` lights
    them: RealityKit takes no normals for a mesh on joints but works them out from the posed surface."""
    across = np.tile(_unit(_calmed(V, F, N, fine, width)[F].sum(axis=1)), (3, 1))
    i, j = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).T
    row, span, area = np.arange(len(i)), V[i] - V[j], meshops.face_areas(V, F)
    counts = np.sqrt(np.tile(area, 3)) / np.maximum(np.linalg.norm(span, axis=1), 1e-5)
    rises = [np.einsum("ij,ij->i", across, a) * counts for a in (N[i], N[j], span)]
    asked = coo_matrix((np.r_[rises[0], -rises[1]], (np.r_[row, row], np.r_[i, j])), shape=(len(i), len(V))).tocsr()
    size = np.bincount(F.ravel(), np.repeat(area / 3, 3), len(V))
    out = spsolve((asked.T @ asked + diags(size / STAYS**2)).tocsc(), -asked.T @ rises[2])
    out = BUMP * np.tanh((out + out[mirror]) / 2 / BUMP) * _wide(V, F, fine)
    return V + _apart(V, F, N, out, mirror)[:, None] * N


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


def _ahead(V, F, N, far=0.02):
    """Metres from the points of a skin along their ways out N to the skin before them, in the armpit the other side of
    its fold; endless where there is none within `far`."""
    tree = meshops.triangle_tree(V, F)
    off = [tree.ray_cast(v + 1e-6 * n, n, far)[3] for v, n in zip(V, N)]
    return np.array([np.inf if d is None else d for d in off])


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
    # That of a body with an outline of its own keeps its measures but where they leave less than OWN_ROOM of its fat.
    asked = np.maximum((OWN_ROOM if form.spec() else 1) * (fat - slim * (fat - MIN_FAT)), MIN_FAT)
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
    mirror = closed.mirror_map(V)
    midline = mirror == np.arange(len(V))
    return skin.mirrored_influences(W, mirror, (V[:, 0] > 0) & ~midline, midline, skeleton)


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


def _marked(V, F, by_id):
    """The skin cut along the borders of what has a colour of its own (detail.marks), and along lines within the hair's
    edge so that it passes evenly into its colour: (B, faces, the cell of each, how far the points have that
    colour (hair.share))."""
    grown = hair.share(_right(V))
    fades = np.unique(F[(grown[F].max(axis=1) > 0) & (grown[F].min(axis=1) < 1)])
    _, F, pairs = meshops.refine(V, F, np.isin(np.arange(len(V)), fades), HAIR_EDGE, pairs=True)
    halves = np.full(pairs.size, 0.5), (np.arange(len(pairs)).repeat(2), pairs.ravel())
    B = vstack([identity(len(V)), coo_matrix(halves, (len(pairs), len(V)))]).tocsr()
    cell = np.full(len(F), by_id["skin"].cell)
    for name, on in (("skin_head", "skin"), ("lips", "skin_head"), ("eyebrows", "skin_head"), ("nails", "skin"),
                     ("eye_front", "skin_head"), ("iris_front", "eye_front"),
                     ("pupil_front", "iris_front")):  # fmt: skip
        P = B @ V
        inside = P[:, 1] - plain.seam() if name == "skin_head" else detail.marks(_right(P))[name]
        if name in EVEN:  # hairs and creases of the source's meshes
            inside = _diffuse(P, F, inside, EVEN[name])
            inside = (inside + inside[closed.mirror_map(P)]) / 2
        inside = np.round(inside, 8)  # so that twins on a border fall on the same side of it
        more, F, owner, source = _cut_faces(P, F, np.column_stack([np.zeros(len(inside)), inside]))
        own = (owner == 1) & (cell[source] == by_id[on].cell)
        B, cell = more @ B, np.where(own, by_id[name].cell, cell[source])
        if name != "skin_head":  # its border is level as it is
            B = _faired(B @ V, F, own, len(P), FAIR.get(name, 6)) @ B
    head, grown = by_id["skin_head"].cell, hair.share(_right(B @ V))
    grown[np.setdiff1d(np.arange(len(grown)), F[cell == head])] = -1
    for level in FADES:
        P, before = B @ V, len(grown)
        more, F, owner, source = _cut_faces(P, F, np.column_stack([np.zeros(before), np.round(grown - level, 8)]))
        grown, cell = more @ grown, cell[source]
        grown[before:] = level
        if level == 0:
            cell = np.where((owner == 1) & (cell == head), by_id["scalp"].cell, cell)
        B = _faired(more @ P, F, owner == 1, before, FAIR["lips"]) @ more @ B
    return B, F, cell, np.clip(grown, 0, 1)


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


def _by_segment(V, F, segment, shown, key):
    """What `shown` (`relief` in rig/subcutis.yaml) says of the segments, passing evenly from one into the next."""
    said = [shown.get(name, shown["others"]).get(key, 0) for name in subcutis.SEGMENTS]
    chest, abdomen = (subcutis.SEGMENTS.index(name) for name in ("chest", "abdomen"))
    front = segment == chest
    value = _diffuse(V, F, np.array(said, float)[np.where(front, abdomen, segment)], PASSES)
    reach = np.clip(_diffuse(V, F, front.astype(float), CHEST) / 0.2, 0, 1)
    return value + reach**2 * (3 - 2 * reach) * (said[chest] - value)


def _relief(V, F, N, segment, forms, source, shown, own):
    """The relief that a skin (V, F) with the ways out N is to take: metres that its points rise, those of the short
    forms among them, and what the normals lose by these. `forms`: the short ones of the source's skin and of the muscle
    beneath, as strong as there; `source`: that skin (relief.Source); `own`: her breasts, which have none."""
    (rise, tilt), (muscle, slope) = forms
    many, much, whole = (_by_segment(V, F, segment, shown, key) for key in ("short", "beneath", "whole"))
    asked = short = many * rise + much * muscle
    tilt = many[:, None] * tilt + much[:, None] * slope
    if whole.any():
        off, alike = source.over(V, N)
        trunk = np.isin(segment, [subcutis.SEGMENTS.index(name) for name in subcutis.TRUNK])
        sure = trunk * alike * np.clip((relief.SURE[1] - np.abs(off)) / (relief.SURE[1] - relief.SURE[0]), 0, 1)
        off = off - relief.level(functools.partial(_diffuse, V, F), sure, off)
        asked = short + whole * (alike * off - rise)
    if own:
        foot = breast.footprint(V, own, np.ones(len(V), bool))
        beside = np.where(foot["front"], np.clip((foot["s"] - 1) / 0.3, 0, 1), 1.0)
        asked, short, tilt = asked * beside, short * beside, tilt * beside[:, None]
    return asked, short, tilt


def _assemble(log):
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

    beneath, shown = _Beneath(m), subcutis.load()["relief"][skeleton.body]
    if stands:
        on = _under(body, V, meshops.vertex_normals(V, F), seg, -1) == subcutis.SEGMENTS.index("abdomen")
        belly = relief.Beneath(beneath.points, beneath.faces, V[on])

    def forms(V, N):
        """The short forms of the source's skin, but round the end of the fold where its arm lay against its trunk, and
        those of the muscle beneath the belly, neither where the thighs part: what points rise and what normals lose."""
        if stands is None:
            return [(np.zeros(len(V)), np.zeros(V.shape))] * 2
        arm = (fold.query(_right(V), workers=parallel.cores())[0] - FOLD_PLAIN[0]) / (FOLD_PLAIN[1] - FOLD_PLAIN[0])
        thighs = np.maximum(np.abs(V[:, 0]), V[:, 1] - _crotch(body)) / THIGHS_ROUND
        arm, thighs = (t**2 * (3 - 2 * t) for t in np.clip([arm, thighs], 0, 1))
        return [(rise * far, tilt * far[:, None])
                for (rise, tilt), far in ((stands(V, N), arm * thighs), (belly(V, N), thighs))]  # fmt: skip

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
    by_id = {s.id: s for s in catalog.load() if s.layer in catalog.COVER}

    def layer(name, V, N, F, joints, weights, cells, occlusion):
        log(f"{name}: {len(F)} triangles, {len(V)} vertices")
        return model.Layer(name, V.astype(np.float32), N.astype(np.float32), model.uv_for(cells, occlusion),
                           joints, weights, F.astype(np.uint32), cells, occlusion)  # fmt: skip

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
        V = _outlined(V, F, N, mirror, part, _Beneath(m), vertex_seg, near, went, skeleton, log)
        mirror, N = _symmetric(V, F)
    middle = np.mean([skeleton.positions[skeleton.index(name), 1] for name in ("neck_02", "head")])
    free = ~limb_end & ((part == 0) | (V[:, 1] < middle))  # over it hardly anything follows the shoulders
    W = _beneath(V, F, N, mirror, m, limb_end)
    measured = _wanted(V, F, vertex_seg, fine, skeleton).sum(axis=0)

    def raised(*on):
        return parallel.tmap(lambda spec: outline.Raised(m, spec, V, F, W, measured, *on), unfold.poses())

    laid = raised()
    W = drape.fitted(V, F, W, _diffuse(V, F, W, drape.REACH), mirror, m, free, log, laid=laid, thick=measured)
    V = unfold.evened(V, F, W, mirror, m, beneath.room, THIN_SKIN + MIN_FAT + FINE_MARGIN, log)
    mirror, N = _symmetric(V, F)
    calm = subcutis.load()["light"][skeleton.body] / 1000
    V = _calm(V, F, N, mirror, fine, calm)
    mirror, N = _symmetric(V, F)
    rise, tilt = np.zeros(V.shape), np.zeros(V.shape)
    if stands:
        dermis, fat = _wanted(V, F, vertex_seg, fine, skeleton)
        asked, short, tilt = _relief(V, F, N, vertex_seg, forms(V, N), stands, shown, own)
        asked = (asked + asked[mirror]) / 2
        down = beneath.room(V) - dermis - _by_segment(V, F, vertex_seg, shown, "leaves") * fat
        down = _diffuse(V, F, np.maximum(np.minimum(down, down[mirror]), 0), FURROWS)
        # the fold of the armpit stays open, by a limit that does not jump from point to point
        up = np.clip((_ahead(V, F, N) - unfold.APART) / 2, 0, dermis + fat)
        up, (i, j) = np.minimum(up, up[mirror]), _edges(F)[0].T
        least = up.copy()
        np.minimum.at(least, i, up[j])
        up = np.minimum(up, np.maximum(_diffuse(V, F, least, FURROWS), 0))
        taken = _apart(V, F, N, asked * relief.within(asked, down, up), mirror)
        share = taken / np.where(asked == 0, 1, asked)
        V, rise, tilt = V + taken[:, None] * N, (share * short)[:, None] * N, share[:, None] * tilt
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
        inside = (foot["s"][F] < OWNS).all(axis=1) & foot["front"][F].all(axis=1)
        faces[inside] = [sid for sid, _ in subcutis.depots()].index("subcutaneous_fat_chest")
    B, Fc, depot = _smooth_borders(V, F, faces, mirror)
    del seg
    covered = np.isin(np.arange(len(V)), Fc[depot >= 0])
    slim = np.where(fine, 0, np.clip(1 - cKDTree(np.concatenate([apex, narrow])).query(_right(V))[0] / SLIM, 0, 1))
    V, n, dermis, thick, stuck = _fit(V, F, wanted, covered, fine, round_ | (part == 5), slim, beneath)
    B, Fc, depot = _uncrossed(V, F, n, dermis, thick, fine, faces, stuck, mirror, log)
    covered = np.isin(np.arange(len(V)), Fc[depot >= 0])
    sunk = np.maximum(-(rise * n).sum(axis=1), 0)  # the furrow of the belly's middle deepens the navel by as much
    into = covered * np.clip(detail.navel(V, n)[0] - sunk, 0, np.maximum(thick - MIN_FAT, 0))
    V, thick = V - n * into[:, None], thick - into  # the fat behind the navel gives way
    outer = V - n * dermis[:, None]
    inner = outer - n * thick[:, None]
    _log_room(beneath.room(V), dermis, thick, vertex_seg, covered, log)
    mirror, N = _symmetric(V, F)
    gland, ribs, held = None, np.zeros(len(V)), np.zeros(len(V))
    if own:
        flat = V
        V, outer, W, gland, ribs, held = _breasts(V, F, N, W, outer, inner, mirror, m, own, log)
        mirror, N = _symmetric(V, F)
        free &= ribs < 1  # what goes wholly with the ribs; at its border the skin gives way evenly
        laid = raised(F[(np.linalg.norm(V - flat, axis=1) > breast.STANDS)[F].all(axis=1)])  # over them as well
    W = morphs.remixed(V, F, W, free, held, mirror, skeleton, functools.partial(_diffuse, V, F), log)
    W = drape.fitted(V, F, W, _diffuse(V, F, W, drape.REACH), mirror, m, free, log, drape.AGAIN, laid, measured)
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
    even = V - rise  # without the short forms, whose light is not taken from the faces
    _, along = _symmetric(even, F)
    lit = _calmed(even, F, unfold.lit(even, F, along, W, exposure, skeleton), fine, calm)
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

    moves, light, inward = morphs.fitted(even, F, [lit, n], W, held, mirror, skeleton, log)
    lit = _unit(lit - tilt)

    out = Cover(skeleton)
    turned = (lit != N).any(axis=1)
    parts = _fat_shells(F, B, Fc, depot, outer, inner, by_id, gland, log, (B @ lit, B @ turned > 0))
    fat = np.concatenate([p[3] + off for p, off in zip(parts, np.cumsum([0] + [len(p[1]) for p in parts[:-1]]))])
    source = np.concatenate([p[4] for p in parts])  # points of the cut skin; the gland's are its first, the vertices
    joints, weights = _influences(B @ V, B @ W, skeleton)
    out.layers["fat"] = layer("fat", np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]),
                              fat, joints[source], weights[source],
                              np.concatenate([np.full(len(p[1]), p[0].cell, np.uint16) for p in parts]),
                              (B @ shading)[source].astype(np.float32))  # fmt: skip
    under = out.layers["fat"]  # its points stay as deep under the skin, along the way in that the morphs turn
    deep = np.einsum("ij,ij->i", (B @ V)[source] - under.V, _unit(B @ n)[source])[:, None, None]
    faces_out = np.sign(np.einsum("ij,ij->i", under.N, (B @ lit)[source]))[:, None, None]
    under.morphs = morphs.of_layer(skeleton, _at(B, moves)[source] - deep * _at(B, inward)[source],
                                   faces_out * _at(B, light)[source])  # fmt: skip
    marks, faces, cell, grown = _marked(V, F, by_id)
    cut = marks @ V, faces, cell, marks @ W, marks @ shading
    morphed = _at(marks, moves), _at(marks, light)
    out.layers["skin"] = _skin_layer(*cut, by_id, skeleton, layer, (marks @ lit, marks @ turned > 0), grown, morphed)
    log(f"fat: {sum(meshops.volume(p[1], p[3]) for p in parts) * 1e3:.1f} litres in all")
    out.instances = [model.Instance(s.id, s, s.cell, "m", len(Fs)) for s, _, _, Fs, _ in parts]
    out.covered = coverage(m, out)
    log(f"the fat hides {len(out.covered)} of the full model's {len(m.instances)} structures at rest")
    if gland is not None:  # inside the breast: the chest's fat hides it
        out.covered["mammary_gland"] = ["subcutaneous_fat_chest"]

    def beneath_(V, F, N):
        return _beneath(V, F, N, closed.mirror_map(V), m, np.zeros(len(V), bool))

    def light(P, n, V, F):
        return LIGHT + (1 - LIGHT) * shade.among(P, n, meshops.triangle_tree(V, F), FAR_SHADE, 96)

    def influences(V, W):
        return _influences(V, W, skeleton)

    tools = SimpleNamespace(layer=layer, beneath=beneath_, influences=influences, light=light)
    quiet = plain.build(body, _lattice(body), m, *cut, morphed, by_id, tools)
    out.layers["hair"] = _hair_layer(*cut[:4], quiet.layers["head_skin"], by_id, skeleton, layer)
    cells = np.concatenate([la.cell[la.F[:, 0]] for la in (out.layers["skin"], out.layers["hair"])])
    out.instances += [model.Instance(s.id, s, s.cell, "m", int((cells == s.cell).sum())) for s in by_id.values()
                      if s.layer != "fat"]  # fmt: skip
    return out, quiet


def _at(cut, values):
    """Values (n, ...) of a mesh's points at those of the mesh cut from it."""
    return (cut @ values.reshape(len(values), -1)).reshape(-1, *values.shape[1:])


def _fat_shells(F, B, Fc, depot, outer, inner, by_id, gland, log, lit):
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


def _skin_layer(P, faces, cell, W, shading, by_id, skeleton, layer, lit, grown, morphed):
    """The skin's layer from its faces as cut by colour (_marked). Along a border of two colours the points are there
    twice; the eye's face meets the lids at an edge, so that each side keeps its own normals. `lit` as `_fat_shells`
    takes it, `grown` as _marked gives it; `morphed`: what the morphs add to the points and to their normals."""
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
    N = _relit(N, lit[0][point], lit[1][point])
    sid = _names(cells, by_id)
    tone = detail.tones(P, faces, point, sid, N, shading[point], grown, skeleton)
    made = layer("skin", P[point], N, corners.reshape(-1, 3), joints[point], weights[point], cells,
                 tone.astype(np.float32))  # fmt: skip
    made.morphs = morphs.of_layer(skeleton, *(values[point] for values in morphed))
    return made


def _names(cells, by_id):
    """The structure of each palette cell of an array."""
    names = {s.cell: sid for sid, s in by_id.items()}
    found, which = np.unique(cells, return_inverse=True)
    return np.array([names[int(c)] for c in found])[which.reshape(-1)]


def _hair_layer(P, faces, cell, W, head, by_id, skeleton, layer):
    """The hair on the skin as cut by colour (hair.py); `head`: the layer of the head's skin without a face."""
    smooth = head.V.astype(np.float64), head.F.astype(np.int64)
    V, N, F, weights, sid, tone = hair.grown(P, faces, _names(cell, by_id), W, smooth, skeleton)
    cells = np.array([by_id[s].cell for s in sid], np.uint16)
    return layer("hair", V, N, F, *skin.top_influences(weights, skeleton.parents), cells, tone.astype(np.float32))


def _breasts(V, F, N, W, outer, inner, mirror, m, own, log):
    """Raise her skin and the fat's outer face into breasts as deep as `own` asks, give what lies over the ribs their
    weights and find the gland inside. Returns (skin, the fat's outer face, weights, (gland's outer face, its inner
    face, its faces), how much of its weights every point has from the ribs so)."""
    skeleton = m.skeleton
    arm = np.flatnonzero(skin._limbs(skeleton) == 1 + list(skeleton.config["limbs"]).index("upper_arm"))
    left = np.flatnonzero(V[:, 0] > 0)
    trunk = W[:, arm].sum(axis=1) < 0.5
    trunk[left] = trunk[mirror[left]]  # alike on both sides, where the weights of a vertex at the armpit differ
    d = breast.directions(V, F, N, own)
    target, before = breast.depth_target(own), breast.bust(V, F, trunk, own)
    room = np.linalg.norm(outer - inner, axis=1) - MIN_FAT
    place, breadth = own, own["breadth"] * np.ptp(V[:, 1])
    for _ in range(8):  # it rises outwards: its foot goes so far in that the bust points come to stand at their breadth
        foot = breast.footprint(V, place, trunk)
        chest = np.maximum(breast.filled(V, F, d, foot), -np.maximum(room, 0))  # taken off no further than fat allows
        projection = breast.calibrate(V + d * chest[:, None], F, d, foot, trunk, own, target)
        raised = V + d * (chest + breast.heights(foot, projection))[:, None]
        off = breast.apart(raised, foot) - breadth
        if abs(off) < 0.0005:
            break
        place = place | {"breadth": place["breadth"] - off / np.ptp(V[:, 1])}
    share = breast.weight_share(foot)
    raised[left] = raised[mirror[left]] * [-1, 1, 1]  # alike on both sides, to the last bit
    outer = outer + (raised - V)  # the fat's face rises with the skin; its inner face stays at the muscles
    W = W * (1 - share)[:, None] + breast.carried(V, m, foot, own) * share[:, None]
    after = breast.bust(raised, F, trunk, own)
    top, bottom, faces, volume, whole = breast.gland(raised, inner, F, foot, own)
    for face in (top, bottom):
        face[left] = face[mirror[left]] * [-1, 1, 1]
    feet = place["breadth"] * np.ptp(V[:, 1])
    log(f"breasts: bust points {(breadth + off) * 1000:.1f} mm apart, risen from places {feet * 1000:.1f} mm apart")
    log(f"breasts: projection {projection * 1000:.1f} mm for a bust {target * 1000:.1f} mm deep; bust depth "
        f"{before[0] * 1000:.1f} -> {after[0] * 1000:.1f} mm, tape {before[1] * 1000:.1f} -> {after[1] * 1000:.1f} mm; "
        f"each {whole / 2e-6:.0f} cm3 over the muscles, {(meshops.volume(raised, F) - meshops.volume(V, F)) / 2e-6:.0f}"
        f" raised; each gland {volume / 2e-6:.0f} cm3 ({volume / whole:.0%})")  # fmt: skip
    return raised, outer, W, (top, bottom, faces), share, breast.held(foot)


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

    V = np.concatenate([pose.skinned(la, matrices) for la in layers])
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
    from . import parallel, pose

    inner = drawn_under_fat(m, cover, patches)
    fat = _depots(cover)
    left = bare(fat, inner, m.skeleton)

    def one(q):
        matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q))
        skin_ = through(cover.layers["skin"], [], matrices)
        fat_ = through(fat, inner, matrices, left)
        return tuple(a / max(b, 1) for a, b in (skin_, fat_))

    return dict(zip(frames, parallel.tmap(one, list(frames.values()))))


def drawn_out(skin, matrices):
    """What a pose, given by skin matrices, does to the skin: the shares of its area at rest that it draws out to over
    twice and to over three times their length, and of what is seen of it from the directions an app views from
    (rays.VIEWED) the shares lit as if it looked over 60 degrees elsewhere than it does, and met from its inside."""
    from . import pose, rays

    V, F = skin.V.astype(np.float64), skin.F.astype(np.int64)
    P, N = pose.skinned(skin, matrices), pose.morphed(skin, matrices)[1]
    area, most = meshops.face_areas(V, F), meshops.stretches(V, P, F)[:, 0]
    turns = np.einsum("nk,nkij->nij", skin.weights, matrices[skin.joints][:, :, :3, :3])  # as a viewer turns a normal
    lit = _unit(_unit(np.einsum("nij,nj->ni", turns, N))[F].sum(axis=1))
    looks = _unit(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]))
    askew = (lit * looks).sum(axis=1) < 0.5
    seen, inside = (
        np.concatenate(a) for a in zip(*(rays.first_hits(P, F, d, rays.STEP) for d in rays.DIRECTIONS[rays.VIEWED]))
    )
    stretched = (float(area[most > times].sum() / area.sum()) for times in (2, 3))
    return *stretched, float(askew[seen].mean()), float(inside.mean())

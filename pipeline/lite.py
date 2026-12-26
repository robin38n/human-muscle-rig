"""The lighter model: one closed surface over the body, each face carrying the cell of the structure beneath it.

The surface is the boundary of the body's solid on the geometry stage's lattice (ADR 13.4): the voxels of
every structure, the head, and the body cavities. Hands and feet are their own structures closed up, with fingers
of flesh and a front of the foot that hints at the toes, the head is set back where it meets the neck, and a limb
parts from what it only touches. The skin weights follow the full model's chain (ADR 13.6).
"""

import pickle

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import ConvexHull, cKDTree
from skimage import measure

from . import catalog, geometry, kept, meshops, model, parallel, rig, shade, skin, strung, voxel
from .paths import BODY, BUILD, build_of

TRIANGLES = 36_750  # the whole surface after decimation
EXTREMITY_TRIANGLES = 5_000  # of them in both hands and feet
COARSE = 2  # cavities and limb contacts are worked out on a lattice this many times coarser
CAVITY = 0.025  # free space this far under the skin and nearly out of its sight is a body cavity, filled
SIGHT_RAYS, SIGHT_STEPS = 64, 40  # lines that look for the skin from there, and their length in 5 mm steps
SIGHT_SHARE = 0.1  # a cavity sees the skin along at most this share of them
GAP = 0.005  # carved where a limb touches the trunk or the other leg away from its joint; 2.5 mm smooth over again
CLOSE = {"hand": 0.004, "foot": 0.0075}  # radius that closes the gaps between the structures of hands and feet
LIMB = {"hand": "upper_arm", "foot": "thigh"}  # the limbs of joints.yaml they belong to
BLEND = 0.025  # metres up forearm and shin over which that closing fades out
TIP_PERCENTILE = 90  # a phalanx is as wide as this percentile of its half-widths, near its base or its tip
FINGER_SOFT = 0.002  # fingers are as wide as their bones and this much more all round
TOE_SOFT = 0.004  # so are the toes that the front of the foot hints at
TOE_GROOVE = 0.004  # the front of the foot between two toes lies this far under their tops
TOE_NOTCH = 0.008  # and ends up to this far behind their tips
TOE_ROUND = 0.004  # edges of the front of the foot rounded to this radius
NECK = 0.3  # near the neck the head stands out from the muscles by at most this share of its height above them
NECK_LAYER = 0.015  # the outer layer of the head that may be set back
CREVICE = 0.0035  # gaps between structures up to twice this wide are filled
RELAX = 6  # rounds of relaxing the notches that decimation folds into narrow grooves
SMOOTH = 0.8  # Gaussian sigma in voxels of the surface's distance field, as the geometry stage
SMOOTH_HEAD = 4.5  # as the head's in the catalog
SMOOTH_EXTREMITY = 1.4  # hands and feet
CELL_DEPTH = 0.008  # a face takes the first structure this deep along its inward normal
MIN_REGION = 6  # faces a region of one cell needs, else it takes its neighbour's
# structures without a cell of their own: they come to the surface on a square centimetre that no view shows, in the pit
# above the collarbone and beside her breastbone, and its faces go to their neighbours
UNSEEN = frozenset({"intercostals", "costal_cartilage"})
MAJORITY = 2  # rounds of the majority filter over the cell borders
SEEN_DIRECTIONS, SEEN_STEP = 100, 0.002  # rays at rest, from these directions and their mirror images, this far apart
WEIGHT_ROUNDS = 4  # rounds of evening out the weights over the surface
TAKEN = 3  # points of the full model's muscle from which a point of the surface over it takes its weights
BORDER_REACH = 0.004  # metres from a cell border over which the line between structures fades
PAD = 16  # mirrored slices beyond the midline, so the smoothing sees the left side
SLIT_ROUND = 0.004  # metres: how round the edges are along which a slit opens


def build(log=print, body=BODY):
    """The lighter model of a body, as build/ holds it: assembled anew when something its assembly used has changed
    (kept.apart)."""
    folder = build_of(body)
    stored = folder / "lite.pkl"
    kept.apart("lite", "lite._store", [stored], log, body)
    return pickle.loads(stored.read_bytes())


def _store():
    (BUILD / "lite.pkl").write_bytes(pickle.dumps(_assemble(print), protocol=pickle.HIGHEST_PROTOCOL))


def surfaced(log=print, body=BODY):
    """The surface of a body's lighter model with its cells and its shade (`_surfaced`), kept by itself (kept.apart):
    most of the work, and as it asks nothing of the full model it is done beside that one."""
    rig.frame(log, body)
    stored = build_of(body) / "surface.pkl"
    kept.apart("surface", "lite._store_surface", [stored], log, body, tight=True)
    return pickle.loads(stored.read_bytes())


def _store_surface():
    (BUILD / "surface.pkl").write_bytes(pickle.dumps(_surfaced(print), protocol=pickle.HIGHEST_PROTOCOL))


class Body:
    """The saved lattice with what the lighter model needs to know about it."""

    def __init__(self):
        self.grid, self.label, self.inside, self.part, self.parts, ids = geometry.load_body()
        self.structures = {s.id: s for s in catalog.load()}
        self.ids = [""] + [str(i) for i in ids]  # by lattice label
        self.number = {sid: i for i, sid in enumerate(self.ids) if sid}
        self.solids = geometry.load_solids()
        layer = [self.structures[sid].layer if sid else "" for sid in self.ids]
        self.is_bone = np.array([name == "bones" for name in layer])
        group = [self.structures[sid].group if sid else "" for sid in self.ids]
        # hands and feet: where the nearest bone is one of theirs
        self.extremity = {kind: np.array([g == kind for g in group]) & self.is_bone for kind in ("hand", "foot")}
        self.shown = np.array(
            [not sid or ("lite" in self.structures[sid].variants and sid not in UNSEEN) for sid in self.ids]
        )
        self._smooth_forms()

    def _smooth_forms(self):
        """The lattice as this model has it: what only the full model has (the face, the eyes, the small parts of hand
        and foot) gives its voxels to the smooth form over it, the head, or leaves them free."""
        apart = np.array([bool(sid) and "lite" not in self.structures[sid].variants for sid in self.ids])
        self.label = np.where(apart[self.label], 0, self.label).astype(self.label.dtype)
        for sid, (grid, mask) in self.solids.items():
            at = tuple(np.argwhere(mask).T + np.subtract(grid.lo, self.grid.lo)[:, None])
            at = tuple(i[self.inside[at] & (self.label[at] == 0)] for i in at)
            self.label[at] = self.number[sid]

    def window(self, mask_or_box, margin):
        """Slices of the lattice around a region (a boolean mask or index corners), widened by `margin` metres."""
        if isinstance(mask_or_box, tuple):
            lo, hi = mask_or_box
        else:
            idx = np.nonzero(mask_or_box)
            lo, hi = np.array([i.min() for i in idx]), np.array([i.max() + 1 for i in idx])
        pad = int(np.ceil(margin / self.grid.h))
        lo, hi = np.maximum(np.asarray(lo) - pad, 0), np.minimum(np.asarray(hi) + pad, self.label.shape)
        return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))

    def sub(self, block):
        """Grid of a block of the lattice given by slices."""
        return voxel.Grid(tuple(int(g + s.start) for g, s in zip(self.grid.lo, block)),
                          tuple(s.stop - s.start for s in block), self.grid.h)  # fmt: skip


# ------------------------------------------------------------------------------------------------- solid


def _head(body, occ):
    """Put the head's solid into `occ`, set back where it meets the neck.

    Over the neck the full model's head is a rim lying on the muscles and the base of the skull. Here its outer
    layer may stand out from them only by NECK times its height above the tissue below the head, so that neck and
    head meet flush; over the jaw it keeps its padding. Returns the block of the lattice around the head and the
    weight of the head's smoothing in it.
    """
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
    above = voxel.distance(soft & ~head) * h  # height above the neck and what lies round it
    outer = voxel.distance(~head, NECK_LAYER / h + 1) * h < NECK_LAYER
    kept = head & ~(outer & (on_other < on_jaw) & (on_other > NECK * above))
    region = occ[block]
    region[(label == body.number["head"]) & ~kept] = False
    region |= kept
    # the head is smoothed as strongly as the full model's, fading out towards the neck
    # (all of it up to 8 mm outside, so that the head's surface is the smooth one throughout)
    weight = np.clip(above / 0.02, 0, 1) * np.clip(3 - voxel.distance(kept, 0.012 / h + 1) * h / 0.004, 0, 1)
    return block, voxel.smoothed(weight.astype(np.float32), 2.0)


def extremity_regions(body, skeleton, structure_limb):
    """[(kind, block, metres from its region)] of hands and feet: where the nearest bone is one of theirs and the
    nearest structure belongs to its limb (not the thigh beside the hand)."""
    limbs = list(skeleton.config["limbs"])
    out = []
    for kind, radius in CLOSE.items():
        bones = body.extremity[kind][body.label]
        block = body.window(bones, BLEND + 2 * radius + 0.01)
        label, part = body.label[block], body.part[block]
        nearest = ndimage.distance_transform_edt(part == 0, return_distances=False, return_indices=True)
        own = body.extremity[kind][label[tuple(nearest)]]
        nearest = ndimage.distance_transform_edt(label == 0, return_distances=False, return_indices=True)
        own &= structure_limb[label[tuple(nearest)]] == limbs.index(LIMB[kind]) + 1
        del nearest
        out.append((kind, block, (voxel.distance(own) * body.grid.h).astype(np.float32)))
    return out


def _extremities(body, occ, skeleton, structure_limb):
    """Close the gaps between the structures of hands and feet, fading out up forearm and shin; the front of the
    foot hints at the toes instead of having them.

    Returns [(kind, block, distance from its region (extremity_regions), smoothing weight)] and (block, fingers):
    the hand's fingers, to be added once the crevices are closed, which would join them.
    """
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
    """{part key: (base, tip, half-width at the base, at the tip)} of the phalanges of `bones` (hand_bones or
    foot_bones) in `block`, the base being the end nearer `root`; a half-width is the TIP_PERCENTILE of the
    voxels' distances from the bone's axis over that half of it."""
    h, g, part = body.grid.h, body.sub(block), body.part[block]
    out = {}
    for k, (sid, key) in enumerate(body.parts, start=1):
        if sid != bones or key[:2] not in ("PP", "MP", "DP"):
            continue
        P = g.world(np.argwhere(part == k))
        c = P.mean(axis=0)
        a = np.linalg.svd(P - c, full_matrices=False)[2][0]  # along the bone
        t = (P - c) @ a
        if np.linalg.norm(c + a * t.max() - root) < np.linalg.norm(c + a * t.min() - root):
            a, t = -a, -t
        across = np.linalg.norm(P - c - t[:, None] * a, axis=1)
        near = t < np.median(t)
        widths = [np.percentile(across[sel], TIP_PERCENTILE) + h / 2 for sel in (near, ~near)]
        out[key] = (c + a * t.min(), c + a * t.max(), *widths)
    return out


def _round_cone(g, shape, start, end, r0, r1):
    """(window, mask) in a block of grid `g` and `shape`: the spheres swept from `start` with radius r0 to `end`
    with radius r1."""
    reach = max(r0, r1) + g.h
    lo = np.maximum(np.floor(g.index(np.minimum(start, end) - reach)).astype(int), 0)
    hi = np.minimum(np.ceil(g.index(np.maximum(start, end) + reach)).astype(int) + 1, shape)
    window = tuple(slice(i, j) for i, j in zip(lo, hi))
    X = g.world(np.stack(np.meshgrid(*[np.arange(i, j) for i, j in zip(lo, hi)], indexing="ij"), axis=-1))
    d = end - start
    s = np.clip((X - start) @ d / max(d @ d, 1e-12), 0, 1)
    return window, np.linalg.norm(X - start - s[..., None] * d, axis=-1) <= r0 + (r1 - r0) * s


def _fingers(body, block, wrist):
    """Mask of the fingers and the thumb in `block`, from their first phalanx on: round cones from joint to joint,
    each as wide as the base of its bone and FINGER_SOFT more, the last ending round at the bone's tip.

    The structures alone made fingers of bone and tendon, half as thick as the palm and forearm ask for; closed
    up with them, the fingers would join.
    """
    g = body.sub(block)
    bones = _phalanges(body, block, "hand_bones", wrist)
    out = np.zeros(body.part[block].shape, bool)
    for digit in sorted({key[2] for key in bones}):
        chain = [bones[key + digit] for key in ("PP", "MP", "DP") if key + digit in bones]
        pieces = [(a[0], b[0], a[2] + FINGER_SOFT, b[2] + FINGER_SOFT) for a, b in zip(chain, chain[1:])]
        base, tip, r, _ = chain[-1]
        r += FINGER_SOFT
        pieces.append((base, tip - r * (tip - base) / np.linalg.norm(tip - base), r, r))  # round at the tip
        for start, end, r0, r1 in pieces:
            window, inside = _round_cone(g, out.shape, start, end, r0, r1)
            out[window] |= inside
    return out


def _in_hull(X, points):
    """Which of the points `X` (any shape, their coordinates last) lie in the convex hull of `points`."""
    inside = ((X >= points.min(axis=0)) & (X <= points.max(axis=0))).all(axis=-1)
    planes = ConvexHull(points).equations
    inside[inside] = (X[inside] @ planes[:, :3].T + planes[:, 3] <= 0).all(axis=1)
    return inside


def _toe_box(body, tissue, block, ankle):
    """Replace the toes in `tissue` (the lattice in `block`) by the front of a foot that hints at them: a toe is
    the convex hull of its phalanges, each as wide as its bone and TOE_SOFT more, the last ending round at its
    tip, flattened below to the lowest tissue beneath it; two neighbours are joined by the hull of both,
    TOE_GROOVE lower and their tips TOE_NOTCH further back.

    From above a shallow groove runs between two toes and the front is scalloped, the sole is flat; the structures
    alone made webbed, splayed toes, and one hull of all of them the front of a shoe.
    """
    g, h = body.sub(block), body.grid.h
    bones = _phalanges(body, block, "foot_bones", ankle)
    spheres = []  # (toe, centre, radius, the way back from a tip)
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
        """Points round a toe, `lower` taken off its top and sides and `shorter` off its tip."""
        out = []
        for (d, c, r, back), floor in zip(spheres, floors):
            if d != digit:
                continue
            p = c + shorter * back + (r - lower) * D
            # the lower half of every sphere squashed down to the lowest tissue beneath it: a flat underside with
            # round edges, where the toes rest on the floor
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
    inside = voxel.within(core, TOE_ROUND, h)  # opened: the edges rounded
    # the toes' own tissue goes: everything ahead of the bases of their first phalanges
    first = bones["PP1"][0]
    front = np.cross(bones["PP5"][0] - first, [0.0, 1.0, 0.0])
    front *= np.sign(front @ (bones["DP1"][1] - first))
    region = tissue[window]
    region &= (X - first) @ front <= 0
    region |= inside


def _closed(occ, radius, h):
    """Close the crevices narrower than twice `radius`; at the midline the left side is mirrored in."""
    pad = int(np.ceil(2 * radius / h)) + 1
    grown = voxel.within(np.concatenate([occ, occ[::-1][:pad]], axis=0), radius, h)
    return occ | ~voxel.within(~grown, radius, h)[: occ.shape[0]]


def _blocks(a, f=COARSE):
    """(nx, f, ny, f, nz, f) view of a lattice array padded so that blocks end at the midline."""
    pads = [((-a.shape[0]) % f, 0), (0, (-a.shape[1]) % f), (0, (-a.shape[2]) % f)]
    a = np.pad(a, pads)
    nx, ny, nz = (n // f for n in a.shape)
    return a.reshape(nx, f, ny, f, nz, f), pads


def _filled(a, f=COARSE):
    """How many of the voxels of every coarse block a mask holds."""
    blocks = _blocks(a)[0]
    return sum(blocks[:, i, :, j, :, k].astype(np.uint8) for i, j, k in np.ndindex(f, f, f))


def _up(a, shape, f=COARSE):
    """A coarse array back on the lattice."""
    pads = [(-shape[0]) % f, 0, 0]
    a = np.repeat(np.repeat(np.repeat(a, f, 0), f, 1), f, 2)
    return a[pads[0] : pads[0] + shape[0], : shape[1], : shape[2]]


def _evened(a, shape, f=COARSE):
    """A coarse field evened out and interpolated on the lattice, where `_up` leaves its blocks."""
    pad = (-shape[0]) % f
    a = ndimage.zoom(voxel.smoothed(a.astype(np.float32), 1.0), f, order=1, grid_mode=True, mode="nearest")
    return a[pad : pad + shape[0], : shape[1], : shape[2]]


def _cavities_and_contacts(body, occ, skeleton, structure_limb, log):
    """Body cavities to fill and the gaps to carve where limbs only touch."""
    f = COARSE
    tissue, skin_in = (2 * _filled(a) >= f**3 for a in (occ, body.inside))
    head = _filled(body.label == body.number["head"]) > 0
    depth = voxel.distance(~skin_in) * body.grid.h * f
    cavity = skin_in & (depth > CAVITY) & ~tissue & ~head
    sight = _skin_in_sight(_filled(tissue) > 0, _filled(skin_in) == f**3, _filled(cavity) > 0)
    cavity &= _up(sight <= SIGHT_SHARE, cavity.shape)
    log(f"body cavities {cavity.sum() * (body.grid.h * f) ** 3 * 1e3:.1f} litres (half body)")
    limb, limbs = limbs_of(body, skeleton, structure_limb)
    solid = occ | _up(cavity, occ.shape)
    carve = np.zeros_like(solid)
    # the gap is a sheet halfway between a limb and the rest; across what filled the space between them the difference
    # of the two distances changes twice as fast as within either
    reach = np.where(body.label > 0, GAP / 2, GAP) / (body.grid.h * f)

    def beside(limb_of):
        k, (name, joined) = limb_of
        mine, rest = (np.maximum(voxel.distance(tissue & part) - 0.5, 0) for part in (limb == k, limb != k))
        return name, solid & (np.abs(_evened(rest - mine, occ.shape)) < reach) & ~_up(joined, occ.shape)

    for name, gap in parallel.tmap(beside, enumerate(limbs, start=1)):
        carve |= gap
        log(f"limb {name}: {gap.sum()} voxels carved")
    legs = np.zeros_like(tissue)  # they part at the midline: each meets only its mirror image there
    legs[-1] = (tissue | cavity)[-1] & (limb[-1] == list(skeleton.config["limbs"]).index(LIMB["foot"]) + 1)
    return _up(cavity, occ.shape), carve | _up(legs, occ.shape)


def limbs_of(body, skeleton, structure_limb, radii=None):
    """On the coarse lattice: the limb of every voxel, its structure's, else the nearest structure's (0 for the trunk,
    then the `limbs` of joints.yaml in their order), and of each limb (its name, where it is one piece with the trunk:
    within `radii` ({limb: metres}) round its joint, else `joined` of joints.yaml)."""
    f = COARSE
    blocks, pads = _blocks(body.label)
    label = blocks[:, f // 2, :, f // 2, :, f // 2]
    limb = np.where(label > 0, structure_limb[label], -1)
    nearest = ndimage.distance_transform_edt(limb < 0, return_distances=False, return_indices=True)
    limb = limb[tuple(nearest)]
    origin = (np.array(body.grid.lo) - [p[0] for p in pads]) * body.grid.h
    centres = [origin[a] + (np.arange(limb.shape[a]) + 0.5) * body.grid.h * f for a in range(3)]
    x, y, z = np.meshgrid(*centres, indexing="ij", sparse=True)
    limbs = []
    for name, spec in skeleton.config["limbs"].items():
        p, r = skeleton.positions[skeleton.index(name + "_r")], (radii or {}).get(name, spec["joined"])
        limbs.append((name, (x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2 < r**2))
    return limb, limbs


def _directions(n):
    """Evenly spread unit vectors."""
    i = np.arange(n) + 0.5
    z, phi = 1 - 2 * i / n, i * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def _skin_in_sight(tissue, inside, candidates, reach=SIGHT_STEPS, rays=SIGHT_RAYS):
    """Share of straight lines from each candidate voxel that reach the skin through free space.

    Fat over a muscle sees the skin in half of all directions, a body cavity that muscles and bones enclose in
    next to none. Lines run through the midline into the mirrored left side; one that stays in free space all
    the way counts as seeing.
    """
    at = np.argwhere(candidates).astype(np.float64)
    shape = np.array(tissue.shape)

    def along(d):
        seen, todo, p = np.zeros(len(at)), np.arange(len(at)), at.copy()
        for _ in range(reach):
            p += d
            i = np.round(p).astype(int)
            i[:, 0] = np.where(i[:, 0] >= shape[0], 2 * shape[0] - 1 - i[:, 0], i[:, 0])  # the left side
            out = (i < 0).any(axis=1) | (i >= shape).any(axis=1)
            i = np.clip(i, 0, shape - 1)
            reached = out | ~inside[tuple(i.T)]
            seen[todo[reached]] += 1
            keep = ~reached & ~tissue[tuple(i.T)]
            todo, p = todo[keep], p[keep]
            if not len(todo):
                break
        seen[todo] += 1  # free space all the way
        return seen

    share = np.zeros(candidates.shape)
    share[tuple(at.astype(int).T)] = sum(parallel.tmap(along, _directions(rays))) / rays
    return share


def _fill_holes(occ):
    """Fill what the solid encloses; open to the midline counts as enclosed, since the left side closes it."""
    padded = np.pad(occ, ((0, 1), (0, 0), (0, 0)), constant_values=True)
    labels, _ = ndimage.label(~padded)
    border = np.unique(np.concatenate([labels[0].ravel(), labels[:, [0, -1]].ravel(), labels[:, :, [0, -1]].ravel()]))
    outside = np.isin(labels[:-1], border[border > 0])
    return ~outside


def _largest(occ):
    labels, n = ndimage.label(occ)
    if n <= 1:
        return occ
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def solid(body, skeleton, structure_limb, log=print):
    """The body's solid on the lattice (right half) and the blocks that are smoothed more strongly."""
    occ = body.label > 0
    head_block, head_weight = _head(body, occ)
    extremities, (block, fingers) = _extremities(body, occ, skeleton, structure_limb)
    # a crevice between two muscles would fold the decimated surface into a notch; the cell border draws the line
    occ = _closed(occ, CREVICE, body.grid.h)
    occ[block] |= fingers
    cavity, carve = _cavities_and_contacts(body, occ, skeleton, structure_limb, log)
    occ |= cavity
    occ &= ~carve
    del cavity, carve
    occ = _largest(_fill_holes(occ))
    log(f"solid {occ.sum() * body.grid.h**3 * 1e3:.1f} litres (half body)")
    smoothing = [(head_block, head_weight, SMOOTH_HEAD)]
    smoothing += [(block, weight, SMOOTH_EXTREMITY) for _, block, _, weight in extremities]
    return occ, smoothing, [(kind, block, distance) for kind, block, distance, _ in extremities]


# ------------------------------------------------------------------------------------------------- surface


def either(a, b, blend):
    """The larger of two fields, rounded where they are less than `blend` apart: of two solids negative inside what lies
    in both, with a round edge."""
    near = np.maximum(blend - np.abs(a - b), 0)
    return np.maximum(a, b) + near * near / (4 * blend)


def surface(body, occ, smoothing, log=print, slit=None):
    """Closed triangle mesh of the solid at the lattice's resolution, both body sides. `slit`: (a block of the lattice,
    metres into a slit at its cells, negative beside it) to cut from the solid, its edges round."""
    h = body.grid.h
    padded = np.concatenate([occ, occ[::-1][:PAD]], axis=0)
    far = voxel.felt(max([SMOOTH, *(sigma for *_, sigma in smoothing)]))
    field = voxel.sdf(padded, h, smooth=0, reach=far, depth=far)
    smooth = voxel.smoothed(field, SMOOTH)
    for block, weight, sigma in smoothing:
        stop = block[0].stop + (PAD if block[0].stop == occ.shape[0] else 0)
        wide = (slice(block[0].start, stop), *block[1:])
        w = np.zeros([s.stop - s.start for s in wide], np.float32)
        w[: weight.shape[0]] = weight
        if stop > block[0].stop:
            w[weight.shape[0] :] = weight[::-1][:PAD]
        strong = voxel.smoothed(field[wide], sigma, "nearest")
        # stronger smoothing thins the solid, so its surface is taken a little further out (geometry stage)
        strong -= (sigma - SMOOTH) * h * 0.35
        smooth[wide] = (1 - w) * smooth[wide] + w * strong
    del field
    if slit:
        smooth[slit[0]] = either(smooth[slit[0]], slit[1], SLIT_ROUND)
    g = voxel.Grid(body.grid.lo, padded.shape, h)
    # a lattice point right on the surface would give the triangles round it vertices that the welding merges
    level, tiny = geometry.SURFACE_OFFSET, 0.01 * h
    near = np.abs(smooth - level) < tiny
    smooth[near] = level + np.where(smooth[near] < level, -tiny, tiny)
    del near
    V, F, _, _ = measure.marching_cubes(smooth, level=level, allow_degenerate=False)
    del smooth
    V = g.world(V)
    F = F.astype(np.int64)
    V, F = meshops.symmetrize_x(V, F)
    labels = meshops.components(F, len(V))
    F = F[labels == np.bincount(labels).argmax()]
    V, F = meshops.compact(V, F)
    if meshops.volume(V, F) < 0:
        F = F[:, [0, 2, 1]]
    log(f"surface {len(F)} triangles, {meshops.area(V, F):.2f} m2, open and non-manifold edges {meshops.edge_stats(F)}")
    return V, F


def collapse(V, F, ratio, part):
    """Quadric decimation to a share of the triangles that collapses only edges within `part` (of the vertices) and
    treats the two body sides alike."""
    import bpy  # imported here: Blender loads only where meshes are simplified

    from . import blender_ops

    me = blender_ops._new_mesh("lite", V, F)
    ob = bpy.data.objects.new("lite", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.vertex_groups.new(name="part").add(np.flatnonzero(part).tolist(), 1.0, "REPLACE")
    mod = ob.modifiers.new("decimate", "DECIMATE")
    mod.ratio, mod.vertex_group = ratio, "part"
    mod.use_symmetry, mod.symmetry_axis = True, "X"
    evaluated = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    V, F = blender_ops._read_mesh(evaluated.to_mesh())
    evaluated.to_mesh_clear()
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return V, F


def _unpinned(V, F, apart=0.0002):
    """The surface without edges that more than two faces share, where a collapse let two folds of it meet: at every
    such edge the two faces round one piece of the solid get a middle of their own, drawn `apart` metres into it."""
    for _ in range(20):
        E = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
        edges, which, count = np.unique(np.sort(E, axis=1), axis=0, return_inverse=True, return_counts=True)
        if (count <= 2).all():
            break
        V, F, which = list(V), F.copy(), which.reshape(-1, 3)
        more, changed = [], np.zeros(len(F), bool)
        for e in np.flatnonzero(count > 2):
            a, b = edges[e]
            faces, corner = np.nonzero(which == e)
            if changed[faces].any():  # a face lies at two such edges: the other one in the next round
                continue
            changed[faces] = True
            middle, axis = (V[a] + V[b]) / 2, (V[b] - V[a]) / np.linalg.norm(V[b] - V[a])
            side = np.cross(axis, np.eye(3)[np.abs(axis).argmin()])
            side /= np.linalg.norm(side)
            out = np.array([V[c] for c in F[faces, (corner + 2) % 3]]) - middle
            angle = np.arctan2(out @ np.cross(axis, side), out @ side)
            along = F[faces, corner] == a  # these have the solid behind them, up to the face before them round the edge
            against = np.flatnonzero(~along).tolist()
            if 2 * len(against) != len(along):  # faces that do not run round it one way: nothing to pair
                continue
            for i in np.flatnonzero(along)[np.argsort(angle[along])]:
                j = min(against, key=lambda j: (angle[i] - angle[j]) % (2 * np.pi))
                against.remove(j)
                half = angle[i] - (angle[i] - angle[j]) % (2 * np.pi) / 2
                V.append(middle + apart * (np.cos(half) * side + np.sin(half) * np.cross(axis, side)))
                for f, c in ((faces[i], corner[i]), (faces[j], corner[j])):
                    p, q, r = F[f, c], F[f, (c + 1) % 3], F[f, (c + 2) % 3]
                    F[f] = p, len(V) - 1, r
                    more.append((len(V) - 1, q, r))
        V, F = np.array(V), np.concatenate([F, np.array(more, F.dtype).reshape(-1, 3)])
    return V, F


def closed(V, F):
    """A decimated surface made exact and closed again: its right side and that side's mirror image."""
    # a collapse can leave a fin, a face and its reverse on the same three vertices: neither is surface
    key = np.sort(F, axis=1)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    F = F[count[inverse.ravel()] == 1]
    V, F = meshops.symmetrize_x(*meshops.compact(V, F))
    if meshops.edge_stats(F)[1]:
        V, F = _unpinned(V, F)
        V[np.abs(V[:, 0]) < 1e-9, 0] = 0.0
        V, F = meshops.symmetrize_x(V, F)
    boundary, non_manifold = meshops.edge_stats(F)
    if boundary or non_manifold:
        raise RuntimeError(f"decimated surface not closed: {boundary} open, {non_manifold} non-manifold edges")
    return V, F


def decimate(V, F, target, extremity, log=print, own=EXTREMITY_TRIANGLES):
    """Quadric decimation that keeps the two body sides mirror images, then made exact and closed again.

    `extremity(points)` gives the distance from hands and feet: they are decimated to `own` triangles of their own,
    since the thin fingers would otherwise give up their triangles to the rest.
    """
    hands = extremity(V) == 0
    V, F = collapse(V, F, (target - own + hands[F].all(axis=1).sum()) / len(F), ~hands)
    V, F = collapse(V, F, target / len(F), extremity(V) < 0.02)  # with the seam left by the first pass
    V, F = closed(V, F)
    before = len(folds(V, F))
    V = _relax(V, F, mirror_map(V), extremity(V) > 0.01)  # fingers have sharp tips of their own
    log(f"decimated to {len(F)} triangles, {len(V)} vertices; edges folded beyond a right angle {before}, "
        f"after relaxing {len(folds(V, F))}")  # fmt: skip
    return V, F


def folds(V, F):
    """Edges whose two faces turn by more than a right angle against each other: notches in the surface."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    edges, faces = _edges(F)
    return edges[np.einsum("ij,ij->i", n[faces[:, 0]], n[faces[:, 1]]) < 0]


def _relax(V, F, mirror, movable, rounds=RELAX):
    """Move the ends of folded edges and their neighbours towards the middle of their neighbours.

    Decimation folds a groove narrower than its triangles into a notch; relaxing flattens it.
    """
    V = V.copy()
    edges = _edges(F)[0]
    graph = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(V), len(V)))
    graph = (graph + graph.T).tocsr()
    mean = sparse.diags(1.0 / graph.sum(axis=1).A1) @ graph
    left, midline = V[:, 0] > 0, mirror == np.arange(len(V))
    for _ in range(rounds):
        bad = np.unique(folds(V, F))
        if not len(bad):
            break
        moved = np.unique(np.concatenate([bad, graph[bad].indices]))
        moved = moved[movable[moved]]
        V[moved] = (mean @ V)[moved]
        V[left] = V[mirror[left]] * [-1.0, 1.0, 1.0]
        V[midline, 0] = 0.0
    return V


def mirror_map(V):
    """Index of every vertex's mirror image (itself on the midline)."""
    distance, partner = cKDTree(V).query(V * [-1.0, 1.0, 1.0])
    if distance.max() > 1e-7 or (partner[partner] != np.arange(len(V))).any():
        raise RuntimeError("lighter surface is not its own mirror image")
    return partner


# ------------------------------------------------------------------------------------------------- cells


def _lookup(body, points):
    """Lattice label at world points of either body side, 0 outside the lattice."""
    p = np.array(points, np.float64)
    p[:, 0] = -np.abs(p[:, 0])
    index = np.floor(p / body.grid.h - np.array(body.grid.lo)).astype(int)
    inside = ((index >= 0) & (index < body.label.shape)).all(axis=1)
    out = np.zeros(len(p), np.int64)
    out[inside] = body.label[tuple(index[inside].T)]
    return out


def extremity_distance(body, extremities, points):
    """For world points of either side: (metres from the nearest hand or foot region, its number from 1)."""
    p = np.array(points, np.float64)
    p[:, 0] = -np.abs(p[:, 0])
    out, which = np.full(len(p), np.inf), np.zeros(len(p), np.int64)
    for k, (_, block, distance) in enumerate(extremities, start=1):
        g = body.sub(block)
        index = np.floor(p / g.h - np.array(g.lo)).astype(int)
        inside = ((index >= 0) & (index < distance.shape)).all(axis=1)
        d = np.full(len(p), np.inf)
        d[inside] = distance[tuple(index[inside].T)]
        nearer = d < out
        which[nearer], out[nearer] = k, d[nearer]
    return out, which


def face_structures(body, V, F, extremities):
    """Lattice label of the structure under every face; hands and feet take their own (as negative numbers)."""
    C = V[F].mean(axis=1)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    found = np.zeros(len(F), np.int64)
    # the first structure along the inward normal; where none lies within CELL_DEPTH, the first further in
    for depth in np.arange(-0.0015, 0.03, 0.0005):
        label = _lookup(body, C - n * depth)
        take = (found == 0) & (label > 0) & body.shown[label]
        found[take] = label[take]
        if depth > CELL_DEPTH and (found > 0).all():
            break
    if (found == 0).any():  # none at all: the structure of the nearest face that has one
        has = np.flatnonzero(found > 0)
        found[found == 0] = found[has[cKDTree(C[has]).query(C[found == 0])[1]]]
    # hands and feet take their own cells; so do the ends of the forearm bones at the wrist, while the ankle
    # keeps its bone colour as the full model shows it
    distance, which = extremity_distance(body, extremities, C - n * 0.002)
    on_bone = (found > 0) & body.is_bone[np.maximum(found, 0)]
    wrist = np.array([0.0] + [BLEND if kind == "hand" else 0.0 for kind, _, _ in extremities])[which]
    mine = (distance == 0) | (on_bone & (distance < wrist))
    found[mine] = -which[mine]
    return found


def _neighbours(F):
    """Pairs of faces that share an edge."""
    edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, faces = edges[order], np.tile(np.arange(len(F)), 3)[order]
    same = (edges[1:] == edges[:-1]).all(axis=1)
    return np.stack([faces[:-1][same], faces[1:][same]], axis=1)


def seen_at_rest(V, F, mirror):
    """Faces that a ray from outside meets first, from the front, at rest: SEEN_DIRECTIONS directions and their
    mirror images, SEEN_STEP apart; alike on both sides (`mirror`: every vertex's mirror image)."""
    from . import parallel, rays

    directions = _directions(SEEN_DIRECTIONS)
    all_dirs = np.concatenate([directions, directions * [-1.0, 1.0, 1.0]])

    def cast(d):
        face, behind = rays.first_hits(V, F, d, SEEN_STEP)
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
    found = own[order[at]] == twin  # the lighter surface is its own mirror image, face by face
    return seen | np.where(found, seen[order[at]], seen)


def seen_structures(V, F, found, seen):
    """`found` with every face of a structure that is `seen` nowhere given the structure of the nearest face that is."""
    lost = np.flatnonzero(~np.isin(found, found[seen]))
    if not len(lost) or not seen.any():
        return found
    C = V[F].mean(axis=1)
    out = found.copy()
    out[lost] = found[np.flatnonzero(seen)[cKDTree(C[seen]).query(C[lost])[1]]]
    return out


def face_cells(body, V, F, extremities, structures_of_kind, seen=None):
    """Palette cell of every face, regions of fewer than MIN_REGION faces given to their neighbours, and the
    structure beneath every face (for the weights).

    With `seen` (seen_at_rest) a structure none of whose faces a ray reaches, as it lies only in the gaps carved between
    limb and trunk, shows the cells of the nearest faces one does.
    """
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

    pairs = _neighbours(F)
    # the three faces across the edges of every face (the surface is closed)
    a, b = np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]])
    across = b[np.argsort(a, kind="stable")].reshape(-1, 3)
    for _ in range(MAJORITY):  # a face that two of its neighbours outvote joins them: smoother borders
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
            # the most common structure around it; ties go to the lowest number, alike on both sides
            numbers, counts = np.unique(found[around], return_counts=True)
            found[faces] = numbers[np.lexsort((numbers, -counts))[0]]
            changed = True
        if not changed:
            break
    return cells(found if seen is None else seen_structures(V, F, found, seen)), found


def split(F, face_cell, mirror):
    """Duplicate the vertices on cell borders: (source vertex of each new vertex, its cell, new faces).

    The copies of a paired structure's left cell come in the order of their mirror images in the right cell.
    """
    key = np.stack([F.ravel(), np.repeat(face_cell, 3)], axis=1)
    unique, inverse = np.unique(key, axis=0, return_inverse=True)
    source, cell = unique[:, 0], unique[:, 1]
    order = np.lexsort((np.minimum(source, mirror[source]), cell))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return source[order], cell[order], rank[inverse.ravel()].reshape(-1, 3)


# ------------------------------------------------------------------------------------------------- shade


def _edges(F):
    """Every edge shared by two faces: (vertex pairs, face pairs)."""
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    faces = np.tile(np.arange(len(F)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, faces = edges[order], faces[order]
    same = (edges[1:] == edges[:-1]).all(axis=1)
    return edges[:-1][same], np.stack([faces[:-1][same], faces[1:][same]], axis=1)


def shading(body, occ, V, F, N, face_cell):
    """Baked shade per vertex: occlusion as the full model's, darkened along the borders between cells.

    The line between two structures comes from the surface's own cell borders: the lattice's borders would
    mottle a thin sheet with the borders of the muscles just beneath it.
    """
    ao = shade.occlusion(V, N, shade.density(occ), body.grid) ** model.AO_GAMMA
    edges, faces = _edges(F)
    border = edges[face_cell[faces[:, 0]] != face_cell[faces[:, 1]]]
    t = np.linspace(0, 1, 9)[:, None, None]
    points = (V[border[:, 0]] * (1 - t) + V[border[:, 1]] * t).reshape(-1, 3)
    distance = cKDTree(points).query(V, distance_upper_bound=BORDER_REACH)[0]
    near = np.clip(1 - distance / BORDER_REACH, 0, 1)
    return (ao * (1 - model.BORDER_STRENGTH * near)).astype(np.float32)


# ------------------------------------------------------------------------------------------------- weights


def _vertex_structures(F, found, n):
    """Structure number of every vertex: the one most of its faces lie on, ties to the lowest number."""
    corner = np.stack([F.ravel(), np.repeat(found, 3)], axis=1)
    pairs, counts = np.unique(corner, axis=0, return_counts=True)
    order = np.lexsort((pairs[:, 1], -counts, pairs[:, 0]))
    pairs = pairs[order]
    first = np.r_[True, pairs[1:, 0] != pairs[:-1, 0]]
    out = np.zeros(n, np.int64)
    out[pairs[first, 0]] = pairs[first, 1]
    return out


def _bone_parts(body, V, N):
    """Bone part (1-based into body.parts) under each vertex along its inward normal, 0 if none within 2 cm."""
    p = np.array(V, np.float64)
    n = np.array(N, np.float64)
    n[p[:, 0] > 0, 0] *= -1
    p[:, 0] = -np.abs(p[:, 0])
    out = np.zeros(len(p), np.int64)
    for depth in np.arange(-0.002, 0.02, 0.0005):
        index = np.floor((p - n * depth) / body.grid.h - np.array(body.grid.lo)).astype(int)
        inside = ((index >= 0) & (index < body.part.shape)).all(axis=1) & (out == 0)
        out[inside] = body.part[tuple(index[inside].T)]
    return out


def _strung(full):
    """{structure: its points of the right side and their weights (n, J)} on the full model, of the muscles strung
    between their attachments (strung.muscles)."""
    out, joints = {}, len(full.skeleton.names)
    for instance in full.instances:
        if instance.side == "r" and instance.structure.id in strung.muscles(full.skeleton.config["binding"]):
            layer = full.layers[instance.structure.layer]
            mine = np.flatnonzero(layer.cell == instance.cell)
            W = np.zeros((len(mine), joints))
            np.add.at(W, (np.arange(len(mine))[:, None], layer.joints[mine]), layer.weights[mine])
            out[instance.structure.id] = layer.V[mine].astype(np.float64), W
    return out


def weights(body, skeleton, field_, bone_weights, meshes, V, F, N, found, mirror, kinds, full):
    """Skin weights (n, 4 joints, 4 weights) of the surface's vertices, by the `full` model's chain (ADR 13.6); over
    muscles strung between their attachments those the full model has there."""
    hinges = skeleton.hinges
    others = [j for j in skeleton.eases if j not in hinges]
    limbs = list(skeleton.config["limbs"])

    def structure(k):
        return kinds[-k - 1] if k < 0 else body.structures[body.ids[k]]

    number = _vertex_structures(F, found, len(V))
    folds = {skeleton.index(skeleton.joints(n)[0]): s for n, s in skeleton.config["binding"].get("fold", {}).items()}
    limb_of = skin._limbs(skeleton)
    right = np.flatnonzero(V[:, 0] <= 0)  # the left side is their mirror image
    W = np.zeros((len(V), len(skeleton.names)))
    fixed = np.zeros(len(V), bool)  # bone: rigid, and holds its place while the rest is evened out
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
        if s.along:  # handed along its length as on the full model, measured on the full model's mesh
            ((_, full, _),) = meshes[s.id]
            joint = skeleton.index(skeleton.joints(s.joints[1])[0])
            W[sel] = skin.along(np.concatenate([full, V[sel]]), skeleton, joint, *s.along)[len(full) :]
            W[sel] = skin.ease(W[sel], skeleton, others)
            continue
        w = field_.sample(V[sel], skeleton.mirror, limb)
        if s.id == "foot":
            # the front of the foot turns with the toes as one, held there while the rest is evened out: its large
            # triangles would carry the foot's weights far ahead
            bone = np.isin(body.part, feet)
            nearest = body.part[bone][cKDTree(body.grid.world(np.argwhere(bone))).query(V[sel])[1]]
            ahead = np.isin(nearest, toes)
            w[ahead] = [bone_weights[body.parts[i - 1]] for i in nearest[ahead]]
            fixed[sel[ahead]] = True
        if s.joints:
            w = skin.restrict(w, skin.allowed(skeleton, s), V[sel])
        for joint, spec in folds.items():  # the skin round a hinge, on the inner side of its bend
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
    edges = _edges(F)[0]
    graph = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(V), len(V)))
    graph = (graph + graph.T).tocsr() + sparse.identity(len(V), format="csr")
    mean = sparse.diags(1.0 / graph.sum(axis=1).A1) @ graph
    for _ in range(WEIGHT_ROUNDS):
        W = mirrored(np.where(fixed[:, None], W, mean @ W))
    W = skin.ease(W, skeleton, hinges)
    for k in np.unique(number):
        s = structure(k)
        if s.joints and s.id not in taken:  # the neighbours it was evened out with may follow other joints
            sel = np.flatnonzero(number == k)
            W[sel] = skin.restrict(W[sel], skin.allowed(skeleton, s), V[sel])
    W = mirrored(W)
    W[midline] = _drop_in_pairs(W[midline], skeleton)
    joints, w = skin.top_influences(W, skeleton.parents)
    joints[left] = np.where(w[mirror[left]] > 0, skeleton.mirror[joints[mirror[left]]], 0)
    w[left] = w[mirror[left]]
    return joints.astype(np.uint16), w


def _drop_in_pairs(W, skeleton, k=skin.MAX_INFLUENCES):
    """Weights of midline vertices down to k joints with a joint and its twin dropped together, so they stay their
    own mirror image. A dropped weight goes to the nearest kept joints, as in skin.top_influences."""
    W = np.array(W)
    W[W < 1e-4] = 0
    near = skin._neighbours(skeleton.parents)
    for w in W:
        while (w > 0).sum() > k:
            smallest = int(np.argmin(np.where(w > 0, w, np.inf)))
            pair = {smallest, int(skeleton.mirror[smallest])}
            shares = {j: w[j] for j in pair}
            w[list(pair)] = 0.0
            for j, share in shares.items():
                kept = [(hops, other) for hops, other in near[j] if w[other] > 0]
                targets = [(hops, other) for hops, other in kept if hops <= kept[0][0] + 1][:2]
                inverse = np.array([1.0 / hops for hops, _ in targets])
                for (_, other), part in zip(targets, inverse / inverse.sum()):
                    w[other] += share * part
        w[:] = (w + w[skeleton.mirror]) / 2  # the kept joints come in pairs, so this keeps them
    return W


# ------------------------------------------------------------------------------------------------- model


def _surfaced(log):
    """(vertices, faces, normals, the mirror image of each vertex, the kinds of the extremities, each face's cell and
    structure, each vertex's shade)."""
    skeleton = rig.frame(log)
    limbs = skin.structure_limb(skeleton)
    body = Body()
    occ, smoothing, extremities = solid(body, skeleton, limbs, log)

    def extremity(points):
        return extremity_distance(body, extremities, points)[0]

    V, F = decimate(*surface(body, occ, smoothing, log), TRIANGLES, extremity, log)
    mirror = mirror_map(V)
    kinds = [body.structures[kind] for kind, _, _ in extremities]
    seen = seen_at_rest(V, F, mirror)
    log(f"faces no ray meets at rest: {(~seen).sum()}")
    face_cell, found = face_cells(body, V, F, extremities, {s.id: s for s in kinds}, seen)
    N = meshops.vertex_normals(V, F)
    return V, F, N, mirror, [s.id for s in kinds], face_cell, found, shading(body, occ, V, F, N, face_cell)


def _assemble(log):
    V, F, N, mirror, kinds, face_cell, found, occlusion = surfaced(log)
    body, skeleton, meshes = Body(), rig.build(), geometry.load_meshes()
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

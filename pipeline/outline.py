"""The outline of the skin: how it lies over what is beneath it (ADR 44).

BodyParts3D's skin was made for more flesh than the model has. On his upper arm it stood 14 mm off the muscles, where
skin and fat together measure 5, and with that ring all round his limbs he looked as if he wore a padded jacket. Here
the skin lies on what is beneath it at the thickness measured there (subcutis.targets), and over a hollow between two
muscles it runs as a ball does that rolls over them and cannot get in: the more fat there is, the larger the ball. What
lies deeper then shows softer (`softened`). `close` in rig/subcutis.yaml says for each body how much of the way there it
goes from the source's skin, from which head, hands and feet do not move at all. Laid the same way over a raised arm
(`Raised`) it is what the skin's weights are fitted to.
"""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

from . import closed, drape, lattice, meshops, parallel, pose, voxel

WIDE = 5.0  # the ball's radius by the thickness of skin and fat
LEAST, MOST = 0.030, 0.070  # metres it has at least and at most
EVEN = 0.04  # metres of the skin over which its radius is evened out: a ball that grows too fast leaves a step
APART = 0.003  # metres between the points that stand for the surfaces beneath
BURIED = 0.0045  # metres inside a solid from which on a surface is no longer one of what lies beneath the skin
CENTRES = 0.005  # metres between the points of the lattice on which the way of the ball's centre is found
REACH = 0.055  # metres off what is beneath up to which the skin is looked for
OUT = 0.02  # and off the source's skin
FAR = 0.10  # metres that stand for any distance beyond
BESIDE = 0.15  # metres over the midline up to which the left side counts
COARSE = 2  # the skin is found on a lattice this many times as wide as the body's: it bends nowhere as sharply as that
# metres before the finer skin of head, hands and feet over which it comes to lie so
CUFFS = {"head": 0.09, "hand": 0.07, "foot": 0.07}
# What fills the hollows at the joints in a body, fat, vessels, nodes and bursae, is not in the model, nor is all of the
# flesh of his arm (ADR 44). Laid on what there is, the belly stood over the thighs like an apron, a line ran round the
# back of the knee above the calf's heads, a hole opened between arm and chest, his flanks had a notch above the hip
# bone, the buttocks ended in a shelf and the knobs of the sacrum stood out over their cleft. So the skin goes only a
# share of the way there: round HOLLOWS, so many metres towards the midline, up and forwards of a joint, within the
# first distance, and all of it from the second on, and is evened out up and down over so many metres; the last says
# whether on the arm alone: vessels and nerves run on its side of the armpit, and on the chest a raised arm showed what
# was filled up. And along the limb at BENDS, the same to either side of the joint.
HOLLOWS = {
    "groin": ("thigh_r", (0.0, 0.0, 0.02), 0.45, 0.08, 0.18, 0.0, False),
    "armpit": ("upper_arm_r", (0.025, -0.085, 0.01), 0.30, 0.04, 0.13, 0.0, True),
    "flank": ("spine_02", (-0.105, 0.013, -0.06), 0.25, 0.05, 0.12, 0.035, False),
    "seat": ("thigh_r", (0.02, -0.10, -0.06), 0.25, 0.06, 0.13, 0.0, False),
    "sacrum": ("pelvis", (0.0, 0.03, -0.055), 0.25, 0.035, 0.085, 0.0, False),
}
BORDER = 0.02  # metres over which the arm ends so: over 8 the deltoid stood off the back in a flap, 4 mm high
BENDS = {"shin_r": (0.35, 0.03, 0.13), "forearm_r": (0.45, 0.03, 0.13)}
ARM = 0.85  # and on the rest of the upper arm
# the deltoid runs out to a point between biceps and triceps, and the skin with it, as over a larger ball: its radius,
# and the metres round the shoulder's centre within which it is that, and from which on it is no longer larger
SHOULDER = 0.090, 0.10, 0.20
# the ball over a raised arm: with one of 50 mm the armpit's hollow ran out down the flank as a slit
RAISED = 0.080
# where that counts: up to the last of these metres from a place so many towards the midline, up and forwards of the
# shoulder's centre, and upwards less far: round shoulder and neck it filled what sinks in between them
ARMPIT, WITHIN, UPWARDS = (0.02, -0.09, 0.02), 0.14, 2.5
# and round another over the top of the shoulder, where the deltoid's edge stands up over trapezius by 4 cm: held to
# both, the skin went down between them in a step and folded in under the deltoid. All of it within the first of these
# metres, running out up to the second; farther forward the hollow over the collarbone stays
TOP, ROUND = (0.025, 0.05, -0.045), (0.03, 0.065)
# the share of the neck's joints from which on what they hold lies under the skin as they have that: a ball that touched
# it spanned a web from neck to arm. Where that skin meets the one laid over the shoulder a ball of so many metres
# rounds the corner, by so many at most: between neck and arm in a hang it finds no room
NECK, ROUNDS, FILLS = 0.5, 0.012, 0.005
# the ball that rolls over a posed skin (`Filled`), metres of its radius: what one sees of a closed fold. And beside the
# shoulder, from so far towards the midline off its centre on, above it and below it, over so many metres: there the
# deltoid runs out into the raised arm in one curve, and chest, back and arm pass into each other over a shallow hollow.
# The neck's side meets the slope of trapezius in a corner: that it rounds by so many metres at most, with 4 mm of them
# the end of the deltoid stood there as a step in a wide hang; and the neck above it not at all: beside a raised arm
# there is no room for this ball
BALL, WIDER, BEGINS, OVER, CORNER = 0.012, 0.060, (0.035, 0.090), 0.03, 0.012
DEEP = 0.025  # metres under such a skin to which it is known how deep a point lies
RUNS_OUT = 0.03  # metres under the shoulder's centre over which what the ball spans in the armpit ends
SPANS = 0.06  # metres off what is beneath up to which that is looked for: it spans no hollow farther off
FINDS = 0.006  # metres, the radius of a ball that finds its way in from outside: what it does not get into is a hollow
ENDS = 0.025  # metres over which the laid skin comes to count
SOFT, LONG = 1.8, 0.045  # times its depth that the relief beneath is evened out over, and metres over which what this
#                          takes off the body's longer forms comes back
# so far down from a joint towards the next the skin is evened out along the limb alone, over so many metres, and in
# front of the joint over so many, within the first distance along it and no longer from the second on: his knees step
# in by 20 degrees within 5 cm, as the source has them, which ran round the leg as a line, and the deltoid ended in a
# furrow. In front of the knee as much would take the kneecap with it
ALONG = {
    ("shin_r", "foot_r"): (-0.03, (0.032, 0.014), 0.05, 0.13),
    ("upper_arm_r", "forearm_r"): (0.12, (0.022, 0.022), 0.03, 0.08),
}
JOINS = 0.02  # metres of height over which arm and trunk, one above the armpit's fold, come to lie each by itself
CLEFT = 0.03  # and over which the buttocks do
# metres from the midline up to which the skin between them stays the source's, and from which on none of it does:
# evened out over as much fat as lies there their cleft was gone, and in a deep squat a spike hung from the perineum
SEAT = 0.012, 0.055


def _step(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


class _Asked:
    """The thickness of skin and fat round a body, and the radius of the ball that rolls over it: by that thickness and
    larger round a `shoulder`, or `least` everywhere without one."""

    def __init__(self, V, F, thick, mine, shoulder=None, least=LEAST):
        right = np.flatnonzero((V[:, 0] <= 0) & mine)
        normals = meshops.vertex_normals(V, F)[right]
        self.tree, self.thick = cKDTree(V[right]), thick[right]
        radius = np.clip(WIDE * self.thick, least, MOST if shoulder is not None else least)
        if shoulder is not None:
            most, within, beyond = SHOULDER
            off = np.linalg.norm(V[right] - shoulder, axis=1)
            radius = np.maximum(radius, most + (LEAST - most) * _step((off - within) / (beyond - within)))
        distance, near = self.tree.query(V[right], k=150, workers=parallel.cores())
        share = np.exp(-((distance / EVEN) ** 2)) * (np.einsum("nkd,nd->nk", normals[near], normals) > 0)
        self.radius = (share * radius[near]).sum(axis=1) / share.sum(axis=1)

    def __call__(self, points):
        points = np.c_[-np.abs(points[:, 0]), points[:, 1:]]
        distance, near = self.tree.query(points, k=4, workers=parallel.cores())
        share = 1 / np.maximum(distance, 0.002) ** 2
        share /= share.sum(axis=1, keepdims=True)
        return (share * self.thick[near]).sum(axis=1), (share * self.radius[near]).sum(axis=1)


class _Over:
    """How far points lie outside of the skin over some surfaces, given by points on them."""

    def __init__(self, beneath, asked):
        self.asked, self.tree, far = asked, cKDTree(beneath), SHOULDER[0] + 0.03
        lo, hi = beneath.min(axis=0) - far, beneath.max(axis=0) + far
        grid = voxel.Grid.around(lo, [min(hi[0], far), *hi[1:]], CENTRES, pad=0)
        # a layer of its points on the midline: the way of the centres has a crease there over the spine's furrow, and
        # cut short in places it left a knob on her back
        grid = voxel.Grid((grid.lo[0] - 0.5, *grid.lo[1:]), grid.shape, grid.h)
        there = np.zeros(grid.shape, bool)  # a cell for each point: what they enclose counts as off them, but no ball
        at = np.round(grid.index(beneath)).astype(int)  # that rolls inside meets the skin
        there[tuple(at[(at < grid.shape).all(axis=1)].T)] = True
        off = ndimage.distance_transform_edt(~there) * CENTRES
        at = np.argwhere((off > LEAST) & (off < far))
        points, way = grid.world(at), off[tuple(at.T)]
        need = sum(asked(points))
        near = np.abs(way - need) < 2.5 * CENTRES
        way[near] = self.tree.query(points[near], workers=parallel.cores())[0]
        field = np.where(off < far, -FAR, FAR).astype(np.float32)
        field[tuple(at.T)] = way - need
        centres = measure.marching_cubes(np.pad(field, 1, constant_values=FAR), level=0.0)[0] - 1
        self.centres = cKDTree(grid.world(centres))

    def __call__(self, points):
        off, spanned = self.parts(points)
        return off + spanned

    def parts(self, points, deep=False):
        """How far they lie outside of it if it lay on the surfaces everywhere, and what the ball takes off that where
        it spans a hollow; `deep`: also of points nearer to the surfaces than the skin would lie."""
        thick, radius = self.asked(points)
        way = self.tree.query(points, distance_upper_bound=FAR, workers=parallel.cores())[0]
        off = np.minimum(way, FAR) - thick
        near, spanned = (way < FAR) & (deep | (off > 0)) & (off < radius), np.zeros(len(points))
        spanned[near] = np.minimum(
            radius[near] - self.centres.query(points[near], workers=parallel.cores())[0] - off[near], 0
        )
        return off, spanned


def _beneath(m, solid, grid, number):
    """Points on the surfaces beneath the skin, those of the left near the midline too, and the limb of each."""
    limb = {i.cell: m.structure_limb[number[i.structure.id]] for i in m.instances if i.structure.id in number}
    whole = np.concatenate([solid, solid[-1:]])  # the left half goes on from there
    within = ndimage.distance_transform_edt(whole)[:-1].astype(np.float32) * grid.h
    points, limbs = [], []
    for layer in m.layers.values():
        F = layer.F.astype(np.int64)
        F = F[(layer.V[F][:, :, 0] < BESIDE).all(axis=1)]
        P, face = meshops.surface_points(layer.V.astype(np.float64), F, APART)
        shown = grid.read(within, lattice.on_right(P), 0) < BURIED
        points.append(P[shown])
        limbs.append(np.array([limb.get(int(cell), 0) for cell in layer.cell[F[face[shown], 0]]]))
    points, limbs = np.concatenate(points), np.concatenate(limbs)
    _, one = np.unique(np.floor(points / (0.8 * APART)).astype(np.int64), axis=0, return_index=True)
    return points[one], limbs[one]


def laid(body, m, thick, fold, crotch, cleft, log=print):
    """Metres outside of the skin laid over the model `m`, negative within, at every cell of the lattice (right half).
    `thick`: (V, F, metres of skin and fat at each vertex of a surface round the body, which of them are the arm's);
    `fold`: the height at which the armpit's fold ends, above which arm and trunk have one skin; `crotch`: that at
    which the thighs part; `cleft`: (the lowest and the highest height, the depth) of the cleft between the buttocks,
    before which it ends."""
    field, _, pads = _coarse(body, m, thick, fold, crotch, cleft, log)
    # back on the finer lattice, whose cells lie a quarter of a coarse one to either side of its cells' middles
    fine = (np.arange(n) + 0.5 for n in body.grid.shape)
    return _between(field, [(a + pad[0]) / COARSE - 0.5 for a, pad in zip(fine, pads)])


def _coarse(body, m, thick, fold, crotch, cleft, log):
    """What `laid` gives, on a lattice COARSE times as wide: (the metres, that lattice, the body's padding to it)."""
    V, F, metres, on_arm = thick
    shoulder = m.skeleton.positions[m.skeleton.index("upper_arm_r")]
    everywhere, arms, others = (_Asked(V, F, metres, k, shoulder) for k in (on_arm | ~on_arm, on_arm, ~on_arm))
    grid, solid, inside, pads = _halved(body, COARSE)
    points, limb = _beneath(m, solid, grid, body.number)
    here = (points[:, 0] < 0.001) | (points[:, 1] > crotch) & (limb == 0)  # the other thigh is no neighbour
    points, limb = points[here], limb[here]
    arm, own = limb == 1, points[:, 0] < 0.001
    both, trunk = _Over(points, everywhere), _Over(points[~arm], others)
    side, limb = _Over(points[~arm & own], others), _Over(points[arm], arms)
    log(f"the skin laid over {len(points)} points of what is beneath")
    low, high, back = cleft

    def value(P):
        """Metres outside of the skin at points of the right half."""
        joined = _step((P[:, 1] - fold) / JOINS + 0.5)
        parted = _step(np.minimum(P[:, 1] - low, high - P[:, 1]) / CLEFT) * _step((back - P[:, 2]) / CLEFT)

        def over(skin, here):
            found = np.full(len(P), FAR)
            found[here] = skin(P[here])
            return found

        rest = over(trunk, (joined < 1) & (parted < 1))
        rest = np.where(parted > 0, parted * over(side, parted > 0) + (1 - parted) * rest, rest)
        apart = np.minimum(rest, over(limb, joined < 1))
        return np.where(joined > 0, joined * over(both, joined > 0) + (1 - joined) * apart, apart)

    # first at points twice as far apart, then again where that comes near the skin
    wide, full, held, more = _halved(body, 2 * COARSE)
    off, out = (ndimage.distance_transform_edt(~a).astype(np.float32) * wide.h for a in (full, held))
    at = np.argwhere((off < REACH) & (out < OUT))
    rough = np.minimum(np.maximum(off, wide.h), FAR)
    rough[tuple(at.T)] = value(wide.world(at))
    index = [(grid.centers(axis) / wide.h) - wide.lo[axis] - 0.5 for axis in range(3)]
    field = _between(rough, index)
    at = np.argwhere((np.abs(field) < 1.5 * wide.h) & ~solid)
    field[tuple(at.T)] = value(grid.world(at))
    field[solid] = np.minimum(field[solid], -grid.h)
    hollow = closed.fill_holes(field <= 0) & (field > 0)
    field[hollow] = -grid.h
    log(f"{len(at)} cells looked at closely, {hollow.sum() * grid.h**3 * 1e3:.1f} litres of hollows within")
    return field, grid, pads


def _filled(field, solid, everything, h):
    """The metres `field` that cells of `h` lie outside of a skin, where they are `solid` or a hollow that nothing gets
    into from outside, how deep they lie under it: what of the skin lies there is drawn out, not on into the next
    hollow. `everything`: all solids, those that the skin was not laid over as well."""
    rooms, _ = ndimage.label(ndimage.distance_transform_edt(~everything & (field > 0)) * h > FINDS)
    within = ndimage.distance_transform_edt(rooms != rooms[0, 0, 0]) * h > FINDS + h
    deep = (ndimage.distance_transform_edt(within | solid | (field <= 0)) - 0.5) * h
    into, nearest = ndimage.distance_transform_edt(solid, return_indices=True)
    under = np.minimum(np.minimum(field[tuple(nearest)], 0) - into * h, -deep)
    return np.where(solid, under, np.where(within & (field > 0), -deep, field)).astype(np.float32)


class Filled:
    """A posed skin (P, F) as a ball sees it that rolls over it: what lies deeper in a fold than the ball gets counts as
    under its surface, and of skin that passes through other skin only the outside is left. Known round the points
    `near`. With `shoulder` and `neck`, the places of the right one's centre and of the lowest joint of the neck, the
    ball is a larger one beside and under the shoulder, and over the neck's joint it may round a corner a little."""

    CELL, SOFT = 0.004, 0.8  # metres between the points of its lattice, and cells over which it is evened out

    def __init__(self, P, F, near, shoulder=None, neck=None):
        pad = WIDER + 3 * self.CELL
        lo, hi = near.min(axis=0) - pad, near.max(axis=0) + pad
        points = ((P[F].max(axis=1) > lo) & (P[F].min(axis=1) < hi)).all(axis=1)
        points = meshops.surface_points(P, F[points], APART)[0]
        self.grid, field = self._rolled(P, F, points, near, BALL, self.CELL)
        if shoulder is not None:
            grid, wide = self._rolled(P, F, points, near, WIDER, 2 * self.CELL)
            cells = np.argwhere((field > -0.6 * DEEP) & (field < WIDER))
            x = self.grid.world(cells)
            begins = BEGINS[0] + (BEGINS[1] - BEGINS[0]) * _step((shoulder[1] - x[:, 1]) / OVER + 0.5)
            share = _step((shoulder[0] + begins - x[:, 0]) / OVER)
            above = (x[:, 1] - neck[1]) / OVER
            corner = CORNER * _step(above) * _step(2 - above)
            some = (share > 0) | (corner > 0)
            at, x, share, corner = tuple(cells[some].T), x[some], share[some], corner[some]
            wide = ndimage.map_coordinates(wide, grid.index(x).T, order=1, mode="nearest")
            fills = np.maximum(field[at] - wide, 0)
            field[at] -= np.maximum(share * fills, np.minimum(fills, corner))
        self.field = ndimage.gaussian_filter(field, self.SOFT)
        self.slope = np.stack(np.gradient(self.field, self.CELL)).astype(np.float32)

    @staticmethod
    def _rolled(P, F, points, near, radius, h):
        """(a lattice of `h` metres, how far each of its cells lies outside of the skin filled by a ball of `radius`);
        `points`: on the skin."""
        grid = voxel.Grid.around(near.min(axis=0) - radius - 3 * h, near.max(axis=0) + radius + 3 * h, h, pad=0)
        within = voxel.voxelize(P, F, grid)
        depth = voxel.distance(~within, DEEP / h + 2) * h
        shown = grid.read(depth, points, 0.0) < 1.5 * h  # the others are of skin within skin
        off = (voxel.distance(within, radius / h + 4) * h).astype(np.float32)
        cells = np.argwhere(np.abs(off - radius) < 2 * h)
        off[tuple(cells.T)] = cKDTree(points[shown]).query(grid.world(cells), workers=parallel.cores())[0]
        rooms, count = ndimage.label(off >= radius)  # where the ball's centre may be, but for hollows closed to it
        out = np.zeros(count + 1, bool)
        out[np.concatenate([np.unique(np.moveaxis(rooms, axis, 0)[[0, -1]]) for axis in range(3)])] = True
        out[0] = False
        off[(off >= radius) & ~out[rooms]] = 0.0
        centres = cKDTree(grid.world(measure.marching_cubes(off, level=radius)[0]))
        field = np.where(off >= radius, np.minimum(off, radius + 3 * h), -DEEP).astype(np.float32)
        cells = np.argwhere((off < radius) & (depth < DEEP))
        away = centres.query(grid.world(cells), workers=parallel.cores())[0]
        field[tuple(cells.T)] = np.maximum(radius - away, -DEEP)
        return grid, field

    def __call__(self, x):
        """Metres outside of it at points x (n, 3), the way out, and how much that counts, up to 1."""
        at = np.clip(self.grid.index(x), 0, np.array(self.field.shape) - 1).T
        off = ndimage.map_coordinates(self.field, at, order=1)
        out = np.stack([ndimage.map_coordinates(axis, at, order=1) for axis in self.slope], axis=1)
        steep = np.linalg.norm(out, axis=1)  # flat it is deep in the solid
        return off, out / np.maximum(steep, 1e-6)[:, None], np.clip((steep - 0.3) / 0.3, 0, 1)


class Raised:
    """The skin of the armpit and of the shoulder's top laid over the model `m` with its right arm raised as `spec`
    says. At rest arm and trunk are each laid by itself there; raised there is room between them, and one ball rolls
    over both, on the folds of pectoralis and latissimus and over the hollow between the two, and from trapezius to the
    deltoid. `V, F, W`: a skin and the weights it is posed by, which say which place is `thick` how much. `besides`:
    faces of it that lie so much over what is not in the model, her breasts."""

    CELL, SOFT = 0.004, 0.7  # metres between the points of its lattice, and cells over which it is evened out

    def __init__(self, m, spec, V, F, W, thick, besides=None):
        sk = m.skeleton
        self.matrices = M = drape.matrices(sk, spec)
        shoulder = sk.index("upper_arm_r")
        at = (M[shoulder] @ np.append(sk.positions[shoulder], 1))[:3]
        self.middle, self.top = at + ARMPIT, at + TOP
        lo, hi = self.middle - WITHIN - 0.02, np.maximum(self.middle + WITHIN, self.top + ROUND[1]) + 0.02
        hi[0] = min(hi[0], 0.03)
        self.grid = grid = voxel.Grid.around(lo, hi, self.CELL, pad=0)
        layers = [layer for name, layer in m.layers.items() if name != "shell"]
        P = [pose.skin(la.V.astype(float), la.joints, la.weights.astype(float), M) for la in layers]
        P, everything = meshops.merge([(at_, la.F.astype(np.int64)) for at_, la in zip(P, layers)])
        near = ((P > lo - 2 * RAISED) & (P < hi + 2 * RAISED)).all(axis=1)
        everything = everything[near[everything].all(axis=1)]
        neck = np.isin(np.arange(len(sk.names)), sk.below(sk.index("neck_01")))
        held = np.concatenate([(la.weights * neck[la.joints]).sum(axis=1) for la in layers]) > NECK
        faces, neck = everything[~held[everything].any(axis=1)], F[(W[:, neck].sum(axis=1) > NECK)[F].all(axis=1)]
        beneath = [(P, faces)]
        posed = np.einsum("nj,jab,nb->na", W, M[:, :3], np.c_[V, np.ones(len(V))])
        under = posed - meshops.vertex_normals(posed, F) * thick[:, None]
        if besides is not None:
            beneath.append((under, besides))
        solid = voxel.voxelize(P, faces, grid)
        for surface in (*beneath[1:], (under, neck)):
            solid |= voxel.surface(*surface, grid)
        beneath = np.concatenate([meshops.surface_points(*surface, APART)[0] for surface in beneath])
        off = ndimage.distance_transform_edt(~solid) * grid.h
        field = np.clip(off, grid.h, FAR).astype(np.float32)
        near = np.argwhere((off > 0) & (off < SPANS))
        points = grid.world(near)
        asked = _Asked(posed, F, thick, np.ones(len(V), bool), least=RAISED)
        value, spanned = _Over(beneath, asked).parts(points, deep=True)
        armpit = _step((at[1] - points[:, 1]) / RUNS_OUT)
        top = _step((ROUND[1] - np.linalg.norm(points - self.top, axis=1)) / (ROUND[1] - ROUND[0]))
        value += spanned * np.maximum(armpit, top)
        off = cKDTree(meshops.surface_points(under, neck, APART)[0]).query(points, workers=parallel.cores())[0]
        field[tuple(near.T)] = value = np.minimum(value, off - asked(points)[0])
        centres = cKDTree(grid.world(measure.marching_cubes(field, level=ROUNDS)[0]))
        rounded = np.minimum(value, ROUNDS - centres.query(points, workers=parallel.cores())[0])
        field[tuple(near.T)] = np.where(value < ROUNDS, np.maximum(rounded, value - FILLS), value)
        self.field = ndimage.gaussian_filter(
            _filled(field, solid, voxel.voxelize(P, everything, grid), grid.h), self.SOFT
        )
        self.slope = np.stack(np.gradient(self.field, grid.h))

    def __call__(self, x):
        """Metres outside of it at points x (n, 3) of the right half, the way out, and how much that counts, up to 1: in
        the armpit and round the shoulder's top."""
        at = np.clip(self.grid.index(x), 0, np.array(self.field.shape) - 1).T
        off = ndimage.map_coordinates(self.field, at, order=1)
        out = np.stack([ndimage.map_coordinates(axis, at, order=1) for axis in self.slope], axis=1)
        steep = np.linalg.norm(out, axis=1)  # flat it is deep in the solid
        way = x - self.middle
        way[:, 1] = np.where(way[:, 1] > 0, UPWARDS, 1) * way[:, 1]
        armpit = _step((WITHIN - np.linalg.norm(way, axis=1)) / ENDS)
        top = _step((ROUND[1] + ENDS - np.linalg.norm(x - self.top, axis=1)) / ENDS)
        counts = np.maximum(armpit, top) * (np.abs(off) < REACH) * (steep > 0.5)
        return off, out / np.maximum(steep, 1e-6)[:, None], counts


def share(grid, limb, cuts, skeleton, cleft=None):
    """How much of the way from the source's skin to the laid one each cell of a lattice goes: all of it but towards
    `cuts` (detail.cuts), where head, hands and feet begin, at the joints and in the `cleft` between the buttocks (the
    heights it begins and ends at, the depth before which it lies). `limb`: the limb nearest to each cell."""
    arm, out = _about(limb == 1, BORDER / grid.h), np.ones(grid.shape)
    x, *yz = (grid.centers(axis) for axis in range(3))

    def some(part):
        at = np.meshgrid(x[part], *yz, indexing="ij", sparse=True)
        _share(out[part], at, limb[part], arm[part], cuts, skeleton, cleft)

    parallel.tmap(some, voxel._planes(len(out), out[0].size))
    return out


def _share(out, at, limb, arm, cuts, skeleton, cleft):
    """`share` for some planes of the lattice, into `out`; `at`: where their cells lie, `arm`: how much of the arm."""
    x, y, z = at
    for part, (cut, above, _) in cuts.items():
        ramp = _step((cut - y if above else y - cut) / CUFFS[part])
        mine = {"head": True, "hand": limb == 1, "foot": limb == 2}[part]
        np.minimum(out, np.where(mine, ramp, 1), out=out)
    place = lambda joint: skeleton.positions[skeleton.index(joint)]  # noqa: E731

    def go(part, off, within, beyond, mine=True):
        ramp = part + (1 - part) * _step((off - within) / (beyond - within))
        np.multiply(out, np.where(mine, ramp, 1), out=out, casting="same_kind")

    for joint, beside, part, within, beyond, _, only in HOLLOWS.values():
        at = place(joint) + beside
        if only:
            part = 1 - (1 - part) * arm
        go(part, np.sqrt((x - at[0]) ** 2 + (y - at[1]) ** 2 + (z - at[2]) ** 2), within, beyond)
    for (joint, bend), (above, below), number in zip(
        BENDS.items(), (("thigh_r", "foot_r"), ("upper_arm_r", "hand_r")), (2, 1)
    ):
        at, way = place(joint), place(below) - place(above)
        way = way / np.linalg.norm(way)
        off = np.abs((x - at[0]) * way[0] + (y - at[1]) * way[1] + (z - at[2]) * way[2])
        go(bend[0], off, *bend[1:], limb == number)
    shoulder, elbow = place("upper_arm_r"), place("forearm_r")
    go(1 - (1 - ARM) * arm, elbow[1] - y, -0.02, 0.10, y < shoulder[1])
    if cleft:
        low, high, back = cleft
        within = _step((y - low) / CLEFT + 1) * _step((high - y) / CLEFT + 0.5) * _step((back - z) / CLEFT)
        go(1 - within, abs(x), *SEAT)


def _about(mine, cells):
    """A mask over a lattice eased over so many of its cells."""
    f = max(int(cells / 3), 1)  # on every so many of them: it bends no more sharply than that
    eased = ndimage.gaussian_filter(mine[::f, ::f, ::f].astype(np.float32), cells / f)
    return _between(eased, [np.arange(n) / f for n in mine.shape])


def softened(V, depth, moves, mirror, skeleton, diffuse):
    """The skin with the relief of what lies `depth` metres beneath each point evened out as fat does it, the deeper the
    softer, and its outline ALONG the limbs; `moves`: how much each point takes part. `diffuse(values, metres, upright)`
    evens out along the skin, or up and down it alone."""
    even = diffuse(V, np.maximum(SOFT * depth, 1e-4))
    even = even + diffuse(V - even, np.full(len(V), LONG))
    P, width = np.c_[-np.abs(V[:, 0]), V[:, 1:]], np.zeros(len(V))
    for (joint, end), (down, (metres, before), within, beyond) in ALONG.items():
        start, stop = (skeleton.positions[skeleton.index(name)] for name in (joint, end))
        way = (stop - start) / np.linalg.norm(stop - start)
        off = np.abs((P - start) @ way - down)
        beside = np.linalg.norm(P - start - ((P - start) @ way)[:, None] * way, axis=1)
        metres = metres + (before - metres) * _step((P[:, 2] - start[2]) / 0.03)
        width += metres * _step((beyond - off) / (beyond - within)) * _step((0.13 - beside) / 0.03)
    for joint, beside, _, within, beyond, metres, _ in HOLLOWS.values():
        off = np.linalg.norm(P - skeleton.positions[skeleton.index(joint)] - beside, axis=1)
        width += metres * _step((beyond - off) / (beyond - within))
    even = diffuse(even, np.maximum(width * _step(moves / 0.2), 1e-4), True)
    return (even + even[mirror] * [-1, 1, 1]) / 2


def _halved(body, f):
    """The lattice of the body f times as wide: (it, where it is solid, what lies within the source's skin, the padding
    of the body's own to it)."""
    solid, inside = (lattice.blocks(a, f)[0].mean(axis=(1, 3, 5)) >= 0.5 for a in (body.label > 0, body.inside))
    pads = lattice.blocks(body.label, f)[1]
    lo = tuple((low - pad[0]) / f for low, pad in zip(body.grid.lo, pads))
    return voxel.Grid(lo, solid.shape, body.grid.h * f), solid, inside, pads


def _between(field, where):
    """A field read between its cells, along one axis after the other."""
    for axis, index in enumerate(where):
        index = np.clip(index, 0, field.shape[axis] - 1)
        low = np.minimum(index.astype(int), field.shape[axis] - 2)
        shape = [1] * field.ndim
        shape[axis] = -1
        share = (index - low).astype(np.float32).reshape(shape)
        field = np.take(field, low, axis=axis) * (1 - share) + np.take(field, low + 1, axis=axis) * share
    return field

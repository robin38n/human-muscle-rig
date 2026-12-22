"""The skin where the lattice of 1.25 mm is too coarse: the head with its face, the hands and the feet.

Each is a signed distance on a lattice twice as fine, exact to the source's skin itself, which graft.py meshes and puts
into the body's skin at neck, wrist and ankle. What that skin lacks is added here: the ears and lips, which the source
has apart; the eyes behind the lids (eyes.py); nostrils and the openings of the ears; toes, which the scan ran together,
round their bones. On another body than the source's all of it is carried like the rest (shape.py).
"""

import functools

import numpy as np
import yaml
from scipy import ndimage

from . import bp3d, ear, eyes, geometry, meshops, voxel
from .paths import BODIES, BODY, CARRIED, CATALOG, build_of
from .solids import FINE, cone, coords, distance, ellipsoid, joined, lattice, without

PARTS = ("head", "hand", "foot")
LIPS, BROWS = ("FJ2814", "subdivision of mouth"), ("FJ2812", "eyebrow")
LID_GAP = 0.0026  # radius that closes the gap between the lids and the eye
FINEST = 0.004  # metres off the eye, and half as many off the lips, up to which triangles are finest
LIDS = 0.0034  # metres off the eye up to which the skin is a lid's, with no fat beneath
LID_EDGE = 0.00095  # off the eye: what lies nearer is the eye itself, seen between the lids
VERMILION, BROW = 0.0005, 0.0012  # metres off the source's lips and brows that count as theirs
NAIL_UP = 0.35  # a nail lies this far over the digit's axis, in halves of its width
OVER_EYE = 0.0005  # metres of the skin's surface over the eye: its face follows the eye itself, outside iris and pupil


@functools.cache
def spec():
    return yaml.safe_load(open(CATALOG / "skin.yaml", encoding="utf-8"))


# ------------------------------------------------------------------------------------------------- the body at work


def carried(mesh, limb=0):
    """A mesh of the source on the body at work: as it is, or taken along by the map of its tissue (shape.py)."""
    V, F = mesh
    if not CARRIED:
        return V, F
    from . import shape

    return shape.carry_points(BODY, V, limb), F


@functools.cache
def _affine(sid):
    """How a structure's mesh went from the male body to this one: x -> A x + b, by least squares."""
    if not CARRIED:
        return np.eye(3), np.zeros(3)
    his, hers = (np.concatenate([V for _, V, _ in geometry.load_meshes(build_of(b))[sid]]) for b in (BODIES[0], BODY))
    X = np.linalg.lstsq(np.c_[his, np.ones(len(his))], hers, rcond=None)[0]
    return X[:3].T, X[3]


def on_source(sid):
    """Coordinates of this body as those of the source, near a structure."""
    A, b = _affine(sid)
    back = np.linalg.inv(A)
    return lambda x: [sum(back[k][a] * (x[a] - b[a]) for a in range(3)) for k in range(3)]


def there(sid, point):
    """A point of the source on the body at work, as the structure near it went; metres."""
    A, b = _affine(sid)
    return A @ np.asarray(point, float) + b


def scale(sid):
    return float(np.cbrt(np.linalg.det(_affine(sid)[0])))


# ------------------------------------------------------------------------------------------------- head, hand, foot


def eye_distance(x):
    """Signed distance to the right eye, globe and cornea, at coordinates [x, y, z] of the source."""
    out = None
    for centre, radius in (eyes.shape()["globe"], eyes.shape()["cornea"]):
        d = np.sqrt(sum((x[a] - centre[a]) ** 2 for a in range(3))) - radius
        out = d if out is None else np.minimum(out, d)
    return out


def _axes(along, up):
    """Rows: across, up and along, square to each other."""
    a = np.asarray(along, float) / np.linalg.norm(along)
    c = np.cross(a, up)
    c /= np.linalg.norm(c)
    return np.array([c, np.cross(c, a), a])


def head(cut):
    """(grid, signed distance) of the right half of the head from the height `cut` up."""
    own = spec()["head"]
    V, F = carried(bp3d.load(*geometry.SKIN))
    ears, lips = carried(bp3d.load(*ear.SKIN)), carried(bp3d.load(*LIPS))
    right = meshops.compact(ears[0], ears[1][ears[0][ears[1]].mean(axis=1)[:, 0] < 0])
    top = V[V[:, 1] > cut + 0.05]
    neck = V[(V[:, 1] > cut - 0.004) & (V[:, 1] < cut + 0.004)]
    lo = np.minimum(np.minimum(top.min(axis=0), right[0].min(axis=0)), [neck[:, 0].min(), cut, neck[:, 2].min()])
    g = lattice(lo - [0, 0.004, 0], np.maximum(top.max(axis=0), [0, 0, neck[:, 2].max()]) * [0, 1, 1], midline=True)
    x = coords(g)
    ball = eye_distance(on_source("eyeball")(x)) * scale("eyeball")
    # the inside of the source's thin skin, its lids closed over the eye behind them
    wall = voxel.voxelize(V, F, g) | voxel.surface(V, F, g)
    at = np.round(g.index(there("eyeball", eyes.shape()["globe"][0]))).astype(int)
    box = tuple(slice(max(a - int(0.022 / FINE), 0), a + int(0.022 / FINE)) for a in at)
    near = wall[box] | (ball[box] < -0.0004)
    grown = ndimage.distance_transform_edt(~near) <= LID_GAP / FINE
    lids = near | (ndimage.distance_transform_edt(grown) > LID_GAP / FINE)
    wall[box] |= lids
    work = np.pad(np.concatenate([wall, wall[::-1][:1]]), 1)
    work[:, :2] = work[-1] = True  # neck and midline
    filled = ndimage.binary_fill_holes(work)[1:-1, 1:-1, 1:-1][: g.shape[0]]
    if filled.mean() < 0.15:
        raise RuntimeError("The skin of the head does not close")
    field = distance((V, F), g, filled)
    # the corners of the eye: what fills the gap between lids and eye, half a millimetre behind the margins of the lids
    gap = lids & (ball[box] < 0.004) & (ball[box] > -0.002)
    field[box] = np.minimum(field[box], voxel.sdf(gap, FINE, smooth=1.2) + 0.0005)
    field = joined(field, distance(right, g, voxel.voxelize(*right, g)), 0.0012)
    mouth = ndimage.gaussian_filter(distance(lips, g, voxel.voxelize(*lips, g)), 1.0)
    field = joined(field, mouth - 0.0002, 0.0006)
    for name, sid in (("nostril", "nasal_cartilages"), ("meatus", "auricle")):
        hole = own[name]
        radii = np.array(hole["radii"]) / 1000 * scale(sid)
        solid = ellipsoid(g, np.array(hole["at"]) / 1000, radii, _axes(hole["along"], (0, 1, 0)), on_source(sid))
        field = without(field, solid, 0.001)
    return g, np.minimum(field, ball - OVER_EYE)


def _digits(sid, root):
    """{part key: (base, tip, half-width at the base, at the tip)} of the phalanges of a hand or a foot, the base being
    the end nearer `root`."""
    from . import catalog

    out = {}
    for part in next(s for s in catalog.load() if s.id == sid).parts:
        if part.key[:2] not in ("PP", "MP", "DP"):
            continue
        V = geometry.part_mesh(part)[0]
        c = V.mean(axis=0)
        a = np.linalg.svd(V - c, full_matrices=False)[2][0]
        t = (V - c) @ a
        if np.linalg.norm(c + a * t.max() - root) < np.linalg.norm(c + a * t.min() - root):
            a, t = -a, -t
        beside = np.linalg.norm(V - c - t[:, None] * a, axis=1)
        near = t < np.median(t)
        out[part.key] = (c + a * t.min(), c + a * t.max(), *(np.percentile(beside[s], 90) for s in (near, ~near)))
    return out


def before_webs(x, digits):
    """[metres in front of the web beside it, along each toe] at coordinates [x, y, z] of this body."""
    out = []
    for d in "12345":
        base, tip = digits["PP" + d][:2]
        way = (tip - base) / np.linalg.norm(tip - base)
        along = sum((x[a] - base[a]) * way[a] for a in range(3))
        out.append(along - spec()["foot"]["web"] * np.linalg.norm(tip - base))
    return out


@functools.cache
def _toes():
    end = np.concatenate([V for _, V, _ in geometry.load_meshes()["tibia"]])
    return _digits("foot_bones", end[end[:, 1] < end[:, 1].min() + 0.02].mean(axis=0))


def on_toes(P):
    """Which points of the right half of the skin lie on the toes, from a few millimetres behind their webs on."""
    digits = _toes()
    away = np.stack([np.linalg.norm(P - digits["PP" + d][1], axis=1) for d in "12345"])
    ahead = np.stack(before_webs(P.T, digits))
    out = np.take_along_axis(ahead, away.argmin(axis=0)[None], axis=0)[0] > -0.004
    return out & (away.min(axis=0) < 0.05)


def foot(cut, ankle):
    """(grid, signed distance) of the right foot below the height `cut`: the source's skin as far as the webs of the
    toes, and beyond them each toe round its bones, which the scan has as one."""
    own = spec()["foot"]
    V, F = carried(bp3d.load(*geometry.SKIN), 2)
    bones = np.concatenate([V_ for _, V_, _ in geometry.load_meshes()["foot_bones"]])
    here = (V[:, 0] < 0) & (V[:, 1] < cut + 0.01) & (np.abs(V[:, 0] - bones[:, 0].mean()) < 0.10)
    g = lattice(V[here].min(axis=0) - 0.006, [V[here, 0].max(), cut + 0.006, V[here, 2].max() + 0.006])
    field = distance((V, F), g, _within(V, F, g))
    x, size, digits = coords(g), scale("foot_bones"), _digits("foot_bones", ankle)
    sole = there("foot_bones", np.array(own["sole_at"]) / 1000)[1]
    toes = []
    for d in "12345":
        soft = own["hallux" if d == "1" else "toe"]
        chain = [digits[k + d] for k in ("PP", "MP", "DP") if k + d in digits]
        toe = None
        for number, (base, tip, r0, r1) in enumerate(chain):
            last = number == len(chain) - 1
            at_web, at_end = np.array(soft["round"]) / 1000 * size
            round_ = np.interp([number, number + 1], [0, len(chain) - 1], [at_web, at_end])
            r0, r1 = np.maximum(np.array([r0, r1]) * [0.92, 1.0] + round_, soft["least"] / 1000 * size)
            end = tip + (tip - base) / np.linalg.norm(tip - base) * (soft["beyond"] / 1000 * size - r1) if last else tip
            piece = cone(g, base, end, r0, r1)
            toe = piece if toe is None else joined(toe, piece, 0.002)
        base, tip = chain[-1][:2]
        pulp = base + 0.62 * (tip - base) - [0, soft["pulp_down"] / 1000 * size, 0]
        r = soft["pulp"] / 1000 * size
        toe = joined(toe, cone(g, pulp, pulp + 1e-6, r, r), 0.003)
        toes.append(without(toe, x[1] - sole, 0.003))  # the sole flattens it
    ahead = before_webs(x, digits)
    toes = np.stack([np.broadcast_to(t, g.shape) for t in toes])
    nearest = toes.argmin(axis=0)
    beyond = np.take_along_axis(np.stack([np.broadcast_to(a, g.shape) for a in ahead]), nearest[None], axis=0)[0]
    beyond = ndimage.gaussian_filter(beyond, 0.0015 / FINE)  # metres in front of the webs
    gap = own["gap"] / 1000
    order = np.sort(toes, axis=0)
    single = np.maximum(order[0], (order[0] - order[1] + gap) / 2)  # two toes keep a gap between them
    # the scan's one mass slopes down to the webs from half a phalanx behind them and ends there
    slope = np.maximum(beyond + own["slope"] / 1000 * size, 0) * own["fall"]
    return g, joined(without(field + slope, -beyond, 0.004), single, own["round"] / 1000)


def _within(V, F, g):
    """The voxels inside the source's skin, a thin closed wall: what the wall encloses, slice by slice."""
    wall = voxel.voxelize(V, F, g) | voxel.surface(V, F, g)
    return np.stack([ndimage.binary_fill_holes(wall[:, j]) for j in range(wall.shape[1])], axis=1)


def hand(cut, wrist):
    """(grid, signed distance) of the right hand below the height `cut`: the source's skin."""
    V, F = carried(bp3d.load(*geometry.SKIN), 1)
    bones = np.concatenate([V_ for _, V_, _ in geometry.load_meshes()["hand_bones"]])
    ring = V[(np.abs(V[:, 1] - cut) < 0.015) & (np.linalg.norm((V - wrist)[:, [0, 2]], axis=1) < 0.055)]  # the forearm
    lo = np.minimum(bones.min(axis=0) - 0.02, ring.min(axis=0) - 0.004)
    hi = np.maximum(bones.max(axis=0) + 0.022, ring.max(axis=0) + 0.004)
    g = lattice(lo, [hi[0], cut + 0.006, hi[2]])
    return g, distance((V, F), g, _within(V, F, g))


def padded(field, grid, drawn):
    """A field grown round the meshes the skin covers: `drawn` lists (V, F, the metres it stays off them)."""
    for clear in sorted({c for _, _, c in drawn}):
        near = np.zeros(grid.shape, bool)
        for V, F, c in drawn:
            if c == clear:
                near |= voxel.surface(V, F, grid)
        if near.any():
            away = ndimage.distance_transform_edt(~near).astype(np.float32) * grid.h
            field = joined(field, ndimage.gaussian_filter(away, 1.5) - clear, max(0.0015, 3 * clear))
    return field


def cuts():
    """{part: (height at which its skin begins, whether it lies above that, a point in the limb there)}."""
    bones = geometry.load_meshes()
    points = lambda *sids: np.concatenate([V for sid in sids for _, V, _ in bones[sid]])  # noqa: E731
    own = spec()["cuts"]
    out = {}
    for part, end, away, limb in (("head", points("mandible")[:, 1].min(), -1, ("cervical_vertebrae",)),
                                  ("hand", points("hand_bones")[:, 1].max(), 1, ("radius", "ulna")),
                                  ("foot", points("tibia")[:, 1].min(), 1, ("tibia", "fibula"))):  # fmt: skip
        y = float(end + away * own[part] / 1000 * scale("tibia"))
        V = points(*limb)
        out[part] = (y, part == "head", V[np.abs(V[:, 1] - y) < 0.01].mean(axis=0))
    return out


def field(part, cut, centre):
    """(grid, signed distance) of a part's skin beyond its cut; the head's is its right half."""
    return head(cut) if part == "head" else (hand if part == "hand" else foot)(cut, centre)


# ------------------------------------------------------------------------------------------------- parts of the skin


def _beside(P, mesh, reach):
    """Distance of points to a mesh, `reach` where they lie further off."""
    out = np.full(len(P), reach)
    near = ((P > mesh[0].min(axis=0) - reach) & (P < mesh[0].max(axis=0) + reach)).all(axis=1)
    find = meshops.triangle_tree(*mesh).find_nearest
    for i in np.flatnonzero(near):
        d = find(P[i], reach)[3]
        out[i] = reach if d is None else d
    return out


@functools.cache
def _nails():
    """[(a point of its axis, unit vectors across, out of the back of the digit and along it, half the width, half the
    length)] of the nails of the right hand and foot."""
    own, out = spec()["nails"], []
    for part, sid, root in (("hand", "hand_bones", "radius"), ("foot", "foot_bones", "tibia")):
        size = scale(sid)
        end = np.concatenate([V for _, V, _ in geometry.load_meshes()[root]])
        digits = _digits(sid, end[end[:, 1] < end[:, 1].min() + 0.02].mean(axis=0))
        for digit, (width, length, *back) in own[part].items():
            base, tip = digits[f"DP{digit}"][:2]
            axes = _axes(tip - base, back)
            front = np.linalg.norm(tip - base) + own["past"][part] / 1000 * size
            middle = base + axes[2] * (front - length / 2000 * size)
            out.append((middle, axes, width / 2000 * size, length / 2000 * size))
    return out


@functools.cache
def _brows():
    """The brows' mesh on this body; on another than the source's at their own height and size."""
    V, F = carried(bp3d.load(*BROWS))
    if CARRIED:
        from . import shape

        own, size = shape.load(BODY)["brows"], scale("skull")
        skin = meshops.triangle_tree(*carried(bp3d.load(*geometry.SKIN)))
        over = np.array([p - skin.find_nearest(p)[0] for p in V])
        for side in (V[:, 0] < 0, V[:, 0] >= 0):
            middle = (V[side].min(axis=0) + V[side].max(axis=0)) / 2
            stretch = [own["length"], own["height"], own["length"]]
            V[side] = middle + (V[side] - middle) * stretch + [0, own["up"] / 1000 * size, 0]
        V = np.array([skin.find_nearest(p)[0] for p in V]) + over  # as close over the skin as they were
    return V, F


def eye_axis(P):
    """Distance of points from the axis of the right eye, on this body in metres."""
    x = on_source("eyeball")(P.T)
    centre = eyes.shape()["globe"][0]
    return np.hypot(x[0] - centre[0], x[1] - centre[1]) * scale("eyeball")


def off_eye(P):
    """Distance of points from the front of the right eye, large behind it."""
    x = on_source("eyeball")(P.T)
    return np.where(x[2] > eyes.shape()["globe"][0][2], eye_distance(x) * scale("eyeball"), 1.0)


def marks(P):
    """{structure of the skin's layer: metres that points of the right half of the skin lie within its border, negative
    outside}. Iris and pupil count only on the eye."""
    eye, size = eyes.shape(), scale("eyeball")
    front = LID_EDGE - off_eye(P)
    r = eye_axis(P)
    nails = np.full(len(P), -1.0)
    for middle, (across, back, along), wide, tall in _nails():
        q = P - middle
        # a rectangle with round corners on the back of the digit
        rim = (np.abs(q @ across / wide) ** 4 + np.abs(q @ along / tall) ** 4) ** 0.25
        nails = np.maximum(nails, np.minimum((1 - rim) * min(wide, tall), q @ back - NAIL_UP * wide))
    return {
        "lips": VERMILION - _beside(P, carried(bp3d.load(*LIPS)), 0.004),
        "eyebrows": BROW - _beside(P, _brows(), 0.004),
        "nails": nails,
        "eye_front": front,
        "iris_front": np.minimum(eye["limbus"] * size - r, front + 0.002),
        "pupil_front": np.minimum(eye["pupil"] * size - r, front + 0.002),
    }


def onto_eye(P):
    """Points near the right eye moved onto the face the skin has over it."""
    A, b = _affine("eyeball")
    x = np.linalg.solve(A, (P - b).T).T
    best, moved = np.full(len(P), np.inf), x.copy()
    for centre, radius in (eyes.shape()["globe"], eyes.shape()["cornea"]):
        out = x - centre
        d = np.linalg.norm(out, axis=1)
        nearer = d - radius < best
        best = np.where(nearer, d - radius, best)
        spot = centre + out * ((radius + OVER_EYE / scale("eyeball")) / d)[:, None]
        moved = np.where(nearer[:, None], spot, moved)
    return moved @ A.T + b


def bare(P, round_=0.0):
    """Which points of the right half of the skin have no fat beneath them: eyes and lids, lips, ears, the tip and the
    wings of the nose, nails; and those up to `round_` metres beside eyes, lips and nose."""
    given = marks(P)
    out = (off_eye(P) < LIDS + round_) | (given["nails"] > -0.0005)
    out |= _beside(P, carried(bp3d.load(*LIPS)), 0.004 + round_) < 0.0017 + round_
    out |= _beside(P, carried(bp3d.load(*ear.SKIN)), 0.004) < 0.0006
    for balls, more in (("bare", round_), ("still", 0.0)):
        for x, y, z, r in spec()["head"][balls] if balls == "bare" or round_ else ():
            middle = there("nasal_cartilages", np.array([x, y, z]) / 1000)
            out |= np.linalg.norm(P - middle, axis=1) < r / 1000 + more
    return out


def on_ear(P):
    """Which points of the right half of the skin lie on the ear, whose two sides are a few millimetres apart."""
    return _beside(P, carried(bp3d.load(*ear.SKIN)), 0.004) < 0.0015


def features(P):
    """Which points of the right half of the skin lie on the margins of the lids or on the lips: what of the face asks
    for the finest triangles."""
    return (off_eye(P) < FINEST) | (_beside(P, carried(bp3d.load(*LIPS)), 0.004) < FINEST / 2)

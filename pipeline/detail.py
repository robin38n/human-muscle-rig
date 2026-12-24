"""The skin where the lattice of 1.25 mm is too coarse: the head with its face, the hands and the feet.

Each is a signed distance on a lattice twice as fine, exact to the source's skin itself, which graft.py meshes and puts
into the body's skin at neck, wrist and ankle. What that skin lacks is added here: the ears and lips, which the source
has apart; the lids and the eyes between them (lids.py, eyes.py); nostrils and the openings of the ears; toes, which the
scan ran together, round their bones. On another body than the source's all of it is carried like the rest (shape.py).
"""

import functools

import numpy as np

from . import bodies, bp3d, ear, eyes, lids, meshops, parallel, tables, voxel
from .lattice import SKIN, load_meshes, part_mesh
from .paths import BODIES, BODY, CARRIED, CATALOG, build_of
from .solids import FINE, cone, coords, distance, ellipsoid, in_slabs, joined, lattice, without

PARTS = ("head", "hand", "foot")
LIPS, BROWS = ("FJ2814", "subdivision of mouth"), ("FJ2812", "eyebrow")
FINEST = 0.012, 0.002  # metres off the lids and off the lips up to which triangles are finest
LIDS = 0.0034  # metres off the eye up to which the skin is a lid's, with no fat beneath
CREASE = 0.0015  # metres over which the crease is rounded where the skin rises over what it covers: no more, as it
#                 reaches across the gap between two toes
VERMILION, BROW = 0.0005, 0.0012  # metres off the source's lips and brows that count as theirs
HAIR = 0.0006  # and the furthest that the brows of a carried body stand off its skin: beyond that it shows through them
NAIL_UP = 0.35  # a nail lies this far over the digit's axis, in halves of its width
OFF = 32  # voxels outside a solid (20 mm) from which on its distance has no part in where the skin comes to lie


@functools.cache
def spec():
    return tables.read(CATALOG / "skin.yaml")


# ------------------------------------------------------------------------------------------------- the body at work


@functools.cache
def _carried(element, limb=0):
    """A mesh of the source on the body at work: as it is, or taken along by the map of its tissue (shape.py), as tissue
    of the given limb."""
    V, F = bp3d.load(*element)
    if not CARRIED:
        return V, F
    return bodies.carry_points(BODY, V, limb), F


@functools.cache
def _affine(sid):
    """How a structure's mesh went from the male body to this one: x -> A x + b, by least squares."""
    if not CARRIED:
        return np.eye(3), np.zeros(3)
    his, hers = (np.concatenate([V for _, V, _ in load_meshes(build_of(b))[sid]]) for b in (BODIES[0], BODY))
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


def by_eye(P):
    """Points of this body in the frame of the right eye (lids.py), in the source's measure."""
    return lids.place(np.stack(on_source("eyeball")(P.T), axis=1))


def _from_eye(P):
    """And back."""
    A, b = _affine("eyeball")
    return lids.back(P) @ A.T + b


@functools.cache
def _lids():
    V, F = _carried(SKIN)
    return lids.Lids(np.stack(on_source("eyeball")(V.T), axis=1), F)


@functools.cache
def _skin():
    """The source's skin on the body at work, with lids over its right eye."""
    V, _ = _carried(SKIN)
    W, F = _lids().skin()
    return np.concatenate([V, _from_eye(lids.place(W[len(V) :]))]), F


# ------------------------------------------------------------------------------------------------- head, hand, foot


def _axes(along, up):
    """Rows: across, up and along, square to each other."""
    a = np.asarray(along, float) / np.linalg.norm(along)
    c = np.cross(a, up)
    c /= np.linalg.norm(c)
    return np.array([c, np.cross(c, a), a])


def head(cut):
    """(grid, signed distance) of the right half of the head from the height `cut` up."""
    own = spec()["head"]
    V, F = _skin()
    ears, lips = _carried(ear.SKIN), _carried(LIPS)
    right = meshops.compact(ears[0], ears[1][ears[0][ears[1]].mean(axis=1)[:, 0] < 0])
    top = V[V[:, 1] > cut + 0.05]
    neck = V[(V[:, 1] > cut - 0.004) & (V[:, 1] < cut + 0.004)]
    lo = np.minimum(np.minimum(top.min(axis=0), right[0].min(axis=0)), [neck[:, 0].min(), cut, neck[:, 2].min()])
    g = lattice(lo - [0, 0.004, 0], np.maximum(top.max(axis=0), [0, 0, neck[:, 2].max()]) * [0, 1, 1], midline=True)
    wall = voxel.surface(V, F, g)  # and what it encloses
    work = np.pad(np.concatenate([wall, wall[::-1][:1]]), 1)
    work[:, :2] = work[-1] = True  # neck and midline
    filled = voxel.filled(work, levels=False)[1:-1, 1:-1, 1:-1][: g.shape[0]]
    if filled.mean() < 0.15:
        raise RuntimeError("The skin of the head does not close")
    field = joined(distance((V, F), g, filled, reach=OFF), distance(right, g, voxel.voxelize(*right, g), reach=OFF),
                   0.0012)  # fmt: skip
    mouth = voxel.smoothed(distance(lips, g, voxel.voxelize(*lips, g), reach=OFF), 1.0)
    field = joined(field, mouth - 0.0002, 0.0006)
    for name, sid in (("nostril", "nasal_cartilages"), ("meatus", "auricle")):
        hole = own[name]
        radii = np.array(hole["radii"]) / 1000 * scale(sid)
        solid = ellipsoid(g, np.array(hole["at"]) / 1000, radii, _axes(hole["along"], (0, 1, 0)), on_source(sid))
        field = without(field, solid, 0.001)
    return g, field


def _digits(sid):
    """{part key: (base, tip, half-width at the base, at the tip)} of the phalanges of a hand or a foot."""
    from . import catalog

    parts = next(s for s in catalog.load() if s.id == sid).parts
    bones = {p.key: part_mesh(p)[0] for p in parts if p.key[:2] in ("PP", "MP", "DP")}
    out = {}
    for key, V in bones.items():
        digit = [k + key[2:] for k in ("PP", "MP", "DP") if k + key[2:] in bones]
        before, after = digit[max(digit.index(key) - 1, 0)], digit[min(digit.index(key) + 1, len(digit) - 1)]
        way = bones[after].mean(axis=0) - bones[before].mean(axis=0)
        way /= np.linalg.norm(way)
        c = V.mean(axis=0)
        a = np.linalg.svd(V - c, full_matrices=False)[2][0]
        a = way if abs(a @ way) < 0.7 else a * np.sign(a @ way)  # the little toe's middle one is wider than long
        t = (V - c) @ a
        beside = np.linalg.norm(V - c - t[:, None] * a, axis=1)
        near = t < np.median(t)
        out[key] = (c + a * t.min(), c + a * t.max(), *(np.percentile(beside[s], 90) for s in (near, ~near)))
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
    return _digits("foot_bones")


def on_toes(P):
    """Which points of the right half of the skin lie on the toes, from a few millimetres behind their webs on."""
    digits = _toes()
    away = np.stack([np.linalg.norm(P - digits["PP" + d][1], axis=1) for d in "12345"])
    ahead = np.stack(before_webs(P.T, digits))
    out = np.take_along_axis(ahead, away.argmin(axis=0)[None], axis=0)[0] > -0.004
    return out & (away.min(axis=0) < 0.05)


def foot(cut):
    """(grid, signed distance) of the right foot below the height `cut`: the source's skin as far as the webs of the
    toes, and beyond them each toe round its bones, which the scan has as one."""
    own = spec()["foot"]
    V, F = _carried(SKIN, 2)
    bones = np.concatenate([V_ for _, V_, _ in load_meshes()["foot_bones"]])
    here = (V[:, 0] < 0) & (V[:, 1] < cut + 0.01) & (np.abs(V[:, 0] - bones[:, 0].mean()) < 0.10)
    g = lattice(V[here].min(axis=0) - 0.006, [V[here, 0].max(), cut + 0.006, V[here, 2].max() + 0.006])
    field = distance((V, F), g, _within(V, F, g), reach=OFF)
    single, beyond = np.empty(g.shape), np.empty(g.shape)

    def across(part):
        single[part], beyond[part] = _apart(voxel.Grid((g.lo[0] + part.start, *g.lo[1:]),
                                                       (part.stop - part.start, *g.shape[1:]), g.h), own)  # fmt: skip

    parallel.tmap(across, parallel.runs(g.shape[0], max(parallel.BLOCK // (g.shape[1] * g.shape[2]), 1)))
    beyond = voxel.smoothed(beyond, 0.0015 / FINE)
    # the scan's one mass slopes down to the webs from half a phalanx behind them and ends there
    slope = lambda ahead: np.maximum(ahead + own["slope"] / 1000 * scale("foot_bones"), 0) * own["fall"]  # noqa: E731
    mass = in_slabs(lambda field, ahead: field + slope(ahead), field, beyond)
    return g, joined(without(mass, -beyond, 0.004), single, own["round"] / 1000)


def _apart(g, own):
    """On a slab of the foot's lattice: (signed distance to the five toes, each round its bones, metres in front of the
    web beside the nearest of them)."""
    x, size, digits = coords(g), scale("foot_bones"), _toes()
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
    toes = np.stack([np.broadcast_to(t, g.shape) for t in toes])
    ahead = np.stack([np.broadcast_to(a, g.shape) for a in before_webs(x, digits)])
    first, second = np.partition(toes, 1, axis=0)[:2]
    single = np.maximum(first, (first - second + own["gap"] / 1000) / 2)  # two toes keep a gap between them
    return single, np.take_along_axis(ahead, toes.argmin(axis=0)[None], axis=0)[0]


def _within(V, F, g):
    """The voxels inside the source's skin, a thin closed wall: what the wall encloses, slice by slice."""
    return voxel.filled(voxel.voxelize(V, F, g) | voxel.surface(V, F, g))


def hand(cut, wrist):
    """(grid, signed distance) of the right hand below the height `cut`: the source's skin."""
    V, F = _carried(SKIN, 1)
    bones = np.concatenate([V_ for _, V_, _ in load_meshes()["hand_bones"]])
    ring = V[(np.abs(V[:, 1] - cut) < 0.015) & (np.linalg.norm((V - wrist)[:, [0, 2]], axis=1) < 0.055)]  # the forearm
    lo = np.minimum(bones.min(axis=0) - 0.02, ring.min(axis=0) - 0.004)
    hi = np.maximum(bones.max(axis=0) + 0.022, ring.max(axis=0) + 0.004)
    g = lattice(lo, [hi[0], cut + 0.006, hi[2]])
    return g, distance((V, F), g, _within(V, F, g), reach=OFF)


def padded(field, grid, drawn):
    """A field grown round the meshes the skin covers: `drawn` lists (V, F, the metres it stays off them). Exact
    where the skin can come to lie, as the lattice is no finer than the least of these distances."""
    for clear in sorted({c for _, _, c in drawn}):
        meshes = [(V, F) for V, F, c in drawn if c == clear]
        near = np.zeros(grid.shape, bool)
        for V, F in meshes:
            near |= voxel.surface(V, F, grid)
        if not near.any():
            continue
        reach = (clear + CREASE) / grid.h + OFF
        away = np.minimum(voxel.distance(near, reach), reach).astype(np.float32) * grid.h
        del near
        find = meshops.triangle_tree(*meshops.merge(meshes)).find_nearest
        close = np.argwhere((away < clear + 2.5 * grid.h) & (field > -2.5 * grid.h))
        away[tuple(close.T)] = [find(p)[3] for p in grid.world(close)]
        field = joined(field, away - clear, min(2 * clear, CREASE))
    return field


@functools.cache
def cuts():
    """{part: (height at which its skin begins, whether it lies above that, a point in the limb there)}."""
    bones = load_meshes()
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
    return hand(cut, centre) if part == "hand" else (head if part == "head" else foot)(cut)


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
    for part, sid in (("hand", "hand_bones"), ("foot", "foot_bones")):
        size, digits = scale(sid), _digits(sid)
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
    V, F = _carried(BROWS)
    V = V.copy()
    if CARRIED:
        own, size = bodies.load(BODY)["brows"], scale("skull")
        skin = meshops.triangle_tree(*_carried(SKIN))
        over = np.array([p - skin.find_nearest(p)[0] for p in V])
        for side in (V[:, 0] < 0, V[:, 0] >= 0):
            middle = (V[side].min(axis=0) + V[side].max(axis=0)) / 2
            stretch = [own["length"], own["height"], own["length"]]
            V[side] = middle + (V[side] - middle) * stretch + [0, own["up"] / 1000 * size, 0]
        over *= np.minimum(1, HAIR / np.maximum(np.linalg.norm(over, axis=1, keepdims=True), 1e-9))
        V = np.array([skin.find_nearest(p)[0] for p in V]) + over  # as close over the skin as they were
    return V, F


def off_eye(P):
    """Distance of points from the front of the right eye, large behind it."""
    x = on_source("eyeball")(P.T)
    return np.where(x[2] > eyes.shape()["globe"][0][2], eyes.distance(x) * scale("eyeball"), 1.0)


def marks(P):
    """{structure of the skin's layer: metres that points of the right half of the skin lie within its border, negative
    outside}. Iris and pupil count only on the eye."""
    eye, size, place = eyes.shape(), scale("eyeball"), by_eye(P)
    r = np.hypot(place[:, 0], place[:, 1]) * size
    white = np.where(place[:, 2] > -0.02, lids.white(place) * size, -1.0)  # not the back of the head
    nails = np.full(len(P), -1.0)
    for middle, (across, back, along), wide, tall in _nails():
        q = P - middle
        # a rectangle with round corners on the back of the digit
        rim = (np.abs(q @ across / wide) ** 4 + np.abs(q @ along / tall) ** 4) ** 0.25
        nails = np.maximum(nails, np.minimum((1 - rim) * min(wide, tall), q @ back - NAIL_UP * wide))
    return {
        "lips": VERMILION - _beside(P, _carried(LIPS), 0.004),
        "eyebrows": BROW - _beside(P, _brows(), 0.004),
        "nails": nails,
        "eye_front": white,
        "iris_front": np.minimum(eye["limbus"] * size - r, white + 0.002),
        "pupil_front": np.minimum(eye["pupil"] * size - r, white + 0.002),
    }


def off_lids(P):
    """Metres from the opening of the lids to points of the right half of the skin, as seen from the front, more towards
    the nose (lids.beyond)."""
    place = by_eye(P)
    return np.where(place[:, 2] > -0.03, lids.beyond(place) * scale("eyeball"), 1.0)


def lid_mesh():
    """(vertices, faces, the vertices along its rim in order) of lids and eye for the finished skin."""
    P, F, rim = _lids().mesh()
    return _from_eye(P), F, rim


def bare(P, round_=0.0):
    """Which points of the right half of the skin have no fat beneath them: eyes and lids, lips, ears, the tip and the
    wings of the nose, nails; and those up to `round_` metres beside eyes, lips and nose."""
    given = marks(P)
    out = (off_eye(P) < LIDS + round_) | (given["nails"] > -0.0005)
    out |= _beside(P, _carried(LIPS), 0.004 + round_) < 0.0017 + round_
    out |= _beside(P, _carried(ear.SKIN), 0.004) < 0.0006
    for balls, more in (("bare", round_), ("still", 0.0)):
        for x, y, z, r in spec()["head"][balls] if balls == "bare" or round_ else ():
            middle = there("nasal_cartilages", np.array([x, y, z]) / 1000)
            out |= np.linalg.norm(P - middle, axis=1) < r / 1000 + more
    return out


def navel(V, N):
    """Metres that points of the skin, with its normals, go in at the navel, and which lie at it or close by."""
    own = spec()["navel"]
    middle = np.array([own["at"]]) / 1000
    if CARRIED:
        middle = bodies.carry_points(BODY, middle)
    off = np.hypot(V[:, 0], V[:, 1] - middle[0, 1]) / (own["wide"] / 1000)
    front = N[:, 2] > 0.5
    return front * own["deep"] / 1000 * np.maximum(1 - off**2, 0) ** 2, front & (off < 1.3)


def on_ear(P):
    """Which points of the right half of the skin lie on the ear, whose two sides are a few millimetres apart."""
    return _beside(P, _carried(ear.SKIN), 0.004) < 0.0015


def features(P):
    """Which points of the right half of the skin lie round the eye or on the lips: what of the face asks for the finest
    triangles."""
    return (off_lids(P) < FINEST[0]) | (_beside(P, _carried(LIPS), 0.004) < FINEST[1])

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

from . import bp3d, eyes, geometry, meshops, voxel
from .lattice import H
from .paths import BODIES, BODY, CARRIED, CATALOG, build_of

FINE = H / 2
PARTS = ("head", "hand", "foot")
EAR, LIPS, BROWS = ("FJ2811", "external ear"), ("FJ2814", "subdivision of mouth"), ("FJ2812", "eyebrow")
LID_GAP = 0.0026  # radius that closes the gap between the lids and the eye


@functools.cache
def spec():
    return yaml.safe_load(open(CATALOG / "skin.yaml", encoding="utf-8"))


# ------------------------------------------------------------------------------------------------- shapes by distance


def joined(a, b, k):
    """The union of two solids given by their signed distances, the crease between them rounded over about k metres."""
    t = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - t) + a * t - k * t * (1 - t)


def without(a, b, k):
    """The first solid less the second, the edge rounded."""
    return -joined(-a, b, k)


def _coords(grid):
    return [grid.centers(a).reshape([-1 if b == a else 1 for b in range(3)]).astype(np.float32) for a in range(3)]


def cone(grid, start, end, r0, r1):
    """Signed distance to the spheres swept from `start` with radius r0 to `end` with radius r1."""
    x = _coords(grid)
    d = np.subtract(end, start)
    t = sum((x[a] - start[a]) * d[a] for a in range(3)) / max(float(d @ d), 1e-12)
    t = np.clip(t, 0, 1)
    return np.sqrt(sum((x[a] - start[a] - t * d[a]) ** 2 for a in range(3))) - (r0 + (r1 - r0) * t)


def ellipsoid(grid, centre, radii, axes, affine=None):
    """About the signed distance to an ellipsoid with the unit vectors `axes` (rows), its place given on the source."""
    x = _coords(grid)
    if affine is not None:
        x = affine(x)
    q = [sum(axes[k][a] * (x[a] - centre[a]) for a in range(3)) for k in range(3)]
    near = np.sqrt(sum((q[k] / radii[k]) ** 2 for k in range(3)))
    slope = np.sqrt(sum((q[k] / radii[k] ** 2) ** 2 for k in range(3)))
    return near * (near - 1) / np.maximum(slope, 1e-9)


def distance(mesh, grid, inside, band=1.6):
    """Signed distance to a closed mesh: exact near it, from the lattice's voxels `inside` it further off. The side a
    point lies on is read off the nearest triangle, so of a thin wall only the outer face counts."""
    field = voxel.sdf(inside, grid.h, smooth=0)
    find = meshops.triangle_tree(*mesh).find_nearest
    near = np.argwhere(np.abs(field) < band * grid.h)
    value = np.empty(len(near))
    for i, p in enumerate(grid.world(near)):
        q, n, _, d = find(p)
        outside = (p[0] - q[0]) * n[0] + (p[1] - q[1]) * n[1] + (p[2] - q[2]) * n[2] > 0
        value[i] = d if outside else -d
    known = np.abs(value) < 2.5 * grid.h
    field[tuple(near[known].T)] = value[known]
    return field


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


def _on_source(sid):
    """Coordinates of this body as those of the source, near a structure."""
    A, b = _affine(sid)
    back = np.linalg.inv(A)
    return lambda x: [sum(back[k][a] * (x[a] - b[a]) for a in range(3)) for k in range(3)]


def _there(sid, point):
    """A point of the source on the body at work, as the structure near it went; metres."""
    A, b = _affine(sid)
    return A @ np.asarray(point, float) + b


def _scale(sid):
    return float(np.cbrt(np.linalg.det(_affine(sid)[0])))


# ------------------------------------------------------------------------------------------------- head, hand, foot


def _grid(lo, hi, midline=False):
    g = voxel.Grid.around(lo, hi, FINE, pad=6)
    return voxel.Grid(g.lo, (-g.lo[0], *g.shape[1:]), FINE) if midline else g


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
    ears, lips = carried(bp3d.load(*EAR)), carried(bp3d.load(*LIPS))
    ear = meshops.compact(ears[0], ears[1][ears[0][ears[1]].mean(axis=1)[:, 0] < 0])
    top = V[V[:, 1] > cut + 0.05]
    neck = V[(V[:, 1] > cut - 0.004) & (V[:, 1] < cut + 0.004)]
    lo = np.minimum(np.minimum(top.min(axis=0), ear[0].min(axis=0)), [neck[:, 0].min(), cut, neck[:, 2].min()])
    g = _grid(lo - [0, 0.004, 0], np.maximum(top.max(axis=0), [0, 0, neck[:, 2].max()]) * [0, 1, 1], midline=True)
    x = _coords(g)
    ball = eye_distance(_on_source("eyeball")(x)) * _scale("eyeball")
    # the inside of the source's thin skin, its lids closed over the eye behind them
    wall = voxel.voxelize(V, F, g) | voxel.surface(V, F, g)
    at = np.round(g.index(_there("eyeball", eyes.shape()["globe"][0]))).astype(int)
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
    field = joined(field, distance(ear, g, voxel.voxelize(*ear, g)), 0.0012)
    mouth = ndimage.gaussian_filter(distance(lips, g, voxel.voxelize(*lips, g)), 1.0)
    field = joined(field, mouth - 0.0002, 0.0006)
    for name, sid in (("nostril", "nasal_cartilages"), ("meatus", "auricle")):
        hole = own[name]
        radii = np.array(hole["radii"]) / 1000 * _scale(sid)
        solid = ellipsoid(g, np.array(hole["at"]) / 1000, radii, _axes(hole["along"], (0, 1, 0)), _on_source(sid))
        field = without(field, solid, 0.001)
    return g, np.minimum(field, ball)


def auricle():
    """The cartilage of the right ear on the source's body: the form of its skin drawn in by that skin's thickness, and
    none in the lobule."""
    own = spec()["head"]["auricle"]
    V, F = bp3d.load(*EAR)
    V, F = meshops.compact(V, F[V[F].mean(axis=1)[:, 0] < 0])
    g = _grid(V.min(axis=0), V.max(axis=0))
    solid = distance((V, F), g, voxel.voxelize(V, F, g)) + own["skin"] / 1000
    solid = without(solid, _coords(g)[1] - own["lobule_below"] / 1000, 0.002)
    V, F = voxel.mesh(ndimage.gaussian_filter(solid, 0.6), g)
    label = meshops.components(F, len(V))
    return meshops.compact(V, F[label == np.bincount(label).argmax()])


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


def foot(cut, ankle):
    """(grid, signed distance) of the right foot below the height `cut`: the source's skin as far as the webs of the
    toes, and beyond them each toe round its bones, which the scan has as one."""
    own = spec()["foot"]
    V, F = carried(bp3d.load(*geometry.SKIN), 2)
    bones = np.concatenate([V_ for _, V_, _ in geometry.load_meshes()["foot_bones"]])
    here = (V[:, 0] < 0) & (V[:, 1] < cut + 0.01) & (np.abs(V[:, 0] - bones[:, 0].mean()) < 0.10)
    g = _grid(V[here].min(axis=0) - 0.006, [V[here, 0].max(), cut + 0.006, V[here, 2].max() + 0.006])
    field = distance((V, F), g, _within(V, F, g))
    x, size, digits = _coords(g), _scale("foot_bones"), _digits("foot_bones", ankle)
    sole = _there("foot_bones", np.array(own["sole_at"]) / 1000)[1]
    toes, ahead = [], []
    for d in "12345":
        soft = own["hallux" if d == "1" else "toe"]
        chain = [digits[k + d] for k in ("PP", "MP", "DP") if k + d in digits]
        toe = None
        for base, tip, r0, r1 in chain:
            last = tip is chain[-1][1]
            r0, r1 = (np.array([r0, r1]) * [0.92, 1.0]) + soft["round"] / 1000 * size
            end = tip + (tip - base) / np.linalg.norm(tip - base) * (soft["beyond"] / 1000 * size - r1) if last else tip
            piece = cone(g, base, end, r0, r1)
            toe = piece if toe is None else joined(toe, piece, 0.002)
        base, tip = chain[-1][:2]
        pulp = base + 0.62 * (tip - base) - [0, soft["pulp_down"] / 1000 * size, 0]
        r = soft["pulp"] / 1000 * size
        toe = joined(toe, cone(g, pulp, pulp + 1e-6, r, r), 0.003)
        toes.append(without(toe, x[1] - sole, 0.003))  # the sole flattens it
        base, tip = chain[0][:2]
        way = (tip - base) / np.linalg.norm(tip - base)
        ahead.append(sum((x[a] - base[a]) * way[a] for a in range(3)) - own["web"] * np.linalg.norm(tip - base))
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
    g = _grid(lo, [hi[0], cut + 0.006, hi[2]])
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
            field = joined(field, ndimage.gaussian_filter(away, 1.0) - clear, 0.0015)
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
        y = float(end + away * own[part] / 1000 * _scale("tibia"))
        V = points(*limb)
        out[part] = (y, part == "head", V[np.abs(V[:, 1] - y) < 0.01].mean(axis=0))
    return out


def field(part, cut, centre):
    """(grid, signed distance) of a part's skin beyond its cut; the head's is its right half."""
    return head(cut) if part == "head" else (hand if part == "hand" else foot)(cut, centre)

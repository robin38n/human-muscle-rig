"""The eyes: globe, cornea, iris and pupil at the sizes eyes are measured to have (`eye` of catalog/sheets.yaml).

BodyParts3D's globe is 26.2 mm wide and its cornea 14.1 mm, eight and seventeen percent more than measured. The muscles
of the eye, which the source fits to its larger globe, are drawn in to the smaller one. All of it is the right eye's, in
model space; the lids over it are lids.py's.
"""

import functools

import numpy as np
import yaml

from . import meshops
from .paths import CATALOG

AROUND = ("extraocular_muscles",)  # structures of the source that lie on its globe
NEAR, FAR = 0.003, 0.014  # metres off the source's globe up to which they move with it, and beyond which they stay
LIFT = 0.0003  # iris and pupil lie so far over the globe, which has no clear cornea for them to lie behind
ROUND, RINGS = 24, 11  # corners round the eye, and rings of them from the back to the cornea


@functools.cache
def spec():
    given = yaml.safe_load(open(CATALOG / "sheets.yaml", encoding="utf-8"))["eye"]
    return {k: np.array(v, float) / 1000 if np.ndim(v) else v for k, v in given.items()}


@functools.cache
def shape():
    """{globe: (centre, half its size along x, y and z), cornea: (centre, radius), limbus: radius of the cornea's rim,
    pupil: its radius}. The globe is as round from the front as eyes are and flatter from front to back."""
    own = spec()
    rim, bend, wide = own["cornea"] / 2000, own["curvature"] / 1000, own["width"] / 2000
    height = bend - np.sqrt(bend**2 - rim**2)  # of the cornea over its rim
    before = np.sqrt(1 - (rim / wide) ** 2)  # where that lies on the globe, in halves of its length
    deep = (own["length"] / 1000 - height) / (1 + before)
    ahead = np.array([0.0, 0.0, 1.0])
    globe = own["front"] - ahead * (height + deep * before)
    return {"globe": (globe, np.array([wide, wide, deep])), "cornea": (own["front"] - ahead * bend, bend),
            "limbus": rim, "pupil": own["pupil"] / 2000}  # fmt: skip


def surface(r):
    """Height along z of the front of the eye at r metres from its axis; beyond the globe that of its widest place."""
    (globe, (wide, _, deep)), (cornea, bend) = shape()["globe"], shape()["cornea"]
    on_globe = globe[2] + deep * np.sqrt(np.maximum(1 - (r / wide) ** 2, 0))
    return np.where(r < shape()["limbus"], cornea[2] + np.sqrt(np.maximum(bend**2 - r**2, 0)), on_globe)


def _distances(x):
    """Signed distances to globe and cornea at coordinates [x, y, z]: exact on the globe, near it by a hundredth."""
    (globe, half), (cornea, bend) = shape()["globe"], shape()["cornea"]
    q = [x[a] - globe[a] for a in range(3)]
    near = np.sqrt(sum((q[a] / half[a]) ** 2 for a in range(3)))
    slope = np.sqrt(sum((q[a] / half[a] ** 2) ** 2 for a in range(3)))
    ball = np.sqrt(sum((x[a] - cornea[a]) ** 2 for a in range(3))) - bend
    return near * (near - 1) / np.maximum(slope, 1e-9), ball


def distance(x):
    """Signed distance to the eye at coordinates [x, y, z]."""
    return np.minimum(*_distances(x))


def _turned(radii, heights):
    """A surface of revolution about the eye's axis: rings of these radii at these heights, a point where one is 0."""
    x, y = shape()["globe"][0][:2]
    angle = np.arange(ROUND) * 2 * np.pi / ROUND
    V, rings = [], []
    for r, z in zip(radii, heights):
        rings.append(np.arange(1 if r == 0 else ROUND) + len(V))
        V += [(x, y, z)] if r == 0 else [(x + r * np.cos(a), y + r * np.sin(a), z) for a in angle]
    F = []
    for a, b in zip(rings, rings[1:]):
        for k in range(ROUND):
            p, q, r, s = a[k % len(a)], a[(k + 1) % len(a)], b[(k + 1) % len(b)], b[k % len(b)]
            F += [f for f in ((p, q, r), (p, r, s)) if len(set(f)) == 3]
    return np.array(V), np.array(F)


def meshes():
    """{structure id: (V, F)} of the right eye: closed meshes. Iris and pupil lie on the front of the globe."""
    eye = shape()
    (globe, (wide, _, deep)), rim, pupil = eye["globe"], eye["limbus"], eye["pupil"]
    back = np.linspace(np.pi, np.arcsin(rim / wide), RINGS)  # from the back pole to the rim of the cornea
    front = rim * np.array([0.7, 0.35, 0.0])
    ball = _turned(np.r_[0, wide * np.sin(back[1:]), front], np.r_[globe[2] + deep * np.cos(back), surface(front)])
    out = {"eyeball": ball}
    for sid, radii in (("iris", np.linspace(rim, pupil, 5)), ("pupil", pupil * np.array([1.0, 0.5, 0.0]))):
        V, F = _turned(radii, surface(radii))
        used, faces = meshops.shell_faces(F)
        out[sid] = np.concatenate([V[used] + [0, 0, LIFT], V[used] - [0, 0, LIFT]]), faces
    return {sid: (V, F if meshops.volume(V, F) > 0 else F[:, ::-1]) for sid, (V, F) in out.items()}


def drawn_in(V):
    """Points round the source's globe where they lie round this one: near it they move and shrink with it."""
    centre, radius = spec()["source_centre"], spec()["source_radius"] / 1000
    v = V - centre
    t = np.clip((np.linalg.norm(v, axis=1) - radius - NEAR) / (FAR - NEAR), 0, 1)
    share = (1 - t * t * (3 - 2 * t))[:, None]
    globe, half = shape()["globe"]
    return V + share * (globe - centre + (half / radius - 1) * v)


def out_of(V, off=0.0):
    """Points with those within the right eye, or nearer to it than `off` metres, moved out of it the shortest way."""
    (globe, half), (cornea, _) = shape()["globe"], shape()["cornea"]
    V = V.copy()
    for _ in range(4):
        by_globe, by_cornea = _distances(V.T)
        d = np.minimum(by_globe, by_cornea)
        near = np.flatnonzero(d < off - 1e-6)
        if not len(near):
            break
        way = np.where((by_cornea < by_globe)[near, None], V[near] - cornea, (V[near] - globe) / half**2)
        V[near] += (off - d[near])[:, None] * way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    return V

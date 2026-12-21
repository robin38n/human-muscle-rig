"""The eyes: globe, cornea, iris and pupil at the sizes eyes are measured to have (`eye` of catalog/sheets.yaml).

BodyParts3D's globe is 26.2 mm wide and its cornea 14.1 mm, eight and twenty percent more than measured. These end where
its cornea ends, so that they lie behind its lids as its own do, and what the source fits to its larger globe, the eye's
muscles and the plates of the lids, is drawn in to the smaller one. All of it is the right eye's, in model space.
"""

import functools

import numpy as np
import yaml

from . import meshops
from .paths import CATALOG

AROUND = ("extraocular_muscles", "tarsal_plates")  # structures of the source that lie on its globe
NEAR, FAR = 0.003, 0.014  # metres off the source's globe up to which they move with it, and beyond which they stay
LIFT = 0.0003  # iris and pupil lie so far over the globe, which has no clear cornea for them to lie behind
ROUND, RINGS = 24, 11  # corners round the eye, and rings of them from the back to the cornea


@functools.cache
def spec():
    given = yaml.safe_load(open(CATALOG / "sheets.yaml", encoding="utf-8"))["eye"]
    return {k: np.array(v, float) / 1000 if np.ndim(v) else v for k, v in given.items()}


@functools.cache
def shape():
    """{globe: (centre, radius), cornea: (centre, radius), limbus: radius of the cornea's rim, pupil: its radius}."""
    own = spec()
    rim, bend = own["cornea"] / 2000, own["curvature"] / 1000
    radius = own["length"] / 2000 - 0.0002  # the cornea stands out from the globe
    height = bend - np.sqrt(bend**2 - rim**2)
    ahead = np.array([0.0, 0.0, 1.0])
    globe = own["front"] - ahead * (height + np.sqrt(radius**2 - rim**2))
    return {"globe": (globe, radius), "cornea": (own["front"] - ahead * bend, bend), "limbus": rim,
            "pupil": own["pupil"] / 2000}  # fmt: skip


def surface(r):
    """Height along z of the front of the eye at r metres from its axis."""
    (globe, radius), (cornea, bend) = shape()["globe"], shape()["cornea"]
    on_globe = globe[2] + np.sqrt(np.maximum(radius**2 - r**2, 0))
    return np.where(r < shape()["limbus"], cornea[2] + np.sqrt(np.maximum(bend**2 - r**2, 0)), on_globe)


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
    (globe, radius), rim, pupil = eye["globe"], eye["limbus"], eye["pupil"]
    back = np.linspace(np.pi, np.arcsin(rim / radius), RINGS)  # from the back pole to the rim of the cornea
    front = rim * np.array([0.7, 0.35, 0.0])
    ball = _turned(np.r_[0, radius * np.sin(back[1:]), front], np.r_[globe[2] + radius * np.cos(back), surface(front)])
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
    globe, own = shape()["globe"]
    return V + share * (globe - centre + (own / radius - 1) * v)

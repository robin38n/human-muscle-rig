"""The fourth step of the cover (cover_steps.py): the light on the finished skin, at rest and as poses open it, and the
morphs of raised arms (morphs.py)."""

from types import SimpleNamespace

import numpy as np

from . import cover_steps, drape, meshops, model, morphs, shade, subcutis, unfold
from .cover_fat import _calmed
from .cover_skin import _diffuse, _edges, _symmetric, _unit

FAR_SHADE = 0.06  # metres over which what stands over the skin still shades it
LIGHT = 0.4  # how bright the darkest place of skin and fat is, of the palette's range
SOFT_SHADE = 1.2  # edge lengths over which the skin's shading is softened


def _store():
    cover_steps.leave("light", _made(cover_steps.taken("fat"), print))


def _made(skin, log):
    """Of the finished `skin` (cover_fat.py) by its points: the normals it is `lit` by and its `shading`, and what the
    morphs add to the points (`moves`), to those normals (`light`) and to the ways in (`inward`)."""
    skeleton, V, F, W, n = model.build(log).skeleton, skin.V, skin.F, skin.W, skin.n
    mirror, N = _symmetric(V, F)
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
    even = V - skin.rise  # without the short forms, whose light is not taken from the faces
    _, along = _symmetric(even, F)
    calm = subcutis.load()["light"][skeleton.body] / 1000
    lit = _calmed(even, F, unfold.lit(even, F, along, W, exposure, skeleton), skin.fine, calm)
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
    moves, light, inward = morphs.fitted(even, F, [lit, n], W, skin.held, mirror, skeleton, log)
    return SimpleNamespace(lit=_unit(lit - skin.tilt), shading=shading, moves=moves, light=light, inward=inward)

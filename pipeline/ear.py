"""The cartilage of the ears. BodyParts3D has the ear's skin alone (`ear` of catalog/sheets.yaml)."""

import numpy as np
import yaml
from scipy import ndimage

from . import bp3d, meshops, voxel
from .paths import CATALOG
from .solids import coords, distance, lattice, without

SKIN = ("FJ2811", "external ear")


def cartilage():
    """That of the right ear on the source's body: the form of its skin drawn in by that skin's thickness, without the
    lobule."""
    own = yaml.safe_load(open(CATALOG / "sheets.yaml", encoding="utf-8"))["ear"]
    V, F = bp3d.load(*SKIN)
    V, F = meshops.compact(V, F[V[F].mean(axis=1)[:, 0] < 0])
    g = lattice(V.min(axis=0), V.max(axis=0))
    solid = distance((V, F), g, voxel.voxelize(V, F, g)) + own["skin"] / 1000
    solid = without(solid, coords(g)[1] - own["lobule_below"] / 1000, 0.002)
    V, F = voxel.mesh(ndimage.gaussian_filter(solid, 0.6), g)
    label = meshops.components(F, len(V))
    return meshops.compact(V, F[label == np.bincount(label).argmax()])

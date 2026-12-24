"""What lies in which file of a release (ADR 45): the figure of muscles, bones and tendons with a smooth head; the face
that can take that head's place; the fat, skin and hair that cover both, with the smooth head's skin; and the complete
figure in one file. No face of the surface lies in two of the first three.
"""

import dataclasses

import numpy as np

from . import catalog, model

FACE = "face_"  # before the name of a layer: the part of it that lies in the face's file


def _part(layer, mine, name):
    """The points `mine` of a layer with their faces, as a layer of that name."""
    F = layer.F[mine[layer.F[:, 0]]]
    arrays = {key: getattr(layer, key)[mine] for key in ("V", "N", "UV", "joints", "weights", "cell", "occlusion")}
    return dataclasses.replace(layer, name=name, F=(np.cumsum(mine) - 1)[F].astype(np.uint32), **arrays)


def of_face(instances):
    """Those of `instances` in the face's file: what the smooth head stands for, but for what covers that."""
    return [i for i in instances if i.structure.id in catalog.of_a_face() and i.structure.layer in model.LAYER_ORDER]


def figure(full, head):
    """The full model with the smooth head in place of its face: what the release's main files hold."""
    cells = [i.cell for i in of_face(full.instances)]
    layers = {name: _part(layer, ~np.isin(layer.cell, cells), name) for name, layer in full.layers.items()}
    layers["shell"] = dataclasses.replace(head.layers["head"], name="shell")
    return model.Model(full.skeleton, layers)


def face(full):
    """What makes the face of the full model, each layer's part of it a layer of its own."""
    cells = [i.cell for i in of_face(full.instances)]
    parts = {name: np.isin(layer.cell, cells) for name, layer in full.layers.items()}
    layers = {FACE + name: _part(full.layers[name], mine, FACE + name) for name, mine in parts.items()}
    return model.Model(full.skeleton, layers)


def over(cover, head):
    """The fat, the skin and the hair, and the smooth head's skin."""
    return model.Model(cover.skeleton, cover.layers | {"head_skin": head.layers["head_skin"]})


def complete(full, cover):
    """The full model with its face and all that covers it."""
    return model.Model(full.skeleton, full.layers | cover.layers)

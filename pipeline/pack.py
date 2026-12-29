import dataclasses

import numpy as np

from . import catalog, model

FACE = "face_"


def _part(layer, mine, name):
    F = layer.F[mine[layer.F[:, 0]]]
    arrays = {key: getattr(layer, key)[mine] for key in ("V", "N", "UV", "joints", "weights", "cell", "occlusion")}
    return dataclasses.replace(layer, name=name, F=(np.cumsum(mine) - 1)[F].astype(np.uint32), **arrays)


def of_face(instances):
    return [i for i in instances if i.structure.id in catalog.of_a_face()]


def figure(full, head):
    cells = [i.cell for i in of_face(full.instances)]
    layers = {name: _part(layer, ~np.isin(layer.cell, cells), name) for name, layer in full.layers.items()}
    layers["shell"] = dataclasses.replace(head.layers["head"], name="shell")
    return model.Model(full.skeleton, layers)


def face(full):
    cells = [i.cell for i in of_face(full.instances)]
    parts = {name: np.isin(layer.cell, cells) for name, layer in full.layers.items()}
    layers = {FACE + name: _part(full.layers[name], mine, FACE + name) for name, mine in parts.items()}
    return model.Model(full.skeleton, layers)

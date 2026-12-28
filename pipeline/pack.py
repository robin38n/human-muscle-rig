"""What lies in which file of a release (ADR 45): the figure of muscles, bones and tendons with a smooth head; the face
that can take that head's place; and the complete figure, with its face, in one file. In all of them what the shapes of
a limb move (forms.py) is a part of its own beside the layers, one for each limb and side: a renderer keeps every shape
for every point of a part, and each limb has shapes that no other needs.
"""

import dataclasses

import numpy as np

from . import catalog, forms, model

FACE = "face_"


def _part(layer, mine, name):
    F = layer.F[mine[layer.F[:, 0]]]
    keys = "V", "N", "UV", "joints", "weights", "cell", "occlusion", "shapes", "limb"
    arrays = {key: getattr(layer, key)[mine] for key in keys if getattr(layer, key) is not None}
    return dataclasses.replace(layer, name=name, F=(np.cumsum(mine) - 1)[F].astype(np.uint32), **arrays)


def _still(layer):
    """A layer without shapes: what no limb's shapes move."""
    return dataclasses.replace(layer, shapes=None, drive=None, limb=None)


def _limbs(layers):
    """The layers, and after them what of them moves with a limb's shapes: {limb_layer: its part}."""
    out, apart = {}, {}
    for name, layer in layers.items():
        limb = np.zeros(len(layer.V), np.uint8) if layer.limb is None else layer.limb
        rest = _part(layer, limb == 0, name) if limb.any() else layer
        out[name] = _still(rest)
        for k, side in enumerate(forms.limbs()):
            if k and (mine := limb == k).any():
                part = _part(layer, mine, f"{side}_{name}")
                moves = np.abs(part.shapes[..., :3]).max(axis=(0, 2)) > 0
                sizes = np.cumsum([0, *(len(form.offset) for form in part.drive.forms)])
                own = [n for n, (a, b) in enumerate(zip(sizes, sizes[1:])) if moves[a:b].any()]
                columns = [k for n in own for k in range(sizes[n], sizes[n + 1])]
                kept = forms.Forms([part.drive.forms[n] for n in own])
                apart[part.name] = dataclasses.replace(part, shapes=part.shapes[:, columns], drive=kept, limb=None)
    return {**out, **apart}


def layer_of(name):
    """The layer that a part of a file is shown with, None for a layer itself."""
    limb = next((limb for limb in forms.limbs()[1:] if name.startswith(f"{limb}_")), None)
    return name[len(limb) + 1 :] if limb else catalog.SHOWN_WITH.get(name)


def of_face(instances):
    return [i for i in instances if i.structure.id in catalog.of_a_face()]


def figure(full, head):
    cells = [i.cell for i in of_face(full.instances)]
    layers = {name: _part(layer, ~np.isin(layer.cell, cells), name) for name, layer in full.layers.items()}
    layers["shell"] = dataclasses.replace(head.layers["head"], name="shell")
    return model.Model(full.skeleton, _limbs(layers))


def complete(full):
    """The full model with its face, in the parts of its file."""
    return model.Model(full.skeleton, _limbs(full.layers))


def face(full):
    cells = [i.cell for i in of_face(full.instances)]
    parts = {name: np.isin(layer.cell, cells) for name, layer in full.layers.items()}
    layers = {FACE + name: _still(_part(full.layers[name], mine, FACE + name)) for name, mine in parts.items()}
    return model.Model(full.skeleton, layers)

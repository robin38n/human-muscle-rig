"""What lies in which file of a release (ADR 45): the figure of muscles, bones and tendons with a smooth head; the face
that can take that head's place; and the complete figure, with its face, in one file. In all of them what the shapes of
a limb move (forms.py) is a part of its own beside the layers, one for each limb and side: a renderer keeps every shape
for every point of a part, and each limb has shapes that no other needs.
"""

import dataclasses

import numpy as np

from . import catalog, forms, model

FACE = "face_"  # before the name of a layer: the part of it that lies in the face's file
UNITS = 32  # per metre in a GLB limb's bind space, so a signed short spans steps of about a micrometre
STILL = 3e-6  # metres below which a shape leaves a point where it is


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


def scaled(m):
    """Keep both the move and the turn in [-1, 1] in the GLB. The same share multiplies both, in every part that
    uses a shape. Put its scale in the function of the pose, so clips and apps use the same numbers in both formats.
    """
    parts = {
        name: dataclasses.replace(layer, shapes=layer.shapes.copy())
        for name, layer in m.layers.items()
        if layer.shapes is not None
    }
    sizes = {}
    for part in parts.values():
        moves = part.shapes
        moves[np.linalg.norm(moves[:, :, :3], axis=2) <= STILL] = 0
        largest = np.abs(moves).max(axis=0)
        needed = np.maximum(UNITS * largest[:, :3].max(1), largest[:, 3:].max(1))
        for name, size in zip(part.drive.names, needed):
            sizes[name] = max(sizes.get(name, 1.0), float(size))

    def scaled(form):
        scale = np.array([sizes[name] for name in form.names])
        return dataclasses.replace(form, offset=form.offset * scale, factors=form.factors * scale)

    for part in parts.values():
        part.shapes /= np.array([sizes[name] for name in part.drive.names], np.float32)[:, None]
        part.drive = forms.Forms([scaled(form) for form in part.drive.forms])
    return dataclasses.replace(m, layers=m.layers | parts)


def layer_of(name):
    """The layer that a part of a file is shown with, None for a layer itself."""
    limb = next((limb for limb in forms.limbs()[1:] if name.startswith(f"{limb}_")), None)
    return name[len(limb) + 1 :] if limb else catalog.SHOWN_WITH.get(name)


def bind_space(layer, layers):
    """The surface to store and whether its bind reflects x. Equal moves on the two sides can share the same bytes,
    while indices of triangles and joints, palette cells and how much of a shape a clip takes stay each side's own.
    """
    if layer.shapes is not None and "_l_" in layer.name:
        right = layers.get(layer.name.replace("_l_", "_r_"))
        flip = np.array([-1, 1, 1], np.float32)
        if (
            right is not None
            and right.shapes is not None
            and right.shapes.shape == layer.shapes.shape
            and np.array_equal(right.V * flip, layer.V)
            and np.allclose(right.N * flip, layer.N, atol=1e-6, rtol=0)
            and np.allclose(right.shapes * np.tile(flip, 2), layer.shapes, atol=1e-12, rtol=0)
        ):
            return right, True
    return layer, False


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

import numpy as np

from . import meshops, native, voxel
from .lattice import bounds

SKIN = 1
BESIDE = 4
MARGIN = 12
CLEAR = 0.1


def through(V, F):
    used, edges = np.unique(F), meshops.edges_of(F)[0]
    pieces = len(np.unique(meshops.components(F, len(V))))
    return pieces - (len(used) - len(edges) + len(F)) // 2


def towards(solid, wanted, turn):
    out = np.array(solid, bool, order="C")
    wanted, turn = np.ascontiguousarray(wanted), np.ascontiguousarray(turn, np.float32)
    native.compiled("holes", "towards")(out, out.shape, wanted, turn)
    return out


def cleared(solid, turn):
    out = np.array(solid, bool, order="C")
    native.compiled("holes", "cleared")(out, out.shape, np.ascontiguousarray(turn, np.float32))
    return out


def _through_cells(solid):
    solid = np.ascontiguousarray(solid)
    parts, hollows = voxel.labelled(solid)[1], voxel.labelled(~solid)[1] - 1
    return parts + hollows - native.compiled("holes", "euler")(solid, solid.shape)


def closed(solid, across):
    reach, pad = across / 2, int(across) // 2 + 2
    whole = np.pad(solid, pad)
    if not _through_cells(whole):
        return solid
    near = voxel.distance(whole, reach + 1).astype(np.float32)
    level = voxel.distance(near > reach, reach + 1) > reach
    full = towards(whole, near <= reach, near)
    native.compiled("holes", "filled")(full, full.shape)
    middle_last = voxel.distance(~full) - near
    skin = towards(full, whole, middle_last) & ~whole
    if not skin.any():
        return solid
    plug = voxel.grown(skin, SKIN) | voxel.grown(skin, BESIDE) & level
    return towards(full, whole | plug & full, middle_last)[pad:-pad, pad:-pad, pad:-pad]


def _led(field, held, level, h, other):
    wrong = (field < level) != held
    if not wrong.any():
        return field
    lo, hi = bounds(wrong)
    box = tuple(slice(max(a - MARGIN, 0), b + MARGIN) for a, b in zip(lo, hi))
    out, own, held = field.copy(), field[box], held[box]
    share = voxel.smoothed(voxel.grown(wrong[box], BESIDE).astype(np.float32), 1)
    even = own + share * (other(box) - own)
    least = np.where(held, np.minimum(even, level - CLEAR * h), np.maximum(even, level + CLEAR * h))
    out[box] = np.where((even < level) == held, even, least)
    return out


def mended(field, level, h, across):
    held = cleared(closed(field < level, across / h), np.abs(field - level))
    return _led(field, held, level, h, lambda box: voxel.sdf(held[box], h) + np.float32(level))


def _towards_both(own, wanted, field, out):
    return towards(towards(own, own | wanted, field), wanted, -out)


def kept(field, out, level, h):
    own, wanted = field < level, out < level
    held = _towards_both(own, wanted, field, out)
    torn = held != wanted
    if torn.any():
        held = _towards_both(own, np.where(voxel.grown(torn, BESIDE), own, wanted), field, out)
    held = cleared(held, np.abs(out - level))
    return _led(out, held, level, h, lambda box: field[box])

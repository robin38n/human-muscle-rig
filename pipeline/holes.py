import numpy as np

from . import graph, meshops, native, voxel
from .lattice import bounds

SKIN = 1
BESIDE = 4
MARGIN = 12
CLEAR = 0.1
PART = 100
NEARBY = 8
DIAGONALS = [way for way in np.ndindex(3, 3, 3) if way > (1, 1, 1) and way.count(1) < 2]


def through(V, F):
    unused = np.ones(len(V), bool)
    unused[F] = False
    alone = np.count_nonzero(unused)
    pieces = graph.parts(len(V), F[:, :2], F[:, 1:])[0] - alone
    return pieces - (len(V) - alone - meshops.edge_counts(F)[0] + len(F)) // 2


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
    out = np.pad(solid, pad)
    box = tuple(slice(a - pad, b + pad) for a, b in zip(*bounds(out)))
    whole = np.ascontiguousarray(out[box])
    if not _through_cells(whole):
        return solid
    near = voxel.distance(whole, reach + 1).astype(np.float32)
    full = towards(whole, near <= reach, near)
    native.compiled("holes", "filled")(full, full.shape)
    middle_last = voxel.distance(~full) - near
    skin = towards(full, whole, middle_last) & ~whole
    if not skin.any():
        return solid
    level = voxel.distance(near > reach, reach + 1) > reach
    plug = voxel.grown(skin, SKIN) | voxel.grown(skin, BESIDE) & level
    out[box] = towards(full, whole | plug & full, middle_last)
    return out[pad:-pad, pad:-pad, pad:-pad]


def _touching(labels, parts):
    touching, met = native.compiled("holes", "touching"), np.empty((1024, 2, 3), np.int64)
    while (many := touching(labels, labels.shape, parts, PART, np.array(DIAGONALS) - 1, met)) > len(met):
        met = np.empty((many, 2, 3), np.int64)
    return met[:many]


def joined(solid):
    labels, parts = voxel.labelled(solid)
    neck, one_with = np.zeros(solid.shape, bool), np.arange(parts + 1)
    for at, there in _touching(labels, parts) if parts > 1 else ():
        one, other = one_with[labels[tuple(at)]], one_with[labels[tuple(there)]]
        if one != other:
            neck[there[0], at[1], at[2]] = neck[there[0], there[1], at[2]] = True
            one_with[one_with == other] = one
    return towards(solid | neck, solid | voxel.grown(neck, SKIN), np.zeros(solid.shape)) if neck.any() else solid


def _meet_nearby(solid, one, other):
    lo = np.minimum(one, other) - NEARBY
    near = solid[tuple(map(slice, lo, np.maximum(one, other) + NEARBY + 1))]
    sides = voxel.labelled(np.ascontiguousarray(near))[0]
    return sides[tuple(one - lo)] == sides[tuple(other - lo)]


def sewn(solid, apart):
    whole = np.pad(solid, NEARBY + apart)
    for steps in range(2, apart + 1):
        for way in np.array([way for way in np.ndindex(3, 3, 3) if way > (1, 1, 1)]) - 1:
            between = [tuple(-step * way) for step in range(1, steps + 1)]
            free = [np.roll(whole, step, axis=(0, 1, 2)) for step in between]
            for at in np.argwhere(whole & free[-1] & ~np.any(free[:-1], axis=0)):
                if not _meet_nearby(whole, at, at + steps * way):
                    line = np.zeros(whole.shape, bool)
                    line[tuple((at + np.arange(steps + 1)[:, None] * way).T)] = True
                    whole |= voxel.grown(line, SKIN)
    inner = slice(NEARBY + apart, -NEARBY - apart)
    return whole[inner, inner, inner]


def _box(at, margin):
    return tuple(slice(max(low - margin, 0), high + margin + 1) for low, high in zip(at.min(axis=0), at.max(axis=0)))


def _groups(at, apart):
    for along in at.T:
        places = np.unique(along)
        gaps = np.flatnonzero(np.diff(places) > apart)
        if len(gaps):
            low = along <= places[gaps[len(gaps) // 2]]
            return _groups(at[low], apart) + _groups(at[~low], apart)
    return [at]


def _led(field, held, level, h, other):
    wrong = voxel.below(field, level) != held
    at = np.stack(np.unravel_index(np.flatnonzero(wrong), wrong.shape), axis=1)
    if not len(at):
        return field
    out, other = field.copy(), other(at)
    for box in (_box(some, 2 * BESIDE) for some in _groups(at, 4 * BESIDE)):
        own, kept = field[box], held[box]
        share = voxel.smoothed(voxel.grown(wrong[box], BESIDE).astype(np.float32), 1)
        even = own + share * (other(box) - own)
        least = np.where(kept, np.minimum(even, level - CLEAR * h), np.maximum(even, level + CLEAR * h))
        out[box] = np.where((even < level) == kept, even, least)
    return out


def _of_cells(held, level, h):
    def around(at):
        whole = _box(at, MARGIN)
        inside = voxel.sdf_in_boxes(held[whole], h)
        lows = [along.start for along in whole]
        return lambda box: inside(tuple(slice(b.start - low, b.stop - low) for b, low in zip(box, lows))) + level

    return around


def mended(field, level, h, across, torn=0):
    whole = sewn(joined(voxel.below(field, level)), round(torn / h))
    held = cleared(closed(whole, across / h), np.abs(field - level))
    return _led(field, held, level, h, _of_cells(held, np.float32(level), h))


def _towards_both(own, wanted, field, out):
    return towards(towards(own, own | wanted, field), wanted, -out)


def kept(field, out, level, h):
    own, wanted = voxel.below(field, level), voxel.below(out, level)
    held = _towards_both(own, wanted, field, out)
    torn = held != wanted
    if torn.any():
        held = _towards_both(own, np.where(voxel.grown(torn, BESIDE), own, wanted), field, out)
    held = cleared(held, np.abs(out - level))
    return _led(out, held, level, h, lambda _: field.__getitem__)

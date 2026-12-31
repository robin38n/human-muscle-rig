import numpy as np

from . import forms, native


def skin(V, joints, weights, shaped=()):
    n, wide = joints.shape
    V = np.ascontiguousarray(V, np.float64)
    held, share = np.zeros((n, 4), np.uint16), np.zeros((n, 4))
    held[:, :wide], share[:, :wide] = joints, weights
    lead = held[np.arange(n), np.argmax(share, axis=1)].astype(np.int64)
    order, first_point, first_tile, many = (np.empty(size, np.int64) for size in (n, n + 1, n + 1, 2))
    native.compiled("tiled", "laid")(V, lead, order, first_point, first_tile, many)
    first_point, first_tile = first_point[: many[0]], first_tile[: many[1]]
    V, held, share, bounds = V[order], held[order], share[order], []
    for first in (first_point, first_point[first_tile]):
        tiles = len(first) - 1
        middle, radius, first_bone, bones = np.empty((tiles, 3)), np.empty(tiles), np.empty(len(first), np.int64), None
        bones = np.empty(4 * n, np.int64)
        found = native.compiled("tiled", "bounded")(V, held, share, first, middle, radius, first_bone, bones)
        bounds.append((middle, radius, first_bone, bones[:found]))
    (middle, radius, first_bone, bones), (wide_middle, wide_radius, wide_first, wide_bones) = bounds
    driven, place = forms.driven(shaped), np.argsort(order, kind="stable")
    points = place[driven.arrays["spans"][:, 0]]
    tiles = np.searchsorted(first_point, points, side="right") - 1
    blocks = np.searchsorted(first_tile, tiles, side="right") - 1
    return native.struct(
        "tiles",
        "Skin",
        forms=driven,
        bounds=np.column_stack([tiles, len(middle) + blocks]),
        points=V,
        joints=held,
        weights=share,
        lead=lead[order],
        vertex=order,
        place=place,
        first_point=first_point,
        first_tile=first_tile,
        middle=np.concatenate([middle, wide_middle]),
        radius=np.concatenate([radius, wide_radius]),
        first_bone=np.concatenate([first_bone[:-1], wide_first + first_bone[-1]]),
        bones=np.concatenate([bones, wide_bones]),
    )

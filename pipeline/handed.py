import numpy as np

from . import graph, laid, meshops, solvers, strung

HELD = 1e4


def evened(parts, W, reach, much, held=None):
    V, F = meshops.merge(parts)
    area = np.bincount(F.ravel(), np.repeat(meshops.face_areas(V, F) / 3, 3), len(V))
    broad = laid._broadly(V, area)
    like, own = laid._from_around(V, area, reach), np.arange(len(V))
    apart = graph.Rows.listed(np.r_[own, like.row()], np.r_[own, like.to], np.r_[np.ones(len(V)), -like.value], len(V))
    stay = broad * np.where(held, HELD, 1.0) if held is not None else broad
    joints = np.flatnonzero(W.any(axis=0))
    out = np.zeros_like(W, dtype=float)
    out[:, joints] = np.maximum(solvers.normal_solved(apart, much * broad, stay, stay[:, None] * W[:, joints]), 0)
    return out / out.sum(axis=1, keepdims=True)


def _of(meshes, W, muscles):
    parts = [((sid, key), V, F) for sid in muscles for key, V, F in meshes[sid]]
    return parts, np.concatenate([W[part] for part, *_ in parts])


def _split(parts, W):
    return dict(zip([part for part, *_ in parts], np.split(W, np.cumsum([len(V) for _, V, _ in parts])[:-1])))


def settled(skeleton, spec, meshes, W):
    W = dict(W)
    for sheet in spec.get("evened", ()):
        parts, given = _of(meshes, W, sheet["muscles"])
        V, near = np.concatenate([V for _, V, _ in parts]), sheet["near"]
        far = np.linalg.norm(V - skeleton.positions[skeleton.index(near["joint"] + "_r")], axis=1) > near["within"]
        held = far | (strung._near(V, meshes, sheet["held"]) < strung.CONTACT)
        W |= _split(parts, evened([(V, F) for _, V, F in parts], given, sheet["reach"], sheet["much"], held))
    return W

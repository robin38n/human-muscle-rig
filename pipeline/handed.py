import numpy as np

from . import graph, laid, meshops, solvers, strung

HELD = 1e4


def _eased(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _shared(W, joints, fallback):
    part = np.zeros_like(W)
    part[:, joints] = W[:, joints]
    total = part.sum(axis=1, keepdims=True)
    return np.where(total > 1e-9, part / np.maximum(total, 1e-9), np.eye(W.shape[1])[fallback])


def place(points, skeleton, joint):
    way = skeleton.positions[joint] - skeleton.positions[skeleton.parents[joint]]
    axis = next(iter(skeleton.axes[skeleton.names[joint]].values()))
    way = way - (way @ axis) / (axis @ axis) * axis
    return (np.asarray(points, float) - skeleton.positions[joint]) @ (way / np.linalg.norm(way))


def over(W, points, skeleton, joint, begin, end, halfway=0.0, rider=None):
    W, helpers = np.asarray(W, float), list(skeleton.eases.get(joint, ()))
    share = _eased((place(points, skeleton, joint) - begin) / (end - begin))
    middle = 2 * halfway * share * (1 - share) if helpers else np.zeros(len(W))
    lower = [j for j in skeleton.below(joint) if j not in skeleton.keeps] if rider is None else [rider]
    upper = np.setdiff1d(np.arange(W.shape[1]), [*lower, *helpers])
    out = (1 - share - middle / 2)[:, None] * _shared(W, upper, skeleton.parents[joint])
    out += (share - middle / 2)[:, None] * _shared(W, lower, joint if rider is None else rider)
    for helper in helpers:
        out[:, helper] = middle / len(helpers)
    return out


def between(W, chain):
    W = np.array(W, float)
    total = W[:, chain].sum(axis=1)
    stage = W[:, chain] @ np.arange(len(chain)) / np.maximum(total, 1e-9)
    for k, joint in enumerate(chain):
        W[:, joint] = total * np.clip(1 - np.abs(stage - k), 0, 1)
    return W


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
        if "chain" in sheet:
            given = between(given, [skeleton.index(name) for name in sheet["chain"]])
        V = np.concatenate([V for _, V, _ in parts])
        held = strung._near(V, meshes, sheet["held"]) < strung.CONTACT
        if near := sheet.get("near"):
            held |= (
                np.linalg.norm(V - skeleton.positions[skeleton.index(near["joint"] + "_r")], axis=1) > near["within"]
            )
        W |= _split(parts, evened([(V, F) for _, V, F in parts], given, sheet["reach"], sheet["much"], held))
    for hinge in spec.get("over", ()):
        parts, given = _of(meshes, W, hinge["muscles"])
        joint = skeleton.index(hinge["joint"] + "_r")
        rider = skeleton.index(hinge["rider"] + "_r") if "rider" in hinge else None
        V = np.concatenate([V for _, V, _ in parts])
        W |= _split(parts, over(given, V, skeleton, joint, *hinge["span"], hinge.get("halfway", 0.0), rider))
    return W

import numpy as np

from . import graph, laid, meshops, solvers, strung

HELD = 1e4
SOFT = 0.002
FADE = 0.01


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
    way /= np.linalg.norm(way)
    off = np.asarray(points, float) - skeleton.positions[joint]
    return off @ way, off @ np.cross(axis / np.linalg.norm(axis), way)


def over(W, points, skeleton, joint, begin, end, halfway=0.0, rider=None, crook=None, stays=0.0):
    W, helpers = np.asarray(W, float), list(skeleton.eases.get(joint, ()))
    along, inward = place(points, skeleton, joint)
    if crook is not None:
        inside = _eased(inward / crook["deep"])
        begin, end = (out + inside * (within - out) for out, within in zip((begin, end), crook["span"]))
    share = _eased((along - begin) / (end - begin)) * (1 - stays)
    middle = np.minimum(1 - np.abs(1 - 2 * share), 2 * halfway * share * (1 - share)) * bool(helpers)
    lower = [j for j in skeleton.below(joint) if j not in skeleton.keeps] if rider is None else [rider]
    upper = np.setdiff1d(np.arange(W.shape[1]), [*lower, *helpers])
    out = (1 - share - middle / 2)[:, None] * _shared(W, upper, skeleton.parents[joint])
    out += (share - middle / 2)[:, None] * _shared(W, lower, joint if rider is None else rider)
    for helper in helpers:
        out[:, helper] = middle / len(helpers)
    return out


def turned(W, points, skeleton, joint, begin, end):
    W, below = np.array(W, float), skeleton.below(joint)
    stages = [skeleton.parents[joint], *skeleton.eases.get(joint, ())]
    bone = skeleton.positions[skeleton.child(joint)] - skeleton.positions[joint]
    along = (np.asarray(points, float) - skeleton.positions[joint]) @ bone / (bone @ bone)
    stage = len(stages) * np.clip((along - begin) / (end - begin), 0, 1)
    whole, lower = W[:, [*stages, *below]].sum(axis=1), _shared(W, below, joint)[:, below]
    for k, helper in enumerate(stages):
        W[:, helper] = whole * np.clip(1 - np.abs(stage - k), 0, 1)
    W[:, below] = (whole * np.clip(1 + stage - len(stages), 0, 1))[:, None] * lower
    return W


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
        beside = set(sheet.get("beside", ()))
        parts, given = _of(meshes, W, [*sheet["muscles"], *sheet.get("beside", ())])
        V = np.concatenate([V for _, V, _ in parts])
        off = strung._near(V, meshes, sheet["held"]) - strung.CONTACT
        off[np.repeat([sid in beside for (sid, _), *_ in parts], [len(V) for _, V, _ in parts])] = -1
        if near := sheet.get("near"):
            centre = skeleton.positions[skeleton.index(near["joint"] + "_r")]
            off[np.linalg.norm(V - centre, axis=1) > near["within"]] = -1
        chain, free = [skeleton.index(name) for name in sheet.get("chain", ())], _eased(off / FADE)[:, None]
        if chain:
            given = given + free * (between(given, chain) - given)
        now = evened([(V, F) for _, V, F in parts], given, sheet["reach"], sheet["much"], off < 0)
        if sheet.get("again"):
            now = now + free * (between(now, chain) - now)
        now = _split(parts, now)
        W |= {part: shares for part, shares in now.items() if part[0] not in beside}
    for hinge in spec.get("over", ()):
        parts, given = _of(meshes, W, hinge["muscles"])
        joint = skeleton.index(hinge["joint"] + "_r")
        rider = skeleton.index(hinge["rider"] + "_r") if "rider" in hinge else None
        V, stays = np.concatenate([V for _, V, _ in parts]), 0.0
        if "stays" in hinge:
            on, (firm, free) = hinge["stays"], hinge["stays"]["until"]
            bone, tendon = (strung._near(V, meshes, on[side]) + SOFT for side in ("bones", "against"))
            stays = tendon / (bone + tendon) * _eased((free - place(V, skeleton, joint)[0]) / (free - firm))
        how = hinge.get("halfway", 0.0), rider, hinge.get("crook"), stays
        W |= _split(parts, over(given, V, skeleton, joint, *hinge["span"], *how))
    for bone in spec.get("turned", ()):
        parts, given = _of(meshes, W, bone["muscles"])
        V = np.concatenate([V for _, V, _ in parts])
        W |= _split(parts, turned(given, V, skeleton, skeleton.index(bone["joint"] + "_r"), *bone["span"]))
    return W

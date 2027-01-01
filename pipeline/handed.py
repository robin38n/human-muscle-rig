import numpy as np

from . import graph, laid, meshops, solvers, stretch, strung, tree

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
    along, inward = place(points, skeleton, joint)
    if crook is not None:
        outer, inner = crook["deep"]
        inside = _eased((inward - outer) / (inner - outer))
        begin, end = (out + inside * (within - out) for out, within in zip((begin, end), crook["span"]))
    share = _eased((along - begin) / (end - begin)) * (1 - stays)
    return _carried(W, skeleton, joint, share, halfway, rider)


def _carried(W, skeleton, joint, share, halfway, rider):
    W, helpers = np.asarray(W, float), list(skeleton.eases.get(joint, ()))
    middle = np.minimum(1 - np.abs(1 - 2 * share), 2 * halfway * share * (1 - share)) * bool(helpers)
    lower = [j for j in skeleton.below(joint) if j not in skeleton.keeps] if rider is None else [rider]
    upper = np.setdiff1d(np.arange(W.shape[1]), [*lower, *helpers])
    out = (1 - share - middle / 2)[:, None] * _shared(W, upper, skeleton.parents[joint])
    out += (share - middle / 2)[:, None] * _shared(W, lower, joint if rider is None else rider)
    for helper in helpers:
        out[:, helper] = middle / len(helpers)
    return out


def passed(W, giving, taking, share):
    W = np.array(W, float)
    given = W[:, giving] * share[:, None]
    W[:, giving] -= given
    W[:, taking] += given.sum(axis=1, keepdims=True) / len(taking)
    return W


def close_to(V, meshes, skeleton, joint, spec):
    first, last = spec["until"]
    near = _eased(1 - strung._near(V, meshes, spec["bones"]) / spec["within"])
    return spec["much"] * near * _eased((last - place(V, skeleton, joint)[0]) / (last - first))


def turned(W, points, skeleton, joint, begin, end):
    W, stages = np.array(W, float), [skeleton.parents[joint], *skeleton.eases.get(joint, ()), joint]
    bone = skeleton.end(joint) - skeleton.positions[joint]
    along = (np.asarray(points, float) - skeleton.positions[joint]) @ bone / (bone @ bone)
    stage = (len(stages) - 1) * np.clip((along - begin) / (end - begin), 0, 1)
    whole = W[:, stages].sum(axis=1)
    for k, helper in enumerate(stages):
        W[:, helper] = whole * np.clip(1 - np.abs(stage - k), 0, 1)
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


def anchored(W, parts, skeleton, joint, support, reach, halfway, near, much, within):
    V = np.concatenate([V for V, _ in parts])
    distance = tree.Surface(*meshops.merge(support)).nearest(V)[2]
    off = distance - stretch.CONTACT
    share = _eased(1 - off / reach)
    carried = _carried(W, skeleton, joint, share, halfway, None)
    held = (off < 0) | (place(V, skeleton, joint)[0] < -within)
    return evened(parts, carried, near, much, held)


def at_hinge(W, skeleton, joint, above, below):
    helpers = list(skeleton.eases[joint])
    out = np.array(W, float)
    on, under = above < stretch.CONTACT, below < stretch.CONTACT
    fade = np.where(on, 0.0, _eased((below - stretch.CONTACT) / FADE))
    moving = out[:, helpers] * fade[:, None]
    out[:, helpers] -= moving
    out[:, skeleton.parents[joint]] += moving.sum(axis=1)
    out[on & under] = 0.0
    out[np.ix_(on & under, helpers)] = 1.0 / len(helpers)
    return out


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
        if hinge := sheet.get("hinge"):
            above, below = (tree.Surface(*meshops.merge([t[1:] for t in meshes[b]])) for b in sheet["held"])
            now = at_hinge(now, skeleton, skeleton.index(hinge + "_r"), above.nearest(V)[2], below.nearest(V)[2])
        now = _split(parts, now)
        W |= {part: shares for part, shares in now.items() if part[0] not in beside}
    for end in spec.get("anchored", ()):
        parts, given = _of(meshes, W, end["muscles"])
        joint = skeleton.index(end["joint"] + "_r")
        support = [part[1:] for bone in end["bones"] for part in meshes[bone]]
        now = anchored(
            given,
            [(V, F) for _, V, F in parts],
            skeleton,
            joint,
            support,
            end["reach"],
            end["halfway"],
            end["near"],
            end["much"],
            end["within"],
        )
        W |= _split(parts, now)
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
        now = over(given, V, skeleton, joint, *hinge["span"], *how)
        if lift := hinge.get("lifted"):
            now = passed(now, [rider], skeleton.eases[joint], close_to(V, meshes, skeleton, joint, lift))
        if "onward" in hinge:
            first, last = hinge["onward"]
            now = passed(now, [rider], [joint], _eased((place(V, skeleton, joint)[0] - first) / (last - first)))
        W |= _split(parts, now)
    for draw in spec.get("drawn", ()):
        parts, given = _of(meshes, W, draw["muscles"])
        V = np.concatenate([V for _, V, _ in parts])
        joint, to = (skeleton.index(draw[key] + "_r") for key in ("joint", "to"))
        W |= _split(parts, passed(given, slice(None), [to], close_to(V, meshes, skeleton, joint, draw)))
    for bone in spec.get("turned", ()):
        parts, given = _of(meshes, W, bone["muscles"])
        V = np.concatenate([V for _, V, _ in parts])
        W |= _split(parts, turned(given, V, skeleton, skeleton.index(bone["joint"] + "_r"), *bone["span"]))
    return W

import numpy as np

from .. import meshops, tree
from . import equilibrium, measure, touch


def pins(n, ends, bones):
    bound = np.full(n, -1)
    for own in ends.values():
        for partner, points in own.items():
            if partner in bones:
                bound[points] = bones.index(partner)
    return bound


def cut(V, F, bound, side):
    edges, which = meshops.edges_of(F)
    p, q = edges.T
    chosen = (bound[p] != bound[q]) & (np.linalg.norm(V[p] - V[q], axis=1) >= side)
    return *meshops.halved(V, F, edges, which, chosen), edges[chosen]


def finer(V, F, bound, side):
    X, faces, first = cut(V, F, bound, side)
    all_edges = [first]
    for _ in range(2):
        kept = np.full(len(X), -1)
        kept[: len(bound)] = bound
        X, faces, added = cut(X, faces, kept, side / 2)
        if not len(added):
            break
        all_edges.append(added)
    return X, faces, np.concatenate(all_edges)


def links(tied, edges):
    parents = np.sort(tied[edges].reshape(len(edges), 2 * touch.TIES), axis=1)
    keep = (parents >= 0) & (parents != np.roll(parents, 1, axis=1))
    keep[:, 0] = parents[:, 0] >= 0
    i, j = np.nonzero(keep)
    tags = np.full((len(edges), touch.TIES), -1)
    if np.max(keep.sum(1), initial=0) > touch.TIES:
        raise ValueError("too many bodies at the new point")
    tags[i, np.cumsum(keep, axis=1)[i, j] - 1] = parents[i, j]
    return np.concatenate([tied, tags])


def closest(on, V, reach):
    out = np.full(len(V), reach)
    for kind, pairs in zip((touch.FACE, touch.EDGE), touch.near(on, V, 2.5 * reach)[:2]):
        d = touch.distances(kind, V, pairs) * 0.45
        for k in range(4):
            np.minimum.at(out, pairs[:, k], d)
    return out


def _meetings(system):
    on, rest = system.on, system.rest
    on.looked = on.shortlist = None
    crossing = measure.crossings(on, rest)
    hits = np.concatenate([on.edges[crossing[:, 0]], on.faces[crossing[:, 1]]], axis=1)
    close = touch.contacts(on, rest, equilibrium.CONTACT * system.stress, False)[0]
    return hits, close


def _unfastened(system, a, b):
    on = system.on
    skin, wall = (np.arange(*system.start[k : k + 2]) for k in (a, b))
    locked = system.bonds[on.body[system.bonds[:, 1]] == b, 0]
    loose = skin[(system._tied[skin] == b).any(1) & ~np.isin(skin, locked)]
    on.tied[loose] = np.where(on.tied[loose] == b, -1, on.tied[loose])
    on.tied[wall] = np.where(on.tied[wall] == a, -1, on.tied[wall])
    return loose, wall


def _narrow(system, pairs, a, b, loose, wall):
    on, rest = system.on, system.rest
    surface = system.bones[b - len(system.softs)]
    inside = measure.Enclosure(rest[wall], surface.F).inside(rest[loose])
    distance = tree.Surface(rest[wall], surface.F).nearest(rest[loose])[0] - rest[loose]
    depth = np.linalg.norm(distance, axis=1) * np.where(inside, 1, -1)
    retain = inside.copy()
    for group in pairs:
        both = (on.body[group] == a).any(1) & (on.body[group] == b).any(1)
        for hit in group[both]:
            which = np.flatnonzero(np.isin(loose, hit))
            if len(which):
                retain[which[depth[which].argmax()]] = True
            else:
                rigid = hit[on.body[hit] == b]
                on.tied[rigid] = np.where(system._tied[rigid] == a, a, on.tied[rigid])
    who = loose[retain]
    on.tied[who] = np.where(system._tied[who] == b, b, on.tied[who])


def sliding(system, around, reach):
    on, rest = system.on, system.rest
    softs = {part.name: a for a, part in enumerate(system.softs)}
    hard = {part.name: b for b, part in enumerate(system.bones, len(system.softs))}
    selected = {(softs[name], hard[bone]) for bone, muscles in around.items() for name in muscles}
    cleared = [(a, b, *_unfastened(system, a, b)) for a, b in sorted(selected)]
    pairs = _meetings(system)
    for entry in cleared:
        _narrow(system, pairs, *entry)
    system._tied[:] = on.tied
    for i, part in enumerate([*system.softs, *system.bones]):
        if part.tied is not None:
            part.tied[:] = on.tied[system.start[i] : system.start[i + 1], : part.tied.shape[1]]
    on.looked = on.shortlist = None
    end = system.start[-1]
    on.reach[:end] = closest(on, rest, reach)[:end]


def release(system, edges, reach):
    on, rest = system.on, system.rest
    mid = [
        np.arange(end - len(edges[b.name]), end) for b, end in zip(system.softs, system.start[1:]) if b.name in edges
    ]
    mid = np.concatenate(mid)
    saved = on.tied[mid]
    rigid = saved >= len(system.softs)
    on.tied[mid] = np.where(rigid, -1, saved)
    hits, close = _meetings(system)
    for bone in np.unique(saved[rigid]):
        linked = saved == bone
        who = mid[linked.any(1)]
        wall = on.faces[on.body[on.faces[:, 0]] == bone]
        surface = measure.Enclosure(rest, wall)
        blocked = [who[surface.inside(rest[who])]]
        for pairs in (hits, close):
            blocked.append(pairs[(on.body[pairs] == bone).any(1)].ravel())
        pinned = np.isin(mid, np.concatenate(blocked))
        i, j = np.nonzero(linked & pinned[:, None])
        on.tied[mid[i], j] = bone
    system._tied[mid] = on.tied[mid]
    for j, b in enumerate(system.softs):
        if b.name in edges:
            b.tied[:] = on.tied[system.start[j] : system.start[j + 1]]
    on.looked = on.shortlist = None
    end = system.start[-1]
    on.reach[:end] = closest(on, rest, reach)[:end]

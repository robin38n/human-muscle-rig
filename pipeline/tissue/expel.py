from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .. import meshops, native
from . import areolar, measure, touch

SIDE, COARSE = 8, 3
CLEAR = 0.0003
STEP = 0.001
ROOM = 0.004
THROUGH = 0.008
ASIDE = 0.01
STAYS = 0.001
CELL = 0.006
RIM = 0.003


@dataclass
class Out:
    pairs: np.ndarray
    shares: np.ndarray
    ways: np.ndarray
    levels: np.ndarray
    firm: np.ndarray

    def pressed(self, P, stiffness=True):
        at = np.einsum("nk,nki->ni", self.shares[:, :3], P[self.pairs[:, :3]])
        short = np.maximum(self.levels - np.einsum("ni,ni->n", at, self.ways), 0.0)
        pull = self.shares[:, :, None] * self.ways[:, None]
        g = -(self.firm * short)[:, None, None] * pull
        if not stiffness:
            return 0.5 * float((self.firm * short**2).sum()), g, None
        flat = pull.reshape(-1, 12)
        H = (self.firm * (short > 0))[:, None, None] * flat[:, :, None] * flat[:, None]
        return 0.5 * float((self.firm * short**2).sum()), g, H

    def part(self, goes, number):
        own = goes[self.pairs].any(1)
        its = {k: getattr(self, k)[own] for k in ("shares", "ways", "levels", "firm")}
        return replace(self, pairs=np.ascontiguousarray(number[self.pairs[own]]), **its) if own.any() else None


class Creases:
    def __init__(self, P, F, wall):
        self.F = F
        self.across = np.zeros_like(F)
        self.tangent = np.zeros(F.shape)
        self.normal = np.zeros(F.shape)
        if not len(wall):
            return
        faces = F[wall]
        _, which = meshops.edges_of(faces)
        key = which.ravel()
        ours = np.arange(len(key), dtype=np.int64) // 3
        count = np.bincount(key)
        other = np.bincount(key, weights=ours)[key].astype(np.int64) - ours
        other = np.where(count[key] == 2, other, ours).reshape(-1, 3)
        V = P[faces]
        flat = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
        flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-300)
        tip = faces[other].sum(2) - faces - np.roll(faces, -1, axis=1)
        hollow = np.einsum("nei,ni->ne", P[tip] - V, flat) > 0
        cosine = np.einsum("nei,ni->ne", flat[other], flat)
        i, j = np.nonzero(hollow & (cosine > 0) & (cosine < 1) & (other != np.arange(len(faces))[:, None]))
        self.normal[wall] = flat
        self.across[wall[i], j] = wall[other[i, j]]
        c = cosine[i, j]
        self.tangent[wall[i], j] = np.sqrt((1 - c) / (1 + c))

    def outward(self, P, face, ways, Q, depth):
        at, j = np.nonzero(self.tangent[face])
        if not len(at):
            return ways
        f = face[at]
        a = P[self.F[f, j]]
        edge = P[self.F[f, (j + 1) % 3]] - a
        d = Q[at] - a
        u = np.einsum("ni,ni->n", edge, d) / np.maximum(np.einsum("ni,ni->n", edge, edge), 1e-300)
        h = np.linalg.norm(d - np.clip(u, 0, 1)[:, None] * edge, axis=1)
        tangent = self.tangent[f, j]
        away = np.maximum(0, h - np.maximum(-depth[at], 0) * tangent)
        w = 1 - (away / (CLEAR * tangent)) ** 2
        normal = self.normal[self.across[f, j]]
        kept = (w > 0) & (np.einsum("ni,ni->n", ways[at], normal) > 0)
        if not kept.any():
            return ways
        total = ways.copy()
        np.add.at(total, at[kept], w[kept, None] * normal[kept])
        chosen = np.unique(at[kept])
        total[chosen] /= np.maximum(np.linalg.norm(total[chosen], axis=1, keepdims=True), 1e-300)
        return total


class Pressure:
    def __init__(self, on, P, late, area, stress):
        self.F, self.area, self.stress = on.faces, area, stress
        self.soft = np.flatnonzero(on.rigid[self.F[:, 0]] == 0)
        low, high, _ = touch._boxes(P, P, self.F[late])
        self.low, self.high = low - ROOM, high + ROOM
        self.targets = []
        body = on.body[self.F[:, 0]]
        ties = on.tied[self.F[self.soft]]
        bodies = np.unique(body[late])
        for number in bodies:
            own = ~(ties == number).any((1, 2))
            gates, wall = np.flatnonzero(late & (body == number)), np.flatnonzero(body == number)
            corners = P[self.F[gates]]
            low, high = corners.min((0, 1)) - ROOM, corners.max((0, 1)) + ROOM
            gates = gates[native.beside(corners.mean(1))]
            volume = measure.Enclosure(P, self.F[wall])
            if volume.order is not None:
                wall = wall[volume.order]
            self.targets.append((own, gates, wall, low, high, volume))
        self.creases = Creases(P, self.F, np.flatnonzero(np.isin(body, bodies)))

    def at(self, P):
        low, high, _ = touch._boxes(P, P, self.F[self.soft])
        near = touch.around(self.low, self.high, low, high, CELL)
        out = []
        for free, gates, wall, a, b, volume in self.targets:
            own = self.soft[near & free & (high > a).all(1) & (low < b).all(1)]
            if len(own) and (part := self._part(P, own, gates, wall, volume)) is not None:
                out.append(part)
        return Out(*(np.ascontiguousarray(np.concatenate(q)) for q in zip(*out))) if out else None

    def _part(self, P, own, gates, wall, volume):
        rule = _spread(SIDE)
        points = np.einsum("nk,mki->mni", rule, P[self.F[own]]).reshape(-1, 3)
        far, where = areolar.nearest(P, self.F, gates, points, THROUGH)
        near = np.flatnonzero(where >= 0)
        if not len(near):
            return None
        dist, face = areolar.nearest(P, self.F, wall, points[near], THROUGH)
        fade = np.clip(1 - (far[near] - dist) / STAYS, 0, 1)
        keep = (fade > 0) & (face >= 0)
        near, dist, face, fade = (q[keep] for q in (near, dist, face, fade))
        depth = np.where(volume.inside(points[near]), dist, -dist)
        due = depth > -CLEAR
        if not due.any():
            return None
        at, depth, face = near[due], depth[due], face[due]
        X, triangles = points[at], P[self.F[face]]
        step = meshops.on_triangles(X, triangles) - X
        flat = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-300)
        ways = np.divide(step, depth[:, None], out=flat, where=np.abs(depth[:, None]) > measure.PLANE)
        ways = self.creases.outward(P, face, ways, step + X, depth)
        levels = np.einsum("ni,ni->n", X, ways) + np.minimum(depth + CLEAR, STEP)
        sample = own[at // len(rule)]
        pairs = np.concatenate([self.F[sample], self.F[face, :1]], axis=1)
        held = np.concatenate([rule[at % len(rule)], -np.ones((len(at), 1))], axis=1)
        firm = self.area[sample] / len(rule) * self.stress / CLEAR * fade[due]
        return pairs, held, ways, levels, firm


def places(on, P, late, closed, stress, by=(), found=None):
    opened = late.any()
    if not opened and not by:
        return None
    soft, body, asked = on.rigid[on.faces[:, 0]] == 0, on.body[on.faces[:, 0]], []
    if opened:
        lowest, highest, _ = touch._boxes(P, P, on.faces)
        some = touch.around(lowest[late] - ROOM, highest[late] + ROOM, lowest, highest, CELL)
        near = some & soft
        ties = on.tied[on.faces[near]]
        for b in np.unique(body[late]):
            own = near.copy()
            own[near] = ~(ties == b).any((1, 2))
            asked.append((b, own, late & (body == b), False))
    for b in {b for _, b in by}:
        let = np.zeros(len(P), bool)
        let[np.concatenate([points for points, other in by if other == b])] = True
        fixed = (on.tied[on.faces] == b).any(2) & ~let[on.faces]
        asked.append((b, soft & let[on.faces].any(1) & ~fixed.any(1), (body == b) & ~closed, True))
    out, sampled = [], set()
    crossed = found is not None and len(found) > 0
    if crossed:
        left, right = on.body[on.edges[found[:, 0], 0]], body[found[:, 1]]
    missed = _missed(on, P, found) if crossed else {}
    for b, own, open_, released in asked:
        for m in np.unique(body[own]):
            gates = open_
            if on.inside and not released:
                gates = open_ & (on.bare | on.inside.get(m, False))
            pair = on, P, own & (body == m), body == m, body == b, gates, closed & (body == b), stress
            one = _drawn(*pair, extra=missed.get((m, b), ()))
            if crossed:
                if one is None:
                    hits = ((left == m) & (right == b)) | ((left == b) & (right == m))
                    if hits.any():
                        one = _drawn(*pair, found[hits])
                else:
                    sampled.add((m, b))
            if one is not None:
                out.append(one)
    if not out:
        return None
    drawn = Out(*(np.ascontiguousarray(np.concatenate(q)) for q in zip(*out)))
    return _edge_contacts(on, P, drawn, found, closed, stress, sampled) if sampled else drawn


def _edge_contacts(on, P, out, found, closed, stress, sampled):
    left, right = found.T
    point, corner = on.edges[left, 0], on.faces[right, 0]
    soft = (on.rigid[point] == 0) & (on.rigid[corner] > 0)
    if not soft.any():
        return out
    add = []
    for e, bone in sorted(set(zip(left[soft], on.body[corner[soft]]))):
        edge = on.edges[e]
        m = on.body[edge[0]]
        if (m, bone) not in sampled:
            continue
        u, v = edge
        on_edge = (out.pairs[:, :3] == u) | (out.pairs[:, :3] == v)
        draws = (on.body[out.pairs[:, 3]] == bone) & (on_edge.sum(1) == 2)
        if not draws.any():
            continue
        faces = on.faces[right]
        opposite = (on.body[point] == bone) & (on.body[corner] == m) & (((faces == u) | (faces == v)).sum(1) == 2)
        bones, count = np.unique(left[opposite], return_counts=True)
        if not len(bones):
            continue
        shared = on.covered()
        gone = on.gone[3].get(m, shared) if on.inside else shared
        if gone is None:
            continue
        bones = bones[(count == 2) & gone[1][bones]]
        if not len(bones):
            continue
        pairs = np.concatenate([np.tile(edge, (len(bones), 1)), on.edges[bones]], axis=1)
        w = touch.foot(touch.EDGE, P[pairs])
        delta = np.einsum("ni,nij->nj", w, P[pairs])
        Q = w[:, :2] @ P[edge]
        d = np.linalg.norm(delta, axis=1)
        inside = (delta @ out.ways[draws].mean(0)) < 0
        take = inside & (w[:, :2] > 0).all(1) & (w[:, 2:] < 0).all(1) & (d < ROOM)
        if not take.any():
            continue
        hard = on.body[on.faces[:, 0]] == bone
        take &= measure.winding(Q, P, on.faces[hard]) > 0.5
        if (d[take] > STAYS).any() and (closed & hard).any():
            take &= _nearest(Q, P, on.faces[closed & hard])[0] + STAYS >= d
        across = np.cross(P[edge[1]] - P[edge[0]], P[pairs[:, 3]] - P[pairs[:, 2]])
        parallel = touch.PARALLEL * (on.length[e] * on.length[bones]) ** 2
        q = np.minimum(np.einsum("ni,ni->n", across, across) / parallel, 1.0)
        face = out.pairs[np.flatnonzero(draws)[0], :3]
        for k in np.flatnonzero(take):
            share = np.r_[np.where(face == edge[0], w[k, 0], np.where(face == edge[1], w[k, 1], 0)), -1.0]
            way = -delta[k] / d[k]
            level = Q[k] @ way + min(d[k] + CLEAR, STEP)
            area = (on.edge_area[e] + on.edge_area[bones[k]]) / 4
            area *= q[k] * (2 - q[k])
            add.append((np.r_[face, pairs[k, 2]], share, way, level, stress * area / CLEAR))
    if not add:
        return out
    before = out.pairs, out.shares, out.ways, out.levels, out.firm
    return Out(*(np.ascontiguousarray(np.concatenate([a, b])) for a, b in zip(before, zip(*add))))


def _crossed(P, edges, corners):
    p, q = np.moveaxis(P[edges], 1, 0)
    a, b, c = np.moveaxis(P[corners], 1, 0)
    normal = np.cross(b - a, c - a)
    sense = np.einsum("ni,ni->n", q - p, normal)
    return np.einsum("ni,ni->n", a - p, normal) / sense, sense


def _missed(on, P, found):
    edges, faces = found.T
    corners = on.faces[faces]
    take = (on.rigid[on.edges[edges, 0]] == 0) & (on.rigid[corners[:, 0]] > 0)
    if take.sum() < 2:
        return {}
    edges, corners = edges[take], corners[take]
    bone = on.body[corners[:, 0]]
    at, sense = _crossed(P, on.edges[edges], corners)
    order = np.lexsort((at, bone, edges))
    i, j = order[:-1], order[1:]
    inside = (edges[i] == edges[j]) & (bone[i] == bone[j]) & (sense[i] < 0) & (sense[j] > 0)
    between = (at[i] < at[j]) & (np.floor(SIDE * at[i]) + 1 >= SIDE * at[j])
    out = {}
    for k in np.flatnonzero(inside & between):
        edge = on.edges[edges[i[k]]]
        pair = on.body[edge[0]], bone[i[k]]
        out.setdefault(pair, []).append((edge, (at[i[k]] + at[j[k]]) / 2))
    return out


def within(on, P, found, late):
    out, body = {}, on.body[on.faces[:, 0]]
    ours, theirs = on.edges[found[:, 0]], on.faces[found[:, 1]]
    hard = on.rigid[ours[:, 0]] > 0
    bone, flesh = (np.where(hard, *(on.body[q[:, 0]] for q in pair)) for pair in ((ours, theirs), (theirs, ours)))
    for b, m in np.unique(np.stack([bone, flesh], axis=1)[on.rigid[ours[:, 0]] != on.rigid[theirs[:, 0]]], axis=0):
        those = (bone == b) & (flesh == m)
        reached = np.zeros(len(P), bool)
        reached[ours[those & hard]] = reached[theirs[those & ~hard]] = True
        rest, its = late & (body == b), on.faces[body == m]
        while (ring := np.flatnonzero(rest & reached[on.faces].any(1))).size:
            rest[ring], reached[:] = False, False
            ring = ring[measure.winding(P[on.faces[ring]].mean(1), P, its) > 0.5]
            if len(ring):
                if m not in out:
                    out[m] = np.zeros(len(on.faces), bool)
                out[m][ring] = reached[on.faces[ring]] = True
    return out or None


def _grazed(on, P, found, own, bone):
    faces, shares = [], []
    ours, theirs = on.edges[found[:, 0]], on.faces[found[:, 1]]
    for e in np.unique(found[bone[found[:, 1]], 0]):
        some, (u, v) = (found[:, 0] == e) & bone[found[:, 1]], on.edges[e]
        beside = np.flatnonzero(own & (on.faces == u).any(1) & (on.faces == v).any(1))
        if some.sum() > 1 and len(beside):
            way = _crossed(P, ours[some], theirs[some])[0]
            half, corners = (way.min() + way.max()) / 2, on.faces[beside[0]]
            faces.append(beside[0])
            shares.append(np.where(corners == u, 1 - half, np.where(corners == v, half, 0.0)))
    points = np.unique(on.faces[bone])
    hard = np.isin(ours[:, 0], points)
    for f in np.unique(found[hard & own[found[:, 1]], 1]):
        some = hard & (found[:, 1] == f)
        if some.sum() > 1:
            way, (p, q) = _crossed(P, ours[some], theirs[some])[0][:, None], np.moveaxis(P[ours[some]], 1, 0)
            middle = (p + way * (q - p)).mean(0)
            faces.append(f)
            shares.append(
                np.linalg.lstsq(np.vstack([P[on.faces[f]].T, np.ones(3)]), np.append(middle, 1.0), rcond=None)[0]
            )
    return np.array(faces, int), np.array(shares).reshape(-1, 3)


def _drawn(on, P, own, flesh, bone, open_, shut, stress, found=(), extra=()):
    if len(found):
        grazed = _grazed(on, P, found, own, bone)
        own = own & np.isin(np.arange(len(own)), grazed[0])
    own, open_, shut = (np.flatnonzero(q) for q in (own, open_, shut))
    if not len(own) or not len(open_):
        return None
    corners, gates = P[on.faces[own]], P[on.faces[open_]]
    lowest, highest = gates.min((0, 1)) - ROOM, gates.max((0, 1)) + ROOM
    near = ((corners.max(1) > lowest) & (corners.min(1) < highest)).all(1)
    own, corners = own[near], corners[near]
    if not len(own):
        return None
    shares, body = _spread(SIDE), P[on.faces[flesh]]
    count, face = len(shares), np.repeat(np.arange(len(own)), len(shares))
    regular = len(face)
    shares = np.tile(shares, (len(own), 1))
    if len(found):
        there = np.isin(grazed[0], own)
        face, shares, count = np.searchsorted(own, grazed[0][there]), grazed[1][there], 1
    elif extra:
        triangles, faces, weights = on.faces[own], [face], [shares]
        for (u, v), t in extra:
            beside = np.flatnonzero((triangles == u).any(1) & (triangles == v).any(1))
            faces.append(beside)
            weights.append((triangles[beside] == u) * (1 - t) + (triangles[beside] == v) * t)
        face, shares = np.concatenate(faces), np.concatenate(weights)
        count = np.bincount(face)
    Q = np.einsum("nk,nki->ni", shares, corners[face])
    ways, far, of = _back(corners, body, gates)[face], np.full(len(Q), np.inf), np.zeros(len(Q), np.intp)
    if len(some := np.flatnonzero(ways.any(1))):
        far[some], of[some] = _leaves(Q[some], ways[some], gates, body)
    lost, middle = np.flatnonzero(np.isinf(far) & ((Q > lowest) & (Q < highest)).all(1)), gates.mean(1)
    if len(lost):
        reach = ROOM + float(np.linalg.norm(gates - middle[:, None], axis=2).max())
        lost = lost[np.isfinite(cKDTree(middle).query(Q[lost], distance_upper_bound=reach)[0])]
    if len(lost):
        d, to, which = _nearest(Q[lost], P, on.faces[open_])
        T = gates[which]
        flat = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-300)
        way = np.where((d > 1e-6)[:, None], (to - Q[lost]) / np.maximum(d, 1e-300)[:, None], flat)
        fits = np.flatnonzero((d < ROOM) & (np.einsum("ni,ni->n", way, ways[lost]) >= 0))
        fits = fits[measure.winding(Q[lost[fits]], P, on.faces[bone]) > 0.5]
        far[lost[fits]], of[lost[fits]], ways[lost[fits]] = d[fits], which[fits], way[fits]
    due = np.flatnonzero(np.isfinite(far))
    if len(shut) and (far[due] > STAYS).any():
        due = due[_nearest(Q[due], P, on.faces[shut])[0] + STAYS >= far[due]]
    if not len(due) or (extra and due[0] >= regular):
        return None
    levels = np.einsum("ni,ni->n", Q[due], ways[due]) + np.minimum(far[due] + CLEAR, STEP)
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    pairs = np.concatenate([on.faces[own[face[due]]], on.faces[open_[of[due]], :1]], axis=1)
    held = np.concatenate([shares[due], np.full((len(due), 1), -1.0)], axis=1)
    return pairs, held, ways[due], levels, (area / count)[face[due]] * stress / CLEAR


def _spread(side):
    i, j = np.array([(i, j) for i in range(side + 1) for j in range(side + 1 - i)]).T
    return np.stack([side - i - j, i, j], axis=1) / side


def _back(corners, body, gates):
    flat = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size, middle, shares = np.linalg.norm(flat, axis=1), corners.mean(1), _spread(COARSE)
    back = -flat / np.maximum(size, 1e-300)[:, None]
    Q = np.einsum("sk,fki->fsi", shares, corners).reshape(-1, 3)
    far = _leaves(Q, np.repeat(back, len(shares), axis=0), gates, body)[0].reshape(-1, len(shares))
    worth = size * (1 / (far + 2 * CLEAR) ** 2).mean(1)
    some = np.flatnonzero(worth > 0)
    if not len(some):
        return np.zeros_like(back)
    tree = cKDTree(middle[some])
    group = connected_components(tree.sparse_distance_matrix(tree, ASIDE), directed=False)[1]
    whole = np.stack([np.bincount(group, worth[some] * back[some, k]) for k in range(3)], axis=1)
    some = some[np.einsum("ni,ni->n", back[some], whole[group]) > 0]
    d = np.linalg.norm(middle[:, None] - middle[some], axis=2)
    out = (np.exp(-((d / ASIDE) ** 2)) * (d < 2 * ASIDE) * worth[some]) @ back[some]
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-300)


def _leaves(Q, ways, gates, body):
    t, out, which = _along(Q, ways, gates)
    own, leaves, _ = _along(Q, ways, body)
    ends = np.where(leaves & (own > -1e-6), own, np.inf).min(1, keepdims=True)
    stop = np.where(~out & (t >= ends), t, THROUGH).min(1, keepdims=True)
    t = np.where(out & (t > -CLEAR) & (t < stop), t, -np.inf)
    last = np.arange(len(Q)), t.argmax(1)
    return np.where(np.isfinite(t[last]), t[last], np.inf), which[last]


def _along(Q, ways, T, around=32):
    k = min(around, len(T))
    which = cKDTree(T.mean(1)).query(Q + ways * THROUGH / 2, k=k)[1].reshape(len(Q), k)
    a, b, c = np.moveaxis(T, 1, 0)
    u, v = b - a, c - a
    flat = np.cross(u, v)[which]
    a = a[which]
    dot = lambda x, y: np.einsum("nki,nki->nk", x, y)  # noqa: E731
    way = np.broadcast_to(ways[:, None], a.shape)
    rise, size = dot(flat, way), np.maximum(dot(flat, flat), 1e-300)
    level = np.abs(rise) <= 1e-9 * np.sqrt(size)
    t = dot(flat, a - Q[:, None]) / np.where(level, 1.0, rise)
    at = Q[:, None] + t[:, :, None] * way - a
    s, r = dot(flat, np.cross(at, v[which])) / size, dot(flat, np.cross(u[which], at)) / size
    return np.where(~level & (s >= -1e-9) & (r >= -1e-9) & (s + r <= 1 + 1e-9), t, np.nan), rise > 0, which


def at_joints(on, P, found, gives=None, parted=None, tight=None):
    ours, theirs = on.edges[found[:, 0]], on.faces[found[:, 1]]
    edge = on.rigid[ours[:, 0]] > 0
    p, q = P[ours[:, 0]], P[ours[:, 1]]
    a, b, c = (P[theirs[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    along = ((a - p) * normal).sum(1) / ((q - p) * normal).sum(1)
    at = p + along[:, None] * (q - p)
    bones = np.where(edge, on.body[ours[:, 0]], on.body[theirs[:, 0]])
    out, soft = np.zeros(len(found), bool), np.zeros(len(found), bool)
    if tight is not None and gives is not None:
        soft = gives[ours].any(1) | gives[theirs].any(1)
    shuts = on.bare if parted is None else on.bare | parted
    for b in np.unique(bones[edge | (on.rigid[theirs[:, 0]] > 0)]):
        for faces, some in ((shuts, bones == b), (tight, (bones == b) & soft)):
            shut = on.faces[faces & (on.body[on.faces[:, 0]] == b)] if some.any() else ()
            if len(shut):
                T = P[shut]
                middle = T.mean(1)
                radius = np.linalg.norm(T - middle[:, None], axis=2).max(1)
                hits = cKDTree(at[some]).query_ball_point(middle, radius + RIM)
                i = np.repeat(np.arange(len(T)), [len(h) for h in hits])
                if len(i):
                    j = np.flatnonzero(some)[np.concatenate(hits).astype(np.intp)]
                    near = meshops.on_triangles(at[j], T[i])
                    out[j[np.linalg.norm(near - at[j], axis=1) < RIM]] = True
    return out


def _nearest(Q, P, faces, around=12):
    T, k = P[faces], min(around, len(faces))
    which = cKDTree(T.mean(1)).query(Q, k=k)[1].reshape(len(Q), k)
    to = meshops.on_triangles(np.repeat(Q, k, axis=0), T[which.ravel()]).reshape(len(Q), k, 3)
    d = np.linalg.norm(to - Q[:, None], axis=2)
    best = d.argmin(1), np.arange(len(Q))
    return d[best[1], best[0]], to[best[1], best[0]], which[best[1], best[0]]

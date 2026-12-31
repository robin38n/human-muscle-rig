import functools
import itertools
from dataclasses import dataclass

import numpy as np

from .. import graph, meshops, solvers
from . import cells

SIDES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
FAINT, FAINT_FLOW = 0.05, 0.25
BINS = 40
BELLY, TENDON = 0.35, 0.15
ALONG, ACROSS = 0.10, 0.010


@dataclass
class Fibres:
    potential: np.ndarray
    rise: np.ndarray
    direction: np.ndarray
    slope: np.ndarray
    clear: np.ndarray
    tendon: np.ndarray
    section: np.ndarray
    fleshy: float


def _gradients(cage):
    at = cells.CORNERS[cells.KUHN] * cage.h
    inverse = np.swapaxes(np.linalg.inv(at[:, 1:] - at[:, :1]), -1, -2)
    one = np.concatenate([-inverse.sum(1, keepdims=True), inverse], axis=1)
    return np.broadcast_to(one, (len(cage.corners), 6, 4, 3))


def _laplace(cage, volume=None):
    n, N, volume = len(cage.X), _gradients(cage), cage.filled if volume is None else volume
    cube, tet = np.nonzero(cage.kept)
    nodes = cage.corners[cube[:, None], cells.KUHN[tet]]
    part = np.einsum("t,tai,tbi->tab", volume[cube, tet], N[cube, tet], N[cube, tet])
    rows, columns = np.repeat(nodes, 4, 1).ravel(), np.tile(nodes, (1, 4)).ravel()
    K = graph.Rows.summed(rows, columns, part.ravel(), n)
    return K, graph.parts(n, rows, columns)[1]


def _between(K, held, within, flows=0.0):
    fixed = within & ~np.isnan(held[:, 0])
    free, known, out = np.flatnonzero(within & ~fixed), np.flatnonzero(fixed), np.full(held.shape, np.nan)
    out[known] = held[known]
    if len(free):
        flows = np.broadcast_to(flows, held.shape)[free]
        block = K[free]
        order = np.full(K.shape[1], -1, np.int64)
        order[free] = np.arange(len(free))
        to = order[block.to]
        inside = to >= 0
        right = flows - block @ np.nan_to_num(out)
        out[free] = solvers.sparse_solved(block.row()[inside], to[inside], block.value[inside], right)
    return out


def _slopes(cage, phi):
    cube, tet = np.nonzero(cage.kept)
    nodes, out = cage.corners[cube[:, None], cells.KUHN[tet]], np.zeros((*cage.kept.shape, 3))
    out[cube, tet] = np.nan_to_num(np.einsum("ta,tai->ti", phi[nodes], _gradients(cage)[cube, tet]))
    return out


def harmonic(cage, start, stop):
    (K, pieces), held = _laplace(cage), np.full((len(cage.X), 1), np.nan)
    held[start], held[stop] = 0.0, 1.0
    whole = np.isin(pieces, pieces[start]) & np.isin(pieces, pieces[stop])
    phi = _between(K, held, whole)[:, 0]
    return phi, _slopes(cage, phi)


def _spread(cage, volume, nodes):
    n, among = len(cage.X), np.isin(np.arange(len(cage.X)), nodes)
    cube, tet = np.nonzero(cage.kept)
    corners = cage.corners[cube[:, None], cells.KUHN[tet]]
    free = np.flatnonzero(~among[corners].all(1))
    faces = corners[free][:, SIDES].reshape(-1, 3)
    some = np.flatnonzero(among[faces].all(1))
    a, b, c = np.sort(faces[some], axis=1).T
    _, first, times = np.unique((a * n + b) * n + c, return_index=True, return_counts=True)
    own = some[first[times == 1]]
    size = meshops.face_areas(cage.X, faces[own]) * volume[cube, tet][free[own // 4]]
    out = np.bincount(faces[own].ravel(), np.repeat(size, 3), n)
    return out if out.any() else among.astype(float)


def flowing(cage, start, stop):
    volume = cage.kept * (cage.filled.sum(1) / np.maximum(cage.kept.sum(1), 1))[:, None]
    (K, pieces), held = _laplace(cage, volume), np.full((len(cage.X), 1), np.nan)
    flows = [_spread(cage, volume, nodes) for nodes in (start, stop)]
    sums = [np.bincount(pieces, q) for q in flows]
    whole = (sums[0] > 0) & (sums[1] > 0)
    into, out = (q / np.maximum(own[pieces], 1e-300) for q, own in zip(flows, sums))
    held[np.unique(pieces, return_index=True)[1]] = 0.0
    phi = _between(K, held, whole[pieces], (out - into)[:, None])[:, 0]
    low, high = np.full(len(whole), np.inf), np.full(len(whole), -np.inf)
    np.minimum.at(low, pieces, np.where(whole[pieces], phi, 0.0))
    np.maximum.at(high, pieces, np.where(whole[pieces], phi, 1.0))
    phi = (phi - low[pieces]) / np.maximum(high - low, 1e-300)[pieces]
    return phi, _slopes(cage, phi)


def shares(cage, sets):
    if len(sets) == 1:
        return [np.ones(cage.kept.shape)]
    (K, pieces), held = _laplace(cage), np.full((len(cage.X), len(sets)), np.nan)
    held[np.concatenate(sets)] = 0.0
    for k, nodes in enumerate(sets):
        held[nodes, k] = 1.0
    field = np.nan_to_num(_between(K, held, np.isin(pieces, pieces[np.concatenate(sets)])))
    field[field.sum(1) == 0] = 1.0
    field /= field.sum(1, keepdims=True)
    return list(np.moveaxis(field[np.maximum(cage.corners, 0)][:, cells.KUHN].mean(2), -1, 0))


def _sections(phi, flow):
    low, high, edges = phi.min(1), phi.max(1), np.linspace(0, 1, BINS + 1)
    share = [np.clip((np.minimum(high, b) - np.maximum(low, a)) / np.maximum(high - low, 1e-300), 0, 1)
             for a, b in zip(edges, edges[1:])]  # fmt: skip
    return np.array([(flow * part).sum() for part in share]) * BINS


def _known(cage, phi, gradient, faint):
    size = np.linalg.norm(gradient, axis=2)
    middle = np.median(size[cage.kept & (size > 0)]) if (size > 0).any() else np.inf
    clear = cage.kept & (size > faint * middle)
    return phi, size, clear, np.where(clear[..., None], gradient / np.maximum(size, 1e-300)[..., None], 0.0)


def _gone_on(cage, direction, flow):
    (K, pieces), held = _laplace(cage), np.zeros((len(cage.X), 3))
    cube, tet = np.nonzero(flow > 0)
    np.add.at(held, cage.corners[cube[:, None], cells.KUHN[tet]], (flow[..., None] * direction)[cube, tet][:, None])
    size = np.linalg.norm(held, axis=1, keepdims=True)
    held = np.where(size > 0, held / np.maximum(size, 1e-300), np.nan)
    field = np.nan_to_num(_between(K, held, np.isin(pieces, pieces[size[:, 0] > 0])))
    out = field[np.maximum(cage.corners, 0)][:, cells.KUHN].mean(2)
    size = np.linalg.norm(out, axis=2, keepdims=True)
    out = np.where(size > FAINT, out / np.maximum(size, 1e-300), 0.0)
    return np.where((flow > 0)[..., None], direction, out * cage.kept[..., None])


def of(cage, start, stop, tendon=None):
    volume = np.where(cage.kept, cage.fill, 0) * cage.h**3 / 6
    phi, size, clear = _known(cage, *harmonic(cage, start, stop), FAINT)[:3]
    at = np.nan_to_num(phi)[np.maximum(cage.corners, 0)][:, cells.KUHN]
    number = np.clip((at.mean(2) * BINS).astype(int), 0, BINS - 1)
    section = _sections(at[clear], (volume * size)[clear])
    if tendon is not None:
        share = np.where(cage.kept, float(tendon), 0.0)
    else:
        smooth = np.convolve(np.pad(section, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        most = int(smooth.argmax())
        thin = smooth / max(smooth[most], 1e-300)
        thin[most:] = np.minimum.accumulate(thin[most:])
        thin[: most + 1] = np.minimum.accumulate(thin[: most + 1][::-1])[::-1]
        t = np.clip((BELLY - thin) / (BELLY - TENDON), 0, 1)
        share = np.where(cage.kept, (t * t * (3 - 2 * t))[number], 0.0)
    steep = _sections(at[clear], (volume * size**2)[clear]) / np.maximum(section, 1e-300)
    way, own = np.where(section > 0, 1 / np.maximum(steep, 1e-300), 0.0), np.where(cage.kept & clear, 1 - share, np.nan)
    muscle = np.array([np.nanmean(own[clear & (number == k)]) if (clear & (number == k)).any() else np.nan
                       for k in range(BINS)])  # fmt: skip
    known = ~np.isnan(muscle)
    fleshy = float((way * muscle)[known].sum() / max(way[known].sum(), 1e-300))
    rise, size, clear, direction = _known(cage, *flowing(cage, start, stop), FAINT_FLOW)
    if clear.any():
        direction = _gone_on(cage, direction, np.where(clear, size * cage.filled, 0.0))
        clear = np.abs(direction).max(2) > 0
    return Fibres(phi, rise, direction, size, clear, share, section, fleshy)


class Even:
    def __init__(self, cage, fibres):
        self.cube, self.tet = np.nonzero(cage.kept & (cage.filled > 0))
        cube, tet = self.cube, self.tet
        N, m, v = _gradients(cage)[cube, tet], fibres.direction[cube, tet], cage.filled[cube, tet]
        self.flesh = np.where(fibres.clear, 1 - fibres.tendon, 0.0)[cube, tet]
        used, own = np.unique(cage.corners[cube[:, None], cells.KUHN[tet]], return_inverse=True)
        self.nodes, self.weight = own.reshape(-1, 4), v * np.maximum(self.flesh, 1e-6)
        slope = np.einsum("tai,ti->ta", N, m)
        part = ACROSS**2 * np.einsum("t,tai,tbi->tab", v, N, N)
        part += (ALONG**2 - ACROSS**2) * np.einsum("t,ta,tb->tab", v, slope, slope)
        part += (self.weight / 16)[:, None, None]
        rows, columns = np.repeat(self.nodes, 4, 1).ravel(), np.tile(self.nodes, (1, 4)).ravel()
        self.matrix = graph.Rows.summed(rows, columns, part.ravel(), len(used))
        self.shape = cage.kept.shape

    def __getstate__(self):
        return {key: value for key, value in vars(self).items() if key != "factor"}

    @functools.cached_property
    def factor(self):
        return solvers.Factored(self.matrix)

    def __call__(self, value):
        own = np.where(self.flesh > 0, value[self.cube, self.tet], 1.0) * self.weight / 4
        r = self.factor.solve(np.bincount(self.nodes.ravel(), np.repeat(own, 4), self.matrix.shape[0]))
        out = np.ones(self.shape)
        out[self.cube, self.tet] = r[self.nodes].mean(1)
        return out


class _Field:
    def __init__(self, cage, fibres):
        cube, tet = np.nonzero(fibres.clear & (cage.filled > 0))
        nodes, flow = cage.corners[cube[:, None], cells.KUHN[tet]], (cage.filled * fibres.slope)[cube, tet]
        self.cage, self.phi = cage, np.nan_to_num(fibres.rise)
        self.last = np.nan_to_num(fibres.potential) >= 1
        self.way, weight = np.zeros_like(cage.X), np.zeros(len(cage.X))
        for k in range(4):
            np.add.at(self.way, nodes[:, k], flow[:, None] * fibres.direction[cube, tet])
            np.add.at(weight, nodes[:, k], cage.filled[cube, tet])
        self.way /= np.maximum(weight, 1e-300)[:, None]

    def __call__(self, x):
        x, cube, tet, share, off = self.cage.within(x)
        nodes = self.cage.corners[cube[:, None], cells.KUHN[tet]]
        way = np.einsum("pk,pki->pi", share, self.way[nodes])
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-300)
        return x, way, (share * self.phi[nodes]).sum(1), self.last[nodes].any(1), off


def _trace(cage, fibres, points, paths, step, most):
    field, around = _Field(cage, fibres), np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)])
    around = around / np.linalg.norm(around, axis=1)[:, None] * step * cage.h
    x, way, phi, arrived, _ = field(np.array(points, float))
    if paths:
        ways, strayed = [[p] for p in x.copy()], np.zeros(len(x))
    going = np.flatnonzero(~arrived)
    for _ in range(most):
        if not len(going):
            break
        to, there, level, last, off = field(x[going] + step * cage.h * way[going])
        if paths:
            strayed[going] = np.maximum(strayed[going], off)
        if len(held := np.flatnonzero((level <= phi[going]) & ~last)):
            near = field((x[going[held], None] + around).reshape(-1, 3))
            best = near[2].reshape(-1, len(around)).argmax(1) + len(around) * np.arange(len(held))
            to[held], there[held], level[held], last[held] = (q[best] for q in near[:4])
        up = (level > phi[going]) | last
        going = going[up]
        x[going], way[going], phi[going] = to[up], there[up], level[up]
        if paths:
            for g in going:
                ways[g].append(x[g].copy())
        arrived[going] = last[up]
        going = going[~last[up]]
    if paths:
        return [(np.array(way), bool(end), float(off)) for way, end, off in zip(ways, arrived, strayed)]
    return arrived


def lines(cage, fibres, points, step=0.25, most=2000):
    return _trace(cage, fibres, points, True, step, most)


def arrivals(cage, fibres, points, step=0.25, most=2000):
    return _trace(cage, fibres, points, False, step, most)

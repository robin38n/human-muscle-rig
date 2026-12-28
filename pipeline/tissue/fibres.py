"""The way the fibres run inside a muscle, from the surfaces it is fixed at (ADR 46).

The harmonic field of specification 2.2: a potential that is 0 where the muscle begins and 1 where it ends, without flux
through its sides; its gradient is the fibres' direction. The hull of a muscle does not say how its fascicles lie, so
this is derived and not measured. Where the gradient all but vanishes, or a part of the body reaches neither end, the
direction is unclear: there no fibre pulls and nothing shortens.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from . import cells

FAINT = 0.05  # share of the median gradient below which a direction is unclear
BINS = 40  # sections between the ends whose area is told
BELLY, TENDON = 0.35, 0.15  # share of the greatest section above which all is muscle, and below which all is tendon


@dataclass
class Fibres:
    potential: np.ndarray  # (n,) at the nodes, nan where a part reaches neither end
    direction: np.ndarray  # (c, 6, 3) unit vectors from the origin to the insertion, 0 where unclear
    slope: np.ndarray  # (c, 6) how fast the potential rises along it, 1/m
    clear: np.ndarray  # (c, 6)
    tendon: np.ndarray  # (c, 6) share of tendon, derived from how thin the section is there
    section: np.ndarray  # (BINS,) area across the fibres from one end to the other
    fleshy: float  # share of the way between the ends that is muscle and no tendon


def _gradients(cage):
    """The gradients (c, 6, 4, 3) of the four corners' shape functions in every tetrahedron: the same in each cube."""
    at = cells.CORNERS[cells.KUHN] * cage.h
    inverse = np.swapaxes(np.linalg.inv(at[:, 1:] - at[:, :1]), -1, -2)
    one = np.concatenate([-inverse.sum(1, keepdims=True), inverse], axis=1)
    return np.broadcast_to(one, (len(cage.corners), 6, 4, 3))


def harmonic(cage, start, stop):
    """The potential at the nodes with 0 at the nodes `start` and 1 at `stop`, and its gradient in every tetrahedron."""
    n, N, volume = len(cage.X), _gradients(cage), cage.filled
    cube, tet = np.nonzero(cage.kept)
    nodes = cage.corners[cube[:, None], cells.KUHN[tet]]
    part = np.einsum("t,tai,tbi->tab", volume[cube, tet], N[cube, tet], N[cube, tet])
    rows, columns = np.repeat(nodes, 4, 1).ravel(), np.tile(nodes, (1, 4)).ravel()
    K = sparse.csr_matrix((part.ravel(), (rows, columns)), shape=(n, n))
    held = np.full(n, np.nan)
    held[start], held[stop] = 0.0, 1.0
    pieces = connected_components(K, directed=False)[1]
    whole = np.isin(pieces, pieces[start]) & np.isin(pieces, pieces[stop])  # a part that has both ends
    fixed = whole & ~np.isnan(held)
    free = np.flatnonzero(whole & ~fixed)
    phi = np.full(n, np.nan)
    phi[fixed] = held[fixed]
    if len(free):
        known = np.flatnonzero(fixed)
        phi[free] = splu(K[free][:, free].tocsc()).solve(-(K[free][:, known] @ phi[known]))
    gradient = np.zeros((*cage.kept.shape, 3))
    gradient[cube, tet] = np.nan_to_num(np.einsum("ta,tai->ti", phi[nodes], N[cube, tet]))
    return phi, gradient


def _sections(phi, flow):
    """The area across the fibres in BINS steps of the potential: what a tetrahedron holds between its lowest and its
    highest corner (`phi` (t, 4)), its volume times its gradient, lies evenly between the two."""
    low, high, edges = phi.min(1), phi.max(1), np.linspace(0, 1, BINS + 1)
    share = [np.clip((np.minimum(high, b) - np.maximum(low, a)) / np.maximum(high - low, 1e-300), 0, 1)
             for a, b in zip(edges, edges[1:])]  # fmt: skip
    return np.array([(flow * part).sum() for part in share]) * BINS


def of(cage, start, stop, tendon=None):
    """The Fibres of a cage between two sets of nodes. `tendon`: a share for all of it in place of the derived one."""
    phi, gradient = harmonic(cage, start, stop)
    size, volume = np.linalg.norm(gradient, axis=2), np.where(cage.kept, cage.fill, 0) * cage.h**3 / 6
    middle = np.median(size[cage.kept & (size > 0)]) if (size > 0).any() else np.inf
    clear = cage.kept & (size > FAINT * middle)
    direction = np.where(clear[..., None], gradient / np.maximum(size, 1e-300)[..., None], 0.0)
    at = np.nan_to_num(phi)[np.maximum(cage.corners, 0)][:, cells.KUHN]
    number = np.clip((at.mean(2) * BINS).astype(int), 0, BINS - 1)
    section = _sections(at[clear], (volume * size)[clear])
    if tendon is not None:
        share = np.where(cage.kept, float(tendon), 0.0)
    else:
        smooth = np.convolve(np.pad(section, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        most = int(smooth.argmax())
        thin = smooth / max(smooth[most], 1e-300)
        thin[most:] = np.minimum.accumulate(thin[most:])  # thinner and thinner from the belly to each end
        thin[: most + 1] = np.minimum.accumulate(thin[: most + 1][::-1])[::-1]
        t = np.clip((BELLY - thin) / (BELLY - TENDON), 0, 1)
        share = np.where(cage.kept, (t * t * (3 - 2 * t))[number], 0.0)
    steep = _sections(at[clear], (volume * size**2)[clear]) / np.maximum(section, 1e-300)  # mean slope of each step
    way, own = np.where(section > 0, 1 / np.maximum(steep, 1e-300), 0.0), np.where(cage.kept & clear, 1 - share, np.nan)
    muscle = np.array([np.nanmean(own[clear & (number == k)]) if (clear & (number == k)).any() else np.nan
                       for k in range(BINS)])  # fmt: skip
    known = ~np.isnan(muscle)
    fleshy = float((way * muscle)[known].sum() / max(way[known].sum(), 1e-300))
    return Fibres(phi, direction, size, clear, share, section, fleshy)


def lines(cage, fibres, points, step=0.25, most=4000):
    """The ways of fibres that begin at `points`: [(places (k, 3), whether it got to the insertion, metres it strayed)].
    A way goes along the direction where it is, a quarter of a cube at a time. No flux leaves the sides, but one
    direction a tetrahedron leads past them by a little: there it is brought back, and the most it strayed is told."""
    phi, x = np.nan_to_num(fibres.potential), np.array(points, float)
    x = cage.within(x)[0]
    ways, arrived, strayed = [[p] for p in x], np.zeros(len(x), bool), np.zeros(len(x))
    going = np.arange(len(x))
    for _ in range(most):
        if not len(going):
            break
        x[going], cube, tet, off = cage.within(x[going])
        strayed[going] = np.maximum(strayed[going], off)
        way, first = fibres.direction[cube, tet], cage.corners[cube, cells.KUHN[tet, 0]]
        there = phi[first] + fibres.slope[cube, tet] * ((x[going] - cage.X[first]) * way).sum(1) >= 0.98
        arrived[going[there]] = True
        on = ~there & (np.abs(way).sum(1) > 0)
        going = going[on]
        x[going] += step * cage.h * way[on]
        for g in going:
            ways[g].append(x[g].copy())
    return [(np.array(way), bool(end), float(off)) for way, end, off in zip(ways, arrived, strayed)]

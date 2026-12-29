"""The way the fibres run inside a muscle, from the surfaces it is fixed at (ADR 63).

A potential of specification 2.2 without flux through the muscle's sides: its gradient is the fibres' direction. What
goes in is spread evenly over the surface it comes from and what goes out over that where it ends, as fibres are. So
they leave a bone at a slant and lie along the muscle. Of the two ways that the specification has to say what holds at
the ends the other, 0 on the one and 1 on the other, let them out of a bone at right angles and stood still between two
places of it: a third of many muscles had no direction, nothing held it against a stretch, and with the elbow at 90
degrees the upper end of extensor digitorum hung 13 mm out below the ulna. That field still tells how far a place is
from either end, and by the sections between them what is tendon.

The hull of a muscle does not say how its fascicles lie, so this is derived and not measured. At the tip of a muscle,
where hardly any fibre has begun, they go on as those beside them. In a part that reaches neither end the direction is
unclear: there no fibre pulls and nothing shortens.
"""

import functools
import itertools
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from .. import meshops
from . import cells

SIDES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])  # of a tetrahedron
# share of the median gradient below which it gives no direction, that of the field between the ends and of the flow: at
# the tip of a muscle, where less than a quarter of its fibres have begun, the flow turns back
FAINT, FAINT_FLOW = 0.05, 0.25
BINS = 40  # sections between the ends whose area is told
BELLY, TENDON = 0.35, 0.15  # share of the greatest section above which all is muscle, and below which all is tendon
ALONG, ACROSS = 0.10, 0.010  # metres over which `Even` spreads a value along the fibres and across them


@dataclass
class Fibres:
    potential: np.ndarray  # (n,) at the nodes, 0 at the origin and 1 at the insertion, nan where a part reaches neither
    rise: np.ndarray  # (n,) that whose gradient is the direction, from 0 to 1 in each part
    direction: np.ndarray  # (c, 6, 3) unit vectors from the origin to the insertion, 0 where unclear
    slope: np.ndarray  # (c, 6) how fast `rise` does so along it, 1/m: as densely the fibres lie there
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


def _laplace(cage, volume=None):
    """(matrix of the harmonic field on a cage's nodes, the number of the connected part that each lies in). `volume`:
    (c, 6) that of the tetrahedra where it is not what they hold."""
    n, N, volume = len(cage.X), _gradients(cage), cage.filled if volume is None else volume
    cube, tet = np.nonzero(cage.kept)
    nodes = cage.corners[cube[:, None], cells.KUHN[tet]]
    part = np.einsum("t,tai,tbi->tab", volume[cube, tet], N[cube, tet], N[cube, tet])
    rows, columns = np.repeat(nodes, 4, 1).ravel(), np.tile(nodes, (1, 4)).ravel()
    K = sparse.csr_matrix((part.ravel(), (rows, columns)), shape=(n, n))
    return K, connected_components(K, directed=False)[1]


def _between(K, held, within, flows=0.0):
    """The fields (n, f) at the nodes `within` that take the values `held`, nan where they are free; nan elsewhere.
    `flows`: (n, f) that leaves at the free ones."""
    fixed = within & ~np.isnan(held[:, 0])
    free, known, out = np.flatnonzero(within & ~fixed), np.flatnonzero(fixed), np.full(held.shape, np.nan)
    out[known] = held[known]
    if len(free):
        flows = np.broadcast_to(flows, held.shape)[free]
        out[free] = splu(K[free][:, free].tocsc()).solve(flows - K[free][:, known] @ out[known])
    return out


def _slopes(cage, phi):
    """The gradient (c, 6, 3) of what the nodes have in every tetrahedron, 0 where they have nothing."""
    cube, tet = np.nonzero(cage.kept)
    nodes, out = cage.corners[cube[:, None], cells.KUHN[tet]], np.zeros((*cage.kept.shape, 3))
    out[cube, tet] = np.nan_to_num(np.einsum("ta,tai->ti", phi[nodes], _gradients(cage)[cube, tet]))
    return out


def harmonic(cage, start, stop):
    """The potential at the nodes with 0 at the nodes `start` and 1 at `stop`, and its gradient in every tetrahedron."""
    (K, pieces), held = _laplace(cage), np.full((len(cage.X), 1), np.nan)
    held[start], held[stop] = 0.0, 1.0
    whole = np.isin(pieces, pieces[start]) & np.isin(pieces, pieces[stop])  # a part that has both ends
    phi = _between(K, held, whole)[:, 0]
    return phi, _slopes(cage, phi)


def _spread(cage, volume, nodes):
    """(n,) what each node has of a flow that is spread evenly over the faces through which one leaves what has all its
    corners in `nodes`, or the outer ones where nothing has: into a tetrahedron as much less as its `volume` (c, 6) is.
    Over the nodes alike where there is no such face."""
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
    """The potential of what comes in evenly at the nodes `start` and goes out evenly at `stop`, from 0 to 1 in each
    part that has both, and its gradient in every tetrahedron. A cube counts as filled alike all over: with each of its
    tetrahedra by itself what comes in evenly did not fit how they lead it on, and ran up to 14 degrees aslant in a
    straight bar."""
    volume = cage.kept * (cage.filled.sum(1) / np.maximum(cage.kept.sum(1), 1))[:, None]
    (K, pieces), held = _laplace(cage, volume), np.full((len(cage.X), 1), np.nan)
    flows = [_spread(cage, volume, nodes) for nodes in (start, stop)]
    sums = [np.bincount(pieces, q) for q in flows]
    whole = (sums[0] > 0) & (sums[1] > 0)
    into, out = (q / np.maximum(own[pieces], 1e-300) for q, own in zip(flows, sums))
    held[np.unique(pieces, return_index=True)[1]] = 0.0  # it says nothing of the height
    phi = _between(K, held, whole[pieces], (out - into)[:, None])[:, 0]
    low, high = np.full(len(whole), np.inf), np.full(len(whole), -np.inf)
    np.minimum.at(low, pieces, np.where(whole[pieces], phi, 0.0))
    np.maximum.at(high, pieces, np.where(whole[pieces], phi, 1.0))
    phi = (phi - low[pieces]) / np.maximum(high - low, 1e-300)[pieces]
    return phi, _slopes(cage, phi)


def shares(cage, sets):
    """Of an end that is fixed in several places, sets of nodes, how much of each element (c, 6) belongs to each of
    them: the harmonic fields that are 1 on the one and 0 on the others. They add up to 1."""
    if len(sets) == 1:
        return [np.ones(cage.kept.shape)]
    (K, pieces), held = _laplace(cage), np.full((len(cage.X), len(sets)), np.nan)
    held[np.concatenate(sets)] = 0.0
    for k, nodes in enumerate(sets):
        held[nodes, k] = 1.0
    field = np.nan_to_num(_between(K, held, np.isin(pieces, pieces[np.concatenate(sets)])))
    field[field.sum(1) == 0] = 1.0  # a part that lies at none of them belongs to all alike
    field /= field.sum(1, keepdims=True)
    return list(np.moveaxis(field[np.maximum(cage.corners, 0)][:, cells.KUHN].mean(2), -1, 0))


def _sections(phi, flow):
    """The area across the fibres in BINS steps of the potential: what a tetrahedron holds between its lowest and its
    highest corner (`phi` (t, 4)), its volume times its gradient, lies evenly between the two."""
    low, high, edges = phi.min(1), phi.max(1), np.linspace(0, 1, BINS + 1)
    share = [np.clip((np.minimum(high, b) - np.maximum(low, a)) / np.maximum(high - low, 1e-300), 0, 1)
             for a, b in zip(edges, edges[1:])]  # fmt: skip
    return np.array([(flow * part).sum() for part in share]) * BINS


def _known(cage, phi, gradient, faint):
    """(the potential, how steep it is in every tetrahedron, where that gives a direction, which). `faint`: the share of
    the median gradient below which it gives none."""
    size = np.linalg.norm(gradient, axis=2)
    middle = np.median(size[cage.kept & (size > 0)]) if (size > 0).any() else np.inf
    clear = cage.kept & (size > faint * middle)
    return phi, size, clear, np.where(clear[..., None], gradient / np.maximum(size, 1e-300)[..., None], 0.0)


def _gone_on(cage, direction, flow):
    """The unit directions (c, 6, 3) of all that hangs together with an element that has one: between those that the
    `flow` (c, 6) through them gives they change as little as they can."""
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
    """The Fibres of a cage between two sets of nodes. `tendon`: a share for all of it in place of the derived one."""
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
    rise, size, clear, direction = _known(cage, *flowing(cage, start, stop), FAINT_FLOW)
    if clear.any():
        direction = _gone_on(cage, direction, np.where(clear, size * cage.filled, 0.0))
        clear = np.abs(direction).max(2) > 0
    return Fibres(phi, rise, direction, size, clear, share, section, fleshy)


class Even:
    """Spreads a value of the elements over their neighbours, along the fibres ten times as far as across them, so that
    it belongs to the fibres and not to single elements: the field r on the nodes with the least sum over elements of

        v ( flesh (mean r - value)^2 + ALONG^2 (m . grad r)^2 + ACROSS^2 |grad r - m (m . grad r)|^2 ).

    What is all tendon has no value of its own, nor what has no clear direction; where nothing has one it is 1."""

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
        self.matrix = sparse.csc_matrix((part.ravel(), (rows, columns)), shape=(len(used), len(used)))
        self.shape = cage.kept.shape

    def __getstate__(self):
        return {key: value for key, value in vars(self).items() if key != "factor"}

    @functools.cached_property
    def factor(self):
        return splu(self.matrix)

    def __call__(self, value):
        """The spread value (c, 6) of one of the elements (c, 6); 1 outside the tissue."""
        own = np.where(self.flesh > 0, value[self.cube, self.tet], 1.0) * self.weight / 4
        r = self.factor.solve(np.bincount(self.nodes.ravel(), np.repeat(own, 4), self.matrix.shape[0]))
        out = np.ones(self.shape)
        out[self.cube, self.tet] = r[self.nodes].mean(1)
        return out


class _Field:
    """The direction of the fibres and their potential at any place of a body, evened out over the nodes: from one
    tetrahedron to the next the direction jumps, and where two lead against each other a way would go to and fro."""

    def __init__(self, cage, fibres):
        cube, tet = np.nonzero(fibres.clear & (cage.filled > 0))
        nodes, flow = cage.corners[cube[:, None], cells.KUHN[tet]], (cage.filled * fibres.slope)[cube, tet]
        self.cage, self.shapes, self.phi = cage, _gradients(cage)[0], np.nan_to_num(fibres.rise)
        self.last = np.nan_to_num(fibres.potential) >= 1
        self.way, weight = np.zeros_like(cage.X), np.zeros(len(cage.X))
        for k in range(4):
            np.add.at(self.way, nodes[:, k], flow[:, None] * fibres.direction[cube, tet])
            np.add.at(weight, nodes[:, k], cage.filled[cube, tet])
        self.way /= np.maximum(weight, 1e-300)[:, None]

    def __call__(self, x):
        """(places inside the body, unit directions, potentials, whether a corner of the tetrahedron lies at the
        insertion, metres that a point lay outside)."""
        x, cube, tet, off = self.cage.within(x)
        nodes = self.cage.corners[cube[:, None], cells.KUHN[tet]]
        share = np.einsum("pki,pi->pk", self.shapes[tet], x - self.cage.X[nodes[:, 0]]) + [1, 0, 0, 0]
        share = np.maximum(share, 0) / np.maximum(share, 0).sum(1, keepdims=True)
        way = np.einsum("pk,pki->pi", share, self.way[nodes])
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-300)
        return x, way, (share * self.phi[nodes]).sum(1), self.last[nodes].any(1), off


def lines(cage, fibres, points, step=0.25, most=2000):
    """The ways of fibres that begin at `points`: [(places (k, 3), whether it got to the insertion, metres it strayed)].
    It did where it comes into a tetrahedron with a corner there. A way follows the direction a quarter of a cube at a
    time. No flux leaves the sides, but a direction may lead past them by a little: there the way is brought back, and
    the most it strayed is told; and where that leads no further up, as before a step in the side, it goes along the
    side to where the potential around it is highest."""
    field, around = _Field(cage, fibres), np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)])
    around = around / np.linalg.norm(around, axis=1)[:, None] * step * cage.h
    x, way, phi, arrived, _ = field(np.array(points, float))
    ways, strayed = [[p] for p in x], np.zeros(len(x))
    going = np.flatnonzero(~arrived)
    for _ in range(most):
        if not len(going):
            break
        to, there, level, last, off = field(x[going] + step * cage.h * way[going])
        strayed[going] = np.maximum(strayed[going], off)
        if len(held := np.flatnonzero((level <= phi[going]) & ~last)):
            near = field((x[going[held], None] + around).reshape(-1, 3))
            best = near[2].reshape(-1, len(around)).argmax(1) + len(around) * np.arange(len(held))
            to[held], there[held], level[held], last[held] = (q[best] for q in near[:4])
        up = (level > phi[going]) | last  # nowhere further up: it ends here
        going = going[up]
        x[going], way[going], phi[going] = to[up], there[up], level[up]
        for g in going:
            ways[g].append(x[g].copy())
        arrived[going] = last[up]
        going = going[~last[up]]
    return [(np.array(way), bool(end), float(off)) for way, end, off in zip(ways, arrived, strayed)]

"""The hair of the head, of the brows and of the upper lids (ADR 45): a part of the cover that stands on its skin.

The skin within the hairline is a structure of its own, `scalp`, that passes into the skin round it where the hair thins
out (`share`). What stands off it is form, with its shade in the palette and none of it in the normals alone, which some
renderers work out anew: a close shell with locks over the top (`cut`, his), a sheet of ridges that run as the hair
does to where it is tied, and the tail from there (`tied`, hers). The way it runs is the slope of a field over the
smooth head without a face (plain.py). The numbers are those of catalog/hair.yaml.
"""

import functools

import numpy as np
from scipy.interpolate import CubicSpline, RBFInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from . import detail, lids, meshops, shade, tables
from .detail import smooth
from .paths import BODY, CATALOG

CREST = 0.002  # metres between the points of the hairline
STEP = 0.002  # metres of a step along the way of the hair
OUTSIDE = 0.012  # metres of skin beside the hairline from which the hair is taken to come
APART = 0.006  # metres between two columns of a sheet over which another one goes between them
CROSSED = 5e-6  # m2 of folds between two ways over which one of them goes
NONE = 0.02  # how much a pair of points counts at the least in the field: with none below there is no trap in it
CLOSE, SHADES = 0.0012, 0.012  # metres over which a hair does not shade its neighbours, and up to which it does
RAYS = 48
HUNG = 0.004, 0.010  # metres off the skin up to which the tail goes with what is beneath it, and from which on it hangs


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


@functools.cache
def load():
    return tables.read(CATALOG / "hair.yaml")


def own(body=BODY):
    """`hair` of catalog/hair.yaml as a body has it."""
    return {k: v[body] if isinstance(v, dict) and body in v else v for k, v in load()["hair"].items()}


def _mm():
    """Metres of a millimetre on the source's man."""
    return detail.scale("skull") / 1000


def there(points):
    """Points in millimetres on the source's man on the body at work."""
    return np.array([detail.there("skull", np.array(p, float) / 1000) for p in points])


def _arc(line):
    """Metres along a line up to each of its points."""
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]


# ------------------------------------------------------------------------------------------------- the hairline


@functools.cache
def _hairline():
    """(the middle of the head, unit vectors from there to points of the closed hairline in order from the middle of the
    forehead round the right ear, metres over which the hair thins out there, where it comes from: whether that is the
    front (0), round the ear (1) or the nape (2))."""
    spec = own()
    rows = np.array([row[:4] for row in spec["line"]], float)
    kind = np.array([("front", "ear", "nape").index(row[4]) for row in spec["line"]])
    P, middle = there(rows[:, :3]), there([spec["middle"]])[0]
    t = _arc(P)
    ends = [(1, [(P[k + 1, 0] - P[k, 0]) / (t[k + 1] - t[k]), 0, 0]) for k in (0, -2)]  # square to the midline
    at = np.linspace(0, t[-1], int(t[-1] / CREST))
    Q = CubicSpline(t, P, bc_type=tuple(ends))(at)
    # nobody's runs evenly: it goes in and out a little, over a centimetre or two
    rng, way = np.random.default_rng(spec["seed"]), unit(np.gradient(Q, axis=0))
    long = np.array([43, 27, 16])[:, None] * _mm()
    waves = (rng.uniform(0.5, 1, (3, 1)) * np.sin(2 * np.pi * (at / long + rng.uniform(size=(3, 1))))).sum(axis=0)
    aside = unit(np.cross(way, unit(Q - middle))) * (waves * spec["uneven"] * _mm() / 2)[:, None]
    Q = Q + aside * np.minimum(1, np.minimum(at, at[-1] - at) / 0.01)[:, None]
    fade = np.interp(at, t, rows[:, 3]) * _mm()
    kind = kind[np.minimum(np.searchsorted(t, at, "right"), len(t)) - 1]
    back = slice(-2, 0, -1)
    U = unit(np.concatenate([Q, Q[back] * [-1, 1, 1]]) - middle)
    return middle, U, np.r_[fade, fade[back]], np.r_[kind, kind[back]]


def _flat(U):
    """Directions from the middle of the head in the plane, by how far they lie from the one out of its back and top."""
    axis, across = unit(np.array([0, 0.72, -0.69])), np.array([1.0, 0, 0])
    x, y = U @ across, U @ np.cross(axis, across)
    turn = np.arccos(np.clip(U @ axis, -1, 1)) / np.maximum(np.hypot(x, y), 1e-12)
    return np.column_stack([turn * x, turn * y])


def within(P):
    """(metres that points of the head lie within the hairline, negative outside it; those over which the hair thins out
    where they are nearest to it; which part of it that is)."""
    middle, line, fade, kind = _hairline()
    radius = np.linalg.norm(P - middle, axis=1)
    U = (P - middle) / np.maximum(radius, 1e-9)[:, None]
    off, k = cKDTree(line).query(U)
    return np.where(meshops._within(_flat(U), _flat(line)), 1, -1) * off * radius, fade[k], kind[k]


@functools.cache
def parting():
    """Points of the parting, close together, or None where there is none."""
    given = own().get("parting")
    if not given:
        return None
    P = there(given)
    return CubicSpline(_arc(P), P)(np.arange(0, _arc(P)[-1], CREST))


def share(P):
    """How far points of the skin have the colour of the hair that grows from it: 0 at the hairline and less outside, 1
    where the hair begins to stand close and more within."""
    off, fade, _ = within(P)
    return np.clip(off / fade, -3, 3)


# ------------------------------------------------------------------------------------------------- the way it runs


class Head:
    """The form the hair lies on: the head without a face, on which its ways run smoothly, and how high the skin lies
    over that. `plain`, `skin`: their (V, F)."""

    def __init__(self, plain, skin):
        self.V, self.F = _rounded(*meshops.weld(*plain, 1e-6))
        self.N = meshops.vertex_normals(self.V, self.F)
        self.tree = meshops.triangle_tree(self.V, self.F)
        self.off, self.fade, self.kind = within(self.V)
        self.skin = meshops.triangle_tree(*skin)

    def mix(self, values, face, q):
        """Values of the points of a face at a place in it."""
        a, b, c = self.V[self.F[face]]
        e, g, h = b - a, c - a, q - a
        ee, eg, gg, he, hg = e @ e, e @ g, g @ g, h @ e, h @ g
        whole = max(ee * gg - eg * eg, 1e-24)
        v, w = (gg * he - eg * hg) / whole, (ee * hg - eg * he) / whole
        return (1 - v - w) * values[self.F[face, 0]] + v * values[self.F[face, 1]] + w * values[self.F[face, 2]]

    def near(self, p, *values):
        """The place of the form nearest to a point, and values of its points there."""
        q, _, face, _ = self.tree.find_nearest(p)
        q = np.array(q)
        return q, *(self.mix(v, face, q) for v in values)

    def under(self, P):
        """(the nearest places of the form, its normals there, metres that the skin lies over it there)."""
        Q, N = (np.array(a) for a in zip(*(self.near(p, self.N) for p in P)))
        N, high = unit(N), np.full(len(P), np.nan)
        for i, (q, n) in enumerate(zip(Q, N)):
            met = self.skin.ray_cast(q + 0.02 * n, -n, 0.03)[3]
            if met is not None and abs(0.02 - met) < 0.006:  # else an ear
                high[i] = 0.02 - met
        known = np.isfinite(high)
        high[~known] = high[known][cKDTree(Q[known]).query(Q[~known])[1]]
        return Q, N, high

    def field(self, source, sink):
        """(values that run evenly over the head within the hairline from 0 at the points `source` to 1 at `sink`, unit
        vectors of their slope): where the hairline is neither they run along it."""
        used = (self.off > 0.0005) | source | sink
        F = self.F[used[self.F].all(axis=1)]
        n, u = len(self.V), sink.astype(float)
        free = np.flatnonzero(used & ~source & ~sink & (np.bincount(F.ravel(), minlength=n) > 0))
        given = np.flatnonzero(source | sink)
        L = _even(self.V, F, n)
        u[free] = spsolve(L[free][:, free].tocsc(), -L[free][:, given] @ u[given])
        a, b, c = self.V[F].transpose(1, 0, 2)
        out = np.cross(b - a, c - a)
        slope = sum(u[F[:, k], None] * np.cross(out, side) for k, side in enumerate((c - b, a - c, b - a)))
        slope /= np.linalg.norm(out, axis=1, keepdims=True)
        G = np.stack([np.bincount(F.ravel(), np.repeat(axis, 3), n) for axis in slope.T], axis=1)
        return u, unit(G - (G * self.N).sum(axis=1, keepdims=True) * self.N)

    def way(self, G, start, stop, most=0.6):
        """Points from `start` along the directions `G`, until `stop(place)`."""
        p, out = start, [start]
        for _ in range(int(most / STEP)):
            q, d = self.near(p, G)
            _, d = self.near(q + unit(d) * STEP / 2, G)
            p = self.near(q + unit(d) * STEP)[0]
            out.append(p)
            if stop(p):
                break
        return np.array(out)


def _rounded(V, F):
    """A form with four faces for each, the new points not in the middle of an edge but on the arc over it, square to
    the normals at its ends: halved flat, its outline would stay as angular as it is."""
    N, n = meshops.vertex_normals(V, F), len(V)
    V, F, pairs = meshops.refine(V, F, np.ones(n, bool), pairs=True)
    a, b = pairs.T
    rise = [np.einsum("ij,ij->i", V[b] - V[a], N[k])[:, None] * N[k] for k in (a, b)]
    V[n:] += (rise[1] - rise[0]) / 8
    return V, F


def _even(V, F, n):
    """The matrix whose zero is a field that runs evenly over a mesh (cotangents, none below NONE)."""
    out = coo_matrix((n, n)).tocsr()
    for k in range(3):
        i, j, o = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        a, b = V[i] - V[o], V[j] - V[o]
        w = np.clip((a * b).sum(axis=1) / np.maximum(np.linalg.norm(np.cross(a, b), axis=1), 1e-12), NONE, 3) / 2
        out = out + coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    return diags(np.asarray(out.sum(axis=1)).ravel()) - out


def _level(head, u, level):
    """The longest closed line on the form along which a field has a value, its points in order."""
    above, points, after = u[head.F] > level, {}, {}
    for f in head.F[above.any(axis=1) & ~above.all(axis=1)]:
        ends = {}
        for i, j in zip(f, np.roll(f, -1)):
            if (u[i] > level) != (u[j] > level):
                lo, hi = sorted((i, j))
                t = (level - u[lo]) / (u[hi] - u[lo])
                points[lo, hi] = head.V[lo] * (1 - t) + head.V[hi] * t
                ends[u[i] > level] = lo, hi
        after[ends[False]] = ends[True]
    lines = []
    while after:
        line = [next(iter(after))]
        while line[-1] in after:
            line.append(after.pop(line[-1]))
        lines.append(np.array([points[k] for k in line[:-1]]))
    return max(lines, key=len)


def _spaced(line, count, closed=False):
    """Points at even distances along a line."""
    if closed:
        line = np.r_[line, line[:1]]
    t = _arc(line)
    at = np.linspace(0, t[-1], count, endpoint=not closed)
    return np.column_stack([np.interp(at, t, x) for x in line.T])


# ------------------------------------------------------------------------------------------------- forms


def _grid(rows, columns, closed=False):
    """The faces between the points of a grid, row by row; `closed`: the last column meets the first."""
    a = np.arange(rows * columns).reshape(rows, columns)
    b = np.roll(a, -1, axis=1) if closed else a[:, 1:]
    a = a if closed else a[:, :-1]
    quad = a[:-1], b[:-1], b[1:], a[1:]
    return np.concatenate([np.stack([quad[i] for i in t], axis=-1).reshape(-1, 3) for t in ((0, 1, 2), (0, 2, 3))])


def _facing(V, F, N):
    """The faces of a sheet, all turned if they look the other way than the vectors `N` of its points."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return F if (n * N[F[:, 0]]).sum() > 0 else F[:, ::-1]


def _ridges(count, widths, rng):
    """For each of `count` columns side by side: 0 to 1 over the strand of them it lies in, and a number of its strand,
    0 to 1. `widths`: how many columns a strand may have."""
    cuts = [0]
    while cuts[-1] < count:
        cuts.append(cuts[-1] + rng.choice(widths))
    if count - cuts[-2] < min(widths):
        cuts.pop(-2)
    cuts = np.array(cuts[:-1])
    strand = np.searchsorted(cuts, np.arange(count), "right") - 1
    place = (np.arange(count) - cuts[strand] + 0.5) / np.diff(np.r_[cuts, count])[strand]
    return np.sin(np.pi * place), rng.uniform(0, 1, len(cuts))[strand]


def _stands(P):
    """Metres that the hair stands off the skin at the most at points of the head, both sides alike: what the places of
    `stands` have, and a smooth field between them."""
    mirrored = np.c_[-np.abs(P[:, 0]), P[:, 1:]]
    return np.maximum(_heights()(mirrored), 0.8 * _mm())


@functools.cache
def _heights():
    places = np.array(own()["stands"], float)
    at, beside = there(places[:, :3]), places[:, 0] < 0
    at = np.concatenate([at, at[beside] * [-1, 1, 1]])
    return RBFInterpolator(at, np.r_[places[:, 3], places[beside, 3]] * _mm(), kernel="cubic")


def _turned(d, n, angle):
    """Directions turned about the normals."""
    return d * np.cos(angle) + np.cross(n, d) * np.sin(angle)


# along a lock from its root: how high it lies over the shell in shares of its rise, how wide it is; across it: places
# of its points, and how far they lie over it: two strands with a furrow between them, its sides within the shell
ALONG = np.array([0, 0.14, 0.32, 0.52, 0.76, 1.0])
RISE, WIDE = np.array([-0.6, 0.5, 1.0, 1.0, 0.75, 0.35]), np.array([0.5, 0.85, 1.0, 0.96, 0.7, 0.06])
ACROSS, OVER = np.array([-1, -0.5, 0, 0.5, 1]), np.array([-2.4, 0.8, -0.3, 0.8, -2.4])


def _strip(P, N, middle, width, rng):
    """A lock over a way: (V, F, how light its points are). `P`, `N`: points of the way at ALONG and the normals there,
    `middle`: metres that the lock lies over them, `width`: metres it is wide, both along the way."""
    aside = unit(np.cross(N, unit(np.gradient(P, axis=0))))
    over = OVER * np.where(OVER > 0, rng.uniform(0.5, 1.25, 5), 1) * np.minimum(1, width.max() / (12 * _mm())) * _mm()
    pinch = np.interp(ALONG, [0, 0.2, 0.7, 1], [0.7, 1, 0.9, 0.3])
    V = (P + N * middle[:, None])[:, None] + (ACROSS * width[:, None] / 2)[..., None] * aside[:, None]
    V = (V + (over * pinch[:, None])[..., None] * N[:, None]).reshape(-1, 3)
    light = np.interp(ALONG, [0, 0.3, 1], [0.75, 1, 1.06])[:, None] * np.interp(
        OVER, [-2.4, -0.3, 0.8], [0.72, 0.86, 1]
    )
    return V, _facing(V, _grid(len(ALONG), 5), np.repeat(N, 5, axis=0)), light.ravel() * rng.uniform(0.86, 1.1)


def _lock(head, G, root, high, length, width, rise, turn, bend, rng):
    """A lock from a root on the head. `high(points)`: metres that the hair lies over the form of the head; `turn`,
    `bend`: radians it leaves the way of the hair by at its root, and more towards its end."""
    p, places, normals = root, [], []
    for step, t in zip(np.diff(ALONG, prepend=0), ALONG):
        q, n, d = head.near(p, head.N, G)
        p, n = head.near(q + _turned(unit(d), unit(n), turn + bend * t) * step * length, head.N)
        places.append(p)
        normals.append(unit(n))
    P, N = np.array(places), np.array(normals)
    rises = RISE * np.r_[1, 1, 1, 1, np.full(2, rng.uniform(0.7, 1.7))]  # some ends stand off, some lie down
    return _strip(P, N, high(P) + rises * rise, WIDE * width, rng)


def cut(head):
    """A short cut: a shell that stands closer at the sides and the nape than on top, and over the top locks that the
    hair of the forehead is brushed up and aside into. [(V, F, tone)]."""
    spec, mm, rng = own(), _mm(), np.random.default_rng(own()["seed"])
    outside = (head.off <= 0.0005) & (head.off > -OUTSIDE)
    _, G = head.field(outside & (head.kind == 0), outside & (head.kind == 2))

    def stands(P):
        """The shell: lower than the hair stands by what the locks rise over it, beneath the skin where that is bare."""
        off, fade, _ = within(P)
        full = _stands(P)
        out = (full - np.minimum(full / 2, spec["locks"]["rise"] * mm)) * smooth(
            (off - 0.9 * fade) / spec["rises"] / mm
        )
        return out - 0.0022 * (1 - smooth((off - 0.5 * fade) / (0.6 * fade)))

    P, F = meshops.compact(head.V, head.F[(head.off[head.F] > -0.001).all(axis=1)])
    _, N, lift = head.under(P)
    out = [(P + N * (lift + stands(P))[:, None], F, np.full(len(P), spec["tone"]))]
    lifts = cKDTree(P)

    def high(Q):
        return np.maximum(stands(Q), 0) + lift[lifts.query(Q)[1]]

    size = spec["locks"]
    up = there([[0, y, 0] for y in size["over"]])[:, 1]
    back = there([[0, 1600, z] for z in size["before"]])[:, 2]
    front = cKDTree(there([row[:3] for row in spec["line"] if row[4] == "front" and row[1] > size["over"][1]]))

    def top(Q):
        """How much the locks show at places: not at the sides and the nape."""
        return smooth((Q[:, 1] - up[0]) / (up[1] - up[0])) * smooth((Q[:, 2] - back[0]) / (back[1] - back[0]))

    Q, _ = meshops.surface_points(head.V, head.F, 0.0025)
    off, fade, _ = within(Q)
    Q = rng.permutation(Q[(off > 0.9 * fade) & (top(Q) > 0.05)])
    roots = Q[:1]
    for q in Q[1:]:
        if np.min(((roots - q) ** 2).sum(axis=1)) > (size["apart"] * mm) ** 2:
            roots = np.r_[roots, q[None]]
    shows, behind = top(roots), front.query(np.c_[-np.abs(roots[:, 0]), roots[:, 1:]])[0] / mm
    lead, aside = 1 - smooth((behind - 6) / 40), smooth((np.abs(roots[:, 0]) / mm - 34) / 30)
    for root, show, first, side in zip(roots, shows, lead, aside):
        length = size["long"] * rng.uniform(0.85, 1.15) * (1 - 0.3 * side) * mm
        width = size["wide"] * rng.uniform(0.75, 1.2) * mm
        turn = np.radians(size["aside"] * (0.35 + 0.65 * first) * (1 - 0.6 * side) + rng.normal(0, size["wild"]))
        rise = min(size["rise"] * mm, _stands(root[None])[0] / 2) * rng.uniform(0.8, 1.1) * (0.25 + 0.75 * show)
        bend = rng.normal(0, np.radians(1.8 * size["wild"]))
        V, F, light = _lock(head, G, root, high, length, width, rise, turn, bend, rng)
        light = 1 + (light - 1) * (0.35 + 0.65 * show)
        out.append((V, F, spec["tone"] * (1 + 0.35 * show) * light))
    return out


def _columns(head, u, G, source, stop, count):
    """Ways of the hair side by side from the hairline and the parting to where `stop(place)` holds, further ones
    between those that part by more than APART: [(points, the values of the field `u` there)], in order."""

    def whole(p):
        back = head.way(-G, p, lambda q: head.near(q, u)[1] < 1e-4)
        way = np.concatenate([back[::-1], head.way(G, p, stop)[1:]])
        level = np.maximum.accumulate([head.near(q, u)[1] for q in way])
        return way, level + 1e-9 * np.arange(len(way))

    ways = _uncrossed([whole(p) for p in _spaced(_level(head, u, source), count, closed=True)])
    for _ in range(3):
        rows = _rows(ways)
        gaps = np.linalg.norm(rows - np.roll(rows, -1, axis=0), axis=2)
        more = []
        for k, way in enumerate(ways):
            more.append(way)
            if gaps[k].max() > APART:
                m = gaps[k].argmax()
                more.append(whole(head.near((rows[k, m] + rows[(k + 1) % len(ways), m]) / 2)[0]))
        ways = _uncrossed(more)
    return ways


def _levels(ways, count):
    """Values of the field that lie about evenly along the ways."""
    share_ = np.linspace(0, 1, count)
    return np.mean([np.interp(share_, _arc(way) / _arc(way)[-1], level) for way, level in ways], axis=0)


def _rows(ways, count=24):
    """The ways where the field has the same values, which is where a line square to them all meets them: (ways, count,
    3), without the beginnings."""
    levels = _levels(ways, count + 1)[1:]
    return np.array([np.column_stack([np.interp(levels, level, x) for x in way.T]) for way, level in ways])


def _folds(rows):
    """How much of the sheet between ways side by side lies folded over, by way and row: m2."""
    right, on = np.roll(rows, -1, axis=0)[:, :-1] - rows[:, :-1], np.diff(rows, axis=1)
    area = np.einsum("krx,krx->kr", np.cross(right, on), unit(rows[:, :-1] - rows.mean(axis=(0, 1))))
    return np.maximum(-area * np.sign(area.sum()), 0)


def _uncrossed(ways):
    """The ways without those that cross others, which only the coarse field at the parting lets happen."""
    rows, keep = _rows(ways), list(range(len(ways)))
    while (folds := _folds(rows[keep]).sum(axis=1)).max() > CROSSED:
        k = int(folds.argmax())
        near = [(k + d) % len(keep) for d in range(-2, 4)]
        rest = {n: _folds(rows[keep[:n] + keep[n + 1 :]]).sum() for n in near}
        keep.pop(min(rest, key=rest.get))
    return [ways[k] for k in keep]


def seam(head):
    """What shows between the two sides of the parting, lighter than the hair beside it, not evenly, and lost in it at
    both ends: (V, F, tone)."""
    spec, rng = own()["parted"], np.random.default_rng(own()["seed"] + 2)
    line = parting()
    P = _spaced(line[share(line) > 1], 40)
    Q, N, lift = head.under(P)
    way = unit(np.cross(N, unit(np.gradient(Q, axis=0))))
    at = np.linspace(0, 1, len(P))
    ends = smooth(at / 0.25) * smooth((1 - at) / 0.4)
    wide, aside, light = (np.interp(at, np.linspace(0, 1, 11), rng.uniform(*span, 11))
                          for span in ((0.6, 1.2), (-0.4, 0.4), (0.7, 1)))  # fmt: skip
    wide = spec["wide"] / 2 * (0.3 + 0.7 * ends) * wide
    middle = Q + N * (lift + 0.0009)[:, None]
    V = np.stack([middle + way * ((aside + side * wide) * _mm())[:, None] for side in (-1, 1)], axis=1).reshape(-1, 3)
    tone = np.repeat(0.3 + (spec["tone"] - 0.3) * ends * light, 2)
    return V, _facing(V, _grid(len(P), 2), np.repeat(N, 2, axis=0)), tone


def tied(head):
    """Hair drawn back from the hairline and a parting to where it is tied. (`cut`'s list, the points of its last row
    round the tie in order, the middle of the tie, the way out of the head there)."""
    spec, mm, rng = own(), _mm(), np.random.default_rng(own()["seed"])
    tie, out = head.near(there([spec["tie"]])[0], head.N)
    out = unit(out)
    ring = spec["ring"] * mm
    away = np.linalg.norm(head.V - tie, axis=1)
    source = (head.off <= 0.0005) & (head.off > -OUTSIDE)
    if parting() is not None:
        source |= cKDTree(parting()).query(head.V)[0] < 0.0026
    u, G = head.field(source, away < 0.6 * ring)
    ways = _columns(head, u, G, 0.003, lambda q: np.linalg.norm(q - tie) < ring, spec["columns"])
    P, gone, levels = [], [], _levels(ways, spec["rows"] - 3)
    for way, level in ways:
        parted = parting() is not None and cKDTree(parting()).query(way[0])[0] < 0.006
        thin = 0.001 if parted else 0.75 * within(way[:1])[1][0]
        t = _arc(way)
        # close together where it comes up
        first = np.array([0, thin, thin + 0.005, thin + 0.012]) * min(1, t[-1] / 0.035)
        rest = np.linspace(first[-1], t[-1], len(levels))
        at = np.r_[first, np.maximum(np.interp(levels, level, t), 0.7 * first[-1] + 0.3 * rest)[1:-1], t[-1]]
        P.append(np.column_stack([np.interp(at, t, x) for x in way.T]))
        gone.append(np.maximum(at - thin, 0) / mm)  # millimetres from where it comes out of the skin
    P, gone = np.array(P).transpose(1, 0, 2), np.array(gone).T
    count, along = len(ways), np.linspace(0, 1, len(P))
    for _ in range(2):
        P[2:-1] = (2 * P[2:-1] + np.roll(P[2:-1], 1, axis=1) + np.roll(P[2:-1], -1, axis=1)) / 4
    for _ in range(40):  # the last folds, at the parting, are drawn out sideways
        r, k = np.nonzero(_folds(P.transpose(1, 0, 2)).T > 0)
        r, k = np.r_[r, r, r + 1, r + 1], np.r_[k, k + 1, k, k + 1] % P.shape[1]
        P[r, k] = (P[r, k - 1] + P[r, (k + 1) % P.shape[1]]) / 2
    Q, N, lift = head.under(P.reshape(-1, 3))
    (major, tall), (minor, fine) = (_ridges(count, widths, rng) for widths in ([10, 11, 13, 15, 18], [3, 4, 4, 6]))
    stands = _stands(Q).reshape(P.shape[:2]) / mm
    ridge = np.minimum(stands / 2, spec["ridges"])
    wide = np.linalg.norm(np.roll(P, -1, axis=1) - np.roll(P, 1, axis=1), axis=2) / 2 / mm  # of a column
    wide = sum(np.roll(wide, k, axis=1) for k in range(-3, 4)) / 7
    over = 0.65 * smooth(wide / 1.6) * (major * (0.75 + 0.25 * tall) - 1)  # none is steeper than strands are
    over = 1 + over + 0.35 * smooth(wide / 1.9) * (minor**0.6 * (0.4 + 0.6 * fine) - 1)
    high = (stands - ridge * (1 - over)) * smooth(gone / spec["rises"]) - 1.4 * (1 - smooth(gone / 4))
    V = Q + N * (lift + high.ravel() * mm)[:, None]
    V, N = V.reshape(P.shape), N.reshape(P.shape)
    tone = 0.5 + 0.22 * (tall - 0.5) + 0.26 * (fine - 0.5) + 0.10 * (major - 0.5) + 0.24 * (minor - 0.6)
    tone = tone * np.interp(gone, [0, 6, 30], [0.75, 0.85, 1]) * np.interp(along, [0, 0.85, 1], [1, 1, 0.7])[:, None]
    F = _facing(V.reshape(-1, 3), _grid(*P.shape[:2], closed=True), N.reshape(-1, 3))
    return [(V.reshape(-1, 3), F, tone.ravel())], V[-1], tie, out


def _ring(middle, way, wide, deep, turn):
    """Points round a tail, by the angles `turn` (a quarter turn: its back): `wide` to the sides, `deep` forwards and
    back, half as measured across, square to its `way` there."""
    across = np.array([1.0, 0, 0])
    back = unit(np.cross(way, across))
    back = back * -np.sign(back[..., 2:])
    return middle + (np.cos(turn) * wide)[..., None] * across + (np.sin(turn) * deep)[..., None] * back


def tail(last, tie, out, behind):
    """The hair from the tie down the back of the neck: [(V, F, tone)] of what runs into the tie, the band, the tail,
    round below the band and flat where it lies on the back, and the locks that its end runs out into. `last`: the last
    row of the sheet round the tie; `behind(x, y)`: how far back the skin lies there."""
    spec, mm, rng = own()["tail"], _mm(), np.random.default_rng(own()["seed"] + 1)
    rows = np.array(spec["rows"], float)  # height, half its width, half its depth, how far off the skin
    y = there(np.column_stack([0 * rows[:, 0], rows[:, 0], 0 * rows[:, 0]]))[:, 1]
    t = np.r_[0, np.cumsum(-np.diff(y))] / (y[0] - y[-1])
    begin = tie + out * spec["out"] * mm
    # its middle lies as near as the skin lets it, but as hair does it spans the hollow of the neck
    down = np.linspace(0, 1, 256)
    on_skin = behind(np.zeros(256), np.interp(down, t, y)) - np.interp(down, t, rows[:, 2] + rows[:, 3]) * mm
    hangs = on_skin
    for width in spec["spans"]:
        hangs = np.minimum(on_skin, gaussian_filter1d(hangs, width * mm * 256 / (y[0] - y[-1]), mode="nearest"))

    def at(s, turn, full=1.0, off=0.0):
        """Points of the tail's surface at shares `s` of its length and the angles `turn`, `full` times as far from its
        middle, `off` metres over it; and how flat it is there."""
        height, wide, deep, clear = (np.interp(s, t, v) for v in (y, *(rows[:, 1:].T * mm)))
        z = np.interp(s, down, hangs)
        early = 1 - smooth(s / 0.10)
        middle = np.column_stack([spec["sway"] * mm * np.sin(1.7 * np.pi * s) * np.sqrt(s), height, z])
        middle[:, 1:] += early[:, None] * (begin - middle)[:, 1:]
        way = unit(np.gradient(middle, axis=0))
        free = np.interp(s, down, on_skin - hangs) / mm  # millimetres that it hangs off the skin
        flat, back = (1 - smooth((deep / mm - 2.2) / 3.5)) * (1 - smooth(free / 3)), np.sin(turn)
        P = _ring(middle, way, wide * (1 + (full - 1) * (1 - flat)) + off, deep * full + off, turn)
        # flat, its inside lies on the skin as that is there, and its back is an arch over it
        lies = behind(P[:, 0], P[:, 1]) - clear - np.maximum(back, 0) ** 0.8 * (2 * deep * full + off)
        P[:, 2] += flat * (lies - P[:, 2])
        return P, way, flat

    n, share_ = spec["round"], np.linspace(0, 1, spec["steps"])
    turn = np.arange(n) * 2 * np.pi / n
    (place, hue), (fine, light) = _ridges(n, [4, 5, 5, 6], rng), _ridges(n, [2, 2, 3], rng)
    full = 1 + spec["grooves"] * (0.7 * place**0.8 + 0.3 * fine - 0.8)
    made = [at(share_, np.full(len(share_), a), f) for a, f in zip(turn, full)]
    start = begin - unit(at(np.array([0.05, 0.1]), np.zeros(2), 0.0)[0].mean(axis=0) - begin) * spec["band"] * mm
    way, size = unit(begin - start), rows[0, 1:3] * mm
    inside = _ring((start + begin) / 2, way, *np.outer(size, full), turn)  # it comes out of the band
    V, flat = np.concatenate([inside[None], np.stack([P for P, *_ in made], axis=1)]), np.r_[0, made[0][2]]
    share_ = np.r_[0, share_]
    tone = 0.36 + 0.26 * place**0.7 + 0.14 * fine + 0.14 * (hue - 0.5) + 0.12 * (light - 0.5) + 0.05 * np.sin(turn)
    tone = tone * np.interp(share_, [0, 0.08, 0.3, 1], [0.6, 0.9, 1, 1.05])[:, None]
    outward = V - V.mean(axis=1, keepdims=True)
    P, first = np.concatenate([V.reshape(-1, 3), V[-1].mean(axis=0, keepdims=True)]), len(share_) * n
    ends = np.column_stack([np.arange(first - n, first), np.roll(np.arange(first - n, first), -1), np.full(n, first)])
    F = _facing(P, _grid(len(share_), n, closed=True), outward.reshape(-1, 3))
    row, column = np.divmod(F, n)
    beneath = (flat[row] > 0.98).all(axis=1) & (np.sin(turn[column]) < 0.05).all(axis=1)  # on the skin: nobody sees it
    ends = _facing(P, ends, np.r_[outward.reshape(-1, 3), [[0, -1, 0]]])
    parts = [(P, np.concatenate([F[~beneath], ends]), np.r_[tone.ravel(), 0.5])]

    for begins, stops, angle, wide in spec["locks"]:  # its end is not one point: locks run out beside each other
        s = np.linspace(begins, stops, 9)
        over = np.interp(np.linspace(0, 1, 9), [0, 0.25, 1], [-0.6, 0.9, 0.5]) * mm
        lines = []
        for side, high in ((-1, -1.2), (-0.35, 0.5), (0.4, 0.3), (1, -1.2)):
            swing = np.radians(angle) + side * wide * np.interp(np.linspace(0, 1, 9), [0, 0.3, 1], [0.6, 1, 0.05])
            lines.append(at(s, swing, 1.0, over + high * mm * np.interp(s, [begins, stops], [1, 0.2]))[0])
        V = np.stack(lines, axis=1)
        N = np.repeat(unit(V.mean(axis=1) - at(s, np.zeros(9), 0.0)[0] + [0, 0, -0.004]), 4, axis=0)
        light = (0.58 + rng.uniform(-0.05, 0.07)) * np.array([0.9, 1.05, 1, 0.9])
        parts.append((V.reshape(-1, 3), _facing(V.reshape(-1, 3), _grid(9, 4), N), np.tile(light, 9)))

    across, up = np.array([1.0, 0, 0]), unit(np.cross(out, [1.0, 0, 0]))
    up = up * np.sign(up[1])
    round_ = np.arctan2((last - tie) @ up, (last - tie) @ across)
    ring = _ring(start, way, *size, round_)
    gather = np.array([last, (last + ring) / 2 + out * 0.0016, ring])
    N = unit(np.concatenate([np.tile(out, (len(last), 1)), gather[1] - tie, ring - start]))
    F = _facing(gather.reshape(-1, 3), _grid(3, len(last), closed=True), N)
    parts.append((gather.reshape(-1, 3), F, np.repeat([0.40, 0.34, 0.24], len(last))))
    turn = np.arange(18) * np.pi / 9
    band = [(0.0, 0.98), (0.12, 1.22), (0.88, 1.22), (1.0, 0.98)]
    V = np.array([_ring(start + (begin - start) * s, way, *(k * size), turn) for s, k in band])
    F = _facing(V.reshape(-1, 3), _grid(4, 18, closed=True), (V - start).reshape(-1, 3))
    return [*parts, (V.reshape(-1, 3), F, np.full(72, 0.03))]


# ------------------------------------------------------------------------------------------------- brows and lashes


def _both(V, F, tone):
    """A form of the right side and its mirror image."""
    return (*meshops.merge([(V, F), meshops.mirror_x(V, F)]), np.tile(tone, 2))


def brows(ground, skin):
    """Single hairs over the soft ground of the brows: slender, up from the nose, down outwards. `ground`, `skin`: (V,
    F) of the brows' own faces and of these with the skin round them."""
    spec, mm, rng = load()["brows"], _mm(), np.random.default_rng(11)
    V, F = meshops.compact(ground[0], ground[1][(ground[0][ground[1]][:, :, 0] < 0).all(axis=1)])
    rim, tree = cKDTree(V[np.unique(meshops.rim(F, len(V)))]), meshops.triangle_tree(*skin)
    spots, _ = meshops.surface_points(V, F, 0.001)
    first, last = np.percentile(-spots[:, 0], (1, 99))
    spots = spots[rim.query(spots)[0] > 0.0012]
    roots = spots[rng.integers(len(spots), size=1)]
    for _ in range(spec["hairs"] - 1):  # as evenly as dice allow
        some = spots[rng.integers(len(spots), size=24)]
        off = np.linalg.norm(some[:, None] - roots[None], axis=2).min(axis=1)
        roots = np.r_[roots, some[off.argmax()][None]]
    points, tone, full = [], [], detail.fades("eyebrows")
    for root in roots:
        at = np.clip((-root[0] - first) / (last - first), 0, 1)
        long, lean = (np.interp(at, np.linspace(0, 1, 4), spec[k]) for k in ("long", "lean"))
        long, lean = long * rng.uniform(0.85, 1.15) * mm, np.radians(lean + rng.normal(0, 6))
        way = np.array([-np.cos(lean), np.sin(lean), 0]) * long
        met = [tree.find_nearest(root + way * (k - 0.4) - [0, 0.1 * long * k * k, 0]) for k in (0, 0.5, 1)]
        Q, N = np.array([np.array(q) for q, *_ in met]), unit(sum(np.array(n) for _, n, *_ in met))
        aside = unit(np.cross(N, Q[2] - Q[0])) * spec["wide"] * mm / 2 * rng.uniform(0.8, 1.2)
        N = N * 0.00042
        points += [
            Q[0] - 0.6 * aside + 0.1 * N,
            Q[0] + 0.6 * aside + 0.1 * N,
            Q[1] - aside + N,
            Q[1] + aside + N,
            Q[2] + 0.8 * N,
        ]
        tone += (rng.uniform(0.55, 1) * full * np.array([1.35, 1.35, 1, 1, 1.55])).tolist()
    V, F = np.array(points), _slender(len(roots))
    return _both(V, _facing(V, F, np.tile([0.0, 0, 1], (len(V), 1))), np.minimum(tone, 1))


def _slender(count):
    """The faces of single hairs of five points each: two at the root, two in the middle, the end."""
    a = np.arange(count)[:, None] * 5
    return np.concatenate([a + t for t in ([0, 1, 3], [0, 3, 2], [2, 3, 4])])


def lashes():
    """The lashes of the upper lids: a line on the lid's edge, soft upwards, and single ones that stand out of it."""
    spec, rng, full = load()["lashes"], np.random.default_rng(2), detail.fades("eyelashes")
    size, margin = detail.scale("eyeball") / 1000, lids.margins()[0]

    def places(t):
        """(points of the lid's margin at shares of its length, the way out over the lid there)."""
        P = margin[np.round(t * (len(margin) - 1)).astype(int)]
        level = np.interp(P[:, 0], margin[[0, -1], 0], margin[[0, -1], 1]) - 0.004
        return P, unit(P - np.column_stack([np.clip(P[:, 0], -0.008, 0.0088), level]))

    t = np.linspace(0.06, 1, 21)
    P, up = places(t)
    thick = np.interp(t, [0.06, 0.3, 0.8, 1], [0.2, 0.8, 1, 0.7])[:, None] * size
    rows = [detail.over_lids(P + up * w * thick, off * size) for w, off in ((2.1, 0.10), (0.8, 0.18), (0.3, 0.22))]
    line, shades = np.concatenate(rows), np.repeat([1, 0.75 * full, 0.45 * full], len(t))

    n = spec["hairs"]
    t = np.clip(np.sort(np.linspace(0.16, 0.99, n) + rng.normal(0, 0.008, n)), 0.1, 0.995)
    P, up = places(t)
    long = np.interp(t, [0.12, 0.4, 0.8, 1], [0.45, 0.85, 1, 0.8]) * rng.uniform(0.85, 1.1, n) * spec["long"] * size
    root = detail.over_lids(P + up * 0.4 * size, 0.1 * size)
    fan = np.column_stack(
        [-0.55 * np.clip(P[:, 0] / 0.013, -1, 1) + rng.normal(0, 0.06, n), np.full(n, 0.1), np.full(n, 0.95)]
    )
    middle = root + unit(fan) * 0.55 * long[:, None]
    end = middle + unit(unit(fan) + [0, 0.75, -0.1]) * 0.5 * long[:, None]
    aside = np.array([spec["wide"] / 2 * size, 0, 0])
    V = np.stack([root - aside, root + aside, middle - 0.75 * aside, middle + 0.75 * aside, end], axis=1).reshape(-1, 3)
    ahead = np.array([0, 0.35, 0.94])
    F = [_facing(v, f, np.tile(ahead, (len(v), 1))) for v, f in ((line, _grid(3, 21)), (V, _slender(n)))]
    V, F = meshops.merge([(line, F[0]), (V, F[1])])
    return _both(V, F, np.r_[shades, np.tile(np.array([0.5, 0.5, 0.9, 0.9, 1.25]) * full, n)])


# ------------------------------------------------------------------------------------------------- the whole


def grown(P, F, sid, W, plain, skeleton):
    """The hair on the finished skin: (vertices, normals, faces, weights, the structure of every vertex, where in the
    shades of its cell it lies). `P`, `F`, `sid`, `W`: the skin's points and faces, the structure of every face, the
    points' weights; `plain`: (V, F) of the head's skin without a face. On another body than the source's all of it is
    carried like the rest, but the tail, which follows the skin of the back itself."""
    ears = detail.on_ear(np.c_[-np.abs(P[:, 0]), P[:, 1:]])
    held = np.isin(sid, ("skin", "skin_head", "scalp")) & ~ears[F].any(axis=1)
    skin, whole = meshops.compact(P, F[held]), meshops.triangle_tree(P, F)
    head = Head(plain, skin)
    if own()["tie"]:
        sheet, last, tie, out = tied(head)
        *hangs, gather, band = tail(last, tie, out, functools.partial(_behind, whole))
        parts = [("hair", *part) for part in (*sheet, gather, band, *hangs, seam(head))]
        hanging = range(3, 3 + len(hangs))
    else:
        parts, hanging = [("hair", *part) for part in cut(head)], ()
    V, G = meshops.merge([part[1:3] for part in parts])
    N, tone = meshops.vertex_normals(V, G), np.concatenate([part[3] for part in parts])
    tree = meshops.triangle_tree(*meshops.merge([(P, F), (V, G)]))
    open_ = shade.among(V + N * CLOSE, N, tree, SHADES, RAYS)
    tone = np.clip(tone * (0.35 + 0.65 * np.minimum(1.25 * open_, 1)), 0, 1)

    used = np.unique(F[held])
    off, k = cKDTree(P[used]).query(V)
    weights = W[used[k]]
    first = np.cumsum([0] + [len(part[1]) for part in parts])
    for i in hanging:
        mine = slice(first[i], first[i + 1])
        share_ = 1 - smooth((off[mine] - HUNG[0]) / (HUNG[1] - HUNG[0]))[:, None]
        weights[mine] = share_ * weights[mine] + (1 - share_) * _down_the_neck(P[used], W[used], V[mine, 1], skeleton)

    brow = sid == "eyebrows"
    fine = [("eyebrows", *brows((P, F[brow]), (P, F[brow | (sid == "skin_head")]))), ("eyelashes", *lashes())]
    for _, v, f, _ in fine:
        n = len(V)
        V, G, N = np.concatenate([V, v]), np.concatenate([G, f + n]), np.concatenate([N, meshops.vertex_normals(v, f)])
        weights = np.concatenate([weights, W[used[cKDTree(P[used]).query(v)[1]]]])
    tone = np.concatenate([tone, *(part[3] for part in fine)])
    of = np.concatenate([np.full(len(part[1]), part[0]) for part in (*parts, *fine)])
    used, G = np.unique(G, return_inverse=True)  # what lies on the skin has no faces, and a packed file no such points
    return V[used], N[used], G.reshape(-1, 3), weights[used], of[used], tone[used]


def _behind(tree, x, y):
    """How far back the skin lies at places seen from behind."""
    met = (tree.ray_cast((a, b, -0.4), (0, 0, 1))[0] for a, b in zip(x, y))
    return np.array([np.nan if q is None else q[2] for q in met])


def _down_the_neck(P, W, y, skeleton):
    """The weights of the skin on the midline of neck and back at heights, both sides alike: what hangs there goes with
    them, whole."""
    line = (np.abs(P[:, 0]) < 0.01) & (P[:, 2] < skeleton.positions[skeleton.index("neck_01"), 2])
    near = np.exp(-(((P[line, 1] - y[:, None]) / 0.012) ** 2))
    out = near @ (W[line] + W[line][:, skeleton.mirror]) / 2
    return out / out.sum(axis=1, keepdims=True)

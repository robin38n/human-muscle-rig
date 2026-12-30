import itertools

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .. import pose, rays, tables
from ..paths import RIG

TABLE = RIG / "smooth.yaml"
FOLLOWED, MARGIN = 0.010, 0.016
FINE, COARSE, WIDE = 0.7, 1.0, 0.025
LEFT, HELD = 0.03, 0.004
AT_MOST = 5


def _across(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _shaded(P, F):
    faces, out = _unit(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])), np.zeros_like(P)
    for k in range(3):
        a, b = (_unit(P[F[:, (k + n) % 3]] - P[F[:, k]]) for n in (1, 2))
        np.add.at(out, F[:, k], faces * np.arccos(np.clip(np.einsum("ij,ij->i", a, b), -1, 1))[:, None])
    return _unit(out)


class Figure:
    def __init__(self, m):
        self.skeleton, self.surface = m.skeleton, pose.Surface(m)
        self.V, cell = self.surface.V, self.surface.cell
        self.cells, sides = np.zeros(int(cell.max()) + 1, bool), np.full(int(cell.max()) + 1, "m")
        self.of_name, shell = {}, self.cells.copy()
        for i in m.instances:
            self.of_name.setdefault(i.structure.id, []).append(i.cell)
            sides[i.cell], shell[i.cell] = i.side, i.structure.layer == "shell"
        F = self.surface.faces
        self.F = np.ascontiguousarray(F[~shell[cell[F[:, 0]]]])
        self.cell = cell[self.F[:, 0]].astype(int)
        self.side = sides[self.cell]

    def limb(self, joint):
        sk = self.skeleton
        return self.surface.bound(tuple(sk.below(sk.index(joint))))[self.F].any(axis=1)

    def part(self, name):
        if name is None:
            return np.ones(len(self.F), bool)
        if name == "without arms":
            return ~(self.limb("upper_arm_r") | self.limb("upper_arm_l"))
        return self.limb({"arm": "upper_arm_r", "leg": "thigh_r"}[name])

    def marked(self, names):
        mask = self.cells.copy()
        mask[[cell for name in names for cell in self.of_name[name]]] = True
        return mask

    def of(self, names):
        return self.marked(names)[self.cell]

    def posed(self, spec):
        return self.surface.posed(pose.matrices(self.skeleton, spec))


class Look:
    def __init__(self, figure, P, place):
        self.figure, self.P, self.radius = figure, P, place["radius"] / 1000
        self.rest = np.array(place["at"][figure.skeleton.body])
        v = np.flatnonzero(figure.marked(place.get("follow", place["of"]))[figure.surface.cell])
        near = np.exp(-((np.linalg.norm(figure.V[v] - self.rest, axis=1) / FOLLOWED) ** 2) / 2) + 1e-9
        self.step = place.get("step", COARSE if self.radius > WIDE else FINE) / 1000
        self.cm2 = self.step**2 * 1e4
        ahead = rays.looking(dict(zip(("azimuth", "elevation"), place["view"])))
        aside = _unit(np.cross(ahead, (0.0, 1.0, 0.0)))
        self.axes = np.stack([aside / self.step, np.cross(ahead, aside) / self.step, ahead])
        half = round((self.radius + MARGIN) / self.step)
        self.size = 2 * half + 1
        self.q = P @ self.axes.T - self.axes @ (near @ P[v] / near.sum()) + [half, half, 0]
        u, w = self.q[:, 0], self.q[:, 1]
        (a, b, c), last = figure.F.T, self.size - 1
        seen = figure.part(place.get("part"))
        for k in (u, w):
            seen &= (np.maximum(np.maximum(k[a], k[b]), k[c]) >= 0) & (np.minimum(np.minimum(k[a], k[b]), k[c]) <= last)
        self.near = np.flatnonzero(seen)
        self.face, self.depth, self.inside = self._first(self.near)
        y, x = np.mgrid[: self.size, : self.size] - half
        self.window = np.hypot(x, y) * self.step < self.radius

    def _first(self, some):
        face, depth, inside = rays.window(self.q, self.figure.F[some], self.size)
        return np.where(face >= 0, np.append(some, -1)[face], -1), depth, inside

    def own(self, of):
        return (self.face >= 0) & self.figure.of(of)[self.face]

    def normals(self, own):
        F = self.figure.F
        N = _shaded(self.P, F[np.isin(self.figure.cell, np.unique(self.figure.cell[self.face[own]]))])
        i, j = np.nonzero(own)
        F = F[self.face[i, j]]
        q = self.q[F][:, :, :2]
        a, b, p = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0], np.stack([i, j], 1) - q[:, 0]
        s, t = _across(p, b) / _across(a, b), _across(a, p) / _across(a, b)
        out = np.zeros((*own.shape, 3))
        out[i, j] = _unit(np.einsum("nk,nkc->nc", np.clip(np.stack([1 - s - t, s, t], 1), 0, 1), N[F]))
        return out

    def blurred(self, a, mm):
        return ndimage.gaussian_filter(a.astype(float), mm / 1000 / self.step, truncate=2.5, mode="constant")

    def area(self, mask):
        return float((mask & self.window).sum() * self.cm2)


def _beside(axis):
    a, b = [slice(None)] * 2, [slice(None)] * 2
    a[axis], b[axis] = slice(1, None), slice(None, -1)
    return tuple(a), tuple(b)


def _jump(look, a, b):
    with np.errstate(invalid="ignore"):
        return look.depth[a] - look.depth[b]


def creased(look, of, broad=4, turn=15):
    own = look.own(of)
    n, out = look.normals(own), np.zeros(own.shape, bool)
    slope = [abs(n @ look.axes[k]) * look.step / np.maximum(abs(n @ look.axes[2]), 0.05) for k in (0, 1)]
    cell = np.where(own, look.figure.cell[look.face], -1)
    for part in np.unique(cell[own]):
        mask = cell == part
        single, lap = mask.copy(), np.zeros(mask.shape, bool)
        for axis in (0, 1):
            a, b = _beside(axis)
            jump, both = abs(_jump(look, a, b)), mask[a] & mask[b]
            for side in (a, b):
                single[side] &= ~(both & (jump > 0.006))
                lap[side] |= both & (jump > 0.003 + 2 * look.step * np.maximum(slope[axis][a], slope[axis][b]))
        out |= ndimage.binary_dilation(lap, iterations=max(1, round(0.0015 / look.step))) & mask
        labels, _ = ndimage.label(single)
        for k, box in enumerate(ndimage.find_objects(labels), 1):
            one = labels[box] == k
            if one.sum() * look.cm2 < 0.2:
                continue
            g = np.where(one[..., None], n[box], 0)
            mean = _unit(np.stack([look.blurred(g[..., c], broad) for c in range(3)], -1))
            inner = ndimage.binary_erosion(np.pad(one, 1), iterations=max(1, round(0.002 / look.step)))[1:-1, 1:-1]
            out[box] |= inner & ((g * mean).sum(-1) < np.cos(np.radians(turn)))
    return look.area(out)


def ragged(look, of, soft=4):
    own = look.own(of)
    return look.area((look.blurred(own, soft) > 0.5) != own)


def opened(look, of, across=0, deep=1.5, bare=()):
    own = look.own(of)
    out = own & look.inside | look.own(bare)
    if across:
        r, pad = across / 1000 / look.step, 60
        wide = ndimage.distance_transform_edt(~np.pad(own, pad)) <= r
        filled = (ndimage.distance_transform_edt(wide) > r)[pad:-pad, pad:-pad] & ~own
        near = look.blurred(np.where(own, look.depth, 0), across) / np.maximum(look.blurred(own, across), 1e-6)
        out |= filled & (look.depth > near + deep / 1000)
    return look.area(out)


def over(look, of, under, within=30):
    _, behind, _ = look._first(look.near[look.figure.of(under)[look.near]])
    return look.area(look.own(of) & (behind < np.where(look.face >= 0, look.depth, 0) + within / 1000))


def proud(look, of, least=1, most=25):
    own, total = look.own(of), 0.0
    for axis in (0, 1):
        for x, y in (_beside(axis), _beside(axis)[::-1]):
            height = _jump(look, y, x)
            ends = own[x] & ~own[y] & look.window[x] & (height > least / 1000) & (height < most / 1000)
            total += height[ends].sum()
    return float(total * look.step * 1e4 * np.pi / 4)


def stretched(look, of, times=2.5):
    own, out = look.own(of), np.zeros(look.face.shape, bool)
    F = look.figure.F[look.face[own]]

    def longest(X):
        return np.stack([np.linalg.norm(X[F[:, a]] - X[F[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))])

    out[own] = (longest(look.P) / np.maximum(longest(look.figure.V), 0.002)).max(axis=0) > times
    return look.area(out)


def _spread(X, F, n):
    shares = np.array([(i / n, j / n, 1 - (i + j) / n) for i in range(n + 1) for j in range(n + 1 - i)]) * 0.94 + 0.02
    return np.einsum("pk,fkd->fpd", shares, X[F])


def _round_about(look, of, reach):
    figure = look.figure
    F = figure.F[figure.of(of) & (figure.side != ("r" if look.rest[0] > LEFT else "l"))]
    return F[np.linalg.norm(figure.V[F].mean(axis=1) - look.rest, axis=1) < reach]


def bent(look, of, over=12):
    V, F = look.figure.V, _round_about(look, of, look.radius * 1.6 + 0.01)
    area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    rest, posed = _spread(V, F, 4), _spread(look.P, F, 4)
    w, rest, posed = np.repeat(area, rest.shape[1]), rest.reshape(-1, 3), posed.reshape(-1, 3)
    mean = w @ rest / w.sum()
    along = np.linalg.eigh(((rest - mean) * w[:, None]).T @ (rest - mean))[1][:, -1]
    s, middle = (rest - mean) @ along, (look.rest - mean) @ along
    first = max(s.min() + 0.004, middle - look.radius)
    count = max(int((min(s.max() - 0.004, middle + look.radius) - first) / 0.001), 1)
    k = np.round((s - first) / 0.001).astype(int) + 12
    ok = (k >= 0) & (k < count + 24)
    sums = [np.bincount(k[ok], each * w[ok], count + 24) for each in (*posed[ok].T, np.ones(ok.sum()))]
    sums = ndimage.gaussian_filter1d(np.stack(sums, 1), 4, axis=0, mode="constant")[12:-12]
    line = sums[:, :3] / np.maximum(sums[:, 3:], 1e-12)
    far = np.append(0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
    line = np.stack([np.interp(np.arange(0, far[-1], 0.001), far, x) for x in line.T], 1)
    way = _unit(line[4:] - line[:-4])
    if len(way) <= over:
        return 180.0
    return float(np.degrees(np.arccos(np.clip((way[:-over] * way[over:]).sum(1), -1, 1))).max())


def loose(look, of, bones, share=95):
    figure, F = look.figure, _round_about(look, of, look.radius * 1.6)
    B = figure.F[figure.of(bones) & (figure.side != "l")]

    def height(X):
        mine, theirs = _spread(X, F, 3).reshape(-1, 3), _spread(X, B, 4)
        n = np.repeat(_unit(np.cross(X[B[:, 1]] - X[B[:, 0]], X[B[:, 2]] - X[B[:, 0]])), theirs.shape[1], 0)
        theirs = theirs.reshape(-1, 3)
        keep = np.linalg.norm(theirs - mine.mean(0), axis=1) < look.radius * 4
        d, i = cKDTree(theirs[keep]).query(mine)
        return np.where(((mine - theirs[keep][i]) * n[keep][i]).sum(1) < 0, -d, d)

    rest = height(figure.V)
    held = abs(rest) < HELD
    return float(np.percentile(abs(height(look.P)[held] - rest[held]), share) * 1000)


KINDS = {"creased": creased, "ragged": ragged, "open": opened, "over": over, "proud": proud, "stretched": stretched,
         "bent": bent, "loose": loose}  # fmt: skip
UNITS = dict.fromkeys(KINDS, "cm2") | {"bent": "degrees", "loose": "mm"}


def load(path=TABLE):
    table = tables.read(path)
    for name, place in table["places"].items():
        if place["pose"] not in table["poses"]:
            raise ValueError(f"{path.name}: {name}: no pose {place['pose']!r}")
        if unknown := set(place["measures"]) - set(KINDS):
            raise ValueError(f"{path.name}: {name}: nothing measures {sorted(unknown)[0]!r}")
    if unknown := set(table["everywhere"]["poses"]) - set(table["poses"]):
        raise ValueError(f"{path.name}: everywhere: no pose {sorted(unknown)[0]!r}")
    return table


def limit_of(limit, body):
    return limit.get(body) if isinstance(limit, dict) else limit


def measured(m, table):
    figure = Figure(m)
    found = {}

    def pose_of(item):
        return item[1]["pose"]

    for name, places in itertools.groupby(sorted(table["places"].items(), key=pose_of), pose_of):
        P = figure.posed(table["poses"][name])
        for place, spec in places:
            look = Look(figure, P, spec)
            for kind, how in spec["measures"].items():
                asked = {"of": spec["of"]} | {key: value for key, value in how.items() if key != "limit"}
                if limit_of(how["limit"], m.skeleton.body) is not None:
                    found[place, kind] = KINDS[kind](look, **asked)
    return found


def told(found, limits, said):
    order = sorted(found, key=lambda what: found[what] / limits[what], reverse=True)
    beyond = [what for what in order if found[what] > limits[what]]
    shown = [f"{said(*what, found[what])} (limit {limits[what]:g})" for what in beyond[:AT_MOST] or order[:1]]
    if not beyond:
        return True, f"{len(found)} measures within their limits, the closest: {shown[0]}"
    more = [f"{len(beyond) - AT_MOST} more"] if len(beyond) > AT_MOST else []
    return False, f"{len(beyond)} of {len(found)} measures beyond their limits: " + "; ".join(shown + more)


def check_places(m, table=None):
    table = table or load()
    places, body = table["places"], m.skeleton.body
    found = measured(m, table)
    limits = {(name, kind): limit_of(places[name]["measures"][kind]["limit"], body) for name, kind in found}

    def said(name, kind, value):
        return f"{name}, {places[name]['where']}: {kind} {value:.2f} {UNITS[kind]}"

    ok, detail = told(found, limits, said)
    poses = {place["pose"] for place in places.values()}
    return ok, f"{len(places)} places in {len(poses)} poses: {detail}"

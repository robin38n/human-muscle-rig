import functools

import numpy as np

from . import bp3d, curves, eyes, lids, meshops, solvers, tables, tree, voxel
from .paths import CATALOG

FIELD = 0.001
EVEN = 0.007
FAR = 0.06
GAP = 0.0002
RIM = 0.00035
ROUNDED = 2.5
LEAST = 0.6
PROUD = 0.004
STRAY = 0.012
HOLE = 0.003
DEEP = 0.006
TRUST = 0.02
PINNED = 50.0


@functools.cache
def load():
    return tables.read(CATALOG / "sheets.yaml")


class Surface:
    def __init__(self, *meshes, on=()):
        self.parts = [*on, *([tree.Surface(*meshops.merge(meshes))] if meshes else [])]

    def cast(self, origins, directions, reach):
        return np.min([part.struck(origins, directions, reach) for part in self.parts], axis=0)

    def nearest(self, points):
        (part,) = self.parts
        place, _, off, _ = part.nearest(points)
        return place, off

    def met(self, origins, directions, reach):
        along, normal = np.full(len(origins), np.inf), np.zeros((len(origins), 3))
        for part in self.parts:
            own, face = part.struck_which(origins, directions, reach)
            nearer = own < along - 1e-12
            normal[nearer] = part.normals(face[nearer])
            along = np.minimum(along, own)
        return along, normal

    def channel(self, points, directions, reach):
        roof, inside, start = np.full(len(points), np.inf), np.zeros(len(points)), np.zeros(len(points))
        open_ = np.arange(len(points))
        while len(open_):
            way = directions[open_]
            met, normal = self.met(points[open_] + (start[open_, None] + 1e-6) * way, way, reach)
            hit = met < reach - start[open_]
            open_, way, met, normal = open_[hit], way[hit], met[hit], normal[hit]
            start[open_] += met + 1e-6
            out = np.einsum("ij,ij->i", normal, way) < 0
            roof[open_[out]] = start[open_[out]]
            inside[open_[~out]] = start[open_[~out]]
            open_ = open_[~out]
            open_ = open_[start[open_] < reach]
        return roof, inside


def _curve(points, n):
    P = np.asarray(points, float)
    if len(P) == 2:
        return P[0] + np.linspace(0, 1, n)[:, None] * (P[1] - P[0])
    t = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(P, axis=0), axis=1)))]
    fine = curves.spline(t, P)(np.linspace(0, t[-1], 400))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, fine[:, k]) for k in range(3)], axis=1)


def net(fibres, across, along, ring=False):
    lines = np.stack([_curve(f, along) for f in fibres])
    if ring:
        lines = np.concatenate([lines, lines[:1]])
    if len(lines) == 2:
        t = np.linspace(0, 1, across)[:, None, None]
        return lines[0] * (1 - t) + lines[1] * t
    t = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(lines, axis=0), axis=2).mean(axis=1)))]
    fine_t = np.linspace(0, t[-1], 400)
    curve = curves.spline(t, lines, periodic=ring)
    fine = curve(fine_t)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=2).mean(axis=1))]
    want = np.interp(np.linspace(0, s[-1], across + 1 if ring else across), s, fine_t)
    out = curve(want)
    return out[:-1] if ring else out


def rounded(P, by):
    across, along = P.shape[:2]
    u = np.abs(np.linspace(-1, 1, across)) ** 1.6
    short = (1 - np.sqrt(np.maximum(1 - u**2, 0)))[:, None] * np.asarray(by, float)
    out = np.empty_like(P)
    for k, line in enumerate(P):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        at = np.linspace(short[k, 0], s[-1] - short[k, 1], along)
        out[k] = np.stack([np.interp(at, s, line[:, a]) for a in range(3)], axis=1)
    return out


def thickness(spec, across, along, ring=False):
    s, t = np.linspace(0, 1, along), np.linspace(0, 1, across, endpoint=not ring)
    given = [np.atleast_1d(row) for row in spec["thickness"]] if np.ndim(spec["thickness"][0]) else [spec["thickness"]]
    rows = np.stack([np.interp(s, np.linspace(0, 1, len(row)), row) for row in given]) / 1000
    if ring and len(rows) > 1:
        rows = np.concatenate([rows, rows[:1]])
    at = np.linspace(0, 1, len(rows)) if len(rows) > 1 else np.zeros(1)
    out = np.stack([np.interp(t, at, rows[:, k]) for k in range(along)], axis=1)
    border = s[None, :] if ring else t[:, None]
    return np.maximum(out * np.clip(1 - np.abs(2 * border - 1) ** spec.get("edge", 3.0), 0, 1) ** 0.7, RIM)


def _bending(across, along, ring, crosswise):
    at = np.arange(across * along).reshape(across, along)
    side = (np.roll(at, 1, 0), at, np.roll(at, -1, 0)) if ring else (at[:-2], at[1:-1], at[2:])
    cells, weights = [], []
    for (a, b, c), w in (((at[:, :-2], at[:, 1:-1], at[:, 2:]), 1.0), (side, crosswise)):
        cells.append(np.stack([a.ravel(), b.ravel(), c.ravel()], axis=1))
        weights.append(np.tile([w, -2 * w, w], (a.size, 1)))
    return np.concatenate(cells), np.concatenate(weights)


def settle(target, trust, low, high, ring=False, stiffness=1.0, crosswise=0.5, rounds=12):
    cells, weights = _bending(*target.shape, ring, crosswise)
    own = np.arange(target.size)
    rows = np.concatenate([np.repeat(cells, 3, axis=1).ravel(), own])
    columns = np.concatenate([np.tile(cells, 3).ravel(), own])
    stiff = stiffness * (weights[:, :, None] * weights[:, None, :]).ravel()
    lo, hi = low.ravel(), np.maximum(high, low).ravel()
    x, held, at = target.ravel(), np.zeros(target.size, bool), np.zeros(target.size)
    for _ in range(rounds):
        values = np.concatenate([stiff, trust.ravel() + 1e4 * held])
        x = solvers.sparse_solved(rows, columns, values, trust.ravel() * target.ravel() + 1e4 * held * at)
        below, above = x < lo - 1e-6, x > hi + 1e-6
        if not (below | above).any():
            break
        at = np.where(below, lo, np.where(above, hi, at))
        held |= below | above
    return np.clip(x, lo, hi).reshape(target.shape)


def shell(inner, outer, ring=False):
    across, along = inner.shape[:2]
    at = np.arange(across * along).reshape(across, along)
    at = np.concatenate([at, at[:1]]) if ring else at
    p, q, r, t = at[:-1, :-1].ravel(), at[1:, :-1].ravel(), at[1:, 1:].ravel(), at[:-1, 1:].ravel()
    P = outer.reshape(-1, 3)
    first = (np.linalg.norm(P[p] - P[r], axis=1) <= np.linalg.norm(P[q] - P[t], axis=1))[:, None]
    F = np.concatenate([np.where(first, np.stack([p, q, r], 1), np.stack([p, q, t], 1)),
                        np.where(first, np.stack([p, r, t], 1), np.stack([q, r, t], 1))])  # fmt: skip
    normal = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    out = (outer - inner).reshape(-1, 3)
    if np.einsum("ij,ij->", normal, out[F].sum(axis=1)) < 0:
        F = F[:, ::-1]
    return np.concatenate([P, inner.reshape(-1, 3)]), meshops.shell_faces(F)[1]


def _part_meshes(structures, ids, under):
    by_id, out = {s.id: s for s in structures}, []
    for sid in ids:
        s = by_id[sid]
        meshes = [bp3d.load(p.element, p.name) for p in s.parts] or [eyes.meshes()[sid]]
        if s.under_skin_mm:
            meshes = [(under(V, s.under_skin_mm / 1000), F) for V, F in meshes]
        for mesh in meshes:
            out.append((sid, mesh if s.paired else meshops.symmetrize_x(*mesh)))
            if s.paired:
                out.append((sid, meshops.mirror_x(*mesh)))
    return out


def _skin_in(box, open_, face):
    lo, hi = np.array(box, float) / 1000
    whole = hi[0] >= 0
    g = voxel.Grid.around(lo, hi, FIELD, pad=0)
    g = voxel.Grid(g.lo, (-g.lo[0], *g.shape[1:]), FIELD) if whole else g
    V, F = bp3d.load("FJ2810", "skin")
    lips = []
    if face:
        V, F = lids.Lids(V, F).skin()
        lips = [bp3d.load("FJ2814", "subdivision of mouth")]
    wall = voxel.surface(V, F, g)
    if whole:
        wall = np.concatenate([wall, wall[::-1]])
        g = voxel.Grid(g.lo, wall.shape, FIELD)
    wall = ~voxel.grown(~voxel.grown(np.pad(wall, 6), 3), 3)[6:-6, 6:-6, 6:-6]
    faces = []
    for name in open_:
        side = [slice(None)] * 3
        side["xyz".index(name[0])] = 0 if name[1] == "-" else -1
        faces.append(tuple(side))
        wall[faces[-1]] = True
    filled = voxel.filled(wall, levels=False)
    for side in faces:
        filled[side] = filled[tuple(i if isinstance(i, slice) else (1 if i == 0 else -2) for i in side)]
    if filled.sum() < 2 * wall.sum():
        raise RuntimeError("The skin of a region of sheets.yaml does not close")
    depth = voxel.distance(~filled) - voxel.distance(filled)
    slope = np.gradient(voxel.smoothed(depth.astype(np.float32), EVEN / FIELD, "nearest"))
    wide = voxel.sdf(np.pad(filled, 3, mode="edge"), FIELD, smooth=0.7)
    closed = voxel.mesh(wide, voxel.Grid(tuple(v - 3 for v in g.lo), wide.shape, FIELD))
    return Surface((V, F), *lips), Surface(closed), [-s for s in slope], g


class Region:
    def __init__(self, structures, spec, skin_in=_skin_in):
        box, open_ = tuple(map(tuple, spec["box"])), tuple(spec["open"])
        self.exact, self.skin, self.slope, self.grid = skin_in(box, open_, spec.get("face", False))
        self.deep = _part_meshes(structures, spec["deep"], self.under)
        self.deeper = functools.cache(self._deeper)
        self.bones = self.deeper(frozenset())
        self.up = 1.0 if spec.get("from_below") else -1.0
        self.sheets = []

    def _deeper(self, beside):
        return Surface(*(mesh for sid, mesh in self.deep if sid not in beside))

    def outward(self, points):
        at = self.grid.index(points).T
        d = np.stack([voxel.interpolated(s, at) for s in self.slope], axis=1)
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)

    def over(self, points, D):
        closed, exact = (FAR - s.cast(points + FAR * D, -D, 2 * FAR) for s in (self.skin, self.exact))
        return np.where(closed - exact < HOLE, exact, closed - FIELD / 2)

    def under(self, V, least):
        side = np.where(V[:, :1] > 0, -1.0, 1.0) * [1.0, 0.0, 0.0] + [0.0, 1.0, 1.0]
        P = V * side
        D = self.outward(P)
        depth = self.over(P, D)
        first = min(depth.min(), least)
        wanted = least + (depth - first) / (DEEP - first) * (DEEP - least)
        return V - (D * np.where(depth < DEEP, wanted - depth, 0)[:, None]) * side

    def find(self, point):
        surface = self.skin if point[3:] == ["skin"] else self.bones
        p = [None if v is None else v / 1000 for v in point[:3]]
        if None not in p:
            return np.array(p)
        axis = p.index(None)
        start, way = np.array([0.0 if v is None else v for v in p]), np.zeros(3)
        way[axis] = (1.0, self.up, -1.0)[axis]
        start[axis] = -2.0 * way[axis]
        met = surface.cast(start[None], way[None], np.inf)[0]
        if np.isfinite(met):
            return start + met * way
        along = np.linspace(self.grid.origin[axis], self.grid.origin[axis] + self.grid.shape[axis] * FIELD, 80)
        place, off = surface.nearest(start + (along - start[axis])[:, None] * np.abs(way))
        return place[np.argmin(off)]

    def lay(self, name, spec):
        ring, (across, along) = spec.get("ring", False), spec["net"]
        P = net([[self.find(p) for p in fibre] for fibre in spec["fibres"]], across, along, ring)
        if not ring:
            P = rounded(P, np.array(spec.get("rounded", (ROUNDED, ROUNDED))) / 1000)
        points, shape = P.reshape(-1, 3), (across, along)
        D = self.outward(points)
        if "way" in spec:
            D = np.tile(np.array(spec["way"], float) / np.linalg.norm(spec["way"]), (len(points), 1))
        beside = spec.get("beside", ())
        laid = [mesh for other, mesh in self.sheets if other not in beside]
        under = Surface(*laid, *(meshops.mirror_x(*mesh) for mesh in laid if mesh[0][:, 0].max() > -0.004),
                        on=self.deeper(frozenset(beside)).parts)  # fmt: skip
        skin = self.over(points, D)
        if not np.isfinite(skin).all():
            raise ValueError(f"{name}: a fibre of catalog/sheets.yaml has no skin over it")
        top = skin + PROUD
        floor = top - under.cast(points + top[:, None] * D, -D, 2 * FAR)
        if spec.get("under_bone"):
            roof, inside = under.channel(points, D, FAR)
            covered = roof < skin
            below = np.where(inside > 0, inside, -under.cast(points, -D, FAR))
            floor, skin = np.where(covered, below, floor), np.where(covered, roof, skin)
        stray = (floor < -STRAY).reshape(shape)
        low = np.where(np.isfinite(floor), floor, -FAR).reshape(shape) + GAP
        over = np.interp(np.linspace(0, 1, along), np.linspace(0, 1, len(spec["cover"])), spec["cover"]) / 1000
        full = thickness(spec, across, along, ring)
        if "way" in spec:
            square = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
            slant = np.abs(square @ D[0]) / np.maximum(np.linalg.norm(square, axis=2), 1e-12)
            full = full / np.maximum(slant, 0.5)
        th = np.clip(skin.reshape(shape) - over - low, np.maximum(spec.get("least", LEAST) * full, RIM), full)
        high = skin.reshape(shape) - over - th
        at, share = np.linspace(0, 1, len(spec["depth"])), np.array([np.nan if v is None else v for v in spec["depth"]])
        given = np.isnan(share)
        s = np.linspace(0, 1, along)
        free = np.interp(s, at, given) > 0.5
        share = np.interp(s, at[~given], share[~given]) if not given.all() else 0 * s
        resting = (1 - share) * low + share * np.maximum(high, low)
        target = np.where(free | (stray & (share < 0.5)), -th / 2, resting)
        trust = np.full(shape, spec.get("trust", TRUST))
        for end in (0, -1):
            if spec.get("pinned", (False, False))[end]:
                target[:, end], trust[:, end] = -th[:, end] / 2, PINNED
                low[:, end] = np.minimum(low[:, end], target[:, end])
        h = settle(target, trust, low, high, ring, spec.get("stiffness", 1.0), spec.get("crosswise", 0.5))
        inner, outer = ((points + (h + t).reshape(-1)[:, None] * D).reshape(*shape, 3) for t in (0 * th, th))
        V, F = shell(inner, outer, ring)
        if spec.get("midline"):
            V[np.abs(V[:, 0]) < 1e-6, 0] = 0.0
            V, F = meshops.symmetrize_x(V, F)
        else:
            V[:, 0] = np.minimum(V[:, 0], -0.0003)
        self.sheets.append((name, (V, F)))
        lengths, widths = (np.linalg.norm(np.diff(P, axis=a), axis=2).sum(axis=a) * 1000 for a in (1, 0))
        return (V, F), {"length": float(lengths.mean()), "width": [float(widths[k]) for k in (0, along // 2, -1)],
                        "thickness": float(th.max() * 1000)}  # fmt: skip


_shared_skin = functools.cache(_skin_in)


@functools.cache
def region(name):
    from . import catalog

    return Region(catalog.load(), load()["regions"][name], _shared_skin)


def lay(structures, log=print):
    spec, wanted = load(), [s.id for s in structures if s.generate == "sheet"]
    if named := {s["structure"] for s in spec["sheets"]} ^ set(wanted):
        raise ValueError(f"catalog/sheets.yaml and the structures with `generate: sheet` differ: {sorted(named)}")
    out = {sid: [] for sid in wanted}
    for sheet in spec["sheets"]:
        name = sheet.get("part", sheet["structure"])
        mesh, size = region(sheet["region"]).lay(name, sheet)
        out[sheet["structure"]].append(mesh)
        wide = "/".join(f"{w:.0f}" for w in size["width"])
        log(f"sheet {name:36s} {size['length']:5.1f} mm long, {wide:>11s} wide, {size['thickness']:.1f} thick, "
            f"{abs(meshops.volume(*mesh)) * 1e6:6.2f} cm3, {len(mesh[1])} tris")  # fmt: skip
    return {sid: meshops.merge(meshes) for sid, meshes in out.items()}

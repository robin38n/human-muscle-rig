"""Muscles that BodyParts3D 4.0 lacks and the 1.25 mm lattice is too coarse for, laid as sheets of fibres between its
bones and its skin: the muscles of the face, the chewing muscles, the galea, sheets of the foot (catalog/sheets.yaml).

A sheet is given by some of its fibres, each by a few points from the origin to the insertion, read on the source's
bones and skin at the distances anatomical studies give. The sheets of a region are laid one after the other from the
deepest to the most superficial. Each keeps clear of the bones and of the sheets laid before it and leaves room for the
fat and the skin over it; between those bounds it bends as little as its points allow, so that it arises on the bone,
crosses the hollows of the face and ends under the skin. They are made on the male body; the female one carries them
(shape.py) like every other mesh.
"""

import functools

import numpy as np
from scipy import ndimage, sparse
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import spsolve

from . import bp3d, eyes, lids, meshops, tables, voxel
from .paths import CATALOG

FIELD = 0.001  # spacing of the lattice on which a region's skin is closed and the way out of the body worked out
EVEN = 0.007  # metres over which that way is evened out
FAR = 0.06  # how far to either side of its fibres a sheet looks for skin and bone
GAP = 0.0002  # between a sheet and what lies under it
RIM = 0.00035  # thickness of a sheet along its borders
ROUNDED = 2.5  # mm by which the outermost fibres end short of the middle ones: the corners of a sheet rounded
LEAST = 0.6  # share of its thickness a sheet keeps where bone and skin leave too little room
PROUD = 0.004  # how far over the skin what lies under a sheet is looked for
STRAY = 0.012  # what lies further than this under a sheet's fibres is not what it rests on
HOLE = 0.003  # where the source's skin lies this much deeper than the closed one, it has a hole: nostrils
DEEP = 0.006  # what lies further than this under the skin stays where it is when a structure is drawn in under it
TRUST = 0.02  # how strongly a sheet holds to its depth against bending
PINNED = 50.0  # and at an end that lies where its points say


@functools.cache
def load():
    return tables.read(CATALOG / "sheets.yaml")


class Surface:
    """Rays against several meshes together."""

    def __init__(self, *meshes):
        self.tree = meshops.triangle_tree(*meshops.merge(meshes))

    def cast(self, origins, directions, reach):
        """Distance along each ray to the first triangle, infinite where none lies within reach."""
        out = np.full(len(origins), np.inf)
        for i, (o, d) in enumerate(zip(origins, directions)):
            hit = self.tree.ray_cast(o, d, reach)[3]
            if hit is not None:
                out[i] = hit
        return out

    def channel(self, points, directions, reach):
        """Along rays: (distance to the first triangle met from outside, how much of the way before it lies inside a
        mesh). A point inside a bone first comes out of it."""
        roof, inside = np.full(len(points), np.inf), np.zeros(len(points))
        for i, (o, d) in enumerate(zip(points, directions)):
            start = 0.0
            while start < reach:
                _, normal, _, t = self.tree.ray_cast(o + (start + 1e-6) * d, d, reach - start)
                if t is None:
                    break
                start += t + 1e-6
                if normal.dot(d.tolist()) < 0:
                    roof[i] = start
                    break
                inside[i] = start
        return roof, inside


# ------------------------------------------------------------------------------------------------- a net of fibres


def _curve(points, n, closed=False):
    """n points evenly spaced along a smooth curve through the control points."""
    P = np.asarray(points, float)
    if len(P) == 2:
        return P[0] + np.linspace(0, 1, n)[:, None] * (P[1] - P[0])
    t = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(P, axis=0), axis=1)))]  # centripetal: it makes no loops
    fine = CubicSpline(t, P, bc_type="periodic" if closed else "natural")(np.linspace(0, t[-1], 400))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, fine[:, k]) for k in range(3)], axis=1)


def net(fibres, across, along, ring=False):
    """(across, along, 3) points of a sheet through its fibres; a `ring` closes from the last fibre to the first."""
    lines = np.stack([_curve(f, along) for f in fibres])
    if ring:
        lines = np.concatenate([lines, lines[:1]])
    if len(lines) == 2:
        t = np.linspace(0, 1, across)[:, None, None]
        return lines[0] * (1 - t) + lines[1] * t
    t = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(lines, axis=0), axis=2).mean(axis=1)))]
    fine_t = np.linspace(0, t[-1], 400)
    fine = CubicSpline(t, lines, bc_type="periodic" if ring else "natural")(fine_t)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=2).mean(axis=1))]
    want = np.interp(np.linspace(0, s[-1], across + 1 if ring else across), s, fine_t)
    out = CubicSpline(t, lines, bc_type="periodic" if ring else "natural")(want)
    return out[:-1] if ring else out


def rounded(P, by):
    """A net with the ends of its outer fibres drawn back, by (origin, insertion) metres at the borders."""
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
    """(across, along) thickness in metres: `thickness` along the fibres (one row, or one for each fibre), rounded off
    towards the borders."""
    s, t = np.linspace(0, 1, along), np.linspace(0, 1, across, endpoint=not ring)
    given = [np.atleast_1d(row) for row in spec["thickness"]] if np.ndim(spec["thickness"][0]) else [spec["thickness"]]
    rows = np.stack([np.interp(s, np.linspace(0, 1, len(row)), row) for row in given]) / 1000
    if ring and len(rows) > 1:
        rows = np.concatenate([rows, rows[:1]])
    at = np.linspace(0, 1, len(rows)) if len(rows) > 1 else np.zeros(1)
    out = np.stack([np.interp(t, at, rows[:, k]) for k in range(along)], axis=1)
    border = s[None, :] if ring else t[:, None]
    return np.maximum(out * np.clip(1 - np.abs(2 * border - 1) ** spec.get("edge", 3.0), 0, 1) ** 0.7, RIM)


# ------------------------------------------------------------------------------------------------- its depth


def _bending(across, along, ring, crosswise):
    """Second differences of a height over a net, along the fibres and, weighted `crosswise`, across them."""
    at = np.arange(across * along).reshape(across, along)
    side = (np.roll(at, 1, 0), at, np.roll(at, -1, 0)) if ring else (at[:-2], at[1:-1], at[2:])
    rows, cols, values, n = [], [], [], 0
    for (a, b, c), w in (((at[:, :-2], at[:, 1:-1], at[:, 2:]), 1.0), (side, crosswise)):
        k = np.arange(a.size) + n
        rows += [k, k, k]
        cols += [a.ravel(), b.ravel(), c.ravel()]
        values += [np.full(a.size, w), np.full(a.size, -2 * w), np.full(a.size, w)]
        n += a.size
    entries = np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))
    return sparse.csr_matrix(entries, shape=(n, across * along))


def settle(target, trust, low, high, ring=False, stiffness=1.0, crosswise=0.5, rounds=12):
    """The heights that bend least while they stay near `target`, as far as `trust` says, and between `low` and
    `high`; where the two leave no room `low` holds."""
    bend = _bending(*target.shape, ring, crosswise)
    stiff = stiffness * (bend.T @ bend)
    lo, hi = low.ravel(), np.maximum(high, low).ravel()
    x, held, at = target.ravel(), np.zeros(target.size, bool), np.zeros(target.size)
    for _ in range(rounds):
        x = spsolve((stiff + sparse.diags(trust.ravel() + 1e4 * held)).tocsc(),
                    trust.ravel() * target.ravel() + 1e4 * held * at)  # fmt: skip
        below, above = x < lo - 1e-6, x > hi + 1e-6
        if not (below | above).any():
            break
        at = np.where(below, lo, np.where(above, hi, at))
        held |= below | above
    return np.clip(x, lo, hi).reshape(target.shape)


def shell(inner, outer, ring=False):
    """Closed mesh of a sheet from its two faces, (across, along, 3) each, every quad split by its shorter diagonal."""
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


# ------------------------------------------------------------------------------------------------- laying them


def _part_meshes(structures, ids, under):
    """[(structure id, mesh)] of what the source has of these structures, and of the eyes, on both sides of the body;
    `under(points, metres)` draws in what reaches the skin (Structure.under_skin_mm)."""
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
    """The source's skin in a box (the lowest and highest corner in millimetres, right of the midline or up to it): (it
    as it is, closed, the way out of the body on a lattice, that lattice). `open_`: the sides on which the box cuts the
    body; `face`: with what the source's skin lacks of one."""
    lo, hi = np.array(box, float) / 1000
    whole = hi[0] >= 0  # up to the midline, where the mirror image goes on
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
    wall = ndimage.binary_closing(np.pad(wall, 6), iterations=3)[6:-6, 6:-6, 6:-6]
    faces = []
    for name in open_:
        side = [slice(None)] * 3
        side["xyz".index(name[0])] = 0 if name[1] == "-" else -1
        faces.append(tuple(side))
        wall[faces[-1]] = True
    filled = ndimage.binary_fill_holes(wall)
    for side in faces:
        filled[side] = filled[tuple(i if isinstance(i, slice) else (1 if i == 0 else -2) for i in side)]
    if filled.sum() < 3 * wall.sum():
        raise RuntimeError("The skin of a region of sheets.yaml does not close")
    depth = voxel.distance(~filled) - voxel.distance(filled)
    slope = np.gradient(voxel.smoothed(depth.astype(np.float32), EVEN / FIELD, "nearest"))
    wide = voxel.sdf(np.pad(filled, 3, mode="edge"), FIELD, smooth=0.7)
    closed = voxel.mesh(wide, voxel.Grid(tuple(v - 3 for v in g.lo), wide.shape, FIELD))
    return Surface((V, F), *lips), Surface(closed), [-s for s in slope], g


class Region:
    """A part of the right side of the source's body: its skin, closed, the way out of it, and what lies in it."""

    def __init__(self, structures, spec, skin_in=_skin_in):
        box, open_ = tuple(map(tuple, spec["box"])), tuple(spec["open"])
        self.exact, self.skin, self.slope, self.grid = skin_in(box, open_, spec.get("face", False))
        self.deep = _part_meshes(structures, spec["deep"], self.under)
        self.bones = Surface(*(mesh for sid, mesh in self.deep))
        self.up = 1.0 if spec.get("from_below") else -1.0
        self.sheets = []  # [(name, mesh)] laid so far

    def outward(self, points):
        """Unit vectors out of the body at points."""
        at = self.grid.index(points).T
        d = np.stack([ndimage.map_coordinates(s, at, order=1, mode="nearest") for s in self.slope], axis=1)
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)

    def over(self, points, D):
        """How far along the ways out `D` the skin lies over points: the source's own, and over its holes the closed
        one."""
        closed, exact = (FAR - s.cast(points + FAR * D, -D, 2 * FAR) for s in (self.skin, self.exact))
        return np.where(closed - exact < HOLE, exact, closed - FIELD / 2)

    def under(self, V, least):
        """Points of a structure drawn in along the way out of the body, those next to the skin most, until the
        outermost lies `least` metres under it."""
        side = np.where(V[:, :1] > 0, -1.0, 1.0) * [1.0, 0.0, 0.0] + [0.0, 1.0, 1.0]
        P = V * side
        D = self.outward(P)
        depth = self.over(P, D)
        first = min(depth.min(), least)
        wanted = least + (depth - first) / (DEEP - first) * (DEEP - least)
        return V - (D * np.where(depth < DEEP, wanted - depth, 0)[:, None]) * side

    def find(self, point):
        """A point of sheets.yaml in metres. A null coordinate is where the line along that axis first meets the bones,
        or with `skin` after the three the skin; past their edge it is the nearest point of them."""
        surface = self.skin if point[3:] == ["skin"] else self.bones
        p = [None if v is None else v / 1000 for v in point[:3]]
        if None not in p:
            return np.array(p)
        axis = p.index(None)
        start, way = np.array([0.0 if v is None else v for v in p]), np.zeros(3)
        way[axis] = (1.0, self.up, -1.0)[axis]  # from the right, from above or below, from the front
        start[axis] = -2.0 * way[axis]
        hit = surface.tree.ray_cast(start, way)[0]
        if hit is not None:
            return np.array(hit)
        along = np.linspace(self.grid.origin[axis], self.grid.origin[axis] + self.grid.shape[axis] * FIELD, 80)
        near = [surface.tree.find_nearest(start + (v - start[axis]) * np.abs(way)) for v in along]
        return np.array(min(near, key=lambda n: n[3])[0])

    def lay(self, name, spec):
        """One sheet: its closed mesh (V, F), of the right side or, on the midline, whole; and its measures."""
        ring, (across, along) = spec.get("ring", False), spec["net"]
        P = net([[self.find(p) for p in fibre] for fibre in spec["fibres"]], across, along, ring)
        if not ring:
            P = rounded(P, np.array(spec.get("rounded", (ROUNDED, ROUNDED))) / 1000)
        points, shape = P.reshape(-1, 3), (across, along)
        D = self.outward(points)
        if "way" in spec:  # deep between bones the depth under the skin does not say where a sheet faces
            D = np.tile(np.array(spec["way"], float) / np.linalg.norm(spec["way"]), (len(points), 1))
        beside = spec.get("beside", ())  # sheets it runs through or next to, not over
        laid = [mesh for other, mesh in self.sheets if other not in beside]
        under = Surface(*(mesh for sid, mesh in self.deep if sid not in beside), *laid,
                        *(meshops.mirror_x(*mesh) for mesh in laid if mesh[0][:, 0].max() > -0.004))  # fmt: skip
        skin = self.over(points, D)  # heights along the way out, from the net on
        if not np.isfinite(skin).all():
            raise ValueError(f"{name}: a fibre of catalog/sheets.yaml has no skin over it")
        top = skin + PROUD  # a sheet laid before may stand out of the skin where there is little room
        floor = top - under.cast(points + top[:, None] * D, -D, 2 * FAR)
        if spec.get("under_bone"):  # where a bone lies over it (the arch over temporalis): the channel beneath
            roof, inside = under.channel(points, D, FAR)
            covered = roof < skin
            below = np.where(inside > 0, inside, -under.cast(points, -D, FAR))
            floor, skin = np.where(covered, below, floor), np.where(covered, roof, skin)
        stray = (floor < -STRAY).reshape(shape)
        low = np.where(np.isfinite(floor), floor, -FAR).reshape(shape) + GAP
        over = np.interp(np.linspace(0, 1, along), np.linspace(0, 1, len(spec["cover"])), spec["cover"]) / 1000
        full = thickness(spec, across, along, ring)
        if "way" in spec:  # as thick as that square to itself, however it lies to its way
            square = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
            slant = np.abs(square @ D[0]) / np.maximum(np.linalg.norm(square, axis=2), 1e-12)
            full = full / np.maximum(slant, 0.5)
        th = np.clip(skin.reshape(shape) - over - low, np.maximum(spec.get("least", LEAST) * full, RIM), full)
        high = skin.reshape(shape) - over - th
        at, share = np.linspace(0, 1, len(spec["depth"])), np.array([np.nan if v is None else v for v in spec["depth"]])
        given = np.isnan(share)  # where the fibres' own points say how deep it lies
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
            V, F = meshops.symmetrize_x(V, F)
        else:
            V[:, 0] = np.minimum(V[:, 0], -0.0003)  # the two sides do not meet
        self.sheets.append((name, (V, F)))
        lengths, widths = (np.linalg.norm(np.diff(P, axis=a), axis=2).sum(axis=a) * 1000 for a in (1, 0))
        return (V, F), {"length": float(lengths.mean()), "width": [float(widths[k]) for k in (0, along // 2, -1)],
                        "thickness": float(th.max() * 1000)}  # fmt: skip


_shared_skin = functools.cache(_skin_in)  # two regions of the foot look at the same box


@functools.cache
def region(name):
    from . import catalog

    return Region(catalog.load(), load()["regions"][name], _shared_skin)


def lay(structures, log=print):
    """{structure id: (V, F)} of the structures with `generate: sheet`, on the male body's right side or whole on the
    midline: every sheet of catalog/sheets.yaml, those of one structure together."""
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

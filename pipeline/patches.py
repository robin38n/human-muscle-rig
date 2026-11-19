"""Show-through patches (DESIGN §13.5): where a deep structure lies under the surface of another, the covering
faces take a cell of their own, so that the deep structure's highlight or role can show there.

The patch list is `catalog/patches.yaml`. A covering face shows an entry when a ray along its smoothed inward
normal reaches one of the entry's deep structures within its depth, before any bone, sampled on the geometry
stage's lattice. The cut runs along mesh edges: no new triangles, only the vertices on a patch border are copied.
"""

from dataclasses import dataclass, field, fields

import numpy as np
import yaml
from scipy import ndimage

from . import catalog, geometry, meshops, model, voxel
from .paths import CATALOG

VARIANTS = ("full", "lite")
START = 0.002  # first sample below the face
STEP = 0.001  # ray samples every millimetre
NORMAL_ROUNDS = 4  # averaging the projection direction over mesh neighbours: about 1-2 cm
TIDY_ROUNDS = 2  # majority filter over edge neighbours: drops specks, fills pinholes
OUTSIDE = 0.002  # full model: faces this close to the outside of the body's solid count
CAVITY = 0.025  # full model: skin interior this deep with no skin in sight is a body cavity (solid)
MIN_FACES = 20  # an unlisted pair is named from this many faces on one side


@dataclass(frozen=True)
class Covering:
    structure: str
    cell: int  # right side; the left side takes cell + 1
    variants: tuple[str, ...]  # the entry's unless the covering names its own


@dataclass(frozen=True)
class Entry:
    deep: tuple[str, ...]
    depth_mm: float
    variants: tuple[str, ...]
    covering: tuple[Covering, ...]


def load(path=CATALOG / "patches.yaml", structures=None):
    """The ordered patch list, checked against the structure catalog."""
    by_id = {s.id: s for s in structures or catalog.load()}
    used = {cell: instance for s in by_id.values() for instance, cell, _ in s.instances}
    entries, seen = [], {}
    for raw in yaml.safe_load(open(path, encoding="utf-8"))["patches"]:
        raw, covering = dict(raw), []
        try:
            variants = tuple(raw.pop("variants"))
            for c in raw.pop("covering"):
                c = dict(c)
                covering.append(Covering(c.pop("structure"), int(c.pop("cell")), tuple(c.pop("variants", variants))))
                if c:
                    raise ValueError(f"unknown keys {sorted(c)}")
            entry = Entry(tuple(raw.pop("deep")), float(raw.pop("depth_mm")), variants, tuple(covering))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"patch entry {raw}: {error}") from error
        name = "+".join(entry.deep)
        if raw:
            raise ValueError(f"patch {name}: unknown keys {sorted(raw)}")
        if not entry.deep or not entry.covering or entry.depth_mm <= 0:
            raise ValueError(f"patch {name}: needs deep structures, coverings and a depth")
        if not entry.variants or set(entry.variants) - set(VARIANTS):
            raise ValueError(f"patch {name}: variants must be among {VARIANTS}")
        if any(not c.variants or set(c.variants) - set(entry.variants) for c in entry.covering):
            raise ValueError(f"patch {name}: a covering's variants must be among the entry's")
        for sid in entry.deep + tuple(c.structure for c in entry.covering):
            if sid not in by_id or by_id[sid].layer == "bones":
                raise ValueError(f"patch {name}: {sid!r} is no soft-tissue structure")
        names = [c.structure for c in entry.covering]
        if len(set(names)) < len(names) or set(names) & set(entry.deep):
            raise ValueError(f"patch {name}: a covering structure twice or among the deep ones")
        for c in entry.covering:
            lo, hi = catalog.CELL_RANGES[by_id[c.structure].layer]
            for cell in (c.cell, c.cell + 1):
                if not lo <= cell < hi:
                    raise ValueError(f"patch {name} on {c.structure}: cell {cell} outside its layer's range")
                if cell in used or cell in seen:
                    raise ValueError(f"patch {name} on {c.structure}: cell {cell} already used by "
                                     f"{used.get(cell) or seen[cell]}")  # fmt: skip
                seen[cell] = f"patch {name} on {c.structure}"
        entries.append(entry)
    return entries


@dataclass
class Lattice:
    """The right half-body on the geometry stage's lattice: label per voxel, 0 free, else 1 + index into `ids`."""

    grid: voxel.Grid
    label: np.ndarray
    inside: np.ndarray  # within the skin
    ids: list
    cache: dict = field(default_factory=dict)

    @classmethod
    def load(cls):
        grid, label, inside, _, _, ids = geometry.load_body()
        return cls(grid, label, inside, [str(i) for i in ids])

    def at(self, points, volume=None):
        """`volume` (default: label) at world points, the left side mirrored onto the right half; 0 off the lattice."""
        volume = self.label if volume is None else volume
        p = np.array(points, np.float64)
        p[:, 0] = -np.abs(p[:, 0])
        idx = np.floor(p / self.grid.h - np.array(self.grid.lo)).astype(np.int64)
        ok = ((idx >= 0) & (idx < volume.shape)).all(1)
        idx[~ok] = 0
        return np.where(ok, volume[idx[:, 0], idx[:, 1], idx[:, 2]], 0)

    def exterior(self):
        """Free space around the body's solid, body cavities closed. The midline face of the half lattice is a
        mirror, not an opening."""
        if "exterior" not in self.cache:
            solid = (self.label > 0) | _upsample(self.cavities(), self.label.shape)
            free = np.pad(~solid, ((1, 0), (1, 1), (1, 1)), constant_values=True)
            parts, _ = ndimage.label(free)
            self.cache["exterior"] = (parts == parts[0, 0, 0])[1:, 1:-1, 1:-1]
        return self.cache["exterior"]

    def cavities(self):
        """Body cavities, on a lattice twice as coarse: skin interior deeper than CAVITY that has no skin in sight,
        neither on the straight way to the nearest skin nor straight ahead, back, up, down or outward.

        The cavities open to the outside (groin, neck), so a flood from outside does not close them; depth alone
        would also close the fat and the clefts between muscles where they lie deeper than CAVITY (groin, back).
        """
        h = 2 * self.grid.h
        inside = self.inside[::2, ::2, ::2]
        depth, nearest = ndimage.distance_transform_edt(inside, return_indices=True)
        tissue = _coarsen(self.label > 0)[: inside.shape[0], : inside.shape[1], : inside.shape[2]]
        state = np.where(tissue, 1, np.where(inside, 0, 2)).astype(np.int8)  # free skin interior, tissue, outside
        sees = np.zeros(inside.shape, bool)
        for axis, sign in ((0, -1), (1, 1), (1, -1), (2, 1), (2, -1)):  # not towards the midline
            sees |= _sight(state, axis, sign)
        start = np.argwhere((depth * h > CAVITY) & ~sees)
        end = nearest[:, start[:, 0], start[:, 1], start[:, 2]].T
        length = np.linalg.norm(end - start, axis=1)
        direction = (end - start) / length[:, None]
        blocked = np.zeros(len(start), bool)
        for step in range(1, int(length.max(initial=0)) + 1):  # one coarse voxel apart, up to the skin
            on = np.flatnonzero(~blocked & (step < length))
            p = np.round(start[on] + direction[on] * step).astype(np.int64)
            blocked[on] = tissue[p[:, 0], p[:, 1], p[:, 2]]
        out = np.zeros(inside.shape, bool)
        out[tuple(start[blocked].T)] = True
        return out


def _sight(state, axis, sign):
    """Where the first voxel past each one along an axis that is not free skin interior (0) is outside (2)."""
    a = np.moveaxis(state, axis, -1)[..., ::sign]
    n = a.shape[-1]
    a = np.concatenate([a, np.full(a.shape[:-1] + (1,), 2, a.dtype)], axis=-1)  # off the lattice is outside
    stop = np.where(a != 0, np.arange(n + 1), n)
    stop = np.minimum.accumulate(stop[..., ::-1], axis=-1)[..., ::-1]  # first voxel at or after that is not free
    seen = np.take_along_axis(a, stop[..., 1:], axis=-1) == 2
    return np.moveaxis(seen[..., ::sign], -1, axis)


def _coarsen(mask):
    """Blocks of 2x2x2 voxels: set where any voxel is."""
    pad = [(0, s % 2) for s in mask.shape]
    m = np.pad(mask, pad)
    a, b, c = (s // 2 for s in m.shape)
    return m.reshape(a, 2, b, 2, c, 2).any(axis=(1, 3, 5))


def _upsample(mask, shape):
    for axis in range(3):
        mask = np.repeat(mask, 2, axis=axis)
    return mask[: shape[0], : shape[1], : shape[2]]


def _owners(model_, entries):
    """{cell: (structure, side)} for the structures' cells and for the patch cells, which belong to their covering."""
    out = {i.cell: (i.structure, i.side) for i in model_.instances}
    by_id = {i.structure.id: i.structure for i in model_.instances}
    for entry in entries:
        for c in entry.covering:
            if c.structure in by_id:
                out[c.cell] = (by_id[c.structure], "r")
                out[c.cell + 1] = (by_id[c.structure], "l")
    return out


def _weld(V, F):
    """Faces on vertices merged by position: the lighter model's cell borders are split, the projection is not."""
    U, inverse = np.unique(V, axis=0, return_inverse=True)
    return U, inverse.ravel()[F]


def _neighbours(F):
    """Pairs of faces that share an edge."""
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    face = np.tile(np.arange(len(F)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    e, f = edges[order], face[order]
    same = (e[1:] == e[:-1]).all(1)
    return f[:-1][same], f[1:][same]


def _inward(V, F):
    """Smoothed inward direction of every face."""
    N = meshops.vertex_normals(V, F)
    for _ in range(NORMAL_ROUNDS):
        acc = N.copy()
        for a, b in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
            np.add.at(acc, F[:, a], N[F[:, b]])
        N = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    n = N[F].mean(1)
    return -n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _tidy(region, pairs, rounds=TIDY_ROUNDS):
    a, b = pairs
    for _ in range(rounds):
        count = np.zeros(len(region))
        np.add.at(count, a, region[b])
        np.add.at(count, b, region[a])
        region = np.where(count >= 2, True, np.where(count == 0, False, region))
    return region


def _near(lattice, exterior, points, distance=OUTSIDE):
    """Points within `distance` of the exterior: sampled at the point and on two shells around it."""
    dirs = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    near = lattice.at(points, exterior).astype(bool)
    for r in (distance / 2, distance):
        for d in dirs:
            near |= lattice.at(points + r * d, exterior).astype(bool)
    return near


def _structures(model_, structures=None):
    """Structures by id: the model's and the catalog's (default) or `structures`. On the lighter model the deep
    structures and the bones beneath its surface have no instance, but sides and the bones that stop a ray do."""
    out = {s.id: s for s in (catalog.load() if structures is None else structures)}
    out.update({i.structure.id: i.structure for i in model_.instances})
    return out


def _classify(model_, variant, entries, lattice, structures=None):
    """Per layer: the entry each face shows (-1 none), its owner side, and the unlisted pairs' face counts."""
    owners = _owners(model_, entries)
    entries = [e for e in entries if variant in e.variants]
    by_id = _structures(model_, structures)
    number = {sid: k for k, sid in enumerate(lattice.ids, start=1)}
    bone = np.zeros(len(lattice.ids) + 1, bool)
    for sid, k in number.items():
        bone[k] = sid in by_id and by_id[sid].layer == "bones"
    deep = np.zeros((len(entries), len(lattice.ids) + 1), bool)
    for k, entry in enumerate(entries):
        deep[k, [number[sid] for sid in entry.deep if sid in number]] = True
    depth = np.array([e.depth_mm / 1000 for e in entries])
    exterior = lattice.exterior() if variant == "full" else None
    out, unlisted = {}, {}
    sid_of = np.full(catalog.PALETTE_CELLS, "", dtype="<U64")
    side_of = np.full(catalog.PALETTE_CELLS, "m", dtype="<U1")
    soft_of = np.zeros(catalog.PALETTE_CELLS, bool)
    for c, (s, side) in owners.items():
        sid_of[c], side_of[c], soft_of[c] = s.id, side, s.layer != "bones"
    for name, layer in model_.layers.items():
        F = layer.F.astype(np.int64)
        V = layer.V.astype(np.float64)
        cell = layer.cell[F[:, 0]].astype(int)
        sid, soft = sid_of[cell], soft_of[cell]
        C = V[F].mean(1)
        side = np.where(side_of[cell] == "m", np.where(C[:, 0] > 0, "l", "r"), side_of[cell])
        if exterior is not None:
            soft[soft] = _near(lattice, exterior, C[soft])
        cand = np.flatnonzero(soft)
        reach = np.zeros((len(entries), len(F)), bool)
        if len(cand) and len(entries):
            U, welded = _weld(V, F)
            n = _inward(U, welded)[cand]
            blocked = np.zeros(len(cand), bool)
            hit = np.zeros((len(entries), len(cand)), bool)
            for d in np.arange(START, depth.max() + STEP / 2, STEP):
                lab = lattice.at(C[cand] + n * d)
                blocked |= bone[lab]
                hit |= deep[:, lab] & ~blocked & (d <= depth[:, None] + 1e-9)
            reach[:, cand] = hit
            pairs = _neighbours(welded)
            reach = np.array([_tidy(r, pairs) for r in reach]).reshape(len(entries), len(F))
        shows = np.full(len(F), -1)
        for k, entry in enumerate(entries):
            hit = reach[k] & soft & ~np.isin(sid, entry.deep) & (shows < 0)
            listed = np.isin(sid, [c.structure for c in entry.covering if variant in c.variants])
            shows[hit & listed] = k
            for f in np.flatnonzero(hit & ~listed):
                key = (k, sid[f], side[f])
                unlisted[key] = unlisted.get(key, 0) + 1
        out[name] = (shows, side, sid)
    return entries, out, unlisted


def _ids(sids, side, by_id):
    """Instance ids on one body side."""
    return [f"{s}_{side}" if by_id[s].paired else s for s in sids]


def apply(model_, variant, entries=None, lattice=None, structures=None):
    """Cut the patch cells into `model_` in place. Returns every listed pair of this variant with its face count:
    [{cell, covering, deep, variants, faces}], ids with their side, in the order of the patch list.

    On the "full" variant only faces within OUTSIDE of the free space around the body count (its separate
    structures lie inside one another); on the lighter one, a closed surface, every face does. `structures`
    (default: the catalog) name the structures the model has no instance of.
    """
    entries = load() if entries is None else entries
    lattice = Lattice.load() if lattice is None else lattice
    entries, classes, _ = _classify(model_, variant, entries, lattice, structures)
    by_id = _structures(model_, structures)
    patches, faces = [], {}
    for k, entry in enumerate(entries):
        for c in entry.covering:
            if variant not in c.variants:
                continue
            for side, cell in (("r", c.cell), ("l", c.cell + 1)):
                patches.append({"cell": cell, "covering": _ids([c.structure], side, by_id)[0],
                                "deep": _ids(entry.deep, side, by_id),
                                "variants": list(c.variants), "faces": 0})  # fmt: skip
                faces[(k, c.structure, side)] = len(patches) - 1
    for name, (shows, side, sid) in classes.items():
        layer = model_.layers[name]
        fcell = layer.cell[layer.F[:, 0]].astype(int)
        for f in np.flatnonzero(shows >= 0):
            patch = patches[faces[(shows[f], sid[f], side[f])]]
            fcell[f] = patch["cell"]
            patch["faces"] += 1
        model_.layers[name] = cut(layer, fcell)
    return patches


def unlisted(model_, variant, entries=None, lattice=None, min_faces=MIN_FACES, structures=None):
    """Pairs the rays find but the patch list leaves out, not drawn: [{covering, deep, faces}], largest first."""
    entries = load() if entries is None else entries
    lattice = Lattice.load() if lattice is None else lattice
    entries, _, found = _classify(model_, variant, entries, lattice, structures)
    by_id = _structures(model_, structures)
    out = [
        {"covering": _ids([s], side, by_id)[0], "deep": _ids(entries[k].deep, side, by_id), "faces": n}
        for (k, s, side), n in found.items()
        if n >= min_faces
    ]
    return sorted(out, key=lambda p: -p["faces"])


def cut(layer, face_cell):
    """`layer` with new face cells, cut along mesh edges: a vertex whose faces take different cells is copied, one
    copy per cell, sharing everything but the cell and `u`. Unchanged vertices keep their index; copies follow."""
    F = layer.F.astype(np.int64)
    n = len(layer.V)
    cells = catalog.PALETTE_CELLS
    corner = F.ravel() * cells + np.repeat(np.asarray(face_cell, np.int64), 3)
    pairs = np.unique(corner)
    vertex, cell = pairs // cells, pairs % cells
    own = cell == layer.cell[vertex]
    keeps = np.zeros(n, bool)
    keeps[vertex[own]] = True
    first = np.r_[True, vertex[1:] != vertex[:-1]]
    stay = own | (first & ~keeps[vertex])  # the vertex's own cell where it keeps it, else its first new one
    index = np.where(stay, vertex, n + np.cumsum(~stay) - 1)
    source = np.concatenate([np.arange(n), vertex[~stay]])
    new_cell = layer.cell.copy()
    new_cell[vertex[stay]] = cell[stay]
    new_cell = np.concatenate([new_cell, cell[~stay]]).astype(layer.cell.dtype)
    arrays = {}
    for f in fields(layer):  # every per-vertex array is copied along
        value = getattr(layer, f.name)
        if f.name != "F" and isinstance(value, np.ndarray) and len(value) == n:
            arrays[f.name] = value[source]
    arrays["cell"] = new_cell
    changed = new_cell != layer.cell[source]
    uv = arrays["UV"].copy()
    uv[changed, 0] = model.uv_for(new_cell[changed], np.zeros(int(changed.sum())))[:, 0]
    arrays["UV"] = uv
    arrays["F"] = index[np.searchsorted(pairs, corner)].reshape(-1, 3).astype(layer.F.dtype)
    return type(layer)(**{f.name: arrays.get(f.name, getattr(layer, f.name)) for f in fields(layer)})

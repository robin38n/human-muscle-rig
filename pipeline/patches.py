"""Show-through patches (ADR 13.5): where a deep structure lies under the surface of another, the covering
faces take a cell of their own, so that the deep structure's highlight or role can show there.

The patch list is `catalog/patches.yaml`. A ray along a covering face's smoothed inward normal reaches an entry
when it meets one of the entry's deep structures within its depth, before any bone, sampled on the geometry stage's
lattice. The entry's region is where that reach, averaged over the covering's faces, is at least half: whole regions
with outlines smooth at the scale of SMOOTH (ADR 19). On the full model the faces a border crosses are cut along
it, so that an outline is a smooth line (ADR 23), on the lighter model too. The vertices on a patch border are
copied.
"""

from collections import Counter
from dataclasses import dataclass, field, fields

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from . import catalog, geometry, kept, meshops, model, parallel, tables, voxel
from .paths import BODY, BUILD, CATALOG, build_of

VARIANTS = ("full", "lite")
START = 0.002  # first sample below the face
STEP = 0.001  # ray samples every millimetre
NORMAL_ROUNDS = 4  # averaging the projection direction over mesh neighbours: about 1-2 cm
TIDY_ROUNDS = 2  # majority filter over edge neighbours (unlisted pairs): drops specks, fills pinholes
SMOOTH = 0.01  # metres: a region is where the reach, averaged over its covering with a Gaussian this wide, is half
# square metres: a spot of one cell smaller than this on a covering joins its neighbour. An island is under 4 cm²
# (checks/regions.py), and the other body takes the full model's cut over with 0.77 of the area in places
MIN_AREA = {"full": 6e-4, "lite": 4e-4}
CLOSING = ("intercostals",)  # ends a ray as bone does: with the ribs they are the wall no muscle inside shows through
# on the lighter model the border between these is cut like one inside a covering: a muscle and its own aponeurosis
ONE_SHEET = (("latissimus_dorsi", "thoracolumbar_fascia"),)
OUTSIDE = 0.002  # full model: faces this close to the outside of the body's solid count
CAVITY = 0.025  # full model: skin interior this deep with no skin in sight is a body cavity (solid)
MIN_FACES = 20  # an unlisted pair is named from this many faces on one side
# colours that read clean (ADR 19): the cutting leaves nothing that sticks out as checks/regions.py judges it
OUTLINE = 0.01  # metres: the scale an outline is judged at, a Gaussian this wide
OUTLINE_SHARE = 0.35  # a face whose colour covers less than this of its structure around it sticks out of its region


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
    joins: tuple[tuple[str, ...], ...] = ()  # a shared cell: the `deep` of the two entries whose regions it takes


def load(path=CATALOG / "patches.yaml", structures=None):
    """The ordered patch list, checked against the structure catalog."""
    by_id = {s.id: s for s in structures or catalog.load()}
    used = {cell: instance for s in by_id.values() for instance, cell, _ in s.instances}
    entries, seen = [], {}
    for raw in tables.read(path)["patches"]:
        raw, covering = dict(raw), []
        try:
            joined = _joined(entries, raw.pop("joins")) if "joins" in raw else []
            variants = (tuple(raw.pop("variants")) if "variants" in raw or not joined
                        else tuple(v for v in VARIANTS if all(v in e.variants for e in joined)))  # fmt: skip
            for c in raw.pop("covering"):
                c = dict(c)
                covering.append(Covering(c.pop("structure"), int(c.pop("cell")), tuple(c.pop("variants", variants))))
                if c:
                    raise ValueError(f"unknown keys {sorted(c)}")
            if joined:
                entry = Entry(joined[0].deep + joined[1].deep, max(e.depth_mm for e in joined), variants,
                              tuple(covering), tuple(e.deep for e in joined))  # fmt: skip
            else:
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
            for cell in (c.cell, c.cell + 1):
                if not catalog.in_layer(cell, by_id[c.structure].layer):
                    raise ValueError(f"patch {name} on {c.structure}: cell {cell} outside its layer's range")
                if cell in used or cell in seen:
                    raise ValueError(f"patch {name} on {c.structure}: cell {cell} already used by "
                                     f"{used.get(cell) or seen[cell]}")  # fmt: skip
                seen[cell] = f"patch {name} on {c.structure}"
        entries.append(entry)
    return entries


def _joined(entries, names):
    """The two earlier entries a shared cell joins, named by their first deep structure."""
    found = [e for n in names for e in entries if not e.joins and e.deep[0] == n]
    if len(names) != 2 or len(found) != 2 or found[0] is found[1]:
        raise ValueError(f"joins {names}: name two earlier entries by their first deep structure")
    return found


@dataclass
class Lattice:
    """The right half-body on the geometry stage's lattice: label per voxel, 0 free, else 1 + index into `ids`."""

    grid: voxel.Grid
    label: np.ndarray
    inside: np.ndarray  # within the skin
    ids: list
    body: str = ""  # whose saved lattice it is
    cache: dict = field(default_factory=dict)

    @classmethod
    def load(cls, body=BODY):
        grid, label, inside, _, _, ids = geometry.load_body(build_of(body))
        return cls(grid, label, inside, [str(i) for i in ids], body)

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
            self.cache["exterior"] = exterior(lambda *_: None, self.body) if self.body else self._around()
        return self.cache["exterior"]

    def _around(self):
        solid = (self.label > 0) | _upsample(self.cavities(), self.label.shape)
        free = np.pad(~solid, ((1, 0), (1, 1), (1, 1)), constant_values=True)
        parts, _ = ndimage.label(free)
        return (parts == parts[0, 0, 0])[1:, 1:-1, 1:-1]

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


def exterior(log=print, body=BODY):
    """`Lattice.exterior` of a body's saved lattice, kept by itself (kept.apart): only the geometry changes it."""
    stored = build_of(body) / "exterior.npz"
    kept.apart("exterior", "patches._store_exterior", [stored], log, body, tight=True)
    data = np.load(stored)
    return np.unpackbits(data["free"], axis=-1, count=int(data["deep"])).view(bool)


def _store_exterior():
    free = Lattice.load()._around()
    packed = {"free": np.packbits(free, axis=-1), "deep": np.array(free.shape[-1])}
    geometry.savez(BUILD / "exterior.npz", packed, compressed=True)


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


def _adjacent(F):
    """The edges two faces share, as pairs of vertices (k, 2), and the two faces of each, (a, b)."""
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    face = np.tile(np.arange(len(F)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    e, f = edges[order], face[order]
    same = (e[1:] == e[:-1]).all(1)
    return e[1:][same], (f[:-1][same], f[1:][same])


@dataclass
class Faces:
    """Some faces with the edges between them: centres, areas and the pairs (a, b) of faces that share an edge."""

    C: np.ndarray
    area: np.ndarray
    a: np.ndarray
    b: np.ndarray

    @classmethod
    def of(cls, V, F, welded):
        return cls(V[F].mean(1), meshops.face_areas(V, F), *_adjacent(welded)[1])

    def part(self, faces):
        """The `faces` alone, numbered as they come, with the pairs within them in their order."""
        pos = np.full(len(self.C), -1)
        pos[faces] = np.arange(len(faces))
        a, b = pos[self.a], pos[self.b]
        within = (a >= 0) & (b >= 0)
        return Faces(self.C[faces], self.area[faces], a[within], b[within])

    def kernel(self, sigma):
        """Pairs (i, j) of faces at most 2.5 sigma apart along the surface, from centre to centre across the edges they
        share, each face with itself too, and the weight of j for i: a Gaussian of sigma of that way times j's area.
        Along the surface, so that the back of a thin part or another piece of surface nearby does not count."""
        C, a, b = self.C, self.a, self.b
        graph = sparse.coo_matrix((np.linalg.norm(C[a] - C[b], axis=1), (a, b)), (len(C),) * 2).tocsr()
        starts = list(range(0, len(C), 512))

        def chunk(start):
            way = csgraph.dijkstra(
                graph, directed=False, indices=np.arange(start, min(start + 512, len(C))), limit=2.5 * sigma
            )
            rows, cols = np.nonzero(np.isfinite(way))
            return rows + start, cols, way[rows, cols]

        parts = parallel.tmap(chunk, starts)
        i = np.concatenate([p[0] for p in parts])
        j = np.concatenate([p[1] for p in parts])
        d = np.concatenate([p[2] for p in parts])
        return i, j, np.exp(-0.5 * (d / sigma) ** 2) * self.area[j]

    def spots(self, label):
        """(n, spot of each face, area of each spot) of the spots: faces of one label joined across edges."""
        same = label[self.a] == label[self.b]
        graph = sparse.coo_matrix((np.ones(same.sum()), (self.a[same], self.b[same])), (len(self.C),) * 2)
        n, part = csgraph.connected_components(graph, directed=False)
        return n, part, np.bincount(part, weights=self.area, minlength=n)

    def settled(self, label, least):
        """`label` where no spot is under `least` and no face sticks out, as `Regions.judge` of checks/regions.py
        asks."""
        for _ in range(10):
            before = label
            label = self._merge_small(self._open(label), least)
            if (label == before).all():
                break
        return label

    def _smooth(self, x):
        """x of faces averaged over the faces around them with a Gaussian of SMOOTH (`kernel`), weighted by area."""
        i, j, w = self.kernel(SMOOTH)
        n = len(self.C)
        return np.bincount(i, weights=w * x[j], minlength=n) / np.bincount(i, weights=w, minlength=n)

    def _open(self, label):
        """`label` of faces where none sticks out: a face whose label covers less than OUTLINE_SHARE of the faces around
        it (Gaussian of OUTLINE, `kernel`) takes, of the labels of the faces it shares an edge with, the one that covers
        most, a few rounds."""
        a, b = self.a, self.b
        i, j, w = self.kernel(OUTLINE)
        labels, label = np.unique(label), label.copy()
        for _ in range(10):
            share = np.array([np.bincount(i, weights=w * (label[j] == k), minlength=len(self.C)) for k in labels])
            out = share[np.searchsorted(labels, label), np.arange(len(self.C))] < OUTLINE_SHARE * share.sum(0)
            if not out.any():
                break
            touch = np.zeros(share.shape, bool)
            touch[np.searchsorted(labels, label[b]), a] = touch[np.searchsorted(labels, label[a]), b] = True
            label[out] = labels[np.where(touch, share, -1)[:, out].argmax(0)]
        return label

    def _merge_small(self, label, least):
        """`label` where every spot under `least` has taken the label of most of its neighbouring faces, smallest
        first; a spot without neighbours keeps its own."""
        a, b = self.a, self.b
        label, kept = label.copy(), set()
        while True:
            n, part, size = self.spots(label)
            first = np.full(n, len(self.C))
            np.minimum.at(first, part, np.arange(len(self.C)))
            small = [p for p in np.argsort(size, kind="stable") if size[p] < least and first[p] not in kept]
            if not small:
                return label
            inside = part == small[0]
            around = np.r_[label[b[inside[a] & ~inside[b]]], label[a[inside[b] & ~inside[a]]]]
            if not len(around):
                kept.add(first[small[0]])
                continue
            values, counts = np.unique(around, return_counts=True)
            label[inside] = values[np.argmax(counts)]


def _inward(V, F):
    """Smoothed inward direction of every face."""
    N, own = meshops.vertex_normals(V, F), np.arange(len(V))
    to, of = (np.concatenate([own, *(F[:, k] for k in ks)]) for ks in ((0, 1, 2, 1, 2, 0), (1, 2, 0, 0, 1, 2)))
    for _ in range(NORMAL_ROUNDS):
        acc = np.stack([np.bincount(to, N[of, k], len(V)) for k in range(3)], axis=1)
        N = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    n = N[F].mean(1)
    return -n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _tidy(region, pairs):
    face, beside = np.concatenate(pairs), np.concatenate(pairs[::-1])
    for _ in range(TIDY_ROUNDS):
        count = np.bincount(face, region[beside], len(region))
        region = np.where(count >= 2, True, np.where(count == 0, False, region))
    return region


def _near(lattice, exterior, points):
    """Points within OUTSIDE of the exterior: sampled at the point and on two shells around it."""
    dirs = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    near = lattice.at(points, exterior).astype(bool)
    pending = np.flatnonzero(~near)
    for r in (OUTSIDE / 2, OUTSIDE):
        for d in dirs:
            if not len(pending):
                return near
            found = lattice.at(points[pending] + r * d, exterior).astype(bool)
            if found.any():
                near[pending[found]] = True
                pending = pending[~found]
    return near


def _outside(model_, name, lattice, C, faces):
    """Which of the `faces` of a layer, centred at C, lie on the body's outside: as the model says (`Model.outside`),
    else within OUTSIDE of the free space around it."""
    if model_.outside:
        return model_.outside[name][faces]
    return _near(lattice, lattice.exterior(), C[faces])


def _structures(model_, structures=None):
    """Structures by id: the model's and the catalog's (default) or `structures`. On the lighter model the deep
    structures and the bones beneath its surface have no instance, but sides and the bones that stop a ray do."""
    out = {s.id: s for s in (catalog.load() if structures is None else structures)}
    out.update({i.structure.id: i.structure for i in model_.instances})
    return out


def _classify(model_, variant, entries, lattice, structures=None, drawn=True):
    """Per layer: the entry each face shows (-1 none), its owner side and structure, and the unlisted pairs' face
    counts. The regions are those of `_regions`, left out without `drawn`; an unlisted pair counts the faces its reach
    covers, tidied face by face, that no listed entry before it takes."""
    owners = _owners(model_, entries)
    entries = [e for e in entries if variant in e.variants]
    by_id = _structures(model_, structures)
    number = {sid: k for k, sid in enumerate(lattice.ids, start=1)}
    wall = np.zeros(len(lattice.ids) + 1, bool)
    for sid, k in number.items():
        wall[k] = sid in CLOSING or (sid in by_id and by_id[sid].layer == "bones")
    deep = np.zeros((len(entries), len(lattice.ids) + 1), bool)
    for k, entry in enumerate(entries):
        if not entry.joins:  # a shared cell takes the regions of the entries it joins
            deep[k, [number[sid] for sid in entry.deep if sid in number]] = True
    depth = np.array([e.depth_mm / 1000 for e in entries])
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
        if variant == "full":
            soft[soft] = _outside(model_, name, lattice, C, soft)
        cand = np.flatnonzero(soft)
        reach = np.zeros((len(entries), len(F)), bool)
        shows = np.full(len(F), -1)
        if len(cand) and len(entries):
            U, welded = _weld(V, F)
            n = _inward(U, welded)[cand]
            hit = np.zeros((len(entries), len(cand)), bool)
            active = np.arange(len(cand))
            base_c = C[cand]
            for d in np.arange(START, depth.max() + STEP / 2, STEP):
                if not len(active):
                    break
                lab = lattice.at(base_c[active] + n[active] * d)
                ended = wall[lab]
                if ended.any():
                    active, lab = active[~ended], lab[~ended]
                if len(active):
                    within = d <= depth[:, None] + 1e-9
                    hit[:, active] |= deep[:, lab] & within
            reach[:, cand] = hit
            surface = Faces.of(V, F, welded)
            if drawn:
                shows = _regions(entries, variant, reach, soft, sid, side, surface)
            tidy = np.array([_tidy(r, (surface.a, surface.b)) for r in reach]).reshape(len(entries), len(F))
            taken = np.zeros(len(F), bool)
            for k, entry in enumerate(entries):
                hit = tidy[k] & soft & ~np.isin(sid, entry.deep) & ~taken
                # listed: by the entry (also where only the other model draws it) or by a shared cell that joins it
                covers = [c.structure for e in entries if e is entry or entry.deep in e.joins for c in e.covering]
                listed = np.isin(sid, covers)
                taken |= hit & listed
                left = np.flatnonzero(hit & ~listed)
                for of, count in Counter(zip(sid[left].tolist(), side[left].tolist())).items():
                    unlisted[k, *of] = unlisted.get((k, *of), 0) + count
        out[name] = (shows, side, sid, soft)
    return entries, out, unlisted


def _regions(entries, variant, reach, soft, sid, side, surface):
    """The entry each face shows (-1 none), as whole regions with smooth outlines (ADR 19).

    On each covering an entry's region is where its reach, averaged over the covering's faces with a Gaussian of
    SMOOTH, is at least half. Where the regions of two entries meet, a face takes the entry that joins them there
    (`joins`), else the first in the list; then a spot of one cell under MIN_AREA takes the cell around it. Worked out
    on the right side and mirrored, so that both sides match exactly.
    """
    shows = np.full(len(surface.C), -1)
    index = {e.deep: k for k, e in enumerate(entries) if not e.joins}
    coverings = dict.fromkeys(c.structure for e in entries for c in e.covering if variant in c.variants)
    for structure in coverings:
        faces = np.flatnonzero(soft & (sid == structure) & (side == "r"))
        if not len(faces):
            continue
        drawn = [k for k, e in enumerate(entries) if any(c.structure == structure and variant in c.variants
                                                         for c in e.covering)]  # fmt: skip
        # the regions of the entries that list this covering (also where only the other model draws it) or that a
        # shared cell on it joins
        needed = {k for k, e in enumerate(entries) if not e.joins and any(c.structure == structure for c in e.covering)}
        needed |= {index[d] for k in drawn for d in entries[k].joins if d in index}
        on = surface.part(faces)
        region = {k: on._smooth(reach[k, faces]) >= 0.5 for k in sorted(needed)}
        label = np.full(len(faces), -1)
        for k in drawn:  # shared cells first: the faces both their entries reach
            first, second = (index.get(d) for d in entries[k].joins) if entries[k].joins else (None, None)
            if first in region and second in region:
                label[(label < 0) & region[first] & region[second]] = k
        for k in drawn:
            if k in region:
                label[(label < 0) & region[k]] = k
        shows[faces] = on.settled(label, MIN_AREA[variant])
    twin = _twins(surface.C, side)
    left = np.flatnonzero(twin >= 0)
    shows[left] = shows[twin[left]]
    return shows


def _twins(C, side):
    """For each face on the left the face on the right whose centre is its mirror image, else -1."""
    twin = np.full(len(C), -1)
    right, left = np.flatnonzero(side == "r"), np.flatnonzero(side == "l")
    if len(right) and len(left):
        d, j = cKDTree(C[right]).query(C[left] * np.array([-1, 1, 1]))
        twin[left[d < 1e-7]] = right[j[d < 1e-7]]
    return twin


def _ids(sids, side, by_id):
    """Instance ids on one body side."""
    return [f"{s}_{side}" if by_id[s].paired else s for s in sids]


def apply(model_, variant, entries=None, lattice=None, structures=None, like=None):
    """Cut the patch cells into `model_` in place. Returns every listed pair of this variant with its face count:
    [{cell, covering, deep, variants, faces}], ids with their side, in the order of the patch list.

    On the "full" variant only faces within OUTSIDE of the free space around the body count (its separate
    structures lie inside one another); on the lighter one, a closed surface, every face counts. The faces are cut
    along the borders between the cells (`_along`). `structures` (default: the catalog) name the structures the model
    has no instance of. `like`: the model and the lattice of the body this one was carried from, whose faces it has:
    what lies under a face there lies under it here, so it is cut as that one is, and both show the same patches.
    """
    entries = load() if entries is None else entries
    shown, lattice = like or (model_, Lattice.load() if lattice is None else lattice)
    entries, classes, _ = _classify(shown, variant, entries, lattice, structures)
    by_id = _structures(model_, structures)
    patches, cells = [], {}
    for k, entry in enumerate(entries):
        for c in entry.covering:
            if variant not in c.variants:
                continue
            for side, cell in (("r", c.cell), ("l", c.cell + 1)):
                patches.append({"cell": cell, "covering": _ids([c.structure], side, by_id)[0],
                                "deep": _ids(entry.deep, side, by_id),
                                "variants": list(c.variants), "faces": 0})  # fmt: skip
                cells[(k, c.structure, side)] = cell
    coverings = {c.structure for e in entries for c in e.covering if variant in c.variants}
    whole = {s: pair for pair in ONE_SHEET if variant == "lite" for s in pair}
    sheets = sorted({whole.get(s, (s,)) for s in coverings})
    for name, (shows, side, sid, outside) in classes.items():
        layer, alike = shown.layers[name], model_.layers[name] if like else None
        if like and not np.array_equal(layer.F, alike.F):
            raise ValueError(f"layer {name}: not the faces of the body it was carried from")
        fcell = layer.cell[layer.F[:, 0]].astype(int)
        for f in np.flatnonzero(shows >= 0):
            fcell[f] = cells[(shows[f], sid[f], side[f])]
        groups = [(np.flatnonzero(outside & np.isin(sid, sheet) & (side == "r")),
                   np.flatnonzero(outside & np.isin(sid, sheet) & (side == "l"))) for sheet in sheets]  # fmt: skip
        groups = [g for g in groups if len(g[0])]
        layer, fcell, alike = _whole(layer, fcell, groups, lattice, MIN_AREA[variant], variant == "lite", alike)
        if variant == "full":
            outside = _near(lattice, lattice.exterior(), layer.V[layer.F].astype(np.float64).mean(1))
            model_.outside = {**model_.outside, name: outside}
        model_.layers[name] = cut(alike if like else layer, fcell)
        count = np.bincount(fcell, minlength=catalog.PALETTE_CELLS)
        for patch in patches:
            patch["faces"] += int(count[patch["cell"]])
    return patches


def unlisted(model_, variant, entries=None, lattice=None, min_faces=MIN_FACES, structures=None):
    """Pairs the rays find but the patch list leaves out, not drawn: [{covering, deep, faces}], largest first."""
    entries = load() if entries is None else entries
    lattice = Lattice.load() if lattice is None else lattice
    entries, _, found = _classify(model_, variant, entries, lattice, structures, drawn=False)
    by_id = _structures(model_, structures)
    out = [
        {"covering": _ids([s], side, by_id)[0], "deep": _ids(entries[k].deep, side, by_id), "faces": n}
        for (k, s, side), n in found.items()
        if n >= min_faces
    ]
    return sorted(out, key=lambda p: -p["faces"])


def _sewn(layer, order):
    """The arrays of `layer` with a new vertex for each (i, j, t) of `order`: t of the way along the edge from vertex
    i to j, every per-vertex array interpolated, the weights of both corners' joints the four largest."""
    n = len(layer.V)
    arrays = {f.name: getattr(layer, f.name) for f in fields(layer)}
    per_vertex = [k for k, v in arrays.items() if k != "F" and isinstance(v, np.ndarray) and len(v) == n]
    first, second, T = (np.array(c) for c in zip(*order))
    first, second = first.astype(np.int64), second.astype(np.int64)
    out = {}
    for k in per_vertex:
        src = arrays[k]
        if k in ("joints", "weights") or not np.issubdtype(src.dtype, np.floating):
            out[k] = src[first].copy()  # cell and the like: the first corner's; joints and weights below
            continue
        t = T.reshape((-1,) + (1,) * (src.ndim - 1))
        out[k] = ((1 - t) * src[first] + t * src[second]).astype(src.dtype)
    if "N" in out:
        out["N"] = (out["N"] / np.maximum(np.linalg.norm(out["N"], axis=1, keepdims=True), 1e-12)).astype(layer.N.dtype)
    for row, (i, j, t) in enumerate(order):
        w = {}
        for jt, x in [*zip(arrays["joints"][i].tolist(), ((1 - t) * arrays["weights"][i]).tolist()),
                      *zip(arrays["joints"][j].tolist(), (t * arrays["weights"][j]).tolist())]:  # fmt: skip
            w[jt] = w.get(jt, 0.0) + x
        top = sorted(w, key=lambda jt: -w[jt])[:4]  # equal weights in the order the joints come: mirrored alike
        out["joints"][row] = top + [top[-1]] * (4 - len(top))
        out["weights"][row] = [w[jt] / sum(w[x] for x in top) for jt in top] + [0.0] * (4 - len(top))
    return {**arrays, **{k: np.concatenate([arrays[k], out[k]]) for k in per_vertex}}


def _whole(layer, face_cell, groups, lattice, least, seams=False, alike=None):
    """`_along` that keeps every region: the cut averages them once more, which takes half of a small one on some meshes
    and leaves it under `least`, where the clean-up gives it to its neighbour. One that was at least that large weighs
    more then, in steps of a tenth, until it stays."""
    weight = {}

    def areas(layer, cell):
        area = meshops.face_areas(layer.V.astype(np.float64), layer.F.astype(np.int64))
        return np.bincount(cell, weights=area, minlength=catalog.PALETTE_CELLS)

    large = areas(layer, np.asarray(face_cell)) >= least
    for _ in range(10):
        found = _along(layer, face_cell, groups, lattice, least, seams, alike, weight)
        lost = np.flatnonzero(large & (areas(*found[:2]) < least)).tolist()
        if not lost:
            break
        weight |= {c: weight.get(c, 1.0) * 1.1 for c in lost}
    return found


def _along(layer, face_cell, groups, lattice, least, seams=False, alike=None, weight=None):
    """`layer` and its face cells with the faces of each group cut along the borders between their cells, so that an
    outline is a smooth line across the faces rather than a path along their edges (ADR 19).

    groups: [(right faces, left faces)] of each paired covering on the outside (or of two that are ONE_SHEET), the left
    side the mirror image of the right. Each corner of a right face takes the cell that covers most round it (the
    faces' shares averaged with a Gaussian of SMOOTH along the surface, then over the faces at the corner); a face whose
    corners lie in two cells is cut in three where those two cover alike (interpolated along its edges), a face with its
    corners in one cell takes it, where three meet the one that covers most at its centre. A face across a cut edge is
    cut into a fan there (the new vertices: `_sewn`); the left side gets the mirror image of every cut, its new vertices
    in the order of the right's. Then the clean-up of `_regions` again (`least`), on the outside as `Regions` takes it.
    With `seams` (a closed surface) a cut edge also cuts the faces across a seam, where the vertices are copied (a
    cell's border), so that the surface stays closed. `alike`: a layer with the same faces that gets the same cuts.
    `weight`: {cell: how much more than the others it covers}. Returns the layer, its face cells and `alike`."""
    F, V = layer.F.astype(np.int64), layer.V.astype(np.float64)
    U, W = _weld(V, F)
    surface = Faces.of(V, F, W)
    n, cell, own = len(V), np.asarray(face_cell).copy(), layer.cell.astype(int)
    edges, order, pieces, group_cells = {}, [], {}, []

    copies = {}  # the faces' edges by the welded edge they lie on, as pairs of vertices, in both directions
    if seams:
        for face, welded in zip(F.tolist(), W.tolist()):
            for s in range(3):
                p, q = face[s], face[(s + 1) % 3]
                copies.setdefault((welded[s], welded[(s + 1) % 3]), set()).add((p, q))
                copies.setdefault((welded[(s + 1) % 3], welded[s]), set()).add((q, p))

    def spot(v):
        """The position of vertex v, a new one on its edge."""
        if v < n:
            return V[v]
        i, j, t = order[v - n]
        return (1 - t) * V[i] + t * V[j]

    wid = np.zeros(n, np.int64)
    wid[F.ravel()] = W.ravel()

    def point(i, j, t):
        """The new vertex on the edge from vertex i to j, t of the way from i; also on its copies across seams."""
        for a, b in sorted(copies.get((wid[i], wid[j]), ()), key=lambda edge: own[edge[0]]):  # alike on both sides
            point1(a, b, t)
        return point1(i, j, t)

    def point1(i, j, t):
        key, t = ((i, j), t) if i < j else ((j, i), 1 - t)
        if key not in edges:
            edges[key] = n + len(order)
            order.append((*key, t))
        return edges[key]

    for right, left in groups:
        cells = np.unique(cell[right])
        if len(cells) < 2:
            continue
        group_cells.append(cells)
        on = surface.part(right)
        i, j, w = on.kernel(SMOOTH)
        share = np.array([np.bincount(i, weights=w * (cell[right][j] == c), minlength=len(right)) for c in cells])
        share /= share.sum(0)
        share *= np.array([(weight or {}).get(c, 1.0) for c in cells.tolist()])[:, None]
        at, count = np.zeros((len(cells), len(U))), np.zeros(len(U))
        for k in range(3):
            np.add.at(at.T, W[right, k], share.T)
            np.add.at(count, W[right, k], 1)
        at /= np.maximum(count, 1)
        best = at.argmax(0)
        d, k = cKDTree(surface.C[left]).query(on.C * [-1, 1, 1])
        twin_face = dict(zip(right.tolist(), np.where(d < 1e-6, left[k], -1).tolist()))
        rv, lv = np.unique(F[right]), np.unique(F[left])
        # the copies of a vertex on both sides of a seam lie in one place: they are told apart by their cells
        d, k = cKDTree(np.c_[V[lv], own[lv] - 1]).query(np.c_[V[rv] * [-1, 1, 1], own[rv]])
        twin = dict(zip(rv.tolist(), np.where(d < 1e-6, lv[k], -1).tolist()))
        for f in right.tolist():
            corner, lf = best[W[f]], twin_face[f]
            if len(set(corner.tolist())) != 2:
                cell[f] = cells[corner[0] if (corner == corner[0]).all() else at[:, W[f]].mean(1).argmax()]
                if lf >= 0:
                    cell[lf] = cell[f] + 1
                continue
            lone = next(s for s in range(3) if (corner == corner[s]).sum() == 1)
            x, y, z = (int(F[f][(lone + s) % 3]) for s in range(3))
            wx, wy, wz = (int(W[f][(lone + s) % 3]) for s in range(3))
            gap = at[corner[lone]] - at[corner[(lone + 1) % 3]]  # >= 0 at the lone corner
            txy = float(np.clip(gap[wx] / (gap[wx] - gap[wy]), 0.02, 0.98))
            txz = float(np.clip(gap[wx] / (gap[wx] - gap[wz]), 0.02, 0.98))
            p, q = int(cells[corner[lone]]), int(cells[corner[(lone + 1) % 3]])
            for face, (vx, vy, vz), side in ((f, (x, y, z), 0), (lf, (twin[x], twin[y], twin[z]), 1)):
                if face >= 0 and min(vx, vy, vz) >= 0:
                    mxy, mxz = point(vx, vy, txy), point(vx, vz, txz)
                    pieces[face] = [((vx, mxy, mxz), p + side), ((mxy, vy, vz), q + side), ((mxy, vz, mxz), q + side)]
    for f in range(len(F)) if edges else ():  # across a cut edge: a fan over the corners and the new vertices
        fans, changed = [], False
        for tri, c in pieces.get(f, [(tuple(F[f].tolist()), int(cell[f]))]):
            ring = []
            for s in range(3):
                u, v = tri[s], tri[(s + 1) % 3]
                ring += [u] + ([edges[min(u, v), max(u, v)]] if (min(u, v), max(u, v)) in edges else [])
            changed |= len(ring) > 3
            if len(ring) > 3:  # from a new vertex (a corner would leave a piece along its cut edge without area), the
                # same on both sides: the one that lies first by |x|, y, z
                new = [s for s, v in enumerate(ring) if v >= n]
                k = min(new, key=lambda s: (round(abs(spot(ring[s])[0]), 7), *np.round(spot(ring[s])[1:], 7)))
                ring = ring[k:] + ring[:k]
            fans += [((ring[0], ring[s], ring[s + 1]), c) for s in range(1, len(ring) - 1)]
        if changed:
            pieces[f] = fans
    if not pieces:
        return layer, cell, alike
    result = _sewn(layer, order)
    allV = result["V"].astype(np.float64)
    newF, extra, extra_cell = F.copy(), [], []
    for f, parts in pieces.items():
        normal = np.cross(V[F[f, 1]] - V[F[f, 0]], V[F[f, 2]] - V[F[f, 0]])
        parts = [(list(t) if np.dot(np.cross(allV[t[1]] - allV[t[0]], allV[t[2]] - allV[t[0]]), normal) > 0
                  else [t[0], t[2], t[1]], c) for t, c in parts]  # fmt: skip
        (newF[f], cell[f]), rest = parts[0], parts[1:]
        extra += [t for t, _ in rest]
        extra_cell += [c for _, c in rest]
    result["F"] = np.concatenate([newF, np.array(extra, np.int64).reshape(-1, 3)]).astype(layer.F.dtype)
    layer, cell = type(layer)(**result), np.concatenate([cell, np.array(extra_cell, int)])
    if alike is not None:
        alike = type(alike)(**{**_sewn(alike, order), "F": layer.F})
    # the clean-up of _regions on the cut faces, on the outside as Regions takes it; the left by mirror image
    F, V = layer.F.astype(np.int64), layer.V.astype(np.float64)
    surface = Faces.of(V, F, _weld(V, F)[1])
    for cells in group_cells:
        mine = np.flatnonzero(np.isin(cell, cells))
        faces = mine[_near(lattice, lattice.exterior(), surface.C[mine])]
        cell[faces] = surface.part(faces).settled(cell[faces], least)
        if seams:  # of which `Regions` judges every face
            cell[mine] = surface.part(mine)._merge_small(cell[mine], least)
        theirs = np.flatnonzero(np.isin(cell, cells + 1))
        d, k = cKDTree(surface.C[theirs]).query(surface.C[mine] * [-1, 1, 1])
        cell[theirs[k[d < 1e-6]]] = cell[mine[d < 1e-6]] + 1
    return layer, cell, alike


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

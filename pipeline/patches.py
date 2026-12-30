from collections import Counter
from dataclasses import dataclass, field, fields

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from . import catalog, kept, meshops, model, native, parallel, tables, voxel
from .lattice import load as load_body
from .lattice import on_right, savez
from .paths import BODY, BUILD, CATALOG, build_of

VARIANTS = ("full", "lite")
START = 0.002
STEP = 0.001
NORMAL_ROUNDS = 4
TIDY_ROUNDS = 2
SMOOTH = 0.01
MIN_AREA = {"full": 6e-4, "lite": 4e-4}
CLOSING = ("intercostals",)
ONE_SHEET = (("latissimus_dorsi", "thoracolumbar_fascia"),)
OUTSIDE = 0.002
CAVITY = 0.025
MIN_FACES = 20
OUTLINE = 0.01
OUTLINE_SHARE = 0.35


@dataclass(frozen=True)
class Covering:
    structure: str
    cell: int
    variants: tuple[str, ...]


@dataclass(frozen=True)
class Entry:
    deep: tuple[str, ...]
    depth_mm: float
    variants: tuple[str, ...]
    covering: tuple[Covering, ...]
    joins: tuple[tuple[str, ...], ...] = ()


def load(path=CATALOG / "patches.yaml", structures=None):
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
    found = [e for n in names for e in entries if not e.joins and e.deep[0] == n]
    if len(names) != 2 or len(found) != 2 or found[0] is found[1]:
        raise ValueError(f"joins {names}: name two earlier entries by their first deep structure")
    return found


@dataclass
class Lattice:
    grid: voxel.Grid
    label: np.ndarray
    inside: np.ndarray
    ids: list
    body: str = ""
    cache: dict = field(default_factory=dict)

    @classmethod
    def load(cls, body=BODY):
        found = load_body(build_of(body))
        return cls(found.grid, found.label, found.inside, [*found.index], body)

    def at(self, points, volume=None):
        return self.grid.read(self.label if volume is None else volume, on_right(points))

    def exterior(self):
        if "exterior" not in self.cache:
            self.cache["exterior"] = exterior(lambda *_: None, self.body) if self.body else self._around()
        return self.cache["exterior"]

    def _around(self):
        solid = (self.label > 0) | _upsample(self.cavities(), self.label.shape)
        free = np.pad(~solid, ((1, 0), (1, 1), (1, 1)), constant_values=True)
        parts, _ = ndimage.label(free)
        return (parts == parts[0, 0, 0])[1:, 1:-1, 1:-1]

    def cavities(self):
        h = 2 * self.grid.h
        inside = self.inside[::2, ::2, ::2]
        depth, nearest = ndimage.distance_transform_edt(inside, return_indices=True)
        tissue = _coarsen(self.label > 0)[: inside.shape[0], : inside.shape[1], : inside.shape[2]]
        state = np.where(tissue, 1, np.where(inside, 0, 2)).astype(np.int8)
        sees = np.zeros(inside.shape, bool)
        for axis, sign in ((0, -1), (1, 1), (1, -1), (2, 1), (2, -1)):
            sees |= _sight(state, axis, sign)
        start = np.argwhere((depth * h > CAVITY) & ~sees)
        end = nearest[:, start[:, 0], start[:, 1], start[:, 2]].T
        length = np.linalg.norm(end - start, axis=1)
        direction = (end - start) / length[:, None]
        blocked = np.zeros(len(start), bool)
        for step in range(1, int(length.max(initial=0)) + 1):
            on = np.flatnonzero(~blocked & (step < length))
            p = np.round(start[on] + direction[on] * step).astype(np.int64)
            blocked[on] = tissue[p[:, 0], p[:, 1], p[:, 2]]
        out = np.zeros(inside.shape, bool)
        out[tuple(start[blocked].T)] = True
        return out


def exterior(log=print, body=BODY):
    stored = build_of(body) / "exterior.npz"
    kept.apart("exterior", "patches._store_exterior", [stored], log, body, tight=True)
    data = np.load(stored)
    return np.unpackbits(data["free"], axis=-1, count=int(data["deep"])).view(bool)


def _store_exterior():
    free = Lattice.load()._around()
    packed = {"free": np.packbits(free, axis=-1), "deep": np.array(free.shape[-1])}
    savez(BUILD / "exterior.npz", packed, compressed=True)


def _sight(state, axis, sign):
    a = np.moveaxis(state, axis, -1)[..., ::sign]
    n = a.shape[-1]
    a = np.concatenate([a, np.full(a.shape[:-1] + (1,), 2, a.dtype)], axis=-1)
    stop = np.where(a != 0, np.arange(n + 1), n)
    stop = np.minimum.accumulate(stop[..., ::-1], axis=-1)[..., ::-1]
    seen = np.take_along_axis(a, stop[..., 1:], axis=-1) == 2
    return np.moveaxis(seen[..., ::sign], -1, axis)


def _coarsen(mask):
    pad = [(0, s % 2) for s in mask.shape]
    m = np.pad(mask, pad)
    a, b, c = (s // 2 for s in m.shape)
    return m.reshape(a, 2, b, 2, c, 2).any(axis=(1, 3, 5))


def _upsample(mask, shape):
    for axis in range(3):
        mask = np.repeat(mask, 2, axis=axis)
    return mask[: shape[0], : shape[1], : shape[2]]


def _owners(model_, entries):
    out = {i.cell: (i.structure, i.side) for i in model_.instances}
    by_id = {i.structure.id: i.structure for i in model_.instances}
    for entry in entries:
        for c in entry.covering:
            if c.structure in by_id:
                out[c.cell] = (by_id[c.structure], "r")
                out[c.cell + 1] = (by_id[c.structure], "l")
    return out


def _weld(V, F):
    U, inverse = np.unique(V, axis=0, return_inverse=True)
    return U, inverse.ravel()[F]


@dataclass
class Faces:
    C: np.ndarray
    area: np.ndarray
    a: np.ndarray
    b: np.ndarray
    kernels: dict = field(default_factory=dict)

    @classmethod
    def of(cls, V, F, welded):
        return cls(V[F].mean(1), meshops.face_areas(V, F), *meshops.adjacent(welded)[1].T)

    def part(self, faces):
        pos = np.full(len(self.C), -1)
        pos[faces] = np.arange(len(faces))
        a, b = pos[self.a], pos[self.b]
        within = (a >= 0) & (b >= 0)
        return Faces(self.C[faces], self.area[faces], a[within], b[within])

    def kernel(self, sigma):
        if sigma not in self.kernels:
            self.kernels[sigma] = self._kernel(sigma)
        return self.kernels[sigma]

    def _kernel(self, sigma):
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
        same = label[self.a] == label[self.b]
        graph = sparse.coo_matrix((np.ones(same.sum()), (self.a[same], self.b[same])), (len(self.C),) * 2)
        n, part = csgraph.connected_components(graph, directed=False)
        return n, part, np.bincount(part, weights=self.area, minlength=n)

    def settled(self, label, least):
        for _ in range(10):
            before = label
            label = self._merge_small(self._open(label), least)
            if (label == before).all():
                break
        return label

    def _smooth(self, x):
        i, j, w = self.kernel(SMOOTH)
        n = len(self.C)
        return np.bincount(i, weights=w * x[j], minlength=n) / np.bincount(i, weights=w, minlength=n)

    def _open(self, label):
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


def _beside():
    whole, flags, reals = native.WHOLE, np.ctypeslib.ndpointer(bool, flags="C_CONTIGUOUS"), native.REALS
    return native.compiled(
        "sight", "beside", reals, whole, whole, reals, whole, flags, native.WHOLES, reals, native.REAL, flags
    )


def _near(lattice, exterior, points):
    dirs = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    ways, near = np.concatenate([np.zeros((1, 3)), OUTSIDE / 2 * dirs, OUTSIDE * dirs]), np.zeros(len(points), bool)
    if kernel := _beside():
        points, volume = np.ascontiguousarray(points, float), np.ascontiguousarray(exterior, bool)
        given = ways, len(ways), volume, np.array(volume.shape), np.array(lattice.grid.lo, float), lattice.grid.h
        parallel.tmap(
            lambda part: kernel(points, part.start, part.stop, *given, near), parallel.runs(len(points), 5000)
        )
        return near
    for way in ways:
        pending = np.flatnonzero(~near)
        near[pending] = lattice.at(points[pending] + way, exterior)
    return near


def _outside(model_, name, lattice, C, faces):
    if model_.outside:
        return model_.outside[name][faces]
    return _near(lattice, lattice.exterior(), C[faces])


def _structures(model_, structures=None):
    out = {s.id: s for s in (catalog.load() if structures is None else structures)}
    out.update({i.structure.id: i.structure for i in model_.instances})
    return out


def _classify(model_, variant, entries, lattice, structures=None, drawn=True):
    owners = _owners(model_, entries)
    entries = [e for e in entries if variant in e.variants]
    by_id = _structures(model_, structures)
    number = {sid: k for k, sid in enumerate(lattice.ids, start=1)}
    wall = np.zeros(len(lattice.ids) + 1, bool)
    for sid, k in number.items():
        wall[k] = sid in CLOSING or (sid in by_id and by_id[sid].layer == "bones")
    deep = np.zeros((len(entries), len(lattice.ids) + 1), bool)
    for k, entry in enumerate(entries):
        if not entry.joins:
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
                covers = [c.structure for e in entries if e is entry or entry.deep in e.joins for c in e.covering]
                listed = np.isin(sid, covers)
                taken |= hit & listed
                left = np.flatnonzero(hit & ~listed)
                for of, count in Counter(zip(sid[left].tolist(), side[left].tolist())).items():
                    unlisted[k, *of] = unlisted.get((k, *of), 0) + count
        out[name] = (shows, side, sid, soft)
    return entries, out, unlisted


def _regions(entries, variant, reach, soft, sid, side, surface):
    shows = np.full(len(surface.C), -1)
    index = {e.deep: k for k, e in enumerate(entries) if not e.joins}
    coverings = dict.fromkeys(c.structure for e in entries for c in e.covering if variant in c.variants)
    for structure in coverings:
        faces = np.flatnonzero(soft & (sid == structure) & (side == "r"))
        if not len(faces):
            continue
        drawn = [k for k, e in enumerate(entries) if any(c.structure == structure and variant in c.variants
                                                         for c in e.covering)]  # fmt: skip
        needed = {k for k, e in enumerate(entries) if not e.joins and any(c.structure == structure for c in e.covering)}
        needed |= {index[d] for k in drawn for d in entries[k].joins if d in index}
        on = surface.part(faces)
        region = {k: on._smooth(reach[k, faces]) >= 0.5 for k in sorted(needed)}
        label = np.full(len(faces), -1)
        for k in drawn:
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
    twin = np.full(len(C), -1)
    right, left = np.flatnonzero(side == "r"), np.flatnonzero(side == "l")
    if len(right) and len(left):
        d, j = cKDTree(C[right]).query(C[left] * np.array([-1, 1, 1]))
        twin[left[d < 1e-7]] = right[j[d < 1e-7]]
    return twin


def _ids(sids, side, by_id):
    return [f"{s}_{side}" if by_id[s].paired else s for s in sids]


def apply(model_, variant, entries=None, lattice=None, structures=None, like=None):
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
    n = len(layer.V)
    arrays = {f.name: getattr(layer, f.name) for f in fields(layer)}
    per_vertex = [k for k, v in arrays.items() if k != "F" and isinstance(v, np.ndarray) and len(v) == n]
    first, second, T = (np.array(c) for c in zip(*order))
    first, second = first.astype(np.int64), second.astype(np.int64)
    out = {}
    for k in per_vertex:
        src = arrays[k]
        if k in ("joints", "weights") or not np.issubdtype(src.dtype, np.floating):
            out[k] = src[first].copy()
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
        top = sorted(w, key=lambda jt: -w[jt])[:4]
        out["joints"][row] = top + [top[-1]] * (4 - len(top))
        out["weights"][row] = [w[jt] / sum(w[x] for x in top) for jt in top] + [0.0] * (4 - len(top))
    return {**arrays, **{k: np.concatenate([arrays[k], out[k]]) for k in per_vertex}}


def _whole(layer, face_cell, groups, lattice, least, seams=False, alike=None):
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
    F, V = layer.F.astype(np.int64), layer.V.astype(np.float64)
    U, W = _weld(V, F)
    surface = Faces.of(V, F, W)
    n, cell, own = len(V), np.asarray(face_cell).copy(), layer.cell.astype(int)
    edges, order, pieces, group_cells = {}, [], {}, []

    copies = {}
    if seams:
        for face, welded in zip(F.tolist(), W.tolist()):
            for s in range(3):
                p, q = face[s], face[(s + 1) % 3]
                copies.setdefault((welded[s], welded[(s + 1) % 3]), set()).add((p, q))
                copies.setdefault((welded[(s + 1) % 3], welded[s]), set()).add((q, p))

    def spot(v):
        if v < n:
            return V[v]
        i, j, t = order[v - n]
        return (1 - t) * V[i] + t * V[j]

    wid = np.zeros(n, np.int64)
    wid[F.ravel()] = W.ravel()

    def point(i, j, t):
        for a, b in sorted(copies.get((wid[i], wid[j]), ()), key=lambda edge: own[edge[0]]):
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
            gap = at[corner[lone]] - at[corner[(lone + 1) % 3]]
            txy = float(np.clip(gap[wx] / (gap[wx] - gap[wy]), 0.02, 0.98))
            txz = float(np.clip(gap[wx] / (gap[wx] - gap[wz]), 0.02, 0.98))
            p, q = int(cells[corner[lone]]), int(cells[corner[(lone + 1) % 3]])
            for face, (vx, vy, vz), side in ((f, (x, y, z), 0), (lf, (twin[x], twin[y], twin[z]), 1)):
                if face >= 0 and min(vx, vy, vz) >= 0:
                    mxy, mxz = point(vx, vy, txy), point(vx, vz, txz)
                    pieces[face] = [((vx, mxy, mxz), p + side), ((mxy, vy, vz), q + side), ((mxy, vz, mxz), q + side)]
    for f in _cut_or_beside_a_cut(F, pieces, edges, n + len(order)):
        fans, changed = [], False
        for tri, c in pieces.get(f, [(tuple(F[f].tolist()), int(cell[f]))]):
            ring = []
            for s in range(3):
                u, v = tri[s], tri[(s + 1) % 3]
                ring += [u] + ([edges[min(u, v), max(u, v)]] if (min(u, v), max(u, v)) in edges else [])
            changed |= len(ring) > 3
            if len(ring) > 3:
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
    normals = _normals(V, F[list(pieces)])
    turned = iter(_normals(allV, np.array([t for parts in pieces.values() for t, _ in parts])))
    for (f, parts), normal in zip(pieces.items(), normals):
        parts = [(list(t) if np.dot(next(turned), normal) > 0 else [t[0], t[2], t[1]], c) for t, c in parts]
        (newF[f], cell[f]), rest = parts[0], parts[1:]
        extra += [t for t, _ in rest]
        extra_cell += [c for _, c in rest]
    result["F"] = np.concatenate([newF, np.array(extra, np.int64).reshape(-1, 3)]).astype(layer.F.dtype)
    layer, cell = type(layer)(**result), np.concatenate([cell, np.array(extra_cell, int)])
    if alike is not None:
        alike = type(alike)(**{**_sewn(alike, order), "F": layer.F})
    F, V = layer.F.astype(np.int64), layer.V.astype(np.float64)
    surface = Faces.of(V, F, _weld(V, F)[1])
    for cells in group_cells:
        mine = np.flatnonzero(np.isin(cell, cells))
        faces = mine[_near(lattice, lattice.exterior(), surface.C[mine])]
        cell[faces] = surface.part(faces).settled(cell[faces], least)
        if seams:
            cell[mine] = surface.part(mine)._merge_small(cell[mine], least)
        theirs = np.flatnonzero(np.isin(cell, cells + 1))
        d, k = cKDTree(surface.C[theirs]).query(surface.C[mine] * [-1, 1, 1])
        cell[theirs[k[d < 1e-6]]] = cell[mine[d < 1e-6]] + 1
    return layer, cell, alike


def _cut_or_beside_a_cut(F, pieces, edges, n):
    if not edges:
        return []
    low, high = np.array(list(edges)).T
    ends = np.sort(np.stack([F, np.roll(F, -1, axis=1)]), axis=0)
    touched = np.isin(ends[0] * n + ends[1], low * n + high).any(axis=1)
    touched[list(pieces)] = True
    return np.flatnonzero(touched).tolist()


def _normals(V, F):
    return np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])


def cut(layer, face_cell):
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
    stay = own | (first & ~keeps[vertex])
    index = np.where(stay, vertex, n + np.cumsum(~stay) - 1)
    source = np.concatenate([np.arange(n), vertex[~stay]])
    new_cell = layer.cell.copy()
    new_cell[vertex[stay]] = cell[stay]
    new_cell = np.concatenate([new_cell, cell[~stay]]).astype(layer.cell.dtype)
    arrays = {}
    for f in fields(layer):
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

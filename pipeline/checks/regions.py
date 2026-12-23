"""The judge of the colours a palette paints on a model's outside (ADR 19) and of the outlines inside a structure
(ADR 23)."""

import numpy as np

from .. import catalog, meshops
from ..patches import OUTLINE, OUTLINE_SHARE, Faces, Lattice, _ids, _outside, _structures, _weld
from ..patches import load as load_patches

ISLAND = 4e-4  # square metres: a region of one colour in a structure smaller than this is an island
ALIKE = 0.02  # colours less than this apart in OKLab read as one
STRAY = 0.01  # metres: an outline is judged against itself averaged along its length with a Gaussian this wide


def _owners_of_cells(model_, entries):
    """The structures that are judged, their patch cells counted as theirs: (ids, sorted; per palette cell the index of
    the one it belongs to, else -1)."""
    by_id = _structures(model_)
    owner = {i.cell: i.id for i in model_.instances if i.structure.layer != "bones"}
    for entry in entries:
        for c in entry.covering:
            for side, cell in (("r", c.cell), ("l", c.cell + 1)):
                owner[cell] = _ids([c.structure], side, by_id)[0]
    names = sorted(set(owner.values()))
    structure_of = np.full(catalog.PALETTE_CELLS, -1)
    for cell, name in owner.items():
        structure_of[cell] = names.index(name)
    return names, structure_of


def oklab(rgb):
    """OKLab of sRGB colours (..., 3), 0 to 255."""
    c = np.asarray(rgb, np.float64) / 255
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lms = linear @ np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                             [0.0883024619, 0.2817188376, 0.6299787005]]).T  # fmt: skip
    return np.cbrt(lms) @ np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                                    [1.9779984951, -2.4285922050, 0.4505937099],
                                    [0.0259040371, 0.7827717662, -0.8086757660]]).T  # fmt: skip


class Regions:
    """The colours a palette paints on a model's outside, judged structure by structure (ADR 19).

    A structure's faces are those of its cell and of its patches; the outside is, on the full model, the faces
    within OUTSIDE of the free space around the body's solid, as the patches take them, on the lighter one every face.
    Faces of one structure on the outside, joined across an edge and alike in colour (ALIKE), form a region. Faces in
    the order of `rays.joined`.
    """

    def __init__(self, model_, variant, lattice=None, entries=None):
        entries = load_patches() if entries is None else entries
        self.names, structure_of = _owners_of_cells(model_, entries)
        cells, structures, centres, areas, pairs, offset = [], [], [], [], [], 0
        for name, layer in model_.layers.items():
            F, V = layer.F.astype(np.int64), layer.V.astype(np.float64)
            cell = layer.cell[F[:, 0]].astype(int)
            structure = structure_of[cell]
            counts = np.bincount(np.unique(np.c_[structure, cell][structure >= 0], axis=0)[:, 0],
                                 minlength=len(self.names))  # fmt: skip
            several = (structure >= 0) & (counts[np.maximum(structure, 0)] > 1)  # with patches here: judged
            surface = Faces.of(V, F, _weld(V, F)[1])
            if variant == "full" and several.any():
                lattice = Lattice.load() if lattice is None else lattice
                several[several] = _outside(model_, name, lattice, surface.C, several)
            structure = np.where(several, structure, -1)
            a, b = surface.a, surface.b
            keep = (structure[a] >= 0) & (structure[a] == structure[b])
            pairs.append(np.c_[a[keep], b[keep]] + offset)
            cells.append(cell)
            structures.append(structure)
            centres.append(surface.C)
            areas.append(surface.area)
            offset += len(F)
        self.cell, self.structure = np.concatenate(cells), np.concatenate(structures)
        self.centre, self.area = np.concatenate(centres), np.concatenate(areas)
        whole = Faces(self.centre, self.area, *np.concatenate(pairs).T)
        self.faces, self.surfaces, self.cells = {}, {}, {}
        for s in np.unique(self.structure[self.structure >= 0]):
            faces = np.flatnonzero(self.structure == s)
            self.faces[s], self.surfaces[s], self.cells[s] = faces, whole.part(faces), np.unique(self.cell[faces])
        self.kernels, self.judged = {}, {}

    def judge(self, colours):
        """{structure id: (islands [(area, faces)], faces that stick out)} of the structures whose outside shows
        more than one colour; colours: sRGB of every palette cell (cells, 3).

        An island is a region under ISLAND that borders another colour of its structure. A face sticks out when its
        colour covers less than OUTLINE_SHARE of its structure around it, weighted by a Gaussian of OUTLINE on the
        faces' centres: the tip of a tooth or a spot narrower than about twice OUTLINE.
        """
        lab = oklab(colours)
        out = {}
        for s, cells in self.cells.items():
            klass = _alike(lab[cells])
            if len(set(klass)) > 1:
                key = (s, klass)
                if key not in self.judged:
                    self.judged[key] = self._judge(s, dict(zip(cells.tolist(), klass)))
                out[self.names[s]] = self.judged[key]
        return out

    def _judge(self, s, klass_of):
        faces, surface = self.faces[s], self.surfaces[s]
        a, b = surface.a, surface.b
        klass = np.array([klass_of[c] for c in self.cell[faces].tolist()])
        same = klass[a] == klass[b]
        _, part, size = surface.spots(klass)
        bordered = np.unique(np.r_[part[a[~same]], part[b[~same]]])
        islands = [(float(size[p]), faces[part == p]) for p in bordered if size[p] < ISLAND]
        if s not in self.kernels:
            i, j, w = surface.kernel(OUTLINE)
            self.kernels[s] = i, j, w, np.bincount(i, weights=w, minlength=len(faces))
        i, j, w, total = self.kernels[s]
        out = np.zeros(len(faces), bool)
        for k in np.unique(klass):
            mine = klass == k
            out |= mine & (np.bincount(i, weights=w * mine[j], minlength=len(faces)) < OUTLINE_SHARE * total)
        return islands, faces[out]


def _alike(lab):
    """A class per colour, colours less than ALIKE apart (and those alike to them) in one, numbered as they come."""
    klass = list(range(len(lab)))
    for x in range(len(lab)):
        for y in range(x):
            if np.linalg.norm(lab[x] - lab[y]) < ALIKE:
                old, new = klass[x], klass[y]
                klass = [new if k == old else k for k in klass]
    first = {}
    return tuple(first.setdefault(k, len(first)) for k in klass)


def outlines(model_, variant, lattice=None, entries=None):
    """How far the outlines inside each structure stray from a smooth line (ADR 23): every border between two
    cells of one structure on the outside (as `Regions` takes it: a patch and its covering, or two patches) as paths
    through its vertices, split where three cells meet, sampled every millimetre. A sample strays by its distance from
    its path averaged along itself with a Gaussian of STRAY (`_stray`); within STRAY of a junction, where an outline
    turns, it is not judged. Returns {structure id: (strays (m), samples)};
    a millimetre of outline per sample. Steps of the triangles a border follows stray by about half their height, a
    spike by most of its length, a smooth bend of radius r by about STRAY² / 2r."""
    entries = load_patches() if entries is None else entries
    names, structure_of = _owners_of_cells(model_, entries)
    found = {}
    for name, layer in model_.layers.items():
        F, V = layer.F.astype(np.int64), layer.V.astype(np.float64)
        cell = layer.cell[F[:, 0]].astype(int)
        structure = structure_of[cell]
        U, W = _weld(V, F)
        edges, faces = meshops.adjacent(W)
        a, b = faces.T
        border = (structure[a] >= 0) & (structure[a] == structure[b]) & (cell[a] != cell[b])
        if variant == "full" and border.any():
            lattice = Lattice.load() if lattice is None else lattice
            ends = np.unique(np.r_[a[border], b[border]])
            outside = np.zeros(len(F), bool)
            outside[ends] = _outside(model_, name, lattice, V[F].mean(1), ends)
            border &= outside[a] & outside[b]
        edges, owners = edges[border], structure[a[border]]
        for s in np.unique(owners):
            for path, closed, junctions in _paths(edges[owners == s]):
                samples, stray = _stray(U[path], closed)
                # where three cells meet an outline turns: the STRAY next to such a junction is not judged
                along = np.arange(len(samples)) * 0.001
                keep = ~((junctions[0] & (along < STRAY)) | (junctions[1] & (along[-1] - along < STRAY)))
                old = found.get(names[s], (np.zeros(0), np.zeros((0, 3))))
                found[names[s]] = (np.r_[old[0], stray[keep]], np.r_[old[1], samples[keep]])
    return found


def _paths(edges):
    """[(vertices, closed, ends)] of the paths the edges (pairs of vertices) make, split at vertices with other than
    two; `ends` tells for the first and the last vertex whether it is a junction (three edges or more)."""
    graph = {}
    for x, y in edges.tolist():
        graph.setdefault(x, []).append(y)
        graph.setdefault(y, []).append(x)
    used, out = set(), []

    def walk(start, nxt):
        path = [start]
        while True:
            used.add(frozenset((path[-1], nxt)))
            path.append(nxt)
            if len(graph[nxt]) != 2 or nxt == start:
                return path
            nxt = next((v for v in graph[nxt] if frozenset((nxt, v)) not in used), None)
            if nxt is None:
                return path

    for v in graph:
        if len(graph[v]) != 2:
            for w in graph[v]:
                if frozenset((v, w)) not in used:
                    out.append(walk(v, w))
    for v in graph:  # what is left are loops
        for w in graph[v]:
            if frozenset((v, w)) not in used:
                out.append(walk(v, w))
    return [(p[:-1], True, (False, False)) if p[-1] == p[0] and len(graph[p[0]]) == 2
            else (p, False, (len(graph[p[0]]) > 2, len(graph[p[-1]]) > 2)) for p in out]  # fmt: skip


def _stray(P, closed, step=0.001):
    """The path resampled every `step` and how far each sample lies from the path averaged along itself with a
    Gaussian of STRAY (ends point-mirrored, so that a straight path stays itself): (samples, strays)."""
    ring = np.r_[P, P[:1]] if closed else P
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    if s[-1] < step:
        return ring[:1], np.zeros(1)
    t = np.arange(0.0, s[-1], step) if closed else np.linspace(0.0, s[-1], max(2, round(s[-1] / step) + 1))
    Q = np.stack([np.interp(t, s, ring[:, k]) for k in range(3)], axis=1)
    half = int(3 * STRAY / step)
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) * step / STRAY) ** 2)
    kernel /= kernel.sum()
    n, pad = len(Q), min(half, len(Q) - 1)
    if closed:
        R = np.concatenate([Q[-half:] if half <= n else np.tile(Q, (half // n + 1, 1))[-half:], Q,
                            np.tile(Q, (half // n + 1, 1))[:half]])  # fmt: skip
    else:
        R = np.r_[2 * Q[0] - Q[pad:0:-1], Q, 2 * Q[-1] - Q[-2 : -pad - 2 : -1]]
        R = np.r_[np.repeat(R[:1], half - pad, 0), R, np.repeat(R[-1:], half - pad, 0)]
    S = np.stack([np.convolve(R[:, k], kernel, mode="valid") for k in range(3)], axis=1)
    # distance of every sample from the averaged polyline, over its segments within the kernel's reach
    A, B = (S, np.roll(S, -1, axis=0)) if closed else (S[:-1], S[1:])
    best = np.full(n, np.inf)
    for k in range(-half, half + 1):
        j = np.arange(n) + k
        ok = np.ones(n, bool) if closed else (j >= 0) & (j < len(A))
        j = j % len(A)
        a, d = A[j], B[j] - A[j]
        u = np.clip(((Q - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
        best = np.where(ok, np.minimum(best, np.linalg.norm(Q - a - u[:, None] * d, axis=1)), best)
    return Q, best

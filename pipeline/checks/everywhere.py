import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .. import gpu, meshops, rays
from .places import TABLE, Figure, _unit, limit_of, load, told

AZIMUTHS = range(0, 360, 45)
STEP = 0.004
ROUND, REACH, FACING = 0.006, 2.5, 0.2
SHORT = 0.002
TURNED, DRAWN = (15, 25), (2, 3)


class Muscles:
    def __init__(self, m):
        self.figure = figure = Figure(m)
        self.names = sorted({i.structure.id for i in m.instances if i.structure.layer in ("muscles", "connective")})
        number = np.full(len(figure.cells), -1)
        for n, name in enumerate(self.names):
            number[figure.of_name[name]] = n
        head = figure.surface.bound(tuple(m.skeleton.below(m.skeleton.index("head"))))
        self.of = np.where((figure.side != "l") & ~head[figure.F].all(axis=1), number[figure.cell], -1)
        self.own = np.flatnonzero(self.of >= 0)
        corners = figure.F[self.own].ravel()
        rows = np.c_[np.round(figure.V[corners] * 1e6), np.repeat(figure.cell[self.own], 3)]
        _, first, G = np.unique(rows, axis=0, return_index=True, return_inverse=True)
        self.G, self.points = G.reshape(-1, 3), corners[first]
        self.of = self.of[self.own]
        rest = figure.V[self.points]
        self.long, self.around = self._long(rest), self._around(rest, rows[first, 3])
        self.views = [rays.looking({"azimuth": azimuth, "elevation": 0}) for azimuth in AZIMUTHS]

    def _long(self, X):
        a, b, c = (X[self.G[:, k]] for k in range(3))
        return np.maximum(np.stack([np.linalg.norm(d, axis=1) for d in (a - b, b - c, c - a)]), SHORT)

    def _around(self, X, cell):
        n, N = len(X), meshops.vertex_normals(X, self.G)
        A = np.bincount(self.G.T.ravel(), np.tile(meshops.face_areas(X, self.G), 3), n)
        i, j = cKDTree(X).query_pairs(ROUND * REACH, output_type="ndarray").T
        near = (cell[i] == cell[j]) & (np.einsum("ij,ij->i", N[i], N[j]) > FACING)
        i, j, k = i[near], j[near], np.arange(n)
        w = np.exp(-(((X[i] - X[j]) / ROUND) ** 2).sum(axis=1) / 2)
        shares = np.concatenate([w * A[j], w * A[i], A])
        return sparse.csr_matrix((shares, (np.concatenate([i, j, k]), np.concatenate([j, i, k]))), shape=(n, n))

    def measure(self, P):
        X, count = P[self.points], len(self.figure.F)
        looks = gpu.looks(P, self.figure.F, self.views, STEP)
        seen = sum(np.bincount(face[~behind], minlength=count) for face, behind in looks)[self.own] * STEP**2 * 1e4
        N = meshops.vertex_normals(X, self.G)
        turned = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", N, _unit(self.around @ N)), -1, 1)))
        shares = {
            "creased": np.interp(turned, TURNED, (0, 1))[self.G].mean(axis=1),
            "stretched": np.interp((self._long(X) / self.long).max(axis=0), DRAWN, (0, 1)),
        }
        return {kind: np.bincount(self.of, share * seen, len(self.names)) for kind, share in shares.items()}


def measured(m, table):
    muscles, everywhere = Muscles(m), table["everywhere"]
    found = [muscles.measure(muscles.figure.posed(table["poses"][name])) for name in everywhere["poses"]]
    totals = {kind: sum(each[kind] for each in found) for kind in found[0]}
    return {(muscles.names[n], kind): float(each[n]) for kind, each in totals.items() for n in np.unique(muscles.of)}


def check_everywhere(m, table=None):
    table = table or load()
    found, body = measured(m, table), m.skeleton.body
    everywhere = table["everywhere"]
    if unknown := set(everywhere["limits"]) - {name for name, _ in found}:
        raise ValueError(f"{TABLE.name}: everywhere: no muscle {sorted(unknown)[0]!r}")
    limits = {
        (name, kind): limit_of(everywhere["limits"].get(name, {}).get(kind, everywhere["others"][kind]), body)
        for name, kind in found
    }

    def said(name, kind, value):
        return f"{name} {kind} {value:.1f} cm2"

    ok, detail = told(found, limits, said)
    muscles = len({name for name, _ in found})
    return ok, f"{muscles} muscles and sheets, all that one sees in {len(everywhere['poses'])} poses together: {detail}"

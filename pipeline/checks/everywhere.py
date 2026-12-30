import numpy as np

from .. import gpu, meshops, rays
from .places import TABLE, Figure, _unit, limit_of, load, told

AZIMUTHS = range(0, 360, 45)
STEP = 0.004
SHORT = 0.002
TURNED, DRAWN = (20, 35), (2, 3)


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
        self.long, self.beside = self._long(figure.V[self.points]), meshops.adjacent(self.G)[1]
        self.rim = np.minimum(self._turned_in(figure.V[self.points]), 0)
        self.views = [rays.looking({"azimuth": azimuth, "elevation": 0}) for azimuth in AZIMUTHS]

    def _long(self, X):
        a, b, c = (X[self.G[:, k]] for k in range(3))
        return np.maximum(np.stack([np.linalg.norm(d, axis=1) for d in (a - b, b - c, c - a)]), SHORT)

    def _turned_in(self, X):
        a, b, c = (X[self.G[:, k]] for k in range(3))
        N, middle, (one, other) = _unit(np.cross(b - a, c - a)), (a + b + c) / 3, self.beside.T
        turned = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", N[one], N[other]), -1, 1)))
        inwards = np.einsum("ij,ij->i", middle[other] - middle[one], N[one] - N[other]) > 0
        return np.where(inwards, turned, -turned)

    def _creased(self, X):
        turned, share = self._turned_in(X), np.zeros(len(self.G))
        folded = np.where(turned > 0, turned, self.rim - turned)
        np.maximum.at(share, self.beside, np.interp(folded, TURNED, (0, 1))[:, None])
        return share

    def measure(self, P):
        X, count = P[self.points], len(self.figure.F)
        looks = gpu.looks(P, self.figure.F, self.views, STEP)
        seen = sum(np.bincount(face[~behind], minlength=count) for face, behind in looks)[self.own] * STEP**2 * 1e4
        drawn = np.interp((self._long(X) / self.long).max(axis=0), DRAWN, (0, 1))
        shares = {"creased": self._creased(X), "stretched": drawn}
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

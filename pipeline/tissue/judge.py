"""What a place that a region came to rest in is judged by (ADR 46, specification 4): volumes, elements, contact, ends
and sections, each beside its limit. It asks the solved surface and elements alone, not how they came about.
"""

import json

import numpy as np

from ..paths import BUILD
from . import cells, measure, region, solve

# limits of the specification, not to be moved to pass
VOLUME = 0.02  # of a muscle's belly, on its surface and in its elements
ELEMENT = 0.08  # of |J - 1|, 99th percentile of the worst muscle, by volume at rest
SLIP = 0.0002  # metres of an end off its bone
SECTIONS = 0.1, 0.3, 0.5, 0.7, 0.9  # shares of the way along a belly


def _percentile(values, weight, share):
    order = np.argsort(values)
    over = np.cumsum(weight[order])
    return float(values[order][np.searchsorted(over, share * over[-1])])


def judge(own, place):
    """What one place is like: {name: number}, with the muscle or pair where it is worst."""
    s, names = own.system, own.names
    s.begin(place.given)
    T = own.matrices(region.spec_of(own.turns, place.angles))
    P, count = s.points(place.x, T), len(s.softs) + len(s.bones)
    kept = (measure.volumes(s.on, P, count)[: len(names)] / measure.volumes(s.on, s.rest, count)[: len(names)]) - 1
    J, w = cells.volumes(s.cells, place.x)[0], s.cells.volume
    inner, off, least = [], [], []
    for a, b in zip(s.first_cell, s.first_cell[1 : len(names) + 1]):
        on = w[a:b] > 0
        inner.append(float((J[a:b][on] * w[a:b][on]).sum() / w[a:b][on].sum()) - 1)
        off.append(_percentile(np.abs(J[a:b][on] - 1), w[a:b][on], 0.99))
        least.append(float(J[a:b][on].min()))
    crossed = measure.between(s.on, measure.crossings(s.on, P))  # what is asked for contact and still passes through
    every = [b.name for b in [*s.softs, *s.bones]]
    worst = lambda values: int(np.argmax(np.abs(values)))  # noqa: E731
    r = place.report
    return {
        "angles": place.angles, "load": place.load, "reached": place.reached, "given": len(place.given),
        "volume": float(kept[worst(kept)]), "volume of": names[worst(kept)],
        "inner volume": inner[worst(inner)], "inner volume of": names[worst(inner)],
        "element": max(off), "element of": names[int(np.argmax(off))],
        "least J": min(least), "least J of": names[int(np.argmin(least))],
        "crossings": int(sum(crossed.values())),
        "crossing": sorted(f"{every[a]} - {every[b]}" for a, b in crossed)[:6],
        "gap": r.gap, "slip": r.slip, "residual": float(r.residual), "move": r.move, "steps": r.steps,
        "seconds": r.seconds, "why": r.why,
    }  # fmt: skip


def passes(row):
    """The names of what a judged place fails."""
    fails = [] if row["reached"] and not row["given"] else ["not reached" if not row["reached"] else "contact given up"]
    fails += ["volume"] if max(abs(row["volume"]), abs(row["inner volume"])) > VOLUME else []
    fails += ["elements"] if row["element"] > ELEMENT or row["least J"] <= 0 else []
    fails += ["crossings"] if row["crossings"] else []
    return fails + (["ends"] if row["slip"] > SLIP else [])


def sections(own, place, muscle, count=SECTIONS, at_rest=False):
    """The cross-sections of a belly in a place: at each share of its midline (by the potential of its fibres, of the
    flesh alone) the area, the two axes, the fibres' stretch and the mean J."""
    k = own.names.index(muscle)
    s, box, way = own.system, own.cages[muscle], own.fibres[muscle]
    x = (s.X if at_rest else place.x)[s.of_soft[k]]
    tets, phi, w = box.corners[:, cells.KUHN], way.potential, box.filled
    on = (w > 0) & way.clear & (way.tendon < 0.5)
    c, t = np.nonzero(on)
    nodes = tets[c, t]
    level = phi[nodes].mean(1)
    low, high = np.nanpercentile(level, [2, 98])
    own_cells = cells.Cells(box.X, box.corners, w, *(np.zeros(shape) for shape in _shapes(len(box.corners))))
    F = cells.gradients(own_cells, x)[c, t]
    m, X = way.direction[c, t], x[nodes].mean(1)
    J, y = np.linalg.det(F), np.einsum("nij,nj->ni", F, m)
    stretch, along = np.linalg.norm(y, axis=1), y / np.linalg.norm(y, axis=1, keepdims=True)
    out = []
    for share in count:
        wide = 0.05 * (high - low)
        near = np.abs(level - (low + share * (high - low))) < wide
        v = w[c, t][near] * J[near]
        if near.sum() < 4:
            out.append(None)
            continue
        axis = (along[near] * v[:, None]).sum(0)
        axis /= np.linalg.norm(axis)
        middle = (X[near] * v[:, None]).sum(0) / v.sum()
        off = X[near] - middle
        flat = off - (off @ axis)[:, None] * axis
        spread = np.linalg.eigvalsh((flat * v[:, None]).T @ flat / v.sum())
        # a slab of tissue between two levels of the potential: its volume over its thickness along the belly
        steep = np.abs(_slope(phi, own_cells, x, c, t)[near] @ axis)
        thick = float((2 * wide / np.maximum(steep, 1e-9) * v).sum() / v.sum())
        mean = lambda q: float((q[near] * v).sum() / v.sum())  # noqa: B023, E731
        out.append({"at": share, "area": float(v.sum()) / thick, "axes": (4 * np.sqrt(spread[1:])).tolist(),
                    "stretch": mean(stretch), "J": mean(J), "middle": middle.tolist()})  # fmt: skip
    return out


def _shapes(c):
    return (c, 6, 3, 3), (c, 6, 2, 3), (c, 6, 2), (c,), (c,)


def _slope(phi, own, x, c, t):
    """The gradient of a potential in the posed elements."""
    tets = own.corners[:, cells.KUHN][c, t]
    edges = x[tets[:, 1:]] - x[tets[:, :1]]
    return np.linalg.solve(edges, (phi[tets[:, 1:]] - phi[tets[:, :1]])[..., None])[..., 0]


def table(name, log=print):
    """Judges every kept place of a region, writes build/tissue/<region>/judged.json and tells it line by line."""
    own, found = solve.kept_places(name)
    rows = []
    for place in sorted((p for p in found.values() if p.source), key=lambda p: (str(p.load), p.angles)):
        rows.append(judge(own, place))
        r, fails = rows[-1], passes(rows[-1])
        said = [f"volume {r['volume'] * 100:+.2f} % {r['volume of']:18.18s}",
                f"elements {r['element'] * 100:.1f} % {r['element of']:18.18s}", f"least J {r['least J']:.2f}",
                f"crossings {r['crossings']}", f"slip {r['slip'] * 1e3:.3f} mm"]  # fmt: skip
        said.append("FAILS: " + ", ".join(fails) if fails else "passes")
        log(f"  {name} {solve.named(place.id):26s} {' '.join(said)}")
    (BUILD / "tissue" / name / "judged.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    log(f"{name}: {sum(not passes(r) for r in rows)} of {len(rows)} places pass")
    return rows

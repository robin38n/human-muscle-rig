"""What a place that a region came to rest in is judged by (ADR 64, specification 4): volumes, elements, contact, ends
and sections, each beside its limit. It asks the solved surface and elements alone, not how they came about. And what an
app shows of it (`shown`), beside what it showed before.
"""

import json

import numpy as np

from .. import kept, model, pose
from ..forms import spec_of
from ..paths import BODY, BUILD
from . import cells, expel, fibres, measure, solve

# limits of the specification, not to be moved to pass
VOLUME = 0.02  # of a muscle's belly, on its surface and in its elements
ELEMENT = 0.08  # of |J - 1|, 99th percentile of the worst muscle, by volume at rest
SLIP = 0.0002  # metres of an end off its bone
ARRIVE = 0.99  # share of a muscle's fibres that get from one end to the other
SECTIONS = 0.1, 0.3, 0.5, 0.7, 0.9  # shares of the way along a belly


def _percentile(values, weight, share):
    order = np.argsort(values)
    over = np.cumsum(weight[order])
    return float(values[order][np.searchsorted(over, share * over[-1])])


def judge(own, place):
    """What one place is like: {name: number}, with the muscle or pair where it is worst."""
    s, names = own.system, own.names
    # A release on the way may have been in a joint that is now open. Only permanent ties
    # excuse a crossing here. Count the releases separately, at the place they were made.
    s.begin()
    angles = place.angles
    if not place.reached and place.source:  # its bones got no further than it did
        angles = [(1 - place.report.at) * a + place.report.at * b for a, b in zip(place.source[0], angles)]
    T = own.matrices(angles)
    s.cover(own.shut(T))
    P, count = s.points(place.x, T), len(s.softs) + len(s.bones)
    kept = (measure.volumes(s.on, P, count)[: len(names)] / measure.volumes(s.on, s.rest, count)[: len(names)]) - 1
    J, w = cells.volumes(s.cells, place.x)[0], s.cells.volume
    inner, off, least = [], [], []
    for name, a, b in zip(names, s.first_cell, s.first_cell[1:]):
        on = w[a:b] > 0
        flesh = on & (own.gives[name] == 1)[:, None]  # and not what stands for the capsule of a joint
        inner.append(float((J[a:b][on] * w[a:b][on]).sum() / w[a:b][on].sum()) - 1)
        off.append(_percentile(np.abs(J[a:b][flesh] - 1), w[a:b][flesh], 0.99))
        least.append(float(J[a:b][on].min()))
    through = measure.crossings(s.on, P)  # what is asked for contact and still passes through
    # told apart: where bones lie in each other, or all but do, there is no room for flesh
    joints = expel.at_joints(s.on, P, through, s.yields, own.shut(T, "parted"), own.shut(T, "tight"))
    crossed = measure.between(s.on, through[~joints])
    every = [b.name for b in [*s.softs, *s.bones]]
    worst = lambda values: int(np.argmax(np.abs(values)))  # noqa: E731
    # an end that lies in a joint with all of its points is held by none of them, and how far it slid is told apart too
    lies, slid = np.linalg.norm(P[s.bonds[:, 0]] - P[s.bonds[:, 1]], axis=1), {}
    for end in np.unique(s.ends[s.on.body[s.bonds[:, 0]] < len(names)]):
        of = s.ends == end
        if not s.core[of].any():
            point, anchor = s.bonds[np.flatnonzero(of)[0], :2]
            slid[f"{every[s.on.body[point]]} on {every[s.on.body[anchor]]}"] = float(np.median(lies[of]))
    r = place.report
    return {
        "angles": place.angles, "load": place.load, "reached": place.reached,
        "given": sum(not one.joint for one in place.given), "given in joints": sum(one.joint for one in place.given),
        "volume": float(kept[worst(kept)]), "volume of": names[worst(kept)],
        "inner volume": inner[worst(inner)], "inner volume of": names[worst(inner)],
        "element": max(off), "element of": names[int(np.argmax(off))],
        "least J": min(least), "least J of": names[int(np.argmin(least))],
        "corners": measure.corners(s.on.edges, s.start, names, s.rest, P),
        "crossings": int(sum(crossed.values())),
        "crossing": sorted(f"{every[a]} - {every[b]}" for a, b in crossed), "at joints": int(joints.sum()),
        "slid in joints": max(slid.values(), default=0.0), "slid of": max(slid, key=slid.get, default=""),
        "gap": r.gap, "slip": r.slip, "residual": float(r.residual), "move": r.move, "steps": r.steps,
        "seconds": r.seconds, "why": r.why, "at": r.at, "where": r.where,
        "released": sorted({" - ".join(one.bodies) for one in place.given if not one.joint}),
    }  # fmt: skip


def passes(row):
    """The names of what a judged place fails."""
    fails = [] if row["reached"] and not row["given"] else ["not reached" if not row["reached"] else "contact given up"]
    fails += ["volume"] if max(abs(row["volume"]), abs(row["inner volume"])) > VOLUME else []
    fails += ["elements"] if row["element"] > ELEMENT or row["least J"] <= 0 else []
    fails += ["crossings"] if row["crossings"] else []
    return fails + (["ends"] if row["slip"] > SLIP else [])


def sections(own, place, muscle, shares=SECTIONS, at_rest=False):
    """The cross-sections of a belly in a place: at each share of its midline, by the potential of its fibres within the
    flesh, the area and the two axes of the visible surface, and of the elements there the fibres' stretch and J."""
    k = own.names.index(muscle)
    s, box, way = own.system, own.cages[muscle], own.fibres[muscle]
    x = (s.X if at_rest else place.x)[s.of_soft[k]]
    c, t = np.nonzero((box.filled > 0) & way.clear & (way.tendon < 0.5))
    nodes, w = box.corners[:, cells.KUHN][c, t], box.filled[c, t]
    level, X0, X = way.potential[nodes].mean(1), box.X[nodes], x[nodes]
    edges = [np.swapaxes(q[:, 1:] - q[:, :1], 1, 2) for q in (X0, X)]
    F = edges[1] @ np.linalg.inv(edges[0])
    J, along = np.linalg.det(F), np.einsum("nij,nj->ni", F, way.direction[c, t])
    stretch = np.linalg.norm(along, axis=1)
    P = np.einsum("pk,pki->pi", box.share, x[box.nodes])  # the visible surface
    low, high = _percentile(level, w, 0.02), _percentile(level, w, 0.98)
    out = []
    for share in shares:
        near = np.abs(level - (low + share * (high - low))) < 0.06 * (high - low)
        v = w[near] * J[near]
        axis = (along[near] * v[:, None]).sum(0)
        axis /= np.linalg.norm(axis)
        middle = (X[near].mean(1) * v[:, None]).sum(0) / v.sum()
        area, axes = _cut(P, own.half.soft[muscle][1], middle, axis)
        mean = lambda q: float((q[near] * v).sum() / v.sum())  # noqa: B023, E731
        out.append({"at": share, "area": area, "axes": axes, "stretch": mean(stretch), "J": mean(J),
                    "middle": middle.tolist()})  # fmt: skip
    return out


def _cut(P, F, middle, axis):
    """(area, the lengths of the two axes of an ellipse that spreads as it does) of a closed surface cut by a plane."""
    side = np.cross(axis, np.eye(3)[np.abs(axis).argmin()])
    side /= np.linalg.norm(side)
    flat = np.stack([side, np.cross(axis, side)])
    height = (P - middle) @ axis
    H, V = height[F], (P - middle)[F] @ flat.T
    ends = []
    for a in range(3):  # where each side of a face passes through the plane, upwards or downwards
        b = (a + 1) % 3
        up = (H[:, a] < 0) & (H[:, b] >= 0)
        down = (H[:, a] >= 0) & (H[:, b] < 0)
        t = np.divide(H[:, a], H[:, a] - H[:, b], out=np.zeros(len(F)), where=up | down)
        ends.append((up, down, V[:, a] + t[:, None] * (V[:, b] - V[:, a])))
    cut = np.any([up for up, *_ in ends], axis=0)
    p = sum(np.where(up[:, None], at, 0) for up, _, at in ends)[cut]
    q = sum(np.where(down[:, None], at, 0) for _, down, at in ends)[cut]
    turn = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    area = turn.sum() / 2
    first = ((p + q) * turn[:, None]).sum(0) / 6
    second = np.einsum("n,nij->ij", turn, _outer(p, p) + _outer(q, q) + _outer(p + q, p + q)) / 24
    spread = second / area - np.outer(first, first) / area**2
    return float(abs(area)), (4 * np.sqrt(np.maximum(np.linalg.eigvalsh(spread), 0))).tolist()


def _outer(a, b):
    return a[:, :, None] * b[:, None, :]


def arrive(own, muscle, count=400):
    """The share of the fibres that get from one end of a muscle to the other, begun at its origin as densely as they
    lie there."""
    box, way = own.cages[muscle], own.fibres[muscle]
    cube, tet = np.nonzero((box.filled > 0) & way.clear)
    nodes = box.corners[cube[:, None], cells.KUHN[tet]]
    first = np.flatnonzero(way.potential[nodes].min(1) <= 0)  # those with a corner on the origin
    flow, rng = (box.filled * way.slope)[cube, tet][first], np.random.default_rng(0)
    some = nodes[first[rng.choice(len(first), count, p=flow / flow.sum())]]
    begin = np.einsum("pk,pki->pi", rng.dirichlet(np.ones(4), count), box.X[some])
    return float(np.mean([end for _, end, _ in fibres.lines(box, way, begin)]))


def _failure(row, fails):
    """Include the failing measure even when the visible surface and the inner elements disagree."""
    detail = [", ".join(fails)]
    if row["why"]:
        detail.append(row["why"])
    if abs(row["inner volume"]) > VOLUME:
        detail.append(f"inner volume {row['inner volume']:+.2%} {row['inner volume of']}")
    detail.extend(row["crossing"] + row["released"])
    if "ends" in fails and "slip" in row["where"]:
        detail.append(" - ".join(row["where"]["slip"]))
    detail.extend(
        [
            f"step {row['steps']} at {row['at']:.3f}",
            f"residual {row['residual']:.3g}",
            f"move {row['move']:.3g}",
            f"gap {row['gap'] * 1e3:.4f} mm",
        ]
    )
    return "FAILS: " + "; ".join(detail)


def review(own, place, checked=None):
    """Reuse a judgment only within one run and only while both the inputs and the result are the same."""
    if checked is None or not place.key:
        return judge(own, place)
    key = kept.key(place.key, place.id, place.x, place.report, place.given)
    if key not in checked:
        checked[key] = judge(own, place)
    return checked[key]


def describe(name, place, r, fails):
    said = [f"volume {r['volume'] * 100:+.2f} % {r['volume of']}",
            f"elements {r['element'] * 100:.1f} % {r['element of']}",
            f"least J {r['least J']:.4f} {r['least J of']}",
            f"crossings {r['crossings']}", f"slip {r['slip'] * 1e3:.3f} mm"]  # fmt: skip
    said.append(f"in joints {r['at joints']} crossings")
    said += [f"and {r['slid of']} {r['slid in joints'] * 1e3:.2f} mm off"] * bool(r["slid of"])
    said.append(_failure(r, fails) if fails else "passes")
    return f"{BODY} {name} {solve.named(place.id):26s} {' '.join(said)}"


def table(name, log=print, checked=None):
    """Judges every kept place of a region and the fibres of its muscles, writes build/tissue/<region>/judged.json and
    tells it line by line."""
    own, found = solve.kept_places(name)
    ways, rows = {muscle: arrive(own, muscle) for muscle in own.names}, []
    lost = [f"{muscle} {share * 100:.1f} %" for muscle, share in ways.items() if share < ARRIVE]
    log(f"  {name}: at least {ARRIVE * 100:.0f} % of the fibres get to the other end in "
        f"{len(ways) - len(lost)} of {len(ways)} muscles{', not in ' * bool(lost)}{', '.join(lost)}")  # fmt: skip
    for place in sorted((p for p in found.values() if p.source), key=lambda p: (str(p.load), p.angles)):
        rows.append(review(own, place, checked))
        r, fails = rows[-1], passes(rows[-1])
        log("  " + describe(name, place, r, fails))
    (BUILD / "tissue" / name / "judged.json").write_text(
        json.dumps({"body": BODY, "places": rows, "fibres that arrive": ways}, indent=1), encoding="utf-8"
    )
    log(f"{name}: {sum(not passes(r) for r in rows)} of {len(rows)} places pass")
    return rows


def _posed(own, m, angles):
    """The points of a region's surfaces as the model `m` shows them in a pose: the muscles by their weights and shapes,
    the bones, and the made up sleeves where nothing meets them."""
    s, M = own.system, pose.matrices(m.skeleton, spec_of(own.turns, angles))
    P = s.points(s.X, own.half.bone_matrices(own.bones, M))
    P[s.start[len(own.names)] : s.soft_points] = np.nan
    for i in m.instances:
        if i.structure.id in own.names and i.side != "l":
            layer, k = m.layers[i.structure.layer], own.names.index(i.structure.id)
            P[s.start[k] : s.start[k + 1]] = pose.skinned(layer, M, np.flatnonzero(layer.cell == i.cell))
    return P


def shown(name, m, log=print):
    """Judges what the model `m` shows in every pose a region was worked out in, beside what it shows without anything
    of the tissue: volumes, what passes through what and how deep, ends off their bones. Writes
    build/tissue/<region>/shown.json."""
    own, found = solve.kept_places(name)
    s, rows, before = own.system, [], model.untouched(m)
    count, sleeves = len(s.softs) + len(s.bones), range(len(own.names), len(s.softs))
    bonds = s.bonds[s.core]
    every = [b.name for b in [*s.softs, *s.bones]]
    rest = {key: _posed(own, figure, (0.0,) * len(own.turns)) for key, figure in (("before", before), ("now", m))}
    for angles in sorted({p.angles for p in found.values()}):
        T = own.matrices(angles)
        s.cover(own.shut(T))
        room = own.shut(T, "parted"), own.shut(T, "tight")
        for key, figure in (("before", before), ("now", m)):
            P = _posed(own, figure, angles)
            volumes = (measure.volumes(s.on, q, count)[: len(own.names)] for q in (P, rest[key]))
            kept = np.divide(*volumes) - 1
            through = measure.crossings(s.on, np.where(np.isnan(P), 1e3, P))
            through = through[~expel.at_joints(s.on, P, through, s.yields, *room)]
            pairs = {pair: n for pair, n in measure.between(s.on, through).items() if not set(pair) & set(sleeves)}
            deep = {pair: d for pair, d in measure.depths(s.on, P, through).items() if not set(pair) & set(sleeves)}
            worst, k = max(deep, key=deep.get, default=None), int(np.abs(kept).argmax())
            off = np.linalg.norm(P[bonds[:, 0]] - P[bonds[:, 1]], axis=1)
            rows.append({
                "angles": angles, "model": key, "volume": float(kept[k]), "volume of": own.names[k],
                "crossings": int(sum(pairs.values())), "deepest": deep[worst] if worst else 0.0,
                "deepest at": f"{every[worst[0]]} in {every[worst[1]]}" if worst else "",
                "corners": measure.corners(s.on.edges, s.start, own.names, rest[key], P),
                "ends off": float(off.max(initial=0.0)),
            })  # fmt: skip
        a, b = rows[-2:]
        log(f"  {name} {' '.join(f'{q:g}' for q in angles):16s} volume {a['volume'] * 100:+.0f} -> "
            f"{b['volume'] * 100:+.1f} % {b['volume of']}, through others {a['crossings']} -> {b['crossings']} edges, "
            f"{a['deepest'] * 1e3:.1f} -> {b['deepest'] * 1e3:.1f} mm {b['deepest at']}, "
            f"ends {a['ends off'] * 1e3:.2f} -> {b['ends off'] * 1e3:.2f} mm")  # fmt: skip
    (BUILD / "tissue" / name / "shown.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows

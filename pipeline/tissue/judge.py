import copy
import json

import numpy as np

from .. import kept, model, pose
from ..forms import extended, spec_of
from ..paths import BODY, BUILD
from . import cells, equilibrium, expel, fibres, fronts, measure, solve

VOLUME = 0.02
ELEMENT = 0.08
SLIP = 0.0002
ARRIVE = 0.99
CALF = ("gastrocnemius_medial", "gastrocnemius_lateral", "soleus")
SECTIONS = 0.1, 0.3, 0.5, 0.7, 0.9
STRICT = equilibrium.FORCE / 100, 1e-7


def _percentile(values, weight, share):
    order = np.argsort(values)
    over = np.cumsum(weight[order])
    return float(values[order][np.searchsorted(over, share * over[-1])])


def _stretch(gradient, volume, first, names):
    count = first[len(names)]
    F, on = gradient[:count], volume[:count] > 0
    squared = np.einsum("...ij,...ij->...", F, F)
    if not np.isfinite(squared[on]).all():
        return None
    cube, tet = np.nonzero(on & (3 * squared >= squared[on].max()))
    lengths = np.linalg.svd(F[cube, tet], compute_uv=False)
    k = lengths[:, 0].argmax()
    m = np.searchsorted(first, cube[k], side="right") - 1
    return {
        "muscle": names[m],
        "cube": int(cube[k] - first[m]),
        "tetrahedron": int(tet[k]),
        "principal stretches": lengths[k].tolist(),
    }


def _masks(own, T):
    return equilibrium.masks(own.shut, T)


def restore(own, place, T, P, masks=None):
    s = own.system
    s.begin()
    closed, parted, tight = _masks(own, T) if masks is None else masks
    s.tight = parted, tight
    joint = s.meet(closed, P)
    own.hold(place.r)
    s._hold()
    return joint


def _balance(own, place, T, P, masks):
    restore(own, place, T, P, masks)
    s = own.system
    state = s.state(place.x, s._looked(P))
    if state.gradient is None:
        return {"residual": np.inf}
    out = {"residual": s.residual(state)}

    def at(node):
        return [part.name for part, nodes in zip(s.softs, s.of_soft) if node in nodes]

    if not 0 <= out["residual"] <= STRICT[0] and s.free.any():
        length = np.linalg.norm(state.gradient, axis=1)
        node = int(np.where(s.free, length, -1).argmax())
        out["node"], out["structures"] = node, at(node)
    if 0 <= out["residual"] <= equilibrium.FORCE:
        try:
            s._stiffened(state, place.x, P, True)
            step = np.abs(s._solved(-state.gradient))
            out["move"] = float(step.max()) / s.length
            if not 0 <= out["move"] <= STRICT[1]:
                node = int(step.argmax() // 3)
                out["move node"], out["move structures"] = node, at(node)
        except (fronts.NotPositive, np.linalg.LinAlgError):
            out["move"] = np.inf
    return out


def judge(own, place):
    r = place.report
    if not place.reached and r.at == 0 and not r.steps and r.why.startswith("no room"):
        return {
            "angles": place.angles, "load": place.load, "reached": False, "blocked": True,
            "why": r.why, "at": r.at, "steps": r.steps, "seconds": r.seconds, "where": r.where,
            "residual": r.residual, "move": r.move, "gap": r.gap, "slip": None, "volume": None,
            "inner volume": None, "element": None, "least J": None, "corners": None, "crossings": None, "stretch": None,
        }  # fmt: skip
    s, names = own.system, own.names
    s.begin()
    angles = place.angles
    if not place.reached and place.source:
        angles = [(1 - place.report.at) * a + place.report.at * b for a, b in zip(place.source[0], angles)]
    T = own.matrices(angles)
    masks = _masks(own, T)
    s.cover(masks[0])
    P, count = s.points(place.x, T), len(s.softs) + len(s.bones)
    kept = (measure.volumes(s.on, P, count)[: len(names)] / measure.volumes(s.on, s.rest, count)[: len(names)]) - 1
    gradient, w = cells.gradients(s.cells, place.x), s.cells.volume
    J = np.linalg.det(gradient)
    inner, off, least = [], [], []
    for name, a, b in zip(names, s.first_cell, s.first_cell[1:]):
        on = w[a:b] > 0
        flesh = on & (own.gives[name] == 1)[:, None]
        inner.append(float((J[a:b][on] * w[a:b][on]).sum() / w[a:b][on].sum()) - 1)
        off.append(_percentile(np.abs(J[a:b][flesh] - 1), w[a:b][flesh], 0.99))
        least.append(float(J[a:b][on].min()))
    through = measure.crossings(s.on, P)
    joints = expel.at_joints(s.on, P, through, s.yields, *masks[1:])
    crossed = measure.between(s.on, through[~joints])
    every = [b.name for b in [*s.softs, *s.bones]]
    worst = lambda values: int(np.argmax(np.abs(values)))  # noqa: E731
    lies, slid = np.linalg.norm(P[s.bonds[:, 0]] - P[s.bonds[:, 1]], axis=1), {}
    for end in np.unique(s.ends[s.on.body[s.bonds[:, 0]] < len(names)]):
        of = s.ends == end
        if not s.core[of].any():
            point, anchor = s.bonds[np.flatnonzero(of)[0], :2]
            slid[f"{every[s.on.body[point]]} on {every[s.on.body[anchor]]}"] = float(np.median(lies[of]))
    balance = _balance(own, place, T, P, masks) if place.stands and not crossed else None
    return {
        "angles": place.angles, "load": place.load, "reached": place.reached,
        "restored": balance,
        "given": sum(not one.joint for one in place.given), "given in joints": sum(one.joint for one in place.given),
        "volume": float(kept[worst(kept)]), "volume of": names[worst(kept)],
        "inner volume": inner[worst(inner)], "inner volume of": names[worst(inner)],
        "element": max(off), "element of": names[int(np.argmax(off))],
        "least J": min(least), "least J of": names[int(np.argmin(least))],
        "stretch": _stretch(gradient, w, s.first_cell, names),
        "corners": measure.corners(s.on.edges, s.start, names, s.rest, P),
        "crossings": int(sum(crossed.values())),
        "crossing": sorted(f"{every[a]} - {every[b]}" for a, b in crossed), "at joints": int(joints.sum()),
        "slid in joints": max(slid.values(), default=0.0), "slid of": max(slid, key=slid.get, default=""),
        "gap": r.gap, "slip": r.slip, "residual": float(r.residual), "move": r.move, "steps": r.steps,
        "seconds": r.seconds, "why": r.why, "at": r.at, "where": r.where,
        "released": sorted({" - ".join(one.bodies) for one in place.given if not one.joint}),
    }  # fmt: skip


def passes(row, *, stricter=False):
    if not row["reached"] and row.get("blocked"):
        return ["not reached"]
    fails = [] if row["reached"] and not row["given"] else ["not reached" if not row["reached"] else "contact given up"]
    if not (abs(row["volume"]) <= VOLUME and abs(row["inner volume"]) <= VOLUME):
        fails.append("volume")
    if not (0 <= row["element"] <= ELEMENT and 0 < row["least J"] < np.inf):
        fails.append("elements")
    if row["crossings"]:
        fails.append("crossings")
    if not 0 <= row["slip"] <= SLIP:
        fails.append("ends")
    force, move = STRICT if stricter else (equilibrium.FORCE, equilibrium.MOVE)
    if row["reached"] and not 0 <= row["residual"] <= force:
        fails.append("residual")
    if (balance := row.get("restored")) is not None:
        if (value := balance["residual"]) is None or not 0 <= value <= force:
            fails.append("restored residual")
        elif (value := balance.get("move")) is None or not 0 <= value <= move:
            fails.append("restored move")
    if row["reached"] and not 0 <= row["move"] <= move:
        fails.append("move")
    return fails


def restored(own, place):
    row = judge(own, place)
    return row.get("restored") is not None and not passes(row)


def sections(own, place, muscle, shares=SECTIONS, at_rest=False):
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
    P = np.einsum("pk,pki->pi", box.share, x[box.nodes])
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
    side = np.cross(axis, np.eye(3)[np.abs(axis).argmin()])
    side /= np.linalg.norm(side)
    flat = np.stack([side, np.cross(axis, side)])
    height = (P - middle) @ axis
    H, V = height[F], (P - middle)[F] @ flat.T
    ends = []
    for a in range(3):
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
    box, way = own.cages[muscle], own.fibres[muscle]
    cube, tet = np.nonzero((box.filled > 0) & way.clear)
    nodes = box.corners[cube[:, None], cells.KUHN[tet]]
    first = np.flatnonzero(way.potential[nodes].min(1) <= 0)
    flow, rng = (box.filled * way.slope)[cube, tet][first], np.random.default_rng(0)
    some = nodes[first[rng.choice(len(first), count, p=flow / flow.sum())]]
    begin = np.einsum("pk,pki->pi", rng.dirichlet(np.ones(4), count), box.X[some])
    return float(np.mean(fibres.arrivals(copy.copy(box), way, begin)))


def short_of_end(ways):
    return [m for m in CALF if m in ways and not ARRIVE <= ways[m] <= 1]


def _failure(row, fails):
    detail = [", ".join(fails)]
    if row["why"]:
        detail.append(row["why"])
    if not abs(row["inner volume"]) <= VOLUME:
        detail.append(f"inner volume {row['inner volume']:+.2%} {row['inner volume of']}")
    detail.extend(row["crossing"] + row["released"])
    if "ends" in fails and "slip" in row["where"]:
        detail.append(" - ".join(row["where"]["slip"]))
    if "restored residual" in fails:
        balance = row["restored"]
        value = balance["residual"]
        detail.append(f"after restoring forces {value:.3g}" if value is not None else "non-finite restored forces")
        if "node" in balance:
            detail.append(f"node {balance['node']} {', '.join(balance['structures'])}")
    if "restored move" in fails:
        balance = row["restored"]
        value = balance.get("move")
        detail.append(f"step after restoring forces {value:.3g}" if value is not None else "no restored step")
        if "move node" in balance:
            detail.append(f"node {balance['move node']} {', '.join(balance['move structures'])}")
    detail.extend(
        [
            f"step {row['steps']} at {row['at']}",
            f"residual {row['residual']:.3g}",
            f"move {row['move']:.3g}",
            f"gap {row['gap'] * 1e3:.4f} mm",
        ]
    )
    return "FAILS: " + "; ".join(detail)


def review(own, place, checked=None):
    if checked is None or not place.key:
        return judge(own, place)
    key = kept.key(place.key, place.id, place.x, place.r, place.report, place.given)
    if key not in checked:
        checked[key] = judge(own, place)
    return checked[key]


def describe(name, place, r, fails):
    if r.get("blocked"):
        return (f"{BODY} {name} {solve.named(place.id):26s} FAILS: not reached; {r['why']}; step 0; "
                "residual, least J and gap not measured")  # fmt: skip
    said = [f"volume {r['volume'] * 100:+.2f} % {r['volume of']}",
            f"elements {r['element'] * 100:.1f} % {r['element of']}",
            f"least J {r['least J']:.4g} {r['least J of']}",
            f"crossings {r['crossings']}", f"slip {r['slip'] * 1e3:.3f} mm"]  # fmt: skip
    if stretch := r.get("stretch"):
        said.append(f"peak stretch {stretch['principal stretches'][0]:.2f} {stretch['muscle']}")
    if (mid := r.get("edge midpoints")) and mid["maximum"] is not None:
        said.append(f"midpoint off {mid['maximum'] * 1e3:.2f} mm {mid['muscle']} ({mid['mapped']}/{mid['total']})")
    said.append(f"in joints {r['at joints']} crossings")
    said += [f"and {r['slid of']} {r['slid in joints'] * 1e3:.2f} mm off"] * bool(r["slid of"])
    said.append(_failure(r, fails) if fails else "passes")
    return f"{BODY} {name} {solve.named(place.id):26s} {' '.join(said)}"


def _record(value):
    if isinstance(value, dict):
        return {key: _record(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_record(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def table(name, log=print, checked=None, expected=None, activation=False):
    own, found = solve.kept_places(name)
    ways, rows = {muscle: arrive(own, muscle) for muscle in own.names}, []
    lost = [f"{muscle} {share:.2%}" for muscle, share in ways.items() if not ARRIVE <= share <= 1]
    log(f"  {name}: at least {ARRIVE * 100:.0f} % of the fibres get to the other end in "
        f"{len(ways) - len(lost)} of {len(ways)} muscles{', not in ' * bool(lost)}{', '.join(lost)}")  # fmt: skip
    targets = found if expected is None else dict.fromkeys(expected)
    places = [p for p in found.values() if p.source and p.id in targets]
    midpoints = None
    for place in sorted(places, key=lambda p: (str(p.load), p.angles)):
        r = review(own, place, checked)
        if r.get("corners"):
            midpoints = midpoints or measure.edge_midpoints(own)
            r = {**r, "edge midpoints": midpoints(place.x)}
        if activation and place.stands:
            r = {**r, "sections": {m: sections(own, place, m) for m in own.active}}
        rows.append(r)
        fails = passes(r)
        log("  " + describe(name, place, r, fails))
    missing = [{"angles": angles, "load": load} for angles, load in targets if (angles, load) not in found]
    for row in missing:
        log(f"  {BODY} {name} {solve.named((row['angles'], row['load']))}: FAILS: no result")
    failed = short_of_end(ways)
    if failed:
        log(f"  {BODY} {name} FAILS: fewer than {ARRIVE:.0%} of fibres verified in {', '.join(failed)}")
    report = _record({"body": BODY, "places": rows, "missing": missing, "fibres that arrive": ways,
                      "failed fibres": failed})  # fmt: skip
    file = "judged-activation.json" if activation else "judged.json"
    (BUILD / "tissue" / name / file).write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
    log(f"{name}: {sum(not passes(r) for r in rows)} of {len(rows) + len(missing)} places pass")
    return rows, failed


def _posed(own, m, angles):
    s, M = own.system, pose.matrices(m.skeleton, spec_of(own.turns, angles))
    P = s.points(s.X, own.half.bone_matrices(own.bones, M))
    P[s.start[len(own.names)] : s.soft_points] = np.nan
    for i in m.instances:
        if i.structure.id in own.names and i.side != "l":
            layer, k = m.layers[i.structure.layer], own.names.index(i.structure.id)
            target = P[s.start[k] : s.start[k + 1]]
            placed = pose.skinned(layer, M, np.flatnonzero(layer.cell == i.cell))
            if len(placed) != len(target):
                placed = extended(placed, own.divided[i.structure.id])
            target[:] = placed
    return P


def shown(name, m, log=print):
    own, found = solve.kept_places(name)
    s, rows, before = own.system, [], model.untouched(m)
    count, sleeves = len(s.softs) + len(s.bones), range(len(own.names), len(s.softs))
    bonds = s.bonds[s.core]
    every = [b.name for b in [*s.softs, *s.bones]]
    rest = {key: _posed(own, figure, (0.0,) * len(own.turns)) for key, figure in (("before", before), ("now", m))}
    for angles in sorted({p.angles for p in found.values()}):
        T = own.matrices(angles)
        closed, *room = _masks(own, T)
        s.cover(closed)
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

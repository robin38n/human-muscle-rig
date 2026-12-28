"""Whether a place comes out the same however it is worked out (ADR 46, specification 4.2): finer cubes, shorter steps,
a stricter rest, more of the body round it, the way back, and three times over. Each is told as how far the visible
surface is off, the 95th percentile over it and the most, and by how much the forces on the bones differ.
"""

import json

import numpy as np

from .. import forms, meshops
from ..paths import BUILD
from . import anatomy, equilibrium, measure, region, solve

SURFACE, REACTION = 0.0005, 0.05  # metres (95th percentile) and share of the forces that they may differ by
# what stands round a region for the proof that nothing it needs is left out
WIDER = {"arm": ["deltoid_anterior", "deltoid_lateral", "deltoid_posterior"], "leg": ["tibialis_posterior",
         "flexor_hallucis_longus", "flexor_digitorum_longus", "fibularis_longus", "fibularis_brevis"]}  # fmt: skip


def _walk(own, place, source=None, x=None, **steps):
    """Where the nodes come to rest in a place reached from rest, or from `source` with the nodes at x."""
    source = source or (tuple(0.0 for _ in own.turns), place[1])
    size = max(solve.far(place, source), 1e-9)
    given = {"step": min(solve.FIRST / size, 1.0), "most": min(solve.MOST / size, 1.0), "yielding": False} | steps
    own.system.begin()
    *_, (_, x, report) = own.system.follow(own.way(source, place), own.system.X if x is None else x, **given)
    return x, report


def _like(own, names, place, x):
    """(points of the muscles `names`, area of each, the forces on the bones) as they came to rest."""
    s, T = own.system, own.matrices(region.spec_of(own.turns, place[0]))
    P = s.points(x, T)
    parts = [slice(s.start[own.names.index(n)], s.start[own.names.index(n) + 1]) for n in names]
    X = [s.rest[part] for part in parts]
    area = [np.bincount(b.F.ravel(), np.repeat(meshops.face_areas(V, b.F) / 3, 3), len(V))
            for V, b in zip(X, (s.softs[own.names.index(n)] for n in names))]  # fmt: skip
    force = {bone: f for bone, (f, _) in s.reactions(x, T).items()}
    return np.concatenate([P[part] for part in parts]), np.concatenate(area), force


def prove(name, angles, log=print, what=("steps", "stricter", "back", "thrice", "wider", "finer")):
    """{proof: {how far off, whether it holds}} of one place of a region."""
    own, found = solve.kept_places(name)
    place = tuple(map(float, angles)), "reference"
    kept, spec, out = found[place], anatomy.table()["regions"][name], {}
    P, area, force = _like(own, own.names, place, kept.x)

    def tell(key, other, x, report, limit=(SURFACE, REACTION)):
        if not report.settled:
            out[key] = {"holds": False, "why": f"at {report.at:.3f} of the way: {report.why}"}
        else:
            Q, _, pushed = _like(other, own.names, place, x)
            most, bones = forms.off(P, Q, area), sorted(set(force) & set(pushed))
            size = sum(np.linalg.norm(force[b]) for b in bones)
            differ = sum(np.linalg.norm(force[b] - pushed[b]) for b in bones) / size
            out[key] = {"surface": most, "reactions": differ, "holds": most[0] <= limit[0] and differ <= limit[1]}
        row = out[key]
        said = row.get("why") or (f"surface {row['surface'][0] * 1e3:.3f} mm (95 %), {row['surface'][1] * 1e3:.2f} at "
                                  f"most, forces {row['reactions'] * 100:.2f} %")  # fmt: skip
        log(f"  {name} {solve.named(place)} {key:9s} {said} {'holds' if row['holds'] else 'FAILS'}")

    if "steps" in what:  # steps at most half as long
        half = solve.MOST / 2 / max(solve.far(place, (tuple(0.0 for _ in angles), "")), 1e-9)
        tell("steps", own, *_walk(own, place, most=min(half, 1.0), step=min(half / 16, 1.0)))
    if "stricter" in what:  # twice the steps and a hundredth of the forces left
        own.system.begin(kept.given)
        way = own.way(place, place)(1.0)
        own.system.cells.S, own.system.cells.a = way[1]
        x, report = own.system.settle(kept.x, way[0], 1.0, 2 * equilibrium.AFTER, equilibrium.FORCE / 100, 1e-7)
        tell("stricter", own, x, report, (0.0001, 0.01))
    if "back" in what:  # from the furthest place that was reached from it
        beyond = [p for p in found.values() if p.source == place and p.reached]
        if beyond:
            tell("back", own, *_walk(own, place, beyond[0].id, beyond[0].x))
    if "thrice" in what:
        xs = [_walk(own, place)[0] for _ in range(3)]
        same = all(np.array_equal(xs[0], x) for x in xs[1:])
        out["thrice"] = {"holds": same, "most": float(max(np.abs(xs[0] - x).max() for x in xs[1:]))}
        log(f"  {name} {solve.named(place)} thrice    {'bit for bit the same' if same else 'NOT the same'}")
    if "wider" in what and name in WIDER:
        more = {**spec, "soft": spec["soft"] + WIDER[name], "bones": [*spec["bones"], *_bones(WIDER[name], spec)]}
        other = solve.build(name, log=lambda *_: None, spec=more)
        tell("wider", other, *_walk(other, place))
    if "finer" in what:
        other = solve.build(name, log=lambda *_: None, side=spec["side"] / 2)
        tell("finer", other, *_walk(other, place))
    path = BUILD / "tissue" / name / f"proved_{solve.named(place)}.json"
    path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def _bones(names, spec):
    ends = anatomy.table()["ends"]
    asked = {b for n in names for end in ("from", "to") for b in ends[n][end]}
    return sorted(asked - set(spec["bones"]) - set(names))


def depth(own, place):
    """Metres by which a muscle's points lie inside another where contact is asked for, at most."""
    P = own.system.points(place.x, own.matrices(region.spec_of(own.turns, place.angles)))
    return max(measure.depths(own.system.on, P, measure.crossings(own.system.on, P)).values(), default=0.0)

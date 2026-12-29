"""Whether a place comes out the same however it is worked out (ADR 64, specification 4.2): finer cubes, shorter steps,
a stricter rest, more of the body round it, the way back, and three times over. Each is told as how far the visible
surface is off, the 95th percentile over it and the most, and by how much the forces on the bones differ.
"""

import dataclasses
import json

import numpy as np

from .. import forms, meshops
from ..paths import BODY, BUILD
from . import anatomy, equilibrium, measure, solve

SURFACE, REACTION = 0.0005, 0.05  # metres (95th percentile) and share of the forces that they may differ by
# what stands round a region for the proof that nothing it needs is left out
WIDER = {"arm": ["deltoid_anterior", "deltoid_lateral", "deltoid_posterior"], "leg": ["tibialis_posterior",
         "flexor_hallucis_longus", "flexor_digitorum_longus", "fibularis_longus", "fibularis_brevis"]}  # fmt: skip


def _walk(own, place, source=None, **steps):
    """The Place reached from rest, or from another, with no contact given up."""
    source = source or solve.at_rest(own, place[1])
    return solve.reach(own, place, source, **{"yielding": False} | steps)[0]


def _like(own, names, place):
    """(points of the muscles `names`, area of each, the forces on the bones) as they came to rest in a Place."""
    s, T = own.system, own.matrices(place.angles)
    P = s.points(place.x, T)
    s.begin(place.given)
    s.meet(own.shut(T), P)
    own.hold(place.r)
    parts = [slice(s.start[own.names.index(n)], s.start[own.names.index(n) + 1]) for n in names]
    X = [s.rest[part] for part in parts]
    area = [np.bincount(b.F.ravel(), np.repeat(meshops.face_areas(V, b.F) / 3, 3), len(V))
            for V, b in zip(X, (s.softs[own.names.index(n)] for n in names))]  # fmt: skip
    force = {bone: f for bone, (f, _) in s.reactions(place.x, T).items()}
    return np.concatenate([P[part] for part in parts]), np.concatenate(area), force


def _failed(place):
    """Where the solve stopped, even if a repeated run stopped at the very same nodes."""
    if place.stands:
        return ""
    r = place.report
    why = r.why or ("not reached" if not place.reached else "contact given up")
    lost = sorted({" - ".join(one.bodies) for one in place.given if not one.joint})
    reason = " ".join([why, *lost])
    return (f"{reason} at {r.at:.3f} of the way, step {r.steps}, residual {r.residual:.3g}, "
            f"least J {r.least_volume:.4f}, gap {r.gap * 1e3:.4f} mm, {r.where}")  # fmt: skip


def prove(name, angles, log=print, what=("steps", "stricter", "back", "thrice", "wider", "finer")):
    """{proof: {how far off, whether it holds}} of one place of a region."""
    own, found = solve.kept_places(name)
    place = tuple(map(float, angles)), "reference"
    kept, spec, out = found[place], anatomy.table()["regions"][name], {}
    label = f"{BODY} {name} {solve.named(place)}"
    path = BUILD / "tissue" / name / f"proved_{solve.named(place)}.json"
    if why := _failed(kept):
        log(f"  {label} reference FAILS {why}")
        out["reference"] = {"holds": False, "why": why}
        path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        return out
    P, area, force = _like(own, own.names, kept)

    def tell(key, other, came, limit=(SURFACE, REACTION)):
        if why := _failed(came):
            out[key] = {"holds": False, "why": why}
        else:
            Q, _, pushed = _like(other, own.names, came)
            most, bones = forms.off(P, Q, area), sorted(set(force) & set(pushed))
            size = sum(np.linalg.norm(force[b]) for b in bones)
            differ = sum(np.linalg.norm(force[b] - pushed[b]) for b in bones) / size
            out[key] = {"surface": most, "reactions": differ, "holds": most[0] <= limit[0] and differ <= limit[1]}
        row = out[key]
        said = row.get("why") or (f"surface {row['surface'][0] * 1e3:.3f} mm (95 %), {row['surface'][1] * 1e3:.2f} at "
                                  f"most, forces {row['reactions'] * 100:.2f} %")  # fmt: skip
        log(f"  {label} {key:9s} {said} {'holds' if row['holds'] else 'FAILS'}")

    if "steps" in what:  # steps at most half as long
        half = solve.MOST / 2 / max(solve.far(place, solve.at_rest(own, place[1]).id), 1e-9)
        tell("steps", own, _walk(own, place, most=min(half, 1.0), step=min(half / 16, 1.0)))
    if "stricter" in what:  # twice the steps and a hundredth of the forces left
        T = own.matrices(kept.angles)
        own.system.begin(kept.given)
        own.system.meet(own.shut(T), own.system.points(kept.x, T))
        own.hold(kept.r)
        given = 1.0, 2 * equilibrium.AFTER, equilibrium.FORCE / 100, 1e-7
        x, report = own.system.settle(kept.x, T, *given)
        tell("stricter", own, dataclasses.replace(kept, x=x, report=report), (0.0001, 0.01))
    if "back" in what:  # from the furthest place that was reached from it
        beyond = [p for p in found.values() if p.source == place and p.reached]
        if beyond:
            tell("back", own, _walk(own, place, max(beyond, key=lambda p: solve.far(p.id, place))))
    if "thrice" in what:
        xs = []
        for n in range(3):
            run = _walk(own, place)
            if why := _failed(run):
                out["thrice"] = {"holds": False, "why": f"run {n + 1} {why}"}
                log(f"  {label} thrice    FAILS {out['thrice']['why']}")
                break
            xs.append(run.x)
        else:
            same = all(np.array_equal(xs[0], x) for x in xs[1:])
            out["thrice"] = {"holds": same, "most": float(max(np.abs(xs[0] - x).max() for x in xs[1:]))}
            log(f"  {label} thrice    {'bit for bit the same' if same else 'NOT the same'}")
    if "wider" in what and name in WIDER:
        more = {**spec, "soft": spec["soft"] + WIDER[name], "bones": [*spec["bones"], *_bones(WIDER[name], spec)]}
        other = solve.build(name, log=lambda *_: None, spec=more)
        tell("wider", other, _walk(other, place))
    if "finer" in what:
        other = solve.build(name, log=lambda *_: None, side=spec["side"] / 2)
        tell("finer", other, _walk(other, place))
    path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def _bones(names, spec):
    ends = anatomy.table()["ends"]
    asked = {b for n in names for end in ("from", "to") for b in ends[n][end]}
    return sorted(asked - set(spec["bones"]) - set(names))


def depth(own, place):
    """Metres by which a muscle's points lie inside another where contact is asked for, at most."""
    P = own.system.points(place.x, own.matrices(place.angles))
    return max(measure.depths(own.system.on, P, measure.crossings(own.system.on, P)).values(), default=0.0)

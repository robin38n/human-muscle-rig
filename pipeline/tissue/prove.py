import dataclasses
import json

import numpy as np

from .. import forms, meshops
from ..paths import BODY, BUILD
from . import anatomy, equilibrium, judge, measure, solve

SURFACE, REACTION = 0.0005, 0.05
WIDER = {"arm": ["deltoid_anterior", "deltoid_lateral", "deltoid_posterior"], "leg": ["tibialis_posterior",
         "flexor_hallucis_longus", "flexor_digitorum_longus", "fibularis_longus", "fibularis_brevis"]}  # fmt: skip


def _walk(own, place, source=None, **steps):
    source = source or solve.at_rest(own, place[1])
    return solve.reach(own, place, source, **{"yielding": False} | steps)[0]


def _like(own, names, place):
    s, T = own.system, own.matrices(place.angles)
    P = s.points(place.x, T)
    s.begin()
    s.meet(own.shut(T), P)
    own.hold(place.r)
    parts = [slice(s.start[own.names.index(n)], s.start[own.names.index(n) + 1]) for n in names]
    X = [s.rest[part] for part in parts]
    area = [np.bincount(b.F.ravel(), np.repeat(meshops.face_areas(V, b.F) / 3, 3), len(V))
            for V, b in zip(X, (s.softs[own.names.index(n)] for n in names))]  # fmt: skip
    force = {bone: f for bone, (f, _) in s.reactions(place.x, T).items()}
    return np.concatenate([P[part] for part in parts]), np.concatenate(area), force


def _failed(name, own, place):
    if place.stands:
        row = judge.judge(own, place)
        fails = judge.passes(row)
        return judge.describe(name, place, row, fails) if fails else ""
    r = place.report
    why = r.why or ("not reached" if not place.reached else "contact given up")
    lost = sorted({" - ".join(one.bodies) for one in place.given if not one.joint})
    reason = " ".join([why, *lost])
    return (f"{reason} at {r.at:.3f} of the way, step {r.steps}, residual {r.residual:.3g}, "
            f"least J {r.least_volume:.4f}, gap {r.gap * 1e3:.4f} mm, {r.where}")  # fmt: skip


def _beyond(place, found):
    direction = np.asarray(place[0])
    length = direction @ direction
    if length == 0:
        return None
    best, source = 1.0, None
    for candidate in found.values():
        if candidate.source != place or candidate.load != place[1] or not candidate.stands:
            continue
        scale = direction @ candidate.angles / length
        if scale > best and np.allclose(candidate.angles, scale * direction):
            best, source = scale, candidate
    return source


def _compare(names, start, P, Q, area, force, pushed, limit):
    if missing := sorted(force.keys() - pushed.keys()):
        return {"holds": False, "why": "missing reactions for " + ", ".join(missing)}
    bones = sorted(force)
    size = sum(np.linalg.norm(force[b]) for b in bones)
    if not size or not np.isfinite(size):
        return {"holds": False, "why": "no finite nonzero reference for the reactions"}
    differ = float(sum(np.linalg.norm(force[b] - pushed[b]) for b in bones) / size)
    if not np.isfinite(differ) or not np.isfinite(P - Q).all():
        return {"holds": False, "why": "non-finite difference in positions or reactions"}
    by_name = {n: forms.off(P[a:b], Q[a:b], area[a:b]) for n, a, b in zip(names, start, start[1:])}
    worst = max(names, key=lambda n: by_name[n][0])
    most = by_name[worst][0], max(d[1] for d in by_name.values())
    return {
        "surface": most,
        "surface of": worst,
        "muscles": by_name,
        "reactions": differ,
        "holds": most[0] <= limit[0] and differ <= limit[1],
    }


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def prove(name, angles, log=print, what=("steps", "stricter", "back", "thrice", "wider", "finer")):
    own, found = solve.kept_places(name)
    place = tuple(map(float, angles)), "reference"
    kept, spec, out = found.get(place), anatomy.table()["regions"][name], {}
    label = f"{BODY} {name} {solve.named(place)}"
    path = BUILD / "tissue" / name / f"proved_{solve.named(place)}.json"
    why = _failed(name, own, kept) if kept is not None else "reference pose missing"
    if why:
        log(f"  {label} reference FAILS {why}")
        out["reference"] = {"holds": False, "why": why}
        path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        return out
    P, area, force = _like(own, own.names, kept)

    def tell(key, other, came, limit=(SURFACE, REACTION)):
        if why := _failed(name, other, came):
            out[key] = {"holds": False, "why": why}
        else:
            Q, _, pushed = _like(other, own.names, came)
            out[key] = _compare(own.names, own.system.start, P, Q, area, force, pushed, limit)
        row = out[key]
        said = row.get("why") or (
            f"{row['surface of']} {row['surface'][0] * 1e3:.3f} mm (95 %), "
            f"{row['surface'][1] * 1e3:.2f} at most, forces {row['reactions'] * 100:.2f} %"
        )
        log(f"  {label} {key:9s} {said} {'holds' if row['holds'] else 'FAILS'}")

    if "steps" in what:
        half = solve.MOST / 2 / max(solve.far(place, solve.at_rest(own, place[1]).id), 1e-9)
        tell("steps", own, _walk(own, place, most=min(half, 1.0), step=min(half / 16, 1.0)))
    if "stricter" in what:
        T = own.matrices(kept.angles)
        own.system.begin()
        own.system.meet(own.shut(T), own.system.points(kept.x, T))
        own.hold(kept.r)
        given = 1.0, 2 * equilibrium.AFTER, equilibrium.FORCE / 100, 1e-7
        x, report = own.system.settle(kept.x, T, *given)
        tell("stricter", own, dataclasses.replace(kept, x=x, report=report), (0.0001, 0.01))
    if "back" in what:
        source = _beyond(place, found)
        why = _failed(name, own, source) if source is not None else "no solved pose farther along the same movement"
        if why:
            out["back"] = {"holds": False, "why": why}
            log(f"  {label} back      {why} FAILS")
        else:
            tell("back", own, _walk(own, place, source))
            out["back"]["from"] = source.angles
    if "thrice" in what:
        most, differences = 0.0, set()
        for n in range(3):
            run = _walk(own, place)
            if why := _failed(name, own, run):
                out["thrice"] = {"holds": False, "why": f"run {n + 1} {why}"}
                log(f"  {label} thrice    FAILS {out['thrice']['why']}")
                break
            if n == 0:
                x, r = run.x.copy(), run.r.copy()
                continue
            if not _same(x, run.x):
                differences.add("node positions")
                most = max(most, float(np.abs(x - run.x).max()))
            if not _same(r, run.r):
                differences.add("fibre shortening")
        else:
            out["thrice"] = {"holds": not differences, "most": most}
            if differences:
                out["thrice"]["why"] = "different " + " and ".join(sorted(differences))
            log(f"  {label} thrice    {out['thrice'].get('why', 'bit for bit the same')}")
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
    P = own.system.points(place.x, own.matrices(place.angles))
    return max(measure.depths(own.system.on, P, measure.crossings(own.system.on, P)).values(), default=0.0)

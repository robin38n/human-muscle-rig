import json
from dataclasses import replace

import numpy as np

from .. import forms, meshops, parallel, pose, skin
from ..paths import BUILD, RIG
from . import anatomy, judge, region, rest, solve, transfer

MEANT, LARGEST = forms.MEANT, forms.LARGEST
SHAPES, OWN = 24, 8
HEEDED, HEED = 4, (0.5, 4.0)
FEW = 0.25
ENOUGH = 0.5
SPARE = 0.0002
LITTLE = 5e-5
FADES = 12


def dense(joints, weights, count):
    out = np.zeros((len(joints), count))
    np.add.at(out, (np.arange(len(joints))[:, None], joints), weights)
    return out


def before(m, structure):
    if structure in m.plain:
        return dense(*m.plain[structure], len(m.skeleton.names))
    own = next(i for i in m.instances if i.structure.id == structure and i.side != "l")
    layer = m.layers[own.structure.layer]
    mine = layer.cell == own.cell
    return dense(layer.joints[mine], layer.weights[mine], len(m.skeleton.names))


def _check_region(name, own, half, spec):
    if forms.skeleton_key(own.half.skeleton) != forms.skeleton_key(half.skeleton):
        raise ValueError(f"cannot fit {name}: skeleton changed since the solve")
    if list(own.names) != spec["soft"] or list(own.turns) != spec["turns"]:
        raise ValueError(f"cannot fit {name}: muscles or turns changed since the solve")
    now = anatomy.stilled(half, spec.get("still", {}))
    for muscle in [*own.names, *spec["beside"]]:
        if muscle not in own.half.soft or not all(
            np.array_equal(a, b) for a, b in zip(now.soft[muscle], own.half.soft[muscle])
        ):
            raise ValueError(f"cannot fit {name}: {muscle} changed since the solve")
    for bone in spec["bones"]:
        if now.parts(bone) != own.half.parts(bone):
            raise ValueError(f"cannot fit {name}: {bone} changed since the solve")
        for part in now.parts(bone):
            if not np.array_equal(now.weights[part], own.half.weights[part]) or not all(
                np.array_equal(a, b) for a, b in zip(now.bones[part], own.half.bones[part])
            ):
                raise ValueError(f"cannot fit {name}: {part} changed since the solve")


class Told:
    def __init__(self, name, half, checked=None, *, complete=False):
        self.own, found = solve.kept_places(name)
        s, skeleton, spec = self.own.system, half.skeleton, anatomy.table()["regions"][name]
        _check_region(name, self.own, half, spec)
        expected = solve.places_of(spec, solve.ALL)
        for target in expected:
            if (place := found.get(target)) is not None and not place.reached:
                raise ValueError(f"cannot fit {name}: {solve.named(target)} not reached: {place.report.why}")
        if complete and (missing := [solve.named(p) for p in expected if p not in found]):
            raise ValueError(f"cannot fit {name}: {len(missing)} missing, starting with {missing[0]}")
        calf = {m: judge.arrive(self.own, m) for m in self.own.names if m in judge.CALF}
        if short := judge.short_of_end(calf):
            raise ValueError(
                f"cannot fit {name}: fewer than {judge.ARRIVE:.0%} of fibres verified in {', '.join(short)}"
            )
        self.name, self.names, self.turns = name, self.own.names, spec["turns"]
        self.at = {n: slice(s.start[k], s.start[k + 1]) for k, n in enumerate(self.names)}
        self.places = [p for p in found.values() if p.load == "reference" and p.reached and any(p.angles)]
        asked = {tuple(map(float, a)) for kind in ("fit", "pilot", "more") for a in spec.get(kind, ())}
        self.proof = {tuple(map(float, a)) for kind in ("held", "moves") for a in spec.get(kind, ())}
        for place in self.places:
            if place.angles in asked or place.angles in self.proof:
                row = judge.review(self.own, place, checked)
                if fails := judge.passes(row):
                    raise ValueError(f"cannot fit {judge.describe(name, place, row, fails)}")
        self.matrices = [pose.matrices(skeleton, region.spec_of(self.turns, p.angles)) for p in self.places]
        self.Y = [s.points(p.x, self.own.matrices(p.angles))[: self.at[self.names[-1]].stop]
                  for p in self.places]  # fmt: skip
        self.some = [k for k, p in enumerate(self.places) if p.angles in asked]
        self.joints = list(dict.fromkeys(f"{turn.split('.')[0]}_r" for turn in self.turns))
        self.index = [skeleton.index(j) for j in self.joints]
        self.motion = pose.Motion(skeleton, [])
        about = [turn.split(".") for turn in self.turns]
        alone = [(f"{joint}_r", turn) for joint, turn in about if sum(joint == other for other, _ in about) == 1]
        self.axes = {joint: skeleton.axes[joint][turn] for joint, turn in alone if len(skeleton.axes[joint]) > 1}
        self.fixed = {n: {} for n in self.names}
        for (point, anchor, *_), core in zip(s.bonds, s.core):
            weight = half.weights.get(s.bones[s.bone_of[anchor]].name)
            k = int(np.searchsorted(s.start, point, "right")) - 1
            if core and k < len(self.names) and weight is not None and weight.max() > 0.999:
                self.fixed[self.names[k]][int(point - s.start[k])] = int(weight.argmax())

    def rotations(self, angles, index=None):
        return self.motion.solve(region.spec_of(self.turns, angles))[self.index if index is None else index]


def _subdivided(half, told):
    soft, divided, seen = dict(half.soft), {}, {}
    for t in told:
        for i, n in enumerate(t.names):
            edges = t.own.divided.get(n)
            if n in seen and not np.array_equal(seen[n], edges):
                raise ValueError(f"{n}: regions disagree about subdivision")
            seen[n] = edges
            if edges is None:
                continue
            b = t.own.system.softs[i]
            if n in divided and not np.array_equal(soft[n][1], b.F):
                raise ValueError(f"{n}: regions disagree about faces")
            if not np.array_equal(forms.extended(half.soft[n][0], edges), b.V):
                raise ValueError(f"{n}: the new points are not on the original edges")
            soft[n] = b.V, b.F
            divided[n] = edges
    return replace(half, soft=soft), divided


def _today(names, raw, divided, placed):
    if not any(n in divided for n in names):
        return placed
    sizes = [len(raw.soft[n][0]) for n in names]
    parts = np.split(placed, np.cumsum(sizes)[:-1])
    return np.concatenate([forms.extended(own, divided.get(n)) for n, own in zip(names, parts)])


def _weights(half, m, n, told, edges=None):
    X, F = half.soft[n]
    samples, fixed = [transfer.Sample(pose.matrices(half.skeleton, {}), X)], {}
    for t in told:
        if n in t.at:
            samples += [transfer.Sample(t.matrices[k], t.Y[k][t.at[n]]) for k in t.some]
            fixed |= t.fixed[n]
    W = transfer.fit_weights(X, F, forms.extended(before(m, n), edges), samples, half.skeleton.parents, fixed)
    return skin.top_influences(W, half.skeleton.parents)


def _wall(half, m, n, regions):
    W, near = before(m, n), meshops.neighbour_mean(meshops.edges_of(half.soft[n][1])[0], len(half.soft[n][0]))
    for spec in (spec for spec in regions if n in spec["beside"]):
        own = anatomy.stilled(half, spec.get("still", {}))
        bones = [part for name in spec["bones"] for part in own.parts(name)]
        poses = {}, *region.poses_of(spec, "pilot", "fit", "held")
        M = np.array([pose.matrices(half.skeleton, at) for at in poses])
        alike = anatomy.ways([own.bone_matrices(bones, at) for at in M])
        way, nearest = anatomy.goes_with(own, n, bones, alike)
        rides = np.array([own.weights[bone] for bone in bones])
        stand = np.einsum("j,pjab->pab", rides[int(np.argmax(alike == way))], M)
        moves = np.abs(M - stand[:, None]).max((0, 2, 3)) > transfer.ALIKE
        stands = (alike[nearest] == way).astype(float)
        for _ in range(FADES):
            stands = (stands + near @ stands) / 2
        off = W * moves * stands[:, None]
        W = W - off + off.sum(1, keepdims=True) * rides[nearest]
    return skin.top_influences(W, half.skeleton.parents)


def _fewest(most, tried):
    low, high, found = 1, most, {}
    while low < high:
        middle = (low + high) // 2
        does, found[middle] = tried(middle)
        low, high = (low, middle) if does else (middle + 1, high)
    return found[high] if high in found else tried(high)[1]


def _shapes(t, X, W, faces, area):
    samples = [transfer.Sample(t.matrices[k], t.Y[k]) for k in t.some]
    still = [t.at[n].start + p for n in t.names for p in t.fixed[n]]
    whole = np.array([meshops.volume(X, F) for F in faces])
    of = np.concatenate([np.full(len(X[t.at[n]]), k) for k, n in enumerate(t.names)])

    def off(D, c, screen=False):

        def one(k):
            P = transfer.skinned(X, W, samples[k].matrices, np.tensordot(c[k], D, 1))
            return forms.apart(samples[k].Y, P, faces), [meshops.volume(P, F) for F in faces]

        d, volume = (np.array(q) for q in zip(*parallel.tmap(one, range(len(samples)))))
        wide = max(forms.spread(one, area)[0] for one in d) / MEANT
        by_muscle = np.abs(volume / whole - 1) / forms.VOLUME
        if not screen:
            for k, name in enumerate(t.names):
                part = t.at[name]
                local = area[part]
                for i in np.flatnonzero(d[:, part].max(1) > MEANT * ENOUGH):
                    most = forms.spread(d[i, part], local)[0] / MEANT
                    by_muscle[i, k] = max(by_muscle[i, k], most)
        return d / LARGEST / ENOUGH, by_muscle / ENOUGH, wide / ENOUGH

    def heeding(count, some, left, among):
        heed, take, best = np.ones((len(samples), int(some.sum()))), None, None
        for _ in range(HEEDED):
            D, take = transfer.fit_shapes(X[some], W[some], left, count, area[some], heed, take)
            every = among(D, take)
            d, by_muscle, wide = off(*every)
            much = np.maximum(d, by_muscle[:, of])[:, some]
            if best is None or max(wide, much.max()) < best[0]:
                best = max(wide, much.max()), every, heed
            if best[0] <= 1:
                break
            heed = heed * np.clip(much, *HEED)
            heed /= np.average(heed, axis=1, weights=area[some])[:, None]
        return best[1:]

    def held(D, c):
        D[:, still] = 0.0
        D[np.linalg.norm(D, axis=2) < LITTLE] = 0.0
        return D, c

    most = min(SHAPES, len(samples))

    def for_all(count):
        if count < most and off(*held(*transfer.fit_shapes(X, W, samples, count, area)), screen=True)[2] > 1.1:
            return False, None
        (D, c), heed = heeding(count, np.ones(len(X), bool), samples, held)
        D, c = held(transfer.thinned(X, W, samples, D, c, SPARE, heed), c)
        d, by_muscle, wide = off(D, c)
        bad = np.maximum(d.max(0), by_muscle.max(0)[of])
        bad = np.array([bad[t.at[n]].max() > 1 for n in t.names])[of]
        return wide <= 1 and bad.mean() <= FEW, (D, c, bad)

    D, c, bad = _fewest(most, for_all)
    if not bad.any():
        return D, c
    plain = [transfer.skinned(X, W, s.matrices) for s in samples]
    gone = [transfer.skinned(X, W, s.matrices, np.tensordot(take, D, 1)) for s, take in zip(samples, c)]
    left = [transfer.Sample(s.matrices, (s.Y - P + Q)[bad]) for s, P, Q in zip(samples, gone, plain)]

    def with_all(own, e):
        more = np.zeros((len(own), *X.shape))
        more[:, bad] = own
        more, _ = held(more, e)
        return np.concatenate([D, more]), np.concatenate([c, e], axis=1)

    def of_their_own(count):
        both, _ = heeding(count, bad, left, with_all)
        d, by_muscle, _ = off(*both)
        return max(d.max(), by_muscle.max()) <= 1, both

    return _fewest(min(OWN, len(samples)), of_their_own)


def _proof(t):
    fitted = set(t.some)
    some = [k for k, place in enumerate(t.places) if k in fitted or place.angles in t.proof]
    if not some:
        return {}
    Y = np.stack([t.Y[k] for k in some])
    middle = Y.mean((0, 1)).round(3)
    return {f"proof/{t.name}/turns": np.array(t.turns), f"proof/{t.name}/middle": middle,
            f"proof/{t.name}/angles": np.array([t.places[k].angles for k in some]),
            f"proof/{t.name}/held": np.array([k not in fitted for k in some]),
            f"proof/{t.name}/surface": np.round((Y - middle) / forms.STEP).astype(np.int16)}  # fmt: skip


def run(names, m, log=print, checked=None):
    if not names:
        raise ValueError("cannot fit without solved regions")
    raw, half = rest.load(log=log)
    told, table, out = [Told(name, half, checked, complete=True) for name in names], {}, {}
    half, divided = _subdivided(half, told)
    structures = list(dict.fromkeys(n for t in told for n in t.names))
    count = len(half.skeleton.names)
    for n in structures:
        joints, weights = _weights(half, m, n, told, divided.get(n))
        if n in divided:
            out[f"{n}/edges"] = divided[n].astype(np.int32)
            out[f"{n}/faces"] = half.soft[n][1].astype(np.int32)
        out |= {f"{n}/joints": joints.astype(np.uint8), f"{n}/weights": weights.astype(np.float32)}
    every = anatomy.table()["regions"]
    regions, solved = [every[name] for name in names], {n for spec in every.values() for n in spec["soft"]}
    walls = [n for n in dict.fromkeys(n for spec in regions for n in spec["beside"]) if n not in solved]
    for n in walls:
        joints, weights = _wall(half, m, n, regions)
        out |= {f"{n}/joints": joints.astype(np.uint8), f"{n}/weights": weights.astype(np.float32)}
    told_of = {*structures, *walls}
    moved = [n for n, (V, _) in half.soft.items() if n in told_of or not np.array_equal(V, raw.soft[n][0])]
    for n in moved:
        out |= {f"{n}/of": forms.digest(*raw.soft[n]), f"{n}/V": half.soft[n][0].astype(np.float32)}
    for t in told:
        X = np.concatenate([half.soft[n][0] for n in t.names])
        W = np.concatenate([dense(out[f"{n}/joints"], out[f"{n}/weights"], count) for n in t.names])
        faces = [half.soft[n][1] + t.at[n].start for n in t.names]
        F = np.concatenate(faces)
        area = np.bincount(F.ravel(), np.repeat(meshops.face_areas(X, F) / 3, 3), len(X))
        today = np.concatenate([raw.soft[n][0] for n in t.names]), np.concatenate([before(m, n) for n in t.names])
        D, c = _shapes(t, X, W, faces, area)
        rest_ = t.rotations([0.0] * len(t.turns))
        poses = np.stack([rest_, *(t.rotations(t.places[k].angles) for k in t.some)])
        wanted = np.concatenate([np.zeros((1, c.shape[1])), c])
        form = forms.Form.of(t.name, half.skeleton, t.joints, poses, wanted, axes=t.axes)
        table[t.name] = []
        for k, (place, M, Y) in enumerate(zip(t.places, t.matrices, t.Y)):
            taken = np.tensordot(form(t.rotations(place.angles, form.index)), D, 1)
            row = {"angles": place.angles, "fitted": k in t.some, "stands": place.stands}
            previous = _today(t.names, raw, divided, transfer.skinned(*today, M))
            placed = {"today": previous, "weights": transfer.skinned(X, W, M),
                      "shapes": transfer.skinned(X, W, M, taken)}  # fmt: skip
            for key, P in placed.items():
                errors = forms.by_structure(Y, P, faces, area)
                row[key] = tuple(map(max, zip(*errors)))
                if key == "shapes":
                    row["muscles"] = dict(zip(t.names, errors))
            row["points"] = forms.off(Y, placed["shapes"], area)
            table[t.name].append(row)
            size = [f"{key} {row[key][0] * 1e3:.2f}/{row[key][1] * 1e3:.1f}" for key in (*placed, "points")]
            kind = "" if row["fitted"] else "HELD BACK "
            log(f"  {t.name} {place.angles} {kind}mm off (95 %/most): {', '.join(size)}")
        own = {"names": np.array(t.names), "shapes": D.astype(np.float32), "joints": np.array(form.joints),
               "poses": form.poses, "scale": form.scale, "width": form.width, "offset": form.offset,
               "factors": form.factors}  # fmt: skip
        out |= {f"form/{t.name}/{key}": value for key, value in own.items()} | _proof(t)
        log(f"{t.name}: {len(form.offset)} shapes of {len(X)} points, {len(t.names)} structures")
    forms.FITTED.mkdir(parents=True, exist_ok=True)
    out["skeleton"] = forms.skeleton_key(half.skeleton)
    np.savez_compressed(forms.path(), version=forms.VERSION, structures=np.array(moved), regions=np.array(names), **out)
    (BUILD / "tissue" / "fit.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    log(f"{forms.path().relative_to(RIG.parent).as_posix()}: {forms.path().stat().st_size / 1e6:.2f} MB")
    return table

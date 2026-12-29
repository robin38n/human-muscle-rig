"""From the places a region came to rest in to what the model takes: the surface at rest, skin weights, shapes (ADR 64).

Weights first, for each muscle over the poses of all regions it lies in; then the shapes of each region for what they
leave there, and what drives them (`forms.Form`). The poses kept back (`held`) are measured and never fitted. The result
is kept in rig/tissue/<body>.npz, in the repository: a build takes it as it is (`forms.load`), as the places take hours.
"""

import json

import numpy as np

from .. import forms, meshops, parallel, pose, skin
from ..paths import BUILD, RIG
from . import anatomy, judge, region, rest, solve, transfer

MEANT, LARGEST = forms.MEANT, forms.LARGEST
SHAPES, OWN = 24, 8  # of a region at most, and beside them of those of its muscles alone that these do not do for
# how often they are fitted, and by how many times at least and at most what was too far off counts more the next time:
# by their squares alone 24 shapes of the knee left one place 4.9 mm off and all others under one, and so 2.4
HEEDED, HEED = 4, (0.5, 4.0)
FEW = 0.25  # share of a region's points that these muscles may have together: beyond it one more for all costs less
ENOUGH = 0.5  # share of the limits that the poses fitted to may take: the rest is left to what lies between them
# metres, in the root mean square over these poses, that a point may lie further off for a shape less of its own: of the
# knee's moves 27 in 100 are not needed for that, and the files hold each
SPARE = 0.0002
# metres by which a shape has to move a point to be told of it: of an arm's points a third moved less, of a leg's 13 %
LITTLE = 5e-5
FADES = 12  # rounds of evening out with the neighbouring points over which a wall's hold on its weights ends


def dense(joints, weights, count):
    out = np.zeros((len(joints), count))
    np.add.at(out, (np.arange(len(joints))[:, None], joints), weights)
    return out


def before(m, structure):
    """Weights (n, J) of a structure's right side as the model has them without anything of the tissue."""
    if structure in m.plain:
        return dense(*m.plain[structure], len(m.skeleton.names))
    own = next(i for i in m.instances if i.structure.id == structure and i.side != "l")
    layer = m.layers[own.structure.layer]
    mine = layer.cell == own.cell
    return dense(layer.joints[mine], layer.weights[mine], len(m.skeleton.names))


class Told:
    """What one region has to tell: how its muscles lie in each place it came to rest in, and what holds them."""

    def __init__(self, name, half, checked=None):
        self.own, found = solve.kept_places(name)
        s, skeleton, spec = self.own.system, half.skeleton, anatomy.table()["regions"][name]
        self.name, self.names, self.turns = name, self.own.names, spec["turns"]
        self.at = {n: slice(s.start[k], s.start[k + 1]) for k, n in enumerate(self.names)}
        self.places = [p for p in found.values() if p.load == "reference" and p.reached and any(p.angles)]
        asked = {tuple(map(float, a)) for kind in ("fit", "pilot", "more") for a in spec.get(kind, ())}
        self.proof = {tuple(map(float, a)) for kind in ("pilot", "held", "moves") for a in spec.get(kind, ())}
        # A converged solve can still contain a crossing or an overfilled belly. Neither the fit nor the
        # reference surfaces exported with it may take such a place as ground truth.
        for place in self.places:
            if place.angles in asked or place.angles in self.proof:
                row = judge.review(self.own, place, checked)
                if fails := judge.passes(row):
                    raise ValueError(f"cannot fit {judge.describe(name, place, row, fails)}")
        self.matrices = [pose.matrices(skeleton, region.spec_of(self.turns, p.angles)) for p in self.places]
        self.Y = [s.points(p.x, self.own.matrices(p.angles))[: self.at[self.names[-1]].stop]
                  for p in self.places]  # fmt: skip
        self.some = [k for k, p in enumerate(self.places) if p.angles in asked]  # what may be fitted to
        self.joints = list(dict.fromkeys(f"{turn.split('.')[0]}_r" for turn in self.turns))
        self.index = [skeleton.index(j) for j in self.joints]
        self.motion = pose.Motion(skeleton, [])
        # {joint: its axis} of those that turn about one in all of the region's poses and can turn about others
        about = [turn.split(".") for turn in self.turns]
        alone = [(f"{joint}_r", turn) for joint, turn in about if sum(joint == other for other, _ in about) == 1]
        self.axes = {joint: skeleton.axes[joint][turn] for joint, turn in alone if len(skeleton.axes[joint]) > 1}
        # the points in the core of an end go with their bone and nothing else: {structure: {point: joint}}. What only
        # stands still in these poses, as the fascia of the back does (`still` in the table), follows several joints: an
        # end on it keeps the weights that it has
        self.fixed = {n: {} for n in self.names}
        for (point, anchor, *_), core in zip(s.bonds, s.core):
            weight = half.weights.get(s.bones[s.bone_of[anchor]].name)
            k = int(np.searchsorted(s.start, point, "right")) - 1
            if core and k < len(self.names) and weight is not None and weight.max() > 0.999:
                self.fixed[self.names[k]][int(point - s.start[k])] = int(weight.argmax())

    def rotations(self, angles, index=None):
        """The local rotations (j, 4) of the joints that drive the region in a pose, or of the joints `index` (j,)."""
        return self.motion.solve(region.spec_of(self.turns, angles))[self.index if index is None else index]


def _weights(half, m, n, told):
    """(joints (n, 4), weights (n, 4)) of a structure, fitted to what all regions tell of it."""
    X, F = half.soft[n]
    samples, fixed = [transfer.Sample(pose.matrices(half.skeleton, {}), X)], {}
    for t in told:
        if n in t.at:
            samples += [transfer.Sample(t.matrices[k], t.Y[k][t.at[n]]) for k in t.some]
            fixed |= t.fixed[n]
    W = transfer.fit_weights(X, F, before(m, n), samples, half.skeleton.parents, fixed)
    return skin.top_influences(W, half.skeleton.parents)


def _wall(half, m, n, regions):
    """(joints (n, 4), weights (n, 4)) of a structure that no region of the table works out but some of the `regions`
    have beside them. Where it stands there as a wall (anatomy.beside) it does not go with the joints that would carry
    it off: what these had of a point goes to the bone it lies nearest to."""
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
    """What comes of the smallest number from 1 to `most` that does, by halves, or of `most` where none does. Of a
    number `tried` says (whether it does, what comes of it): a greater one does where a smaller did."""
    low, high, found = 1, most, {}
    while low < high:
        middle = (low + high) // 2
        does, found[middle] = tried(middle)
        low, high = (low, middle) if does else (middle + 1, high)
    return found[high] if high in found else tried(high)[1]


def _shapes(t, X, W, faces, area):
    """(shapes (k, n, 3), how much of each the fitted places take): as few as do for `ENOUGH` of what the surface may be
    off, and then some of those muscles alone of which a point or the volume still is further off. A thin one hardly
    counts among all, and a tenth of a millimetre is a tenth of its volume: with 16 for all the short pronator and the
    extensors of the thumb kept missing theirs, and six more of their own, a twentieth of the moves, did for them."""
    samples = [transfer.Sample(t.matrices[k], t.Y[k]) for k in t.some]
    still = [t.at[n].start + p for n in t.names for p in t.fixed[n]]
    whole = np.array([meshops.volume(X, F) for F in faces])
    of = np.concatenate([np.full(len(X[t.at[n]]), k) for k, n in enumerate(t.names)])

    def off(D, c):
        """How far the places are off, by how many times `ENOUGH`: ((s, n) their points, (s, m) the volumes of their
        muscles, the worst place by 95 % of its surface)."""

        def one(k):
            P = transfer.skinned(X, W, samples[k].matrices, np.tensordot(c[k], D, 1))
            return forms.apart(samples[k].Y, P, faces), [meshops.volume(P, F) for F in faces]

        d, volume = (np.array(q) for q in zip(*parallel.tmap(one, range(len(samples)))))
        wide = max(forms.spread(one, area)[0] for one in d) / MEANT
        return d / LARGEST / ENOUGH, np.abs(volume / whole - 1) / forms.VOLUME / ENOUGH, wide / ENOUGH

    def heeding(count, some, left, among):
        """So many shapes of the points `some` (n,) for what is `left` to them, fitted HEEDED times: what was too far
        off counts more the next time (HEED), and the best stays. `among(D, c)`: all that the places take then."""
        heed, take, best = np.ones((len(samples), int(some.sum()))), None, None
        for _ in range(HEEDED):
            D, take = transfer.fit_shapes(X[some], W[some], left, count, area[some], heed, take)
            every = among(D, take)
            d, volume, wide = off(*every)
            much = np.maximum(d, volume[:, of])[:, some]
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
        # what is off all over is not mended by heeding a few places: too few shapes are told by one fit
        if count < most and off(*held(*transfer.fit_shapes(X, W, samples, count, area)))[2] > 1.1:
            return False, None
        (D, c), heed = heeding(count, np.ones(len(X), bool), samples, held)
        D, c = held(transfer.thinned(X, W, samples, D, c, SPARE, heed), c)
        d, volume, wide = off(D, c)
        bad = np.maximum(d.max(0), volume.max(0)[of])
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
        d, volume, _ = off(*both)
        return max(d.max(), volume.max()) <= 1, both

    return _fewest(min(OWN, len(samples)), of_their_own)


def _proof(t):
    """The tissue at rest in the poses that the fit is judged by, those of the pilot and those kept back, for the check
    of a build (checks/tissue.py): positions in steps of `forms.STEP` about the middle of the region."""
    some = [k for k, place in enumerate(t.places) if place.angles in t.proof]
    if not some:
        return {}
    Y = np.stack([t.Y[k] for k in some])
    middle = Y.mean((0, 1)).round(3)
    return {f"proof/{t.name}/turns": np.array(t.turns), f"proof/{t.name}/middle": middle,
            f"proof/{t.name}/angles": np.array([t.places[k].angles for k in some]),
            f"proof/{t.name}/held": np.array([k not in t.some for k in some]),
            f"proof/{t.name}/surface": np.round((Y - middle) / forms.STEP).astype(np.int16)}  # fmt: skip


def run(names, m, log=print, checked=None):
    """Fits what `solve.run` has kept of these regions and writes it (`forms.path`); {region: [how far off it is]}."""
    raw, half = rest.load(log=log)
    told, table, out = [Told(name, half, checked) for name in names], {}, {}
    structures = list(dict.fromkeys(n for t in told for n in t.names))
    count = len(half.skeleton.names)
    for n in structures:
        joints, weights = _weights(half, m, n, told)
        out |= {f"{n}/joints": joints.astype(np.uint8), f"{n}/weights": weights.astype(np.float32)}
    every = anatomy.table()["regions"]
    regions, solved = [every[name] for name in names], {n for spec in every.values() for n in spec["soft"]}
    walls = [n for n in dict.fromkeys(n for spec in regions for n in spec["beside"]) if n not in solved]
    for n in walls:
        joints, weights = _wall(half, m, n, regions)
        out |= {f"{n}/joints": joints.astype(np.uint8), f"{n}/weights": weights.astype(np.float32)}
    # all came apart together, so what no region told of takes its surface at rest too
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
            placed = {"today": transfer.skinned(*today, M), "weights": transfer.skinned(X, W, M),
                      "shapes": transfer.skinned(X, W, M, taken)}  # fmt: skip
            row |= {key: forms.between(Y, P, faces, area) for key, P in placed.items()}
            row["points"] = forms.off(Y, placed["shapes"], area)  # which may have slid along the surface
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
    np.savez_compressed(forms.path(), version=forms.VERSION, structures=np.array(moved), regions=np.array(names), **out)
    (BUILD / "tissue" / "fit.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    log(f"{forms.path().relative_to(RIG.parent).as_posix()}: {forms.path().stat().st_size / 1e6:.2f} MB")
    return table

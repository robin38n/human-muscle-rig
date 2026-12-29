"""The muscles and tendons of all regions moved apart at rest, once for all of them (ADR 62).

What an app shows at rest is one surface, and a muscle may lie in two regions: so they come apart together, each point
joined only to what it is joined to in every region it lies in. What lies beside them and is worked out in no region
then moves out of them by itself. The result is kept in build/tissue/rest.npz; the regions begin from it, and the model
takes it as its surface at rest.
"""

import dataclasses

import numpy as np

from .. import kept
from ..paths import BUILD
from . import anatomy, apart, measure, region, touch

KEPT = BUILD / "tissue" / "rest.npz"
POSES = "pilot", "fit", "held"
WAY = 0.004  # metres that a point of what only lies beside the regions' muscles moves at most, as it moves alone
VERSION = 4  # raised when the same figure would come apart in another way


def _regions(half):
    """[(its muscles, its bones' parts, its poses)] of the table, and the half with all that any of them holds still."""
    specs = anatomy.table()["regions"].values()
    half = anatomy.stilled(half, {name: joint for spec in specs for name, joint in spec.get("still", {}).items()})
    return half, [
        (spec["soft"], [p for name in spec["bones"] for p in half.parts(name)], region.poses_of(spec, *POSES))
        for spec in specs
    ]


def _work(half, log):
    half, regions = _regions(half)
    names = list(dict.fromkeys(name for soft, *_ in regions for name in soft))
    every = [*names, *half.bones]
    number, asked, joined = {name: k for k, name in enumerate(every)}, {}, {}
    for soft, bones, poses in regions:
        _, own = region.fixed(half, soft, bones, poses)
        for name in soft:
            asked[name] = asked.get(name, 0) + 1
        for at, others in own.items():
            for other in others:
                joined[at, other] = joined.get((at, other), 0) + 1
    meshes = [*(half.soft[n] for n in names), *half.bones.values()]
    starts = np.cumsum([0, *(len(V) for V, _ in meshes)])
    V, body = np.concatenate([V for V, _ in meshes]), np.repeat(np.arange(len(meshes)), np.diff(starts))
    F = np.concatenate([F + s for (_, F), s in zip(meshes, starts)])
    tied, count = np.full((len(V), touch.TIES), -1), np.zeros(len(V), int)
    for ((name, p), other), times in sorted(joined.items()):
        at = starts[number[name]] + p
        if times == asked[name] and count[at] < touch.TIES:
            tied[at, count[at]] = number[other]
            count[at] += 1
    on = touch.Surfaces.of(V, F, body, body >= len(names), tied, np.full(len(V), region.REACH))
    made = apart.separate(V, on, log=log)
    moved = np.linalg.norm(made.V - V, axis=1)[: starts[len(names)]]
    left = len(measure.crossings(on, made.V))
    log(f"{len(names)} muscles and tendons: {made.before} crossings at rest, {left} left, moved by "
        f"{moved.mean() * 1e3:.2f} mm in the mean and {moved.max() * 1e3:.2f} at most")  # fmt: skip
    return {name: made.V[a:b] for name, a, b in zip(names, starts, starts[1:])}


def _beside(half, found, log):
    """{structure: its points} of those that lie beside a region's muscles and are worked out in none, each moved out of
    the muscles as they came apart (`found`), which stay. With each other and with the bones it is as in the figure."""
    asked = [name for spec in anatomy.table()["regions"].values() for name in spec["beside"]]
    out, solved = {}, [(V, half.soft[name][1]) for name, V in found.items()]
    for name in dict.fromkeys(name for name in asked if name not in found):
        meshes = [half.soft[name], *solved]
        starts = np.cumsum([0, *(len(V) for V, _ in meshes)])
        V, body = np.concatenate([V for V, _ in meshes]), np.repeat(np.arange(len(meshes)), np.diff(starts))
        F = np.concatenate([F + s for (_, F), s in zip(meshes, starts)])
        on = touch.Surfaces.of(V, F, body, body > 0, np.full((len(V), touch.TIES), -1), np.full(len(V), region.REACH))
        made = apart.separate(V, on, most=WAY)
        out[name] = made.V[: starts[1]]
        moved = np.linalg.norm(out[name] - half.soft[name][0], axis=1).max() * 1e3
        log(f"  {name} beside them: {made.before} crossings at rest, {sum(made.left.values())} left, moved by "
            f"{moved:.2f} mm at most")  # fmt: skip
    return out


def load(half=None, log=print):
    """(the right half of the body (anatomy.load), the same with the muscles of the regions apart and what lies beside
    them), worked out where it is not kept for this figure and table."""
    half, table = half or anatomy.load(), anatomy.table()
    told = "soft", "bones", "still", "beside", "turns", *POSES
    asked = [[spec.get(key) for key in told] for spec in table["regions"].values()]
    given = [asked, table["ends"], half.soft, half.bones, half.weights, half.skeleton.positions]
    # what is fixed to what, and so need not come apart, follows the numbers of the regions too
    sizes = [{k: v for k, v in vars(module).items() if k.isupper()} for module in (apart, region)]
    key = kept.key(VERSION, sizes, WAY, *given)
    if KEPT.exists():
        with np.load(KEPT) as data:
            if str(data["key"]) == key:
                return half, _with(half, {name: data[name] for name in data.files if name != "key"})
    found = _work(half, log)
    found |= _beside(half, found, log)
    KEPT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(KEPT, key=key, **found)
    return half, _with(half, found)


def _with(half, found):
    soft = {name: (found[name], F) if name in found else (V, F) for name, (V, F) in half.soft.items()}
    return dataclasses.replace(half, soft=soft)

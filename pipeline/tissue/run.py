import statistics
import time

from . import anatomy, fit, judge, prove, solve

STEPS = "solve", "judge", "fit"
WARM = 20


def run(regions=None, only=None, sets=None, load=None, jobs=None, log=None, warm=False, poses=None):
    log = log or (lambda *a: print(*a, flush=True))
    known = anatomy.table()["regions"]
    asked = tuple(sets.split(",")) if sets else solve.ALL
    activation = set(asked) == {"activation"}
    poses = {tuple(map(float, pose.split(","))) for pose in poses or ()}
    steps = only.split(",") if only else STEPS[:2] if activation or poses else STEPS
    regions = regions or [n for n, spec in known.items() if not activation or spec.get("activation")]
    if unknown := (set(regions) - set(known)) | (set(steps) - {*STEPS, "bench", "prove", "shown", "seed"}):
        raise SystemExit(f"tissue: {', '.join(sorted(unknown))}: no region of rig/tissue.yaml and no step")
    if load is None:
        load = "reference"
    elif load not in ("reference", "passive"):
        try:
            load = float(load)
        except ValueError:
            raise SystemExit("tissue: load must be reference, passive or a number from 0 to 1") from None
        if not 0 <= load <= 1:
            raise SystemExit("tissue: activation must be from 0 to 1")
    if unknown := set(asked) - {*solve.ALL, "activation"}:
        raise SystemExit(f"tissue: unknown pose sets: {', '.join(sorted(unknown))}")
    targets = {}
    if "solve" in steps or "judge" in steps:
        targets = {n: solve.places_of(known[n], asked, load) for n in regions}
        if activation and (not targets or not all(targets.values())):
            raise SystemExit("tissue: no activation poses in one or more requested regions")
    if poses:
        targets = {n: own for n, places in targets.items() if (own := [p for p in places if p[0] in poses])}
        if unknown := sorted(poses - {angles for places in targets.values() for angles, _ in places}):
            raise SystemExit(f"tissue: no such pose among those to solve and judge: {unknown}")
        regions = list(targets)
    if "seed" in steps:
        for name in regions:
            log(f"{name}: saved {solve.save_starts(name, restored=judge.restored)} starting points")
    if "solve" in steps:
        begin = time.perf_counter()
        given = {"keep_regions": False, "warm": warm, "poses": poses}
        for name, (_, found) in solve.run(regions, asked, load, jobs, log, **given).items():
            reached = sum(key in found and found[key].reached for key in targets[name])
            log(f"{name}: {reached} of {len(targets[name])} places reached")
        log(f"worked out in {time.perf_counter() - begin:.0f}s")
    checked = {} if "judge" in steps and "fit" in steps else None
    failed, proofs = [], 0
    for name in regions:
        if "judge" in steps:
            expected = targets[name]
            rows, short = judge.table(name, log, checked, expected, activation)
            failed.extend(f"{name} fibres in {muscle}" for muscle in short)
            missing = set(expected) - {(tuple(r["angles"]), r["load"]) for r in rows}
            if not rows or missing or any(judge.passes(row) for row in rows):
                failed.append(f"{name} judge")
        if "bench" in steps:
            bench(name, log)
        for angles in known[name].get("prove", ()) if "prove" in steps else ():
            results = prove.prove(name, angles, log)
            proofs += len(results)
            failed.extend(f"{name} {angles} {key}" for key, row in results.items() if not row["holds"])
    if "prove" in steps and not proofs:
        failed.append("no proof poses in these regions")
    if failed:
        raise SystemExit(f"tissue checks failed: {', '.join(failed)}")
    if "fit" in steps:
        from .. import model

        available = [n for n in known if (solve.KEPT / n / "region.pkl").exists()]
        if missing := [name for name in regions if name not in available]:
            raise SystemExit(f"cannot fit without solved regions: {', '.join(missing)}")
        fit.run(available, model.build(log=log), log, checked)
    if "shown" in steps:
        from .. import model

        m = model.build(log=log)
        for name in regions:
            judge.shown(name, m, log)


def bench(name, log):
    own, found = solve.kept_places(name)
    rest = next(p for p in found.values() if not p.source and p.load == "reference")
    choices = [p for p in found.values() if p.source == rest.id and p.load == rest.load]
    if not choices:
        raise SystemExit(f"{name}: no reference pose from rest to time")
    near = min(choices, key=lambda p: solve.far(p.id, rest.id))

    def check(place, step):
        if why := prove._failed(name, own, place):
            raise SystemExit(f"{name} {solve.named(near.id)} {step} failed: {why}")

    check(near, "reference")
    path, begin = solve.KEPT / name / "region.pkl", time.perf_counter()
    cold, told = solve._reach(path, near.id, rest, near.key)
    took_cold = time.perf_counter() - begin
    check(cold, "cold")
    log(f"{name} {solve.named(near.id)} cold, region read in: {took_cold:.1f}s, {told}")
    took, off = [], 0.0
    for i in range(WARM):
        begin = time.perf_counter()
        again, told = solve._reach(path, near.id, rest, near.key, before=cold)
        took.append(time.perf_counter() - begin)
        check(again, f"warm run {i + 1}")
        if not again.warm:
            raise SystemExit(f"{name} {solve.named(near.id)} warm run {i + 1} restarted from rest: {told}")
        off = max(off, float(abs(again.x - cold.x).max()))
    took.sort()
    log(f"{name} {solve.named(near.id)} warm, {WARM} times: median {statistics.median(took):.2f}s, 95th percentile "
        f"{took[int(0.95 * (WARM - 1))]:.2f}s; nodes at most {off * 1e3:.1e} mm apart")  # fmt: skip

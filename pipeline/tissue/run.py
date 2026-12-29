import statistics
import time

from . import anatomy, fit, judge, prove, solve

STEPS = "solve", "judge", "fit"
WARM = 20


def run(regions=None, only=None, sets=None, load=None, jobs=None, log=None):
    log = log or (lambda *a: print(*a, flush=True))
    known, steps = list(anatomy.table()["regions"]), (only or ",".join(STEPS)).split(",")
    regions = regions or known
    if unknown := (set(regions) - set(known)) | (set(steps) - {*STEPS, "bench", "prove", "shown"}):
        raise SystemExit(f"tissue: {', '.join(sorted(unknown))}: no region of rig/tissue.yaml and no step")
    load = float(load) if load and load.replace(".", "", 1).isdigit() else load or "reference"
    asked = tuple(sets.split(",")) if sets else solve.ALL
    if unknown := set(asked) - {*solve.ALL, "activation"}:
        raise SystemExit(f"tissue: unknown pose sets: {', '.join(sorted(unknown))}")
    if "solve" in steps:
        begin = time.perf_counter()
        for name, (_, found) in solve.run(regions, asked, load, jobs, log).items():
            log(f"{name}: {sum(place.reached for place in found.values())} of {len(found)} places reached")
        log(f"worked out in {time.perf_counter() - begin:.0f}s")
    checked = {} if "judge" in steps and "fit" in steps else None
    failed, proofs = [], 0
    for name in regions:
        if "judge" in steps:
            expected = solve.places_of(anatomy.table()["regions"][name], asked, load)
            rows = judge.table(name, log, checked, expected)
            missing = set(expected) - {(tuple(r["angles"]), r["load"]) for r in rows}
            if not rows or missing or any(judge.passes(row) for row in rows):
                failed.append(f"{name} judge")
        if "bench" in steps:
            bench(name, log)
        for angles in anatomy.table()["regions"][name].get("prove", ()) if "prove" in steps else ():
            results = prove.prove(name, angles, log)
            proofs += len(results)
            failed.extend(f"{name} {angles} {key}" for key, row in results.items() if not row["holds"])
    if "prove" in steps and not proofs:
        failed.append("no proof poses in these regions")
    if failed:
        raise SystemExit(f"tissue checks failed: {', '.join(failed)}")
    if "fit" in steps:
        from .. import model

        fit.run([n for n in known if (solve.KEPT / n / "region.pkl").exists()], model.build(log=log), log, checked)
    if "shown" in steps:
        from .. import model

        m = model.build(log=log)
        for name in regions:
            judge.shown(name, m, log)


def bench(name, log):
    own, found = solve.kept_places(name)
    rest = next(p for p in found.values() if not p.source)
    near = min((p for p in found.values() if p.source == rest.id), key=lambda p: solve.far(p.id, rest.id))
    path, begin = solve.KEPT / name / "region.pkl", time.perf_counter()
    cold, told = solve._reach(path, near.id, rest, near.key)
    log(f"{name} {solve.named(near.id)} cold, region read in: {time.perf_counter() - begin:.1f}s, {told}")
    took, off = [], 0.0
    for _ in range(WARM):
        begin = time.perf_counter()
        again, _ = solve._reach(path, near.id, rest, near.key, before=cold)
        took.append(time.perf_counter() - begin)
        off = max(off, float(abs(again.x - cold.x).max()))
    took.sort()
    log(f"{name} {solve.named(near.id)} warm, {WARM} times: median {statistics.median(took):.2f}s, 95th percentile "
        f"{took[int(0.95 * (WARM - 1))]:.2f}s; nodes at most {off * 1e3:.1e} mm apart")  # fmt: skip

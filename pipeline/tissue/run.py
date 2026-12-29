"""`pipeline tissue`: works the regions out, judges what came to rest, and fits what the model takes (ADR 64).

    uv run python -m pipeline tissue                                     every region, every step
    uv run python -m pipeline tissue --region arm --only solve,judge     one region, without a new fit
    uv run python -m pipeline tissue --region arm --set activation       the pilot's activations
    uv run python -m pipeline tissue --region arm --only bench           how long a place takes, cold and warm
    uv run python -m pipeline tissue --region arm --only prove           finer cubes, shorter steps, the way back, ...
    uv run python -m pipeline tissue --only shown                        what the model shows with the fit, and without

What is kept in build/tissue/ is taken as it is, so a run that was stopped goes on where it was. `--jobs`: places worked
out beside each other across regions (PIPELINE_JOBS or half the cores), some 0.7 GB each.
"""

import statistics
import time

from . import anatomy, fit, judge, prove, solve

STEPS = "solve", "judge", "fit"
WARM = 20  # repeats of a warm start for the benchmark


def run(regions=None, only=None, sets=None, load=None, jobs=None, log=None):
    log = log or (lambda *a: print(*a, flush=True))
    known, steps = list(anatomy.table()["regions"]), (only or ",".join(STEPS)).split(",")
    regions = regions or known
    if unknown := (set(regions) - set(known)) | (set(steps) - {*STEPS, "bench", "prove", "shown"}):
        raise SystemExit(f"tissue: {', '.join(sorted(unknown))}: no region of rig/tissue.yaml and no step")
    load = float(load) if load and load.replace(".", "", 1).isdigit() else load or "reference"
    if "solve" in steps:
        begin = time.perf_counter()
        asked = tuple(sets.split(",")) if sets else solve.ALL
        for name, (_, found) in solve.run(regions, asked, load, jobs, log).items():
            log(f"{name}: {sum(place.reached for place in found.values())} of {len(found)} places reached")
        log(f"worked out in {time.perf_counter() - begin:.0f}s")
    checked = {} if "judge" in steps and "fit" in steps else None
    for name in regions:
        if "judge" in steps:
            judge.table(name, log, checked)
        if "bench" in steps:
            bench(name, log)
        for angles in anatomy.table()["regions"][name].get("prove", ()) if "prove" in steps else ():
            prove.prove(name, angles, log)
    if "fit" in steps:
        from .. import model

        fit.run([n for n in known if (solve.KEPT / n / "region.pkl").exists()], model.build(log=log), log, checked)
    if "shown" in steps:
        from .. import model

        m = model.build(log=log)
        for name in regions:
            judge.shown(name, m, log)


def bench(name, log):
    """How long a place of a region takes from rest and again from where it was, and whether it comes out the same."""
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

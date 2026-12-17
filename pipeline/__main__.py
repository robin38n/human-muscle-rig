"""Command line: `uv run python -m pipeline <stage>`."""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor


def main():
    parser = argparse.ArgumentParser(prog="pipeline")
    stages = ["fetch", "geometry", "preview", "render", "build", "verify", "all", "motion", "space", "closeups"]
    stages += ["carry", "record", "status", "test"]
    parser.add_argument("stage", choices=stages)
    parser.add_argument(
        "path",
        nargs="*",
        help="motion, carry: a pose and clip file (JSON or YAML) or a folder of them; test: optional pytest paths",
    )
    parser.add_argument(
        "--out",
        help="motion: folder for what it writes (default build/motion/<name of the path>); carry: the file it writes",
    )
    parser.add_argument(
        "--only",
        help="preview: comma-separated structure ids; render: shot name prefix; verify: comma-separated check filters",
    )
    parser.add_argument("--list", action="store_true", dest="list_checks", help="verify: list checks and cache status")
    parser.add_argument(
        "--no-runtime",
        action="store_true",
        help="all: skip web (three.js) and RealityKit checks for fast inner-loop iteration",
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="all, verify: skip measuring per-example record values (build/verify/values.json)",
    )
    parser.add_argument("--changed", action="store_true", help="test: run only tests affected by current git changes")
    parser.add_argument("--json", action="store_true", dest="as_json", help="status: emit machine-readable JSON")
    parser.add_argument("--name", default="preview")
    parser.add_argument("--keep-geometry", action="store_true", help="all: reuse the geometry in build/")
    parser.add_argument("--fresh", action="store_true", help="ignore results in build/ kept for unchanged inputs")
    parser.add_argument("--jobs", type=int, help="worker processes (default: PIPELINE_JOBS, or half the cores)")
    parser.add_argument("--body", help="the body to work on: male (default) or female; each has folders of its own")
    parser.add_argument("--limb", action="append", choices=["arm", "leg", "trunk"], help="space: a limb (default all)")
    parser.add_argument("--level", choices=["easy", "limit"], help="space: one level of the limits (default both)")
    parser.add_argument("--samples", type=int, help="space: random poses inside each limb's box (default 256)")
    parser.add_argument(
        "--blender",
        action="store_true",
        help="all, verify: also run the Blender checks (reference renders, glTF import); motion, space: render",
    )
    args = parser.parse_args()
    if args.stage in ("motion", "carry"):
        if len(args.path) != 1:
            parser.error("a single path goes with the stages motion and carry")
        args.path = args.path[0]
    elif args.stage != "test":
        if args.path:
            parser.error(f"{args.stage} takes no positional path argument")
        args.path = None
    if args.body:  # before anything imports paths.py, which reads it; the processes this run starts inherit it
        os.environ["PIPELINE_BODY"] = args.body
    if args.jobs:
        os.environ["PIPELINE_JOBS"] = str(args.jobs)  # the workers read it too
    if args.fresh:
        from . import cache

        cache.enabled = False
        os.environ[cache.FRESH] = "1"  # for the processes this run starts
    if args.stage == "status":  # read-only cache overview: takes no turn in the lock
        from . import status

        status.run(as_json=args.as_json)
        return
    if args.stage == "test":  # parallel pytest runner: takes no turn in the lock
        from . import test_runner

        test_runner.run(paths=args.path, changed=args.changed, jobs=args.jobs)
        return
    if args.stage == "verify" and args.list_checks:  # read-only check status list: takes no turn in the lock
        from . import verify

        verify.run(blender=args.blender, only=args.only, list_checks=True)
        return
    if args.stage == "space":  # reads the built models and writes only build/space/: it takes no turn in the lock
        from . import space

        start = time.monotonic()
        levels = [args.level] if args.level else space.LEVELS
        samples = space.SAMPLES if args.samples is None else args.samples
        space.run(args.limb or list(space.LIMBS), levels, samples, blender=args.blender)
        print(f"space done in {time.monotonic() - start:.1f}s")
        return
    if args.stage == "record":  # the values of the last run become tests/data/record.json: no turn in the lock
        from . import record

        record.record()
        return
    if args.stage == "closeups":  # reads dist/ and the built model, writes only build/closeups/: no turn in the lock
        from . import closeups

        start = time.monotonic()
        closeups.run()
        print(f"closeups done in {time.monotonic() - start:.1f}s")
        return
    from . import parallel
    from .paths import CACHE, ROOT

    # one run at a time on this machine: worktrees link the same .cache, so their runs wait here too
    with parallel.one_run_at_a_time(CACHE.resolve() / "pipeline.lock", f"pid {os.getpid()}: {args.stage} in {ROOT}"):
        from . import timing
        from .paths import BUILD

        start = time.monotonic()
        timing.timed(args.stage, _run, args)
        total = timing.write(BUILD / "timing" / f"{args.stage}.json")
        print(*timing.table(least=1.0), sep="\n")
        cpu = total["cpu"] + total["children"]
        print(f"cpu {cpu:.1f}s, peak {total['peak_mb']:.0f} MB (largest child {total['children_peak_mb']:.0f} MB)")
        print(f"{args.stage} done in {time.monotonic() - start:.1f}s")


def _run(args):
    if args.stage == "fetch":
        from . import sources

        for name in sources.SOURCES:
            print(sources.fetch(name))
    elif args.stage == "geometry":
        from . import geometry

        geometry.run()
    elif args.stage == "preview":
        from . import preview

        preview.run(name=args.name, only=set(args.only.split(",")) if args.only else None)
    elif args.stage == "render":
        from . import render

        render.run(only=args.only)
    elif args.stage == "build":
        from . import build

        build.run()
    elif args.stage == "verify":
        from . import verify

        verify.run(
            blender=args.blender,
            only=args.only,
            list_checks=args.list_checks,
            measure_record=not args.no_record,
        )
    elif args.stage == "all":
        from . import trace

        with trace.recording() as used:  # before the stages' code is imported: what the renders and checks use
            _all(args, used)
    elif args.stage == "motion":
        from . import bake

        bake.run(args.path, args.out, blender=args.blender)
    elif args.stage == "carry":
        from . import carry

        carry.write(args.path, args.out)


def _all(args, used):
    """Geometry, build, renders and checks, each taken as the last run left it while what it used is unchanged
    (stages.py)."""
    from . import build, contact, geometry, render, runtime, stages, timing, trace, verify

    if not args.keep_geometry:
        timing.timed("geometry", geometry.run)
    made = stages.build()
    if why := made.stale():
        print(f"build: running it ({why})")
        timing.timed("build", made.make)
    else:
        with trace.aside():
            build.write_record_and_sums()
        print("build unchanged: reusing dist/ and build/verify/; build.json and the sums written anew")
    release = None

    def models():  # once, and only for a stage that runs: as the build left them
        nonlocal release
        release = release or timing.timed("models", stages.release)
        return release

    shown, ran, checked = stages.render(args.blender), stages.runtime(), stages.verify(args.blender)
    redraw, kept, recheck = shown.stale(), ran.stored(), checked.stale()
    fast_mode = args.no_runtime or args.no_record or bool(args.only)
    need_runtime = verify.needs_runtime(args.only, include_runtime=not args.no_runtime)
    if not fast_mode and not redraw and kept is not None and not recheck:
        print(*kept["lines"], *checked.stored()["lines"], sep="\n")  # nothing any check used has changed
        print("renders and checks unchanged: their results above are those of build/verify/report.json")
        return
    # the checks outside Python read only dist/ and build/verify/: they run beside the checks in Python, which wait
    # for them before the first check that reads what they wrote
    lines = []

    def outside_python():  # no part of what the renders and checks used: they read what it writes
        with trace.aside():
            return (
                timing.timed("runtime: three.js", runtime.web, lines.append),
                timing.timed("runtime: RealityKit", runtime.realitykit, lines.append),
            )

    if need_runtime and kept is None and args.blender:
        # before the other thread starts processes: Blender's libraries take Python's lock while they load, and a
        # process that starts then holds it and waits for the loader, so that neither goes on
        import bpy  # noqa: F401

    with ThreadPoolExecutor(1) as pool:
        if not need_runtime:
            if args.no_runtime:
                print("runtime checks skipped (--no-runtime)")
            outside = pool.submit(lambda: None)
        elif kept is None:
            outside = pool.submit(outside_python)
        else:
            lines += [*kept["lines"], "checks outside Python unchanged: reusing their shots and reports"]
            outside = pool.submit(lambda: None)
        if not redraw:
            print("renders unchanged: reusing build/renders/blender/")
        else:  # Blender checks only now and then, and before work is done
            print(f"render: running it ({redraw})")
            timing.timed("render", render.run, release=models(), draw=args.blender)
            shown.done(used)

        def rendered():
            results = timing.timed("wait for the runtime checks", outside.result)
            if lines:
                print(*lines, sep="\n")
            if need_runtime and kept is None and results and all(ok is not False for ok in results):
                ran.done(lines=lines)
            if need_runtime:
                timing.timed("contact sheets", contact.run)

        logged = []

        def log(line):
            logged.append(line)
            print(line)

        print(f"verify: running it ({recheck or 'a stage before it ran'})")
        timing.timed(
            "verify",
            verify.run,
            models(),
            log,
            blender=args.blender,
            rendered=rendered,
            only=args.only,
            measure_record=not args.no_record,
            include_runtime=not args.no_runtime,
        )
        if not fast_mode:
            checked.done(used, lines=logged)  # only a full run whose checks all passed is kept


if __name__ == "__main__":
    main()

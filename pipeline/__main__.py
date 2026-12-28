"""Command line: `uv run python -m pipeline <stage>`."""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def main():
    parser = argparse.ArgumentParser(prog="pipeline")
    stages = ["fetch", "geometry", "preview", "render", "build", "verify", "all", "motion", "space", "closeups"]
    stages += ["carry", "record", "report", "status", "test"]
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
    parser.add_argument("--json", action="store_true", dest="as_json", help="status: emit machine-readable JSON")
    parser.add_argument("--copies", action="store_true", help="fetch: from our copies at GitHub, not from the archive")
    parser.add_argument(
        "--keep",
        action="store_true",
        help="report: put aside what the last run found, for the next one to compare with",
    )
    parser.add_argument("--name", default="preview")
    parser.add_argument("--fresh", action="store_true", help="ignore results in build/ kept for unchanged inputs")
    parser.add_argument("--jobs", type=int, help="worker processes (default: PIPELINE_JOBS, or half the cores)")
    parser.add_argument(
        "--body",
        help="the body to work on: male (default) or female, each with folders of its own; all, report: also both",
    )
    parser.add_argument("--limb", action="append", choices=["arm", "leg", "trunk"], help="space: a limb (default all)")
    parser.add_argument("--level", choices=["easy", "limit"], help="space: one level of the limits (default both)")
    parser.add_argument("--samples", type=int, help="space: random poses inside each limb's box (default 256)")
    parser.add_argument(
        "--blender",
        action="store_true",
        help="all, verify: also run the Blender checks (reference renders, glTF import); motion, space: render",
    )
    parser.add_argument(
        "--no-renders",
        action="store_true",
        help="all: of the Blender checks the import alone, not the renders, which take minutes without a graphics card",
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
    if args.body == "both" and args.stage not in ("all", "report"):
        parser.error("--body both goes with the stages all and report")
    if args.body and args.body != "both":
        os.environ["PIPELINE_BODY"] = args.body  # before anything imports paths.py; the processes started inherit it
    if args.jobs:
        os.environ["PIPELINE_JOBS"] = str(args.jobs)  # the workers read it too
    if args.fresh:
        from . import kept

        kept.fresh = time.time_ns()  # what was kept before is made anew, here and in the processes this run starts
        os.environ[kept.FRESH] = str(kept.fresh)
    if args.stage == "report":  # reads what the last run left and writes only build/report/: no turn in the lock
        from . import report
        from .paths import BODIES, BODY

        return (report.keep if args.keep else report.run)(BODIES if args.body == "both" else [BODY])
    if args.body == "both":
        return _both([a for a in sys.argv[1:] if a != "--fresh"])  # their environment says since when
    if args.stage == "status":  # read-only cache overview: takes no turn in the lock
        from . import status

        status.run(as_json=args.as_json)
        return
    if args.stage == "test":  # parallel pytest runner: takes no turn in the lock
        from . import test_runner

        test_runner.run(args.path)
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


def _both(arguments):
    """`pipeline all` for each body in turn, in a process of its own, up to one that fails. With --fresh both go by the
    time this run began, not each by its own, so that the female body takes what the male one, whom she is carried from,
    has just made."""
    from .paths import BODIES

    for body in BODIES:
        done = subprocess.run([sys.executable, "-m", "pipeline", *arguments, "--body", body])
        if done.returncode:
            raise SystemExit(done.returncode)


def _run(args):
    if args.stage == "fetch":
        from . import sources

        if args.copies:
            sources.take_copies()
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
    from . import geometry, kept, render, runtime, stages, timing, trace

    timing.timed("geometry", geometry.run)
    timing.timed("build", stages.build)
    release = None

    def models():  # once, and only for a stage that runs: as the build left them
        nonlocal release
        release = release or timing.timed("models", stages.release)
        return release

    draws = args.blender and not args.no_renders
    redraw, recheck = stages.why("render", draws), stages.why("verify", args.blender)
    fast_mode = args.no_runtime or args.no_record or bool(args.only)
    need_runtime = not args.no_runtime
    if need_runtime and args.only:
        from . import verify

        need_runtime = verify.needs_runtime(args.only)
    outside_stands = need_runtime and not runtime.stale()
    if not fast_mode and not redraw and not recheck and outside_stands:
        print(*kept.value("verify"), sep="\n")  # nothing any check used has changed
        print("renders and checks unchanged: their results above are those of build/verify/report.json")
        return
    # the renders and the checks outside Python read only what the build left: they run beside the checks in Python,
    # which wait for them before the first check that reads what they wrote, and are no part of what those used
    lines, beside = [], []

    def outside_python():
        with trace.aside():
            timing.timed("runtime: three.js", runtime.web, lines.append)
            timing.timed("runtime: RealityKit", runtime.realitykit, lines.append)

    def drawing():
        with trace.aside():
            timing.timed("render", stages.render)

    if args.blender and (redraw or need_runtime and not outside_stands):
        # before the other threads start processes: Blender's libraries take Python's lock while they load, and a
        # process that starts then holds it and waits for the loader, so that neither goes on
        import bpy  # noqa: F401

    with ThreadPoolExecutor(2) as pool:
        if need_runtime:
            beside.append(pool.submit(outside_python))
        elif args.no_runtime:
            print("runtime checks skipped (--no-runtime)")
        if not redraw:
            print("renders unchanged: reusing build/renders/blender/")
        elif draws:  # Blender checks only now and then, and before work is done
            beside.append(pool.submit(drawing))
        else:
            print(f"render: running it ({redraw})")
            timing.timed("render", render.run, release=models(), draw=False)
            stages.keep("render", used, False)
        from . import contact, verify  # not before: what the renders used holds all that was imported by then

        logged = []

        def log(line):
            logged.append(line)
            print(line)

        def rendered():
            with timing.step("wait for the renders and the runtime checks"):
                for work in beside:
                    work.result()
            for line in lines:
                log(line)
            if need_runtime:
                timing.timed("contact sheets", contact.run)

        print(f"verify: running it ({recheck or 'a stage before it ran'})")
        timing.timed(
            "verify",
            verify.run,
            log=log,
            blender=args.blender,
            rendered=rendered,
            only=args.only,
            measure_record=not args.no_record,
            include_runtime=not args.no_runtime,
        )
        for work in beside:
            work.result()
        if not fast_mode:
            stages.keep("verify", used, args.blender, logged)  # only a full run whose checks all passed is kept


if __name__ == "__main__":
    main()

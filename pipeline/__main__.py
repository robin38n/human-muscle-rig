import argparse
import importlib.util
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from contextlib import nullcontext

HELD = "PIPELINE_HELD"


def main():
    parser = argparse.ArgumentParser(prog="pipeline")
    stages = ["fetch", "geometry", "preview", "render", "build", "verify", "all", "motion", "space", "closeups"]
    stages += ["carry", "record", "status", "test", "tissue"]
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
        help="preview: comma-separated structure ids; render: shot name prefix; verify: comma-separated check filters; "
        "tissue: some of solve, judge, fit, bench, prove, seed (default the first three); "
        "record: cost, to leave the values of the checks as they are recorded",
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
    parser.add_argument("--name", default="preview")
    parser.add_argument("--fresh", action="store_true", help="ignore results in build/ kept for unchanged inputs")
    parser.add_argument("--jobs", type=int, help="worker processes (default: PIPELINE_JOBS, or half the cores)")
    parser.add_argument(
        "--body",
        help="the body to work on: male (default) or female, each with its own folders; all: also both, side by side",
    )
    parser.add_argument("--region", action="append", help="tissue: a region of rig/tissue.yaml (default all)")
    parser.add_argument("--warm", action="store_true", help="tissue: start from positions saved with --only seed")
    parser.add_argument(
        "--set", help="tissue: comma-separated sets of its poses: pilot, fit, held, more, moves, activation"
    )
    parser.add_argument(
        "--pose",
        action="append",
        help="tissue: solve and judge only this pose of the sets, and those on the way to it: its angles in the order "
        "of the region's turns, --pose=60,-160",
    )
    parser.add_argument("--load", help="tissue: reference (default), passive or an activation from 0 to 1")
    parser.add_argument("--limb", action="append", choices=["arm", "leg", "trunk"], help="space: a limb (default all)")
    parser.add_argument("--level", choices=["easy", "limit"], help="space: one level of the limits (default both)")
    parser.add_argument("--samples", type=int, help="space: random poses inside each limb's box (default 256)")
    parser.add_argument(
        "--blender",
        action="store_true",
        help="all, verify: also run the Blender checks (reference renders, glTF import); motion, space: render",
    )
    args = parser.parse_args()
    from . import rust

    rust.version()
    if args.stage in ("motion", "carry"):
        if len(args.path) != 1:
            parser.error("a single path goes with the stages motion and carry")
        args.path = args.path[0]
    elif args.stage != "test":
        if args.path:
            parser.error(f"{args.stage} takes no positional path argument")
        args.path = None
    if args.body == "both" and args.stage != "all":
        parser.error("--body both goes with the stage all")
    if args.body and args.body != "both":
        assert "pipeline.paths" not in sys.modules, "paths.py has read PIPELINE_BODY already"
        os.environ["PIPELINE_BODY"] = args.body
    if args.jobs:
        os.environ["PIPELINE_JOBS"] = str(args.jobs)
    if args.fresh:
        from . import kept

        kept.fresh = time.time_ns()
        os.environ[kept.FRESH] = str(kept.fresh)
    if args.body == "both":
        return _both([a for a in sys.argv[1:] if a != "--fresh"])
    if args.stage == "status":
        from . import status

        status.run(as_json=args.as_json)
        return
    if args.stage == "test":
        from . import test_runner

        test_runner.run(args.path)
        return
    if args.stage == "verify" and args.list_checks:
        from . import verify

        verify.run(blender=args.blender, only=args.only, list_checks=True)
        return
    if args.stage == "space":
        from . import space

        start = time.monotonic()
        levels = [args.level] if args.level else space.LEVELS
        samples = space.SAMPLES if args.samples is None else args.samples
        space.run(args.limb or list(space.LIMBS), levels, samples, blender=args.blender)
        print(f"space done in {time.monotonic() - start:.1f}s")
        return
    if args.stage == "tissue":
        if importlib.util.find_spec("warp") is None:
            parser.error("the solver needs Warp: uv run --group tissue python -m pipeline tissue")
        from .tissue import run

        run.run(args.region, args.only, args.set, args.load, args.jobs, warm=args.warm, poses=args.pose)
        return
    if args.stage == "record":
        from . import record

        record.record(args.only)
        return
    if args.stage == "closeups":
        from . import closeups

        start = time.monotonic()
        closeups.run()
        print(f"closeups done in {time.monotonic() - start:.1f}s")
        return
    with nullcontext() if os.environ.get(HELD) else _alone(args.stage):
        from . import timing
        from .paths import BUILD

        start = time.monotonic()
        timing.timed(args.stage, _run, args)
        total = timing.write(BUILD / "timing" / f"{args.stage}.json")
        print(*timing.table(least=1.0), sep="\n")
        cpu = total["cpu"] + total["children"]
        print(f"cpu {cpu:.1f}s, peak {total['peak_mb']:.0f} MB (largest child {total['children_peak_mb']:.0f} MB)")
        print(f"{args.stage} done in {time.monotonic() - start:.1f}s")


def _alone(stage):
    from . import parallel
    from .paths import CACHE, ROOT

    return parallel.one_run_at_a_time(CACHE.resolve() / "pipeline.lock", f"pid {os.getpid()}: {stage} in {ROOT}")


def _told(run):
    lines = queue.SimpleQueue()

    def listen():
        for line in run.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=listen, daemon=True).start()
    return iter(lines.get, None)


def _both(arguments):
    from .paths import BODIES

    command = [sys.executable, "-m", "pipeline", *arguments, "--body"]
    how = {"env": os.environ | {HELD: "1", "PYTHONUNBUFFERED": "1"}, "stdout": subprocess.PIPE, "text": True}

    def end(*_):
        sys.exit(128 + signal.SIGTERM)

    signal.signal(signal.SIGTERM, end)
    with _alone("all"):
        runs, early = [], []
        signal.signal(signal.SIGTERM, lambda *_: early.append(True))
        try:
            for body in BODIES:
                runs.append(subprocess.Popen([*command, body], stderr=subprocess.STDOUT, **how))
            signal.signal(signal.SIGTERM, end)
            if early:
                end()
            for body, lines in zip(BODIES, [_told(run) for run in runs]):
                print(f"== {body}", flush=True)
                for line in lines:
                    print(line, end="", flush=True)
        finally:
            for run in runs:
                if sys.exception():
                    run.terminate()
            ends = [run.wait() for run in runs]
    if failed := next(filter(None, ends), 0):
        raise SystemExit(failed)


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
            measure_record=not args.no_record,
        )
    elif args.stage == "all":
        from . import trace

        with trace.recording() as used:
            _all(args, used)
    elif args.stage == "motion":
        from . import trace

        with trace.recording() as used:
            from . import bake

            bake.run(args.path, args.out, blender=args.blender, used=used)
    elif args.stage == "carry":
        from . import carry

        carry.write(args.path, args.out)


def _all(args, used):
    from . import kept

    try:
        _all_stages(args, used)
    finally:
        kept.dismiss()


def _all_stages(args, used):
    from . import geometry, kept, parallel, render, runtime, stages, timing, trace
    from .paths import CARRIED

    timing.timed("geometry", geometry.run)
    if args.blender and not CARRIED and not stages.models_stand():
        kept.begin("render", "stages._render", "render.begin")
    timing.timed("models", stages.models)
    fast_mode = args.no_runtime or args.no_record or bool(args.only)
    need_runtime = not args.no_runtime
    if need_runtime and args.only:
        from . import verify

        need_runtime = verify.needs_runtime(args.only)
    redraw, stands = stages.why("render", args.blender), stages.build_stands()
    if not redraw:
        kept.dismiss()
    if stands:
        timing.timed("build", stages.build)
    recheck = stages.why("verify", args.blender) if stands else "the release files are written anew"
    if not fast_mode and not redraw and not recheck and not runtime.stale():
        print(*kept.value("verify"), sep="\n")
        print("renders and checks unchanged: their results above are those of build/verify/report.json")
        return
    logged = []

    def log(line):
        logged.append(line)
        print(line)

    with parallel.beside(5) as pool:
        exporting = None if stands else pool.submit(timing.timed, "build", stages.build)

        def exported():
            if exporting:
                exporting.result()

        def outside_python(name, work):
            exported()
            with trace.aside():
                timing.timed(name, work, log)

        def drawing():
            with trace.aside():
                timing.timed("render", stages.render)

        beside = []
        if need_runtime:
            beside.append(pool.submit(outside_python, "runtime: three.js", runtime.web))
            beside.append(pool.submit(outside_python, "runtime: RealityKit", runtime.realitykit))
        elif args.no_runtime:
            print("runtime checks skipped (--no-runtime)")
        if not redraw:
            print("renders unchanged: reusing build/renders/blender/")
        elif args.blender:
            beside.append(pool.submit(drawing))
        else:
            print(f"render: running it ({redraw})")
            timing.timed("render", render.run, release=stages.release(), draw=False)
            stages.keep("render", used, False)
        from . import contact, verify

        def rendered():
            for work in beside:
                work.result()

        def sheets():
            rendered()
            timing.timed("contact sheets", contact.run)

        laid_out = pool.submit(sheets if need_runtime else rendered)
        print(f"verify: running it ({recheck or 'a stage before it ran'})")
        timing.timed(
            "verify",
            verify.run,
            log=log,
            blender=args.blender,
            exported=exported,
            rendered=rendered,
            only=args.only,
            measure_record=not args.no_record,
            include_runtime=not args.no_runtime,
        )
        exported()
        laid_out.result()
        if not fast_mode:
            stages.keep("verify", used, args.blender, logged)


if __name__ == "__main__":
    main()

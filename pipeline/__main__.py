"""Command line: `uv run python -m pipeline <stage>`."""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor


def main():
    parser = argparse.ArgumentParser(prog="pipeline")
    stages = ["fetch", "geometry", "preview", "render", "build", "verify", "all", "motion", "space", "closeups"]
    stages.append("record")
    parser.add_argument("stage", choices=stages)
    parser.add_argument("path", nargs="?", help="motion: a pose and clip file (JSON or YAML) or a folder of them")
    parser.add_argument("--out", help="motion: folder for what it writes (default build/motion/<name of the path>)")
    parser.add_argument(
        "--only", help="preview: comma-separated structure ids to show on the bones; render: shot name prefix"
    )
    parser.add_argument("--name", default="preview")
    parser.add_argument("--keep-geometry", action="store_true", help="all: reuse the geometry in build/")
    parser.add_argument("--fresh", action="store_true", help="ignore results in build/ kept for unchanged inputs")
    parser.add_argument("--jobs", type=int, help="worker processes (default: PIPELINE_JOBS, or half the cores)")
    parser.add_argument("--limb", action="append", choices=["arm", "leg", "trunk"], help="space: a limb (default all)")
    parser.add_argument("--level", choices=["easy", "limit"], help="space: one level of the limits (default both)")
    parser.add_argument("--samples", type=int, help="space: random poses inside each limb's box (default 256)")
    parser.add_argument(
        "--blender",
        action="store_true",
        help="all, verify: also run the Blender checks (reference renders, glTF import); motion, space: render",
    )
    args = parser.parse_args()
    if (args.stage == "motion") != (args.path is not None):
        parser.error("a path goes with the stage motion, and only with it")
    if args.jobs:
        os.environ["PIPELINE_JOBS"] = str(args.jobs)  # the workers read it too
    if args.fresh:
        from . import cache

        cache.enabled = False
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
    from . import timing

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

        verify.run(blender=args.blender)
    elif args.stage == "all":
        from . import build, contact, geometry, render, runtime, verify

        if not args.keep_geometry:
            timing.timed("geometry", geometry.run)
        release = timing.timed("build", build.run)
        # the checks outside Python read only dist/ and build/verify/: they run beside the renders and the checks in
        # Python, which wait for them before the first check that reads what they wrote
        lines = []
        with ThreadPoolExecutor(1) as pool:
            outside = pool.submit(
                lambda: (
                    timing.timed("runtime: three.js", runtime.web, lines.append),
                    timing.timed("runtime: RealityKit", runtime.realitykit, lines.append),
                )
            )
            # Blender checks only now and then, and before work is done
            timing.timed("render", render.run, release=release, draw=args.blender)

            def rendered():
                timing.timed("wait for the runtime checks", outside.result)
                print(*lines, sep="\n")
                timing.timed("contact sheets", contact.run)

            timing.timed("verify", verify.run, release, blender=args.blender, rendered=rendered)
    elif args.stage == "motion":
        from . import bake

        bake.run(args.path, args.out, blender=args.blender)


if __name__ == "__main__":
    main()

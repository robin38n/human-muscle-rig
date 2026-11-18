"""Command line: `uv run python -m pipeline <stage>`."""

import argparse
import os
import time


def main():
    parser = argparse.ArgumentParser(prog="pipeline")
    parser.add_argument("stage", choices=["fetch", "geometry", "preview", "render", "build", "verify", "all"])
    parser.add_argument(
        "--only", help="preview: comma-separated structure ids to show on the bones; render: shot name prefix"
    )
    parser.add_argument("--name", default="preview")
    parser.add_argument("--keep-geometry", action="store_true", help="all: reuse the geometry in build/")
    parser.add_argument("--fresh", action="store_true", help="ignore results in build/ kept for unchanged inputs")
    parser.add_argument("--jobs", type=int, help="worker processes (default: PIPELINE_JOBS, or half the cores)")
    parser.add_argument(
        "--blender",
        action="store_true",
        help="all, verify: also run the Blender checks (reference renders, glTF import)",
    )
    args = parser.parse_args()
    if args.jobs:
        os.environ["PIPELINE_JOBS"] = str(args.jobs)  # the workers read it too
    if args.fresh:
        from . import cache

        cache.enabled = False
    from . import parallel
    from .paths import CACHE, ROOT

    # one run at a time on this machine: worktrees link the same .cache, so their runs wait here too
    with parallel.one_run_at_a_time(CACHE.resolve() / "pipeline.lock", f"pid {os.getpid()}: {args.stage} in {ROOT}"):
        start = time.time()
        _run(args)
        print(f"{args.stage} done in {time.time() - start:.1f}s")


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

        verify.run(blender=args.blender)
    elif args.stage == "all":
        from . import build, contact, geometry, pose, render, runtime, verify

        if not args.keep_geometry:
            geometry.run()
        m = build.run()
        render.run(m=m, draw=args.blender)  # Blender checks only now and then, and before work is done
        runtime.web()
        runtime.realitykit()
        contact.run()
        verify.run(m, build.sample_clips(m, pose.Motion.of(m)), blender=args.blender)


if __name__ == "__main__":
    main()

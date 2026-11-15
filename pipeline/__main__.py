"""Command line: `uv run python -m pipeline <stage>`."""

import argparse
import time


def main():
    parser = argparse.ArgumentParser(prog="pipeline")
    parser.add_argument("stage", choices=["fetch", "geometry", "preview", "render", "build", "verify", "all"])
    parser.add_argument(
        "--only", help="preview: comma-separated structure ids to show on the bones; render: shot name prefix"
    )
    parser.add_argument("--name", default="preview")
    parser.add_argument("--keep-geometry", action="store_true", help="all: reuse the geometry in build/")
    args = parser.parse_args()
    start = time.time()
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

        verify.run()
    elif args.stage == "all":
        from . import build, contact, geometry, pose, render, runtime, verify

        if not args.keep_geometry:
            geometry.run()
        m = build.run()
        render.run(m=m)
        runtime.web()
        runtime.realitykit()
        contact.run()
        verify.run(m, build.sample_clips(m, pose.Motion(m.skeleton)))
    print(f"{args.stage} done in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
